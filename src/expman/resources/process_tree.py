"""Sample and terminate a worker's descendants on Linux."""

import ctypes
import errno
import os
import signal
from collections import defaultdict
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import NamedTuple

_PROC = Path("/proc")


class _Process(NamedTuple):
    pid: int
    parent: int
    started: int
    rss_pages: int


def _process(pid: int) -> _Process | None:
    try:
        raw = (_PROC / str(pid) / "stat").read_bytes()
    except (FileNotFoundError, ProcessLookupError):
        return None
    # comm can contain spaces, newlines and ')'. Fields after its closing ')'
    # start at field 3; PPID, starttime and RSS are fields 4, 22 and 24.
    fields = raw.rpartition(b")")[2].split()
    return _Process(pid, int(fields[1]), int(fields[19]), int(fields[21]))


def _children(pid: int) -> set[int]:
    children = set()
    tasks = _PROC / str(pid) / "task"
    for thread in tasks.iterdir():
        try:
            children.update(map(int, (thread / "children").read_bytes().split()))
        except (FileNotFoundError, ProcessLookupError):
            if thread.is_dir():
                raise  # The thread exists but the kernel lacks its children file.
    return children


def _tree(
    root_pid: int, children_of: Callable[[int], set[int]]
) -> list[_Process] | None:
    root = _process(root_pid)
    if root is None:
        return []
    pending = [root]
    seen = {root.pid}
    processes = []
    while pending:
        process = pending.pop()
        processes.append(process)
        try:
            children = children_of(process.pid)
        except OSError:
            if _process(process.pid) is not None:
                return None
            continue
        descendants = []
        for pid in children - seen:
            child = _process(pid)
            if child is not None and child.parent == process.pid:
                descendants.append(child)
        if descendants:
            # The PID can be recycled while we enumerate its threads' children.
            current = _process(process.pid)
            if current is not None and current.started == process.started:
                pending.extend(descendants)
                seen.update(child.pid for child in descendants)
    return processes


def _snapshot(root_pid: int) -> list[_Process]:
    processes = _tree(root_pid, _children)
    if processes is not None:
        return processes
    # Some kernels omit task/<tid>/children. Index visible PPIDs once for
    # this sample, then validate parentage just as on the usual fast path.
    by_parent = defaultdict(set)
    for directory in _PROC.iterdir():
        if directory.name.isdecimal():
            with suppress(PermissionError):
                process = _process(int(directory.name))
                if process is not None:
                    by_parent[process.parent].add(process.pid)
    return _tree(root_pid, by_parent.__getitem__) or []


def tree_rss_kb(root_pid: int) -> float | None:
    """Sum current resident pages of the worker and its observable descendants."""
    try:
        processes = _snapshot(root_pid)
    except (OSError, ValueError, IndexError):
        return None
    if not processes:
        return None
    return (
        sum(process.rss_pages for process in processes)
        * os.sysconf("SC_PAGE_SIZE")
        / 1024
    )


def _send_pidfd_signal(fd: int, sig: int) -> None:
    """Signal the pinned process even when Python was built with older headers."""
    send_signal = getattr(signal, "pidfd_send_signal", None)
    if send_signal is not None:
        send_signal(fd, sig)
        return
    libc = ctypes.CDLL(None, use_errno=True)
    wrapper = getattr(libc, "pidfd_send_signal", None)
    if wrapper is not None:
        result = wrapper(fd, sig, None, 0)
    elif (
        os.uname().machine in ("x86_64", "aarch64")
        and ctypes.sizeof(ctypes.c_void_p) == 8
    ):
        # Linux assigns __NR_pidfd_send_signal 424 on these two 64-bit ABIs.
        result = libc.syscall(424, fd, sig, None, 0)
    else:
        raise OSError(errno.ENOSYS, "pidfd_send_signal is unavailable")
    if result == -1:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def kill_descendants(root_pid: int) -> None:
    """Kill reachable descendants, including children that started a new session."""
    try:
        processes = _snapshot(root_pid)
    except (OSError, ValueError, IndexError):
        return
    for process in reversed(processes[1:]):
        with suppress(OSError):
            # An open proc PID directory works as a pidfd for signal delivery.
            # Pin it first so PID reuse after the identity check is harmless.
            fd = os.open(_PROC / str(process.pid), os.O_RDONLY | os.O_DIRECTORY)
            try:
                current = _process(process.pid)
                if current is not None and current.started == process.started:
                    _send_pidfd_signal(fd, signal.SIGKILL)
            finally:
                os.close(fd)
