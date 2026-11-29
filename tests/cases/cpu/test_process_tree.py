import os
import signal
from pathlib import Path

from expman.resources import process_tree


def process(root, pid, parent, pages, *, started=1):
    directory = root / str(pid)
    thread = directory / "task" / str(pid)
    thread.mkdir(parents=True, exist_ok=True)
    (thread / "children").write_text("")
    fields = ["0"] * 22
    fields[0], fields[1], fields[19], fields[21] = (
        "S",
        str(parent),
        str(started),
        str(pages),
    )
    (directory / "stat").write_text(
        f"{pid} (name has a ) and spaces) " + " ".join(fields)
    )
    return thread / "children"


def test_tree_rss_follows_children_from_all_threads_once(monkeypatch, tmp_path):
    monkeypatch.setattr(process_tree, "_PROC", tmp_path)
    main = process(tmp_path, 100, 1, 2)
    second_thread = main.parents[1] / "101"
    second_thread.mkdir()
    (second_thread / "children").write_text("200 201 202")
    main.write_text("200")
    process(tmp_path, 200, 100, 4).write_text("300")
    process(tmp_path, 300, 200, 3)
    # PID 201 has exited and PID 202 now belongs to an unrelated process.
    process(tmp_path, 202, 1, 500)
    expected = 9 * os.sysconf("SC_PAGE_SIZE") / 1024
    assert process_tree.tree_rss_kb(100) == expected
    main.unlink()
    assert process_tree.tree_rss_kb(100) == expected
    assert process_tree.tree_rss_kb(201) is None


def test_kill_descendants_rechecks_identity_before_signalling(monkeypatch, tmp_path):
    monkeypatch.setattr(process_tree, "_PROC", tmp_path)
    process(tmp_path, 100, 1, 2).write_text("200")
    process(tmp_path, 200, 100, 4).write_text("300")
    process(tmp_path, 300, 200, 3)

    open_dir = os.open

    def open_then_reuse(directory, flags):
        fd = open_dir(directory, flags)
        if directory.name == "200":
            process(tmp_path, 200, 1, 30, started=2)
        return fd

    signals = []

    def send(fd, sig):
        signals.append((Path(os.readlink(f"/proc/self/fd/{fd}")).name, sig))

    monkeypatch.setattr(os, "open", open_then_reuse)
    monkeypatch.setattr(process_tree, "_send_pidfd_signal", send)
    process_tree.kill_descendants(100)
    assert signals == [("300", signal.SIGKILL)]


def test_pidfd_signal_without_python_binding(monkeypatch):
    monkeypatch.delattr(signal, "pidfd_send_signal", raising=False)
    fd = os.open("/proc/self", os.O_RDONLY | os.O_DIRECTORY)
    try:
        # Signal zero checks the handle without delivering a signal.
        process_tree._send_pidfd_signal(fd, 0)
    finally:
        os.close(fd)
