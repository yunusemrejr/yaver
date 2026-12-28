"""Exercise an actual YAVER terminal without loading weights or opening user state."""

import fcntl
import os
from pathlib import Path
import select
import signal
import sqlite3
import struct
import subprocess
import sys
import tempfile
import termios
import time


def exercise(binary, data):
    master, slave = os.openpty()

    def resize(cols, rows):
        size = struct.pack("HHHH", rows, cols, 0, 0)
        fcntl.ioctl(slave, termios.TIOCSWINSZ, size)

    def wait_for(text):
        received = bytearray()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if select.select([master], [], [], 0.1)[0]:
                received.extend(os.read(master, 65536))
                if text in received:
                    return
            elif process.poll() is not None:
                break
        raise AssertionError(f"Missing terminal output {text!r}")

    resize(124, 36)
    settings = termios.tcgetattr(slave)
    args = [binary, "--threads", "1", "--no-voice", "--data-dir", data,
            "--model", data / "absent.yvr", "--kb", data / "absent.ykb"]
    process = subprocess.Popen(args, stdin=slave, stdout=slave, stderr=slave, cwd=data)
    try:
        wait_for(b"YAVER")
        os.write(master, b"/help\r")
        wait_for(b"/sandbox")
        resize(76, 24)
        process.send_signal(signal.SIGWINCH)
        wait_for(b"\x1b[24;")
        # Both submits can arrive before the worker has saved even the first message.
        os.write(master, b"Call me Deniz.\rWhat should you call me?\r")
        wait_for(b"asked me to call you Deniz")
        os.write(master, b"\x11")
        wait_for(b"\x1b[?1049l")
        assert process.wait(timeout=10) == 0
        assert termios.tcgetattr(slave) == settings, "Terminal was left in raw mode"
        db = sqlite3.connect(data / "mind.db")
        try:
            turns = list(db.execute("SELECT role, content FROM turns ORDER BY id"))
            assert [r for r, _ in turns] == ["user", "assistant", "user", "assistant"], turns
            assert turns[0][1] == "Call me Deniz."
            assert turns[2][1] == "What should you call me?"
            assert turns[3][1] == "You asked me to call you Deniz."
        finally:
            db.close()
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=10)
        os.close(master)
        os.close(slave)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="yaver-tty-") as work:
        exercise(Path(sys.argv[1]).absolute(), Path(work))
    print("[PASS] Terminal resize, rapid input, ordering, recall and Ctrl-Q")
