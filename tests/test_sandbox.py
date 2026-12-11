"""Program sandbox for condition C."""
from __future__ import annotations

import os
import time

import pytest

from offload.runtime.sandbox import output_text, run_program


def test_runs_and_prints():
    r = run_program("a = 48 // 2\nprint(a + 48)")
    assert r.ok and r.stdout.strip() == "72"
    assert output_text(r) == "72"


def test_timeout():
    t = time.perf_counter()
    r = run_program("while True:\n    pass", timeout=2.0)
    assert not r.ok and r.error == "timeout"
    assert time.perf_counter() - t < 6
    assert output_text(r) == "Error: timeout"


def test_no_network():
    code = (
        "import socket\n"
        "try:\n"
        "    socket.create_connection(('1.1.1.1', 80), timeout=2)\n"
        "    print('connected')\n"
        "except OSError as e:\n"
        "    print('blocked')\n"
        "try:\n"
        "    import urllib.request\n"
        "    print('urllib')\n"
        "except ImportError:\n"
        "    print('no urllib')\n"
    )
    r = run_program(code)
    assert r.ok, r.stderr
    assert r.stdout.splitlines() == ["blocked", "no urllib"]


def test_errors_reported():
    r = run_program("print(1/0)")
    assert not r.ok and "ZeroDivisionError" in output_text(r)


def test_isolated_environment():
    r = run_program("import os, sys\nprint(len(os.environ) <= 3, sys.flags.isolated)")
    assert r.stdout.split() == ["True", "1"]


@pytest.mark.skipif(os.name != "posix", reason="RLIMIT_AS memory cap is POSIX-only (the GPU machines)")
def test_memory_cap():
    r = run_program("x = bytearray(1024 * 1024 * 1024)\nprint('allocated')", memory_mb=256)
    assert not r.ok and "allocated" not in r.stdout
