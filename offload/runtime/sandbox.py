"""Program sandbox for condition C.

Runs a model-written Python program in a separate process:
  * ``python -I -S`` (isolated mode, no site-packages, no user env), empty
    environment, a fresh temporary working directory;
  * wall-clock timeout (default 5 s);
  * memory cap (default 256 MB) via ``RLIMIT_AS`` on POSIX (Kaggle/Colab/A100);
    on Windows a Job-object limit is not set up and only the timeout and output
    caps apply — the cap is enforced on the Linux machines that run the study;
  * no network: on Linux the child is started in a new network namespace with
    ``unshare -rn`` when the kernel allows it; in every case the ``socket``
    module is disabled inside the child before the program runs.
  * CPU-time limit (``RLIMIT_CPU``) and a cap on output size.

This contains arithmetic programs written by a small model; it is not a
security boundary against a determined attacker.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass

PRELUDE = r"""
import sys, builtins
def _blocked(*a, **k):
    raise OSError("network access is disabled in the sandbox")
try:
    import socket as _s
    for _n in ("socket", "create_connection", "create_server", "getaddrinfo", "socketpair", "fromfd"):
        if hasattr(_s, _n):
            setattr(_s, _n, _blocked)
except Exception:
    pass
for _m in ("urllib.request", "http.client", "ftplib", "smtplib", "ssl", "requests"):
    sys.modules[_m] = None
del _blocked
"""


@dataclass
class ProgramResult:
    ok: bool
    stdout: str
    stderr: str
    error: str | None = None  # "timeout" | "memory" | "exit_code" | ...
    returncode: int | None = None


_UNSHARE_OK: bool | None = None


def _unshare_available() -> bool:
    global _UNSHARE_OK
    if _UNSHARE_OK is None:
        _UNSHARE_OK = False
        if sys.platform.startswith("linux") and shutil.which("unshare"):
            try:
                r = subprocess.run(["unshare", "-rn", "true"], capture_output=True, timeout=5)
                _UNSHARE_OK = r.returncode == 0
            except Exception:
                _UNSHARE_OK = False
    return _UNSHARE_OK


def _posix_limits(mem_bytes: int, cpu_seconds: int):
    def set_limits():
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
        resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))
        try:
            resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
        except (ValueError, OSError):
            pass
        os.setsid()

    return set_limits


def run_program(
    code: str,
    timeout: float = 5.0,
    memory_mb: int = 256,
    max_output_chars: int = 10_000,
    python: str | None = None,
) -> ProgramResult:
    python = python or sys.executable
    with tempfile.TemporaryDirectory(prefix="offload_sbx_") as tmp:
        path = os.path.join(tmp, "prog.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(PRELUDE + "\n" + code + "\n")
        cmd = [python, "-I", "-S", "-X", "utf8", path]
        kwargs: dict = {}
        if os.name == "posix":
            kwargs["preexec_fn"] = _posix_limits(memory_mb * 1024 * 1024, int(timeout) + 1)
            if _unshare_available():
                cmd = ["unshare", "-rn"] + cmd
        env = {"PYTHONIOENCODING": "utf-8", "PYTHONHASHSEED": "0"}
        if os.name == "nt":
            env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", r"C:\Windows")
        try:
            r = subprocess.run(
                cmd,
                cwd=tmp,
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=timeout,
                **kwargs,
            )
        except subprocess.TimeoutExpired as e:
            out = (e.stdout or b"").decode("utf-8", "replace")[:max_output_chars]
            return ProgramResult(False, out, "", "timeout")
        out = r.stdout.decode("utf-8", "replace")[:max_output_chars]
        err = r.stderr.decode("utf-8", "replace")[-2000:]
        if r.returncode != 0:
            kind = "memory" if "MemoryError" in err else "exit_code"
            return ProgramResult(False, out, err, kind, r.returncode)
        return ProgramResult(True, out, err, None, 0)


def output_text(res: ProgramResult) -> str:
    """What the runtime writes into the ```output block."""
    if res.ok:
        return res.stdout.strip()
    if res.error == "timeout":
        return "Error: timeout"
    last = res.stderr.strip().splitlines()[-1] if res.stderr.strip() else res.error
    return f"Error: {last}"
