"""The Hugging Face Hub as the one store for everything the GPU jobs produce, so a session that
crashes or hits Kaggle's 12-hour limit restarts where it stopped.

One private *dataset* repo (default ``<your HF user>/offload-study``; override with ``HF_REPO``)
holds the same layout as ``/kaggle/working``:

    runs/<run>/            run.json, model/ (adapter), adapters/stepN/, eval*/, mech/, and while a
                           run is unfinished its resumable trainer/checkpoint-N/
    programs/              condition-C programs (Job 1), including programs_partial.jsonl mid-way
    logs/<job>/            worker logs
    results/<job>/         analysis, report, figures

* :func:`pull` downloads the files a job needs before it starts (by default without the bulky
  ``episodes.jsonl`` and mechanistic caches, which resuming never reads).
* :class:`HubSync` pushes a folder every few minutes from a background thread, and once more on
  :meth:`HubSync.stop`.  It only uploads files that changed, skips files still being written
  (modified in the last ``settle`` seconds, ``*.tmp``) except job logs (``logs/``: uploaded every
  round as a snapshot, so a session that is cut off still leaves its logs), uploads a training
  checkpoint only once it is complete, deletes remote checkpoints the trainer rotated away, and deletes a run's
  remote ``trainer/`` once the run has finished (its ``run.json`` exists).  Files are hard-linked
  into a staging folder before the upload, so a checkpoint the trainer deletes meanwhile still
  uploads whole.

Authentication: ``HF_TOKEN`` (a *write* token; on Kaggle a notebook secret) or ``hf auth login``.
"""
from __future__ import annotations

import fnmatch
import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

DEFAULT_REPO_NAME = "offload-study"
REPO_TYPE = "dataset"
# never uploaded or downloaded, whatever the caller asks for. Residual caches (GBs each, rebuilt when needed)
# are here because notebook 4 pulls with its own ignore list, and 15 GB of old ones once filled Kaggle's disk
IGNORE = ["*.tmp", "*/__pycache__/*", "*.pyc", "*.lock", ".cache/*", "*/.cache/*", "*/mech/cache_*"]
NO_PULL = ["*episodes.jsonl"]
SYNCED_DIRS = ("runs", "programs", "programs_smoke", "logs", "results")
LIVE = ("logs/",)  # append-only job logs: uploaded every round even while being written (a copy)
CHECKPOINT_FILES = {"trainer_state.json", "optimizer.pt", "scheduler.pt"}
WEIGHT_FILES = ("adapter_model.safetensors", "model.safetensors", "pytorch_model.bin")


def _api(api=None):
    if api is not None:
        return api
    from huggingface_hub import HfApi

    return HfApi()


def resolve_repo(repo: str | None = None, api=None) -> str:
    """``repo`` or ``$HF_REPO`` ("name" or "user/name"); default ``<HF user>/offload-study``."""
    repo = repo or os.environ.get("HF_REPO") or DEFAULT_REPO_NAME
    if "/" in repo:
        return repo
    return f"{_api(api).whoami()['name']}/{repo}"


def ensure_repo(repo: str, api=None) -> str:
    _api(api).create_repo(repo, repo_type=REPO_TYPE, private=True, exist_ok=True)
    return repo


def _live(rel: str) -> bool:
    return rel.startswith(LIVE)


def matches(path: str, patterns) -> bool:
    return any(fnmatch.fnmatch(path, p) for p in (patterns or []))


def checkpoint_complete(d: Path) -> bool:
    """A trainer checkpoint folder holding weights, optimiser, scheduler and trainer state."""
    if not Path(d).is_dir():
        return False
    names = {p.name for p in Path(d).iterdir()}
    weights = any(w in names for w in WEIGHT_FILES) or any(n.startswith("model-") and n.endswith(".safetensors")
                                                            for n in names)
    return weights and CHECKPOINT_FILES <= names


def remote_files(repo: str, api=None) -> dict[str, int]:
    """``{path: size}`` of every file in the repo ({} if the repo does not exist yet)."""
    from huggingface_hub.errors import RepositoryNotFoundError

    try:
        tree = _api(api).list_repo_tree(repo, repo_type=REPO_TYPE, recursive=True)
        return {f.path: f.size for f in tree if getattr(f, "size", None) is not None}  # files, not folders
    except RepositoryNotFoundError:
        return {}


def _checkpoint_of(parts: list[str]) -> str | None:
    """``runs/<run>/trainer/checkpoint-N`` for a path inside a checkpoint, else None."""
    if "trainer" in parts:
        i = parts.index("trainer")
        if i + 1 < len(parts) - 1 and parts[i + 1].startswith("checkpoint-"):
            return "/".join(parts[: i + 2])
    return None


def _step(path: str) -> int:
    try:
        return int(path.rsplit("-", 1)[-1])
    except ValueError:
        return -1


def latest_complete_checkpoint(trainer_dir) -> str | None:
    """The newest ``checkpoint-N`` under ``trainer_dir`` that is complete (a crash or a
    half-finished upload can leave a newer, partial one)."""
    cps = sorted(Path(trainer_dir).glob("checkpoint-*"), key=lambda p: _step(p.name))
    done = [c for c in cps if checkpoint_complete(c)]
    return str(done[-1]) if done else None


def run_patterns(runs, base_models=(), extra=()) -> list[str]:
    """Pull patterns for a run list: every run's folder, the base models' evaluations, and the
    B adapters that recovery runs start from."""
    pats = [f"runs/{r.name}/*" for r in runs]
    for r in runs:
        init = getattr(r, "init_adapter", None)
        if init and str(init).replace("\\", "/").startswith("runs/"):
            pats.append(str(init).replace("\\", "/").rstrip("/") + "/*")
    pats += [f"runs/{b}__base/*" for b in base_models]
    return sorted(set(pats)) + list(extra)


def pull(repo: str, local_dir, allow_patterns=None, ignore_patterns=NO_PULL, api=None) -> int:
    """Download the matching files into ``local_dir`` (same layout as the repo).  Returns how
    many files matched; 0 if the repo is empty or does not exist yet."""
    files = remote_files(repo, api)
    sel = [f for f in files if (allow_patterns is None or matches(f, allow_patterns))
           and not matches(f, ignore_patterns) and not matches(f, IGNORE)]
    if not sel:
        return 0
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=repo, repo_type=REPO_TYPE, local_dir=str(local_dir), allow_patterns=sel,
                      max_workers=8)
    return len(sel)


class HubSync:
    """Push ``root/<dir>`` for ``dir`` in ``include`` to the same paths in ``repo``, every
    ``every`` minutes in a background thread, and once more on :meth:`stop`."""

    def __init__(self, repo: str, root, include=SYNCED_DIRS, every: float = 10.0, settle: float = 20.0,
                 api=None, ignore=IGNORE, log=None):
        self.repo, self.root, self.include = repo, Path(root), tuple(include)
        self.every, self.settle, self.ignore = every, settle, list(ignore)
        self.api = _api(api)
        self.log = log or (lambda m: print(m, file=sys.stderr, flush=True))
        self.remote = remote_files(repo, self.api)
        # files already on the Hub with the same size (e.g. just pulled) are not uploaded again
        self.sent: dict[str, tuple[int, int]] = {}
        for rel, size in self.remote.items():
            p = self.root / rel
            if p.is_file() and p.stat().st_size == size:
                self.sent[rel] = (p.stat().st_size, p.stat().st_mtime_ns)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.commits = 0

    # -- what to push --------------------------------------------------------------------------
    def scan(self, settle: float | None = None) -> tuple[list[str], list[str]]:
        """(files to upload, remote folders to delete).  A training checkpoint is uploaded only
        when it is complete and none of its files changed in the last ``settle`` seconds, all
        of it in the same round; the checkpoint it replaces is deleted in that same round."""
        settle = self.settle if settle is None else settle
        now = time.time()
        cand: list[tuple[str, tuple[int, int], float]] = []
        ckpt_files: dict[str, list[tuple[str, tuple[int, int], float]]] = {}
        finished: set[str] = set()
        for top in self.include:
            base = self.root / top
            if not base.is_dir():
                continue
            for f in sorted(base.rglob("*")):
                if not f.is_file():
                    continue
                rel = f.relative_to(self.root).as_posix()
                if matches(rel, self.ignore):
                    continue
                try:
                    st = f.stat()
                except FileNotFoundError:
                    continue
                item = (rel, (st.st_size, st.st_mtime_ns), st.st_mtime)
                parts = rel.split("/")
                if parts[0] == "runs" and len(parts) == 3 and parts[2] == "run.json":
                    finished.add("/".join(parts[:2]))
                ck = _checkpoint_of(parts)
                if ck:
                    ckpt_files.setdefault(ck, []).append(item)
                else:
                    cand.append(item)
        adds = [rel for rel, key, mt in cand if (now - mt >= settle or _live(rel)) and self.sent.get(rel) != key]
        ready: set[str] = set()
        for ck, items in ckpt_files.items():
            if not checkpoint_complete(self.root / ck) or any(now - mt < settle for _, _, mt in items):
                continue  # unfinished or still being written: the whole checkpoint waits
            ready.add(ck)
            adds += [rel for rel, key, _ in items if self.sent.get(rel) != key]
        deletes: set[str] = set()
        for rel in self.remote:
            parts = rel.split("/")
            if parts[0] != "runs" or "trainer" not in parts:
                continue
            run = "/".join(parts[:2])
            if run in finished:
                deletes.add("/".join(parts[: parts.index("trainer") + 1]))  # finished: drop trainer/
                continue
            ck = _checkpoint_of(parts)
            if ck and ck not in ready and not (self.root / ck).exists():
                parent, step = ck.rsplit("/", 1)
                if any(r.rsplit("/", 1)[0] == parent and _step(r) > _step(step) for r in ready):
                    deletes.add(ck)  # rotated away by the trainer; a newer one goes up now
        adds = [a for a in adds if not any(a.startswith(d + "/") for d in deletes)]
        return sorted(adds), sorted(deletes)

    # -- push ----------------------------------------------------------------------------------
    def push(self, settle: float | None = None, batch: int = 2000) -> int:
        """One sync round; returns the number of operations committed."""
        from huggingface_hub import CommitOperationAdd, CommitOperationDelete

        with self._lock:
            adds, deletes = self.scan(settle)
            if not adds and not deletes:
                return 0
            stage = Path(tempfile.mkdtemp(prefix="hubsync_", dir=self.root if os.name != "nt" else None))
            try:
                staged: list[tuple[str, Path, tuple[int, int]]] = []
                for rel in adds:
                    src, dst = self.root / rel, stage / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        st = src.stat()
                        if _live(rel):
                            shutil.copy2(src, dst)  # a snapshot: the job keeps appending to the log
                        else:
                            try:
                                os.link(src, dst)
                            except OSError:
                                shutil.copy2(src, dst)
                    except FileNotFoundError:
                        continue
                    staged.append((rel, dst, (st.st_size, st.st_mtime_ns)))
                ops = [CommitOperationAdd(path_in_repo=rel, path_or_fileobj=str(p)) for rel, p, _ in staged]
                ops += [CommitOperationDelete(path_in_repo=d + "/", is_folder=True) for d in deletes]
                done = 0
                for i in range(0, len(ops), batch):
                    chunk = ops[i: i + batch]
                    self.api.create_commit(self.repo, operations=chunk, repo_type=REPO_TYPE,
                                           commit_message=f"sync: {sum(isinstance(o, CommitOperationAdd) for o in chunk)}"
                                                          f" files, {sum(isinstance(o, CommitOperationDelete) for o in chunk)}"
                                                          " deletions")
                    self.commits += 1
                    done += len(chunk)
                for d in deletes:
                    for rel in [r for r in self.remote if r.startswith(d + "/")]:
                        self.remote.pop(rel, None)
                        self.sent.pop(rel, None)
                for rel, _, key in staged:
                    self.sent[rel] = key
                    self.remote[rel] = key[0]
                self.log(f"[hub] pushed {len(staged)} files, {len(deletes)} deletions to {self.repo}")
                return done
            finally:
                shutil.rmtree(stage, ignore_errors=True)

    # -- background thread ---------------------------------------------------------------------
    def _loop(self):
        while not self._stop.wait(self.every * 60):
            try:
                self.push()
            except Exception as e:  # network hiccups etc.: try again next round
                self.log(f"[hub] push failed ({type(e).__name__}: {e}); retrying in {self.every} min")

    def start(self) -> "HubSync":
        self._thread = threading.Thread(target=self._loop, name="hub-sync", daemon=True)
        self._thread.start()
        self.log(f"[hub] syncing {self.root}/{{{','.join(self.include)}}} -> {self.repo} every {self.every} min")
        return self

    def stop(self, final: bool = True, retries: int = 3) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=600)
        if final:
            for k in range(retries):
                try:
                    self.push(settle=0)
                    return
                except Exception as e:
                    self.log(f"[hub] final push failed ({type(e).__name__}: {e}); attempt {k + 1}/{retries}")
                    time.sleep(10)


def start_sync(root="/kaggle/working", include=SYNCED_DIRS, every: float = 10.0, repo: str | None = None) -> HubSync:
    """Notebook helper: resolve/create the repo and start syncing ``root``."""
    repo = ensure_repo(resolve_repo(repo))
    return HubSync(repo, root, include=include, every=every).start()
