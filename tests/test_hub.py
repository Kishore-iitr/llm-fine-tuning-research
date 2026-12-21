"""The Hugging Face Hub resume store (offload/hub.py) against an in-memory fake Hub: what gets
pushed, when checkpoints go up and come down, what a restarted session pulls, and that resuming
picks the newest *complete* checkpoint.  No network."""
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from offload import hub
from offload.data.io import read_jsonl, write_json, write_jsonl


class FakeHub:
    def __init__(self):
        self.files: dict[str, bytes] = {}
        self.commits = []

    def whoami(self):
        return {"name": "someone"}

    def create_repo(self, repo, **kw):
        return repo

    def list_repo_tree(self, repo, repo_type=None, recursive=True):
        return [SimpleNamespace(path=p, size=len(b)) for p, b in self.files.items()]

    def create_commit(self, repo, operations, repo_type=None, commit_message=""):
        for op in operations:
            if op.__class__.__name__ == "CommitOperationDelete":
                pre = op.path_in_repo.rstrip("/") + "/"
                for p in [p for p in self.files if p.startswith(pre) or p == op.path_in_repo]:
                    del self.files[p]
            else:
                self.files[op.path_in_repo] = Path(op.path_or_fileobj).read_bytes()
        self.commits.append(commit_message)


def _old(p: Path, age: float = 120):
    t = time.time() - age
    for f in [p] if p.is_file() else [q for q in p.rglob("*") if q.is_file()]:
        os.utime(f, (t, t))


def _ckpt(d: Path, step: int, complete: bool = True) -> Path:
    c = d / f"checkpoint-{step}"
    c.mkdir(parents=True)
    names = ["adapter_model.safetensors", "trainer_state.json", "scheduler.pt", "rng_state.pth"]
    names += ["optimizer.pt"] if complete else []
    for n in names:
        (c / n).write_bytes(f"{n}@{step}".encode())
    return c


def test_push_uploads_changed_settled_files_only(tmp_path):
    api = FakeHub()
    run = tmp_path / "runs" / "r1"
    write_json(run / "eval" / "gsm8k" / "D2" / "summary.json", {"accuracy": 0.5})
    (run / "eval" / "x.json.123.tmp").write_text("partial")
    (tmp_path / "scratch").mkdir()
    (tmp_path / "scratch" / "ignored.txt").write_text("not a synced dir")
    _old(tmp_path)
    write_json(run / "eval" / "gsm8k" / "D4" / "summary.json", {"accuracy": 0.6})  # just written: waits
    s = hub.HubSync("me/repo", tmp_path, api=api, log=lambda m: None)
    s.push()
    assert set(api.files) == {"runs/r1/eval/gsm8k/D2/summary.json"}
    assert s.push() == 0                                   # nothing changed
    s.push(settle=0)                                       # the final push takes everything
    assert "runs/r1/eval/gsm8k/D4/summary.json" in api.files
    write_json(run / "eval" / "gsm8k" / "D2" / "summary.json", {"accuracy": 0.7})
    _old(run)
    s.push()
    assert b"0.7" in api.files["runs/r1/eval/gsm8k/D2/summary.json"]
    assert not any(p.endswith(".tmp") for p in api.files)


def test_job_logs_go_up_while_still_being_written(tmp_path):
    api = FakeHub()
    log = tmp_path / "logs" / "core_part1of2" / "worker0.log"
    log.parent.mkdir(parents=True)
    log.write_bytes(b"[job] train run 1\n")
    write_json(tmp_path / "runs" / "r1" / "eval" / "summary.json", {"accuracy": 0.5})  # fresh: waits
    s = hub.HubSync("me/repo", tmp_path, api=api, log=lambda m: None)
    s.push()
    assert set(api.files) == {"logs/core_part1of2/worker0.log"}  # a log goes up although just written
    with open(log, "ab") as f:
        f.write(b"[job] train run 2\n")
    s.push()
    assert api.files["logs/core_part1of2/worker0.log"].endswith(b"run 2\n")  # and again once it grows
    assert s.push() == 0  # unchanged: not re-sent
    assert "runs/r1/eval/summary.json" not in api.files


def test_checkpoints_go_up_whole_rotate_and_disappear_when_the_run_finishes(tmp_path):
    api = FakeHub()
    tr = tmp_path / "runs" / "r1" / "trainer"
    _ckpt(tr, 25)
    _ckpt(tr, 50, complete=False)                          # being written: no optimizer.pt yet
    _old(tmp_path)
    s = hub.HubSync("me/repo", tmp_path, api=api, log=lambda m: None)
    s.push()
    assert any("checkpoint-25/" in p for p in api.files)
    assert not any("checkpoint-50/" in p for p in api.files)
    # the trainer finishes checkpoint-50 and rotates checkpoint-25 away (save_total_limit=1)
    (tr / "checkpoint-50" / "optimizer.pt").write_bytes(b"opt")
    for f in (tr / "checkpoint-25").iterdir():
        f.unlink()
    (tr / "checkpoint-25").rmdir()
    _old(tmp_path)
    s.push()
    assert any("checkpoint-50/optimizer.pt" in p for p in api.files)
    assert not any("checkpoint-25/" in p for p in api.files)
    # the run finishes: run.json appears, train.py removes trainer/ locally -> it goes on the Hub too
    write_json(tmp_path / "runs" / "r1" / "run.json", {"name": "r1"})
    for f in (tr / "checkpoint-50").iterdir():
        f.unlink()
    (tr / "checkpoint-50").rmdir()
    _old(tmp_path)
    s.push()
    assert "runs/r1/run.json" in api.files
    assert not any("/trainer/" in p for p in api.files)


def test_a_restarted_session_pulls_its_state_and_does_not_reupload_it(tmp_path, monkeypatch):
    api = FakeHub()
    api.files = {"runs/r1/run.json": b"{}", "runs/r1/model/adapter_model.safetensors": b"w" * 10,
                 "runs/r1/eval/gsm8k/D2/episodes.jsonl": b"e" * 100, "runs/r2/run.json": b"{}",
                 "runs/r1/trainer/checkpoint-25/optimizer.pt": b"o", "programs/programs.jsonl": b"p"}

    def fake_snapshot(repo_id, repo_type, local_dir, allow_patterns, **kw):
        for p in allow_patterns:
            f = Path(local_dir) / p
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(api.files[p])

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)
    n = hub.pull("me/repo", tmp_path, ["runs/r1/*", "programs/*"], api=api)
    got = {p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file()}
    assert got == {"runs/r1/run.json", "runs/r1/model/adapter_model.safetensors",
                   "runs/r1/trainer/checkpoint-25/optimizer.pt", "programs/programs.jsonl"}  # no episodes, no r2
    assert n == 4
    s = hub.HubSync("me/repo", tmp_path, api=api, log=lambda m: None)
    assert s.scan(settle=0)[0] == []                       # pulled files are known to be on the Hub
    assert hub.pull("me/empty", tmp_path, ["runs/*"], api=FakeHub()) == 0


def test_resume_uses_the_newest_complete_checkpoint(tmp_path):
    from offload.train import last_checkpoint

    _ckpt(tmp_path, 25)
    _ckpt(tmp_path, 100)
    _ckpt(tmp_path, 125, complete=False)                   # partial (crash or half-finished upload)
    assert Path(last_checkpoint(tmp_path)).name == "checkpoint-100"
    assert hub.latest_complete_checkpoint(tmp_path / "nothing") is None


def test_writes_are_atomic(tmp_path):
    p = tmp_path / "a" / "x.jsonl"
    write_jsonl(p, [{"i": 1}, {"i": 2}])
    write_jsonl(p, [{"i": 3}])
    assert read_jsonl(p) == [{"i": 3}]
    assert [q.name for q in p.parent.iterdir()] == ["x.jsonl"]


def test_patterns_and_repo_name(monkeypatch):
    from offload.config import load_runs

    runs = load_runs("configs/runs/core.yaml")
    pats = hub.run_patterns(runs, ["qwen2.5-1.5b"])
    assert "runs/qwen2.5-1.5b__base/*" in pats
    assert "runs/qwen2.5-1.5b__gsm8k__B__s0/model/*" in pats            # recovery's starting adapter
    assert any(p.startswith("runs/qwen2.5-1.5b__gsm8k__recovery__s0__rec16") for p in pats)
    monkeypatch.delenv("HF_REPO", raising=False)
    assert hub.resolve_repo(api=FakeHub()) == "someone/offload-study"
    monkeypatch.setenv("HF_REPO", "team/x")
    assert hub.resolve_repo(api=FakeHub()) == "team/x"
    assert hub.resolve_repo("y", api=FakeHub()) == "someone/y"


@pytest.mark.parametrize("missing", ["optimizer.pt", "trainer_state.json", "adapter_model.safetensors"])
def test_checkpoint_complete_needs_every_part(tmp_path, missing):
    c = _ckpt(tmp_path, 1)
    assert hub.checkpoint_complete(c)
    (c / missing).unlink()
    assert not hub.checkpoint_complete(c)


def test_residual_caches_never_travel(tmp_path, monkeypatch):
    """Notebook 4 pulls with its own ignore list; 15 GB of old caches on the Hub filled Kaggle's disk."""
    import huggingface_hub

    api, got = FakeHub(), []
    api.files = {"runs/r1/run.json": b"{}", "runs/r1/mech/probes_gsm8k.json": b"{}",
                 "runs/r1/mech/cache_pairs/residuals.npz": b"x", "runs/r1/mech/cache_pairs/info.json": b"{}"}
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kw: got.extend(kw["allow_patterns"]))
    for ignore in ([], ["*episodes.jsonl"], hub.NO_PULL):
        got.clear()
        hub.pull("me/repo", tmp_path, ["runs/r1/*"], ignore, api=api)
        assert sorted(got) == ["runs/r1/mech/probes_gsm8k.json", "runs/r1/run.json"]
    api.files.clear()
    for rel in ("mech/cache_pairs/residuals.npz", "mech/lens_gsm8k.json"):
        f = tmp_path / "runs" / "r2" / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"1")
    hub.HubSync("me/repo", tmp_path, include=("runs",), settle=0, api=api).push()
    assert list(api.files) == ["runs/r2/mech/lens_gsm8k.json"]
