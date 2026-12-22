"""scripts/mech_job.py: order, disk use and resume of the mechanistic analysis."""
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import mech  # noqa: E402
import mech_job  # noqa: E402

GB = {"arithchain": 1.81, "pairs": 2.68, "gsm8k": 1.81}


@pytest.fixture
def job(tmp_path, monkeypatch):
    monkeypatch.setenv("OFFLOAD_CACHE_DIR", str(tmp_path / "caches"))
    monkeypatch.setattr(mech, "ROOT", tmp_path)  # the base model's outputs
    names = {}
    for c in ("B", "Bp", "A"):
        d = tmp_path / "runs" / f"m__arithchain__{c}__s0"
        d.mkdir(parents=True)
        (d / "run.json").write_text(json.dumps({"model_path": "x", "run": {"condition": c, "full_ft": False}}))
        names[c] = str(d)
    return names, mech_job.plan(names["B"], names["Bp"], names["A"], "tiny")


class Fake:
    """Stands in for running mech.py: creates outputs and checks that an analysis finds its caches."""

    def __init__(self, tmp_path, fail=()):
        self.root, self.fail, self.calls, self.peak = tmp_path / "caches", fail, [], 0.0

    def __call__(self, argv):
        self.calls.append(argv)
        args = mech.parser().parse_args(argv)
        if any(f in " ".join(argv) for f in self.fail):
            return False
        out = mech.expected_output(args)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"decoding": mech.PATCH_DECODING}))
        self.peak = max(self.peak, sum(GB[p.parent.name[6:]] for p in self.root.rglob("info.json")))
        return True


def test_all_analyses_run_within_the_disk_budget(job, tmp_path):
    _, steps = job
    assert len(steps) == 4 + 4 * 4 + 4 and len({s.output for s in steps}) == len(steps)
    seen = Fake(tmp_path)

    def run(argv):
        st = next((s for s in steps if s.argv == argv), None)
        for t, s in (st.needs if st else []):
            assert (mech_job.cache_dir(t, "tiny", s) / "info.json").exists()
        return seen(argv)

    res = mech_job.execute(steps, "tiny", run=run)
    assert res == {"failed": [], "left": 0} and all(s.output.exists() for s in steps)
    assert sum(c[0] == "cache" for c in seen.calls) == 12  # each built exactly once
    assert seen.peak < 11 and not list(seen.root.rglob("info.json"))  # all 12 together are 25 GB
    assert not list((tmp_path / "runs").rglob("cache_*"))  # nothing in the synced folder


def test_resume_builds_only_what_is_left(job, tmp_path):
    names, steps = job
    mech_job.execute(steps, "tiny", run=Fake(tmp_path))
    probe = next(s for s in steps if s.argv[0] == "probe" and names["A"] in s.argv and "gsm8k" in s.argv)
    probe.output.unlink()
    again = Fake(tmp_path)
    mech_job.execute(steps, "tiny", run=again)
    assert [c[0] for c in again.calls] == ["cache", "cache", "probe"]


def test_patching_with_the_old_decoding_settings_is_redone(job, tmp_path):
    names, steps = job
    mech_job.execute(steps, "tiny", run=Fake(tmp_path))
    old = Path(names["B"]) / "mech" / f"patch_from_{Path(names['Bp']).name}.json"
    old.write_text('{"same": {}}')  # as the first Kaggle session wrote it
    again = Fake(tmp_path)
    assert mech_job.execute(steps, "tiny", run=again) == {"failed": [], "left": 0}
    assert [(c[0], c[-1]) for c in again.calls] == [("patch", "read")]


def test_failed_cache_skips_its_analyses_only(job, tmp_path):
    names, steps = job
    fake = Fake(tmp_path, fail=(f"cache --run {names['Bp']} --set pairs",))
    res = mech_job.execute(steps, "tiny", run=fake)
    # no probing without the pairs (the operation-swap test would be missing); everything else ran
    assert len(res["failed"]) == 2 and all(f.startswith("probe") and names["Bp"] in f for f in res["failed"])
    assert sum(s.output.exists() for s in steps) == len(steps) - 2
    assert mech_job.execute(steps, "tiny", hours=-1, run=fake)["left"] == 2


def test_whole_job_on_the_tiny_model(tmp_path, monkeypatch):
    """Real caches, probes, patching, CKA and lens on random weights, in this process (one import of torch)."""
    tiny = ROOT / "data" / "models" / "tiny-qwen2.5"
    if not tiny.exists():
        pytest.skip("tiny model missing")
    monkeypatch.setenv("OFFLOAD_CACHE_DIR", str(tmp_path / "caches"))
    dirs = []
    for c in ("B", "Bp", "A"):
        d = tmp_path / "runs" / f"tiny__arithchain__{c}__s0"
        shutil.copytree(tiny, d / "model")
        (d / "run.json").write_text(json.dumps({"model_path": str(tiny), "run": {"condition": c, "full_ft": True}}))
        dirs.append(str(d))
    # the base model writes to ROOT/runs: leave it out here
    steps = [s for s in mech_job.plan(*dirs, "tiny", patch_limit=1) if "--model" not in s.argv]
    keep = [s for s in steps if dirs[1] in s.argv]  # B': patch into B, lens, CKA with B, probes

    def run(argv):
        extra = {"patch": ["--steps-per-problem", "1", "--layers", "1"], "probe": ["--null-perms", "1", "--stride", "9"]}
        monkeypatch.setattr(sys, "argv", ["mech.py", *argv, "--device", "cpu", *extra.get(argv[0], [])])
        mech.main()
        return True

    res = mech_job.execute(keep, "tiny", limits={"arithchain": 20, "pairs": 20, "gsm8k": 20}, run=run)
    assert res == {"failed": [], "left": 0}
    probes = json.loads((Path(dirs[1]) / "mech" / "probes_arithchain.json").read_text())
    assert "read/units" in probes["probes"] and probes["op_swap"]["results"]
    assert not list((tmp_path / "caches").rglob("*.npz"))
    for f, pos in (("patch_from_", "read"), ("patch_value_from_", "value")):
        d = json.loads((Path(dirs[0]) / "mech" / f"{f}{Path(dirs[1]).name}.json").read_text())
        assert d["position"] == pos and d["same"]["summary"]["n"] and d["counterfactual"]["summary"]["n"]


def test_notebook_4_passes_run_folders_to_evaluate():
    import make_notebooks

    src = "".join("".join(c["source"]) for c in make_notebooks.notebooks()["04_recovery_and_mech"])
    assert 'a.split("/adapters/")[0]' in src and "mech_job.py" in src
    a = "/w/runs/x__recovery__s0__rec16/adapters/step48/adapter_config.json"
    assert a.split("/adapters/")[0] == "/w/runs/x__recovery__s0__rec16"
