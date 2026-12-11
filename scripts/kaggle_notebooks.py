"""Write the Kaggle notebooks, one per job, into kaggle_notebooks/ (run locally).

    python3 -X utf8 scripts/kaggle_notebooks.py

Each notebook clones the code from GitHub (REPO_URL) and keeps all of its state in a private
Hugging Face dataset repo (offload/hub.py): it pulls what earlier sessions left, pushes every
10 minutes, and pushes at the end.  If a session crashes or times out, run the same notebook
again and it continues.  Import each .ipynb on kaggle.com (Create -> New Notebook -> File ->
Import Notebook); the order is in kaggle_notebooks/README.md.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "kaggle_notebooks"
REPO_URL = "https://github.com/Kishore-iitr/llm-fine-tuning-research"

SETTINGS = """**Settings (right-hand panel):** Accelerator **{accel}**, Internet **on**.
**Secret:** Add-ons -> Secrets -> add `HF_TOKEN` = a Hugging Face token with **write** access
(huggingface.co -> Settings -> Access Tokens), and tick it for this notebook. No inputs are needed.
**Run:** *Save Version* -> *Save & Run All (Commit)*. Everything is saved to your private Hugging Face
dataset repo (`<your HF user>/offload-study`, or set `HF_REPO` in the first cell) every 10 minutes and at
the end. **If the session stops before the job is done, run this notebook again: it continues.**"""

SETUP = '''# Setup: code from GitHub, the Hugging Face token, {what}.
import glob, json, os, shutil, subprocess, sys
REPO_URL = "{repo_url}"
HF_REPO = ""  # "" = <your HF user>/offload-study (private dataset repo, created on first use)
W = "/tmp/ICML2"  # code + data live outside /kaggle/working
if os.path.isdir(f"{{W}}/.git"):
    subprocess.run(["git", "-C", W, "pull", "-q", "--ff-only"], check=True)
else:
    subprocess.run(["git", "clone", "-q", "--depth", "1", REPO_URL, W], check=True)
print(subprocess.run(["git", "-C", W, "log", "-1", "--format=code: %h %s (%cd)"], capture_output=True,
                     text=True).stdout)
os.makedirs("/kaggle/working/runs", exist_ok=True)
if not os.path.exists(f"{{W}}/runs"):
    os.symlink("/kaggle/working/runs", f"{{W}}/runs")  # runs/<name> paths land in the synced folder
os.chdir(W)
sys.path.insert(0, W)
from kaggle_secrets import UserSecretsClient
os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
if HF_REPO:
    os.environ["HF_REPO"] = HF_REPO
PY = [sys.executable, "-I", "-X", "utf8"]
{install}'''
INSTALL_GPU = '''subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-gpu.txt"], check=True)
subprocess.run(PY + ["scripts/kaggle_check.py", "env"], check=True)'''
INSTALL_CPU = '''subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub==1.33.0", "PyYAML==6.0.3"],
               check=True)'''

LOGGED = '''def run_logged(args, log):
    """Run a command, print its output and append it to a log file (synced to the Hub)."""
    os.makedirs(os.path.dirname(log), exist_ok=True)
    with open(log, "a", encoding="utf-8") as f:
        p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             env=dict(os.environ, PYTHONUNBUFFERED="1"))
        for line in p.stdout:
            print(line, end="")
            f.write(line)
        return p.wait()'''

STATUS = '''# Progress: which runs of this list are trained and have an evaluation summary.
from pathlib import Path
from offload.config import load_runs
R, n_t, n_e = Path("/kaggle/working/runs"), 0, 0
rl = load_runs(RUNS)
for r in rl:
    t, e = (R / r.name / "run.json").exists(), (R / r.name / "eval" / "summary.json").exists()
    n_t, n_e = n_t + t, n_e + e
    print(f"{'trained' if t else '-------'}  {'evaluated' if e else '---------'}  {r.name}")
print(f"\\n{n_t}/{len(rl)} trained, {n_e}/{len(rl)} with an evaluation summary")
print("Not all done? Run this notebook again; it continues from the Hugging Face repo.")'''

LOGS = '''# Last lines of each worker's log (all logs: /kaggle/working/logs/ and the Hub repo's logs/)
for f in sorted(glob.glob("/kaggle/working/logs/*/worker*.log")):
    print("=" * 20, f)
    print("".join(open(f, encoding="utf-8").readlines()[-40:]))'''


def md(s: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)}


def code(s: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(keepends=True)}


def setup(gpu: bool = True) -> dict:
    what = "the pinned GPU stack (~5 min) and a GPU check" if gpu else "the Hub client"
    return code(SETUP.format(what=what, repo_url=REPO_URL, install=INSTALL_GPU if gpu else INSTALL_CPU))


def settings(accel: str = "GPU T4 x2") -> str:
    return SETTINGS.format(accel=accel)


def job(runs: str, flags: str) -> list[dict]:
    return [code(f'RUNS = "{runs}"\n'
                 f'!{{sys.executable}} -I -X utf8 scripts/kaggle_job.py --runs {{RUNS}} --hours 11 --hub {flags}'),
            code(LOGS), code(STATUS)]


def notebook(cells: list[dict], gpu: bool = True) -> dict:
    meta = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "kaggle": {"isInternetEnabled": True, "isGpuEnabled": gpu}}
    if gpu:
        meta["kaggle"]["accelerator"] = "nvidiaTeslaT4"
    return {"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}


HUB_START = '''# Pull what earlier sessions of this job left on the Hub, then push every 10 minutes from now on
from offload import hub
repo = hub.ensure_repo(hub.resolve_repo())
print("Hub repo:", repo, "- pulled", hub.pull(repo, "/kaggle/working", {patterns}, {ignore}), "files")
sync = hub.HubSync(repo, "/kaggle/working", include={include}).start()'''

HUB_STOP = '''# Final push (also run this cell by hand if you stop the notebook early)
sync.stop()
print("pushed to", sync.repo)'''


def notebooks() -> dict[str, list[dict]]:
    nb: dict[str, list[dict]] = {}
    nb["01_programs_and_checks"] = [
        md("# Job 1: condition-C programs and the T4 checks (~2-3 h, once)\n\n" + settings() + """

Writes `programs/` (programs.jsonl, programs_report.json, programs_review.md) to the Hub and the check logs to
`logs/checks/`. Generation saves its progress every 500 problems, so a rerun continues where it stopped.
**Read the check cells' PASS / WARN / FAIL lines before Job 2** (KAGGLE.md, "fp16 risk", says what to change)."""),
        setup(),
        code(HUB_START.format(patterns='["programs/*", "programs_smoke/*", "logs/checks/*"]', ignore="[]",
                              include='("programs", "programs_smoke", "logs")')),
        code(LOGGED),
        md("Smoke test on 20 problems. If the valid rate is far below 50%, or it runs out of memory, add `--awq` "
           "(and `--enforce-eager` if CUDA-graph capture runs out of memory) to this cell and the next."),
        code('''if not os.path.exists("/kaggle/working/programs_smoke/programs.jsonl"):
    run_logged(PY + ["scripts/generate_programs.py", "--backend", "vllm", "--tp", "2", "--limit", "20",
                     "--out", "/kaggle/working/programs_smoke"], "/kaggle/working/logs/checks/programs_smoke.log")
print(open("/kaggle/working/programs_smoke/programs_report.json").read())'''),
        code('''if not os.path.exists("/kaggle/working/programs/programs.jsonl"):  # resumes from programs_partial.jsonl
    run_logged(PY + ["scripts/generate_programs.py", "--backend", "vllm", "--tp", "2",
                     "--out", "/kaggle/working/programs"], "/kaggle/working/logs/checks/programs.log")
print(open("/kaggle/working/programs/programs_report.json").read())
sync.push(settle=0)  # the programs are what Job 2 needs: push them now'''),
        md("## Checks: fp16 numerics, fp16 LoRA training + memory, generation speed\n"
           "Note the `training throughput: N tokens/s` and `M tokens/s on one GPU` lines, then on your machine run "
           "`python3 -X utf8 scripts/estimate_gpu_hours.py --train-tps N --gen-tps M`."),
        code('run_logged(PY + ["scripts/kaggle_check.py", "fp16", "--model", "qwen2.5-1.5b"], '
             '"/kaggle/working/logs/checks/fp16.log")'),
        code('run_logged(PY + ["scripts/kaggle_check.py", "train", "--model", "qwen2.5-1.5b", "--steps", "30"], '
             '"/kaggle/working/logs/checks/train.log")'),
        code('run_logged(PY + ["scripts/kaggle_check.py", "gen", "--model", "qwen2.5-1.5b"], '
             '"/kaggle/working/logs/checks/gen.log")'),
        code(HUB_STOP),
    ]
    nb["02_pilot"] = [
        md("# Job 2: the pilot gate - A, B, B' on GSM8K + ArithChain, seed 0, D1-D5 (~5 h, up to ~10)\n\n"
           + settings() + """

Needs Job 1's programs (it pulls them from the Hub). These six runs are the main grid's seed-0 runs, so later
jobs never train them again. Then decide the gate on your machine (README section 8, `scripts/pilot_gate.py`)."""),
        setup(), *job("configs/runs/pilot.yaml", "--base-model qwen2.5-1.5b"),
    ]
    nb["03_core"] = [
        md("# Job 3: the core grid with pass@k and teacher forcing (~22 h: run it 2-4 times)\n\n" + settings() + """

Qwen2.5-1.5B: A/B/B'/C on GSM8K and A/B/B' on ArithChain, 3 seeds, plus recovery from B (n = 16...1024).
Pilot runs are not retrained; they only get what the pilot left out (pass@k for seed 0, teacher forcing).
Recovery runs wait (`[defer]`) until their B adapters exist. **Rerun until the status cell shows 33/33.**"""),
        setup(), *job("configs/runs/core.yaml", "--passk --teacher-forced --base-model qwen2.5-1.5b"),
    ]
    mech_runs = [f"runs/qwen2.5-1.5b__arithchain__{c}__s0/*" for c in ("A", "B", "Bp")]
    nb["04_recovery_and_mech"] = [
        md("# Job 4: recovery checkpoints + mechanistic analysis (~5 h, after Job 3 is complete)\n\n" + settings()
           + """

Evaluates the recovery adapters saved at steps 48 and 96 (D2-D4, GSM8K) on GPU 1 while the mechanistic analysis
(README section 7) runs on GPU 0 on the seed-0 runs (ArithChain and GSM8K caches; the base model in B's format).
Every step skips what an earlier session finished, so a rerun continues."""),
        setup(),
        code(HUB_START.format(patterns=repr(mech_runs + ["runs/qwen2.5-1.5b__base/*", "runs/*__recovery__*/*"]),
                              ignore='["*episodes.jsonl"]', include='("runs", "logs")')),
        code('''# Recovery checkpoints (adapters/step48, step96) on GPU 1, in the background
import shlex
os.makedirs("/kaggle/working/logs/mech", exist_ok=True)
rec_log = open("/kaggle/working/logs/mech/recovery_ckpts.log", "a", encoding="utf-8")
cmds = [PY + ["scripts/evaluate.py", "--run", os.path.dirname(os.path.dirname(a)), "--checkpoint", ck,
              "--backend", "vllm", "--merge-lora", "--test-sets", "gsm8k", "--deployments", "D2", "D3", "D4",
              "--skip-existing"]
        for ck in ("step48", "step96")
        for a in sorted(glob.glob(f"/kaggle/working/runs/*/adapters/{ck}/adapter_config.json"))]
print(len(cmds), "checkpoint evaluations")
rec = subprocess.Popen(" ; ".join(shlex.join(c) for c in cmds) or "true", shell=True, stdout=rec_log,
                       stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES="1", PYTHONUNBUFFERED="1"))'''),
        code('''# Mechanistic analysis on GPU 0 (outputs: runs/<run>/mech/); finished steps are skipped
B, Bp, A = (f"runs/qwen2.5-1.5b__arithchain__{c}__s0" for c in ("B", "Bp", "A"))
RUNS3 = [f"--run {r}" for r in (B, Bp, A)] + ["--model qwen2.5-1.5b --fmt B"]  # base read in B's format
steps = [f"cache {r} --set {s} --limit {n}" for s, n in (("arithchain", 1000), ("pairs", 2000), ("gsm8k", 1000))
         for r in RUNS3]
steps += [f"probe {r} --set {s}" for s in ("arithchain", "gsm8k") for r in RUNS3]  # + op-swap, ownership
steps += [f"patch --receiver {B} --donor {d} --limit 200" for d in (Bp, A)]
steps += [f"cka --a {B} --b {d} --set {s}" for s in ("arithchain", "gsm8k") for d in (Bp, A)]
steps += [f"lens {r} --set {s}" for s in ("arithchain", "gsm8k") for r in RUNS3]
env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", PYTHONUNBUFFERED="1")
with open("/kaggle/working/logs/mech/mech.log", "a", encoding="utf-8") as log:
    for s in steps:
        print(">>> mech.py", s, flush=True)
        log.write(f">>> mech.py {s}\\n")
        r = subprocess.run(PY + ["scripts/mech.py", *s.split(), "--skip-existing"], env=env, capture_output=True,
                           text=True)
        print(r.stdout[-2000:], r.stderr[-2000:] if r.returncode else "")
        log.write(r.stdout + r.stderr)'''),
        code('''rec.wait()
print("recovery checkpoints: exit code", rec.returncode)
print("".join(open("/kaggle/working/logs/mech/recovery_ckpts.log", encoding="utf-8").readlines()[-30:]))'''),
        code(HUB_STOP),
    ]
    nb["05_mixtures_native"] = [
        md("# Job 5: mixtures M-1/5/25/50 + native <tool_call> format, 3 seeds (~23 h: run it 2-3 times)\n\n"
           + settings() + "\n\nRerun until the status cell shows 21/21."),
        setup(), *job("configs/runs/extras.yaml", ""),
    ]
    nb["06_second_family"] = [
        md("# Job 6: Llama-3.2-1B + SmolLM2-1.7B, A/B/B' on GSM8K + ArithChain, 3 seeds (~36 h: run it 4-6 times)\n\n"
           + settings() + """

`meta-llama/Llama-3.2-1B-Instruct` is gated: accept its licence on huggingface.co with the account whose token
is in `HF_TOKEN`, or set the model path in `configs/models/llama3.2-1b.yaml` to the ungated mirror
`unsloth/Llama-3.2-1B-Instruct` and push that change to GitHub. Rerun until the status cell shows 36/36."""),
        setup(), *job("configs/runs/family2.yaml", "--base-model llama3.2-1b smollm2-1.7b"),
    ]
    nb["07_scale_3b"] = [
        md("# Job 7 (optional): Qwen2.5-3B scale check, A/B/B' on GSM8K, 3 seeds (~17 h: run it 2 times)\n\n"
           + settings() + "\n\nRerun until the status cell shows 9/9."),
        setup(), *job("configs/runs/scale.yaml", "--base-model qwen2.5-3b"),
    ]
    nb["08_report"] = [
        md("# Report: analysis, paper tables, verdicts and figures from everything on the Hub (CPU, minutes)\n\n"
           + settings("None (CPU)") + """

Pulls every run (without the raw episodes and the residual caches), then writes `results/final/` (analysis),
`results/final/report/` (LaTeX tables, number macros, mechanistic verdicts) and `results/final/figures/`,
and pushes them to the Hub. The same works on your machine: `scripts/hub_sync.py pull`, then README section 8."""),
        setup(gpu=False),
        code('''from offload import hub
repo = hub.resolve_repo()
print("pulled", hub.pull(repo, "/kaggle/working", ["runs/*", "programs/*"]), "files from", repo)
F = "/kaggle/working/results/final"
!{sys.executable} -I -X utf8 scripts/analyze.py --runs-dir /kaggle/working/runs --out {F}
!{sys.executable} -I -X utf8 scripts/report.py --analysis {F}/analysis.json --runs-dir /kaggle/working/runs --out {F}/report
!{sys.executable} -I -X utf8 scripts/make_figures.py --analysis {F}/analysis.json --runs-dir /kaggle/working/runs --out {F}/figures
print(hub.HubSync(repo, "/kaggle/working", include=("results",)).push(settle=0), "files pushed")'''),
        code('print(open("/kaggle/working/results/final/report/mech.md", encoding="utf-8").read())'),
    ]
    return nb


README = """# Kaggle notebooks: what to run, in order

Every notebook clones the code from GitHub (""" + REPO_URL + """) and keeps all of its state in a
private Hugging Face dataset repo (`<your HF user>/offload-study`): it pulls what earlier sessions left,
pushes every 10 minutes and at the end. **If a session crashes or hits the 12-hour limit, run the same
notebook again; it continues where it stopped.** Nothing has to be uploaded to Kaggle and no notebook
takes another notebook's output as input.

Once: create a Hugging Face token with **write** access (huggingface.co -> Settings -> Access Tokens).
For each notebook: on kaggle.com Create -> New Notebook -> File -> Import Notebook, pick the `.ipynb`,
set the accelerator it names and Internet **on**, add the secret `HF_TOKEN` (Add-ons -> Secrets) and
tick it, then *Save Version -> Save & Run All (Commit)*.

| # | notebook | accelerator | sessions |
|---|---|---|---|
| 1 | 01_programs_and_checks | GPU T4 x2 | 1 (~2-3 h) |
| 2 | 02_pilot | GPU T4 x2 | 1, maybe 2 (~5-10 h) |
| 3 | 03_core | GPU T4 x2 | 2-4 (~22 h) |
| 4 | 04_recovery_and_mech | GPU T4 x2 | 1 (~5 h) |
| 5 | 05_mixtures_native | GPU T4 x2 | 2-3 (~23 h) |
| 6 | 06_second_family | GPU T4 x2 | 4-6 (~36 h) |
| 7 | 07_scale_3b (optional) | GPU T4 x2 | 2 (~17 h) |
| 8 | 08_report | none (CPU) | any time; minutes |

Jobs 1-4 are the core result set (~33 session-hours expected). Read Job 1's check lines before Job 2.
After Job 2, decide the pilot gate on your machine:
`python3 -X utf8 scripts/hub_sync.py pull --runs configs/runs/pilot.yaml --base-model qwen2.5-1.5b`,
`python3 -X utf8 scripts/analyze.py --out results/pilot --deployments D2 D4`,
`python3 -X utf8 scripts/pilot_gate.py --analysis results/pilot/analysis.json`.
`python3 -X utf8 scripts/hub_sync.py status` shows what is on the Hub (finished runs, resumable checkpoints).
A code change takes effect in the next session once it is pushed to GitHub.
"""


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for old in OUT.glob("*.ipynb"):
        old.unlink()
    for name, cells in notebooks().items():
        p = OUT / f"{name}.ipynb"
        p.write_text(json.dumps(notebook(cells, gpu=name != "08_report"), indent=1, ensure_ascii=False) + "\n",
                     encoding="utf-8")
        print(p)
    (OUT / "README.md").write_text(README, encoding="utf-8")


if __name__ == "__main__":
    main()
