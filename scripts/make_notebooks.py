"""Write the GPU notebooks, one per job, into notebooks/ (run locally).

    python3 -X utf8 scripts/make_notebooks.py

The same notebooks run on Google Colab, on Kaggle and on any Linux GPU machine: the first cell
finds out where it is.  Each notebook clones the code from GitHub (REPO_URL) and keeps all of its
state in a private Hugging Face dataset repo (offload/hub.py): it pulls what earlier sessions left,
pushes every 10 minutes, and pushes at the end.  If a session crashes, disconnects or times out,
run the same notebook again - on the same platform or another one - and it continues.  The order
is in notebooks/README.md.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks"
REPO_URL = "https://github.com/Kishore-iitr/llm-fine-tuning-research"
COLAB = "https://colab.research.google.com/github/Kishore-iitr/llm-fine-tuning-research/blob/main/notebooks/"

SETTINGS = """**Colab:** Runtime -> Change runtime type -> **{colab}**. Add the secret `HF_TOKEN` (key icon on the
left -> Add new secret; value: a Hugging Face token with **write** access) and switch on *Notebook access*.
Then Runtime -> Run all, and keep the tab open (free Colab stops a session whose tab is closed or idle).
**Kaggle:** Accelerator **{kaggle}**, Internet on, Add-ons -> Secrets -> `HF_TOKEN`, Save & Run All.

Everything is saved to your private Hugging Face dataset repo (`<your HF user>/offload-study`, or set `HF_REPO`
in the first cell) every 10 minutes and at the end. **If the session stops before the job is done, run this
notebook again (Colab or Kaggle): it continues where it stopped.** Never run the same notebook in two places
at once."""

SETUP = '''# Setup (Colab, Kaggle or any Linux machine): code from GitHub, the Hugging Face token, {what}.
import glob, json, os, shutil, subprocess, sys
REPO_URL = "{repo_url}"
HF_REPO = ""  # "" = <your HF user>/offload-study (private dataset repo, created on first use)
HOURS = 11    # budget of the long steps; Colab free and Kaggle stop sessions at 12 h (Colab Pro: up to 23)
if os.path.isdir("/kaggle/working"):
    PLATFORM, WORK, W = "kaggle", "/kaggle/working", "/tmp/ICML2"
elif "google.colab" in sys.modules or os.path.isdir("/content"):
    PLATFORM, WORK, W = "colab", "/content/work", "/content/ICML2"
else:
    PLATFORM, WORK, W = "local", os.path.abspath("work"), os.path.abspath("ICML2")
if os.path.isdir(f"{{W}}/.git"):
    subprocess.run(["git", "-C", W, "pull", "-q", "--ff-only"], check=True)
else:
    subprocess.run(["git", "clone", "-q", "--depth", "1", REPO_URL, W], check=True)
print(PLATFORM, subprocess.run(["git", "-C", W, "log", "-1", "--format=code: %h %s (%cd)"], capture_output=True,
                               text=True).stdout)
os.makedirs(f"{{WORK}}/runs", exist_ok=True)
if not os.path.exists(f"{{W}}/runs"):
    os.symlink(f"{{WORK}}/runs", f"{{W}}/runs")  # runs/<name> paths land in the synced folder
os.chdir(W)
sys.path.insert(0, W)


def secret(name):
    if os.environ.get(name):
        return os.environ[name]
    if PLATFORM == "kaggle":
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(name)
    if PLATFORM == "colab":
        from google.colab import userdata
        return userdata.get(name)
    raise RuntimeError(f"set the environment variable {{name}}")


os.environ["HF_TOKEN"] = secret("HF_TOKEN")
if HF_REPO:
    os.environ["HF_REPO"] = HF_REPO
PY = [sys.executable, "-I", "-X", "utf8"]
{install}'''
INSTALL_GPU = '''subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-gpu.txt"], check=True)
subprocess.run(PY + ["scripts/kaggle_check.py", "env"], check=True)
from offload.hardware import gpu_recipe, nvidia_gpus
GPUS = nvidia_gpus()
NGPU = len(GPUS)
assert NGPU, "no GPU: switch the runtime / accelerator to a GPU"
print(f"{NGPU} GPU(s): {', '.join(g['name'] for g in GPUS)}; training recipe: "
      f"{' + '.join(p.name for p in gpu_recipe(GPUS))} (fp16 on every GPU)")'''
INSTALL_CPU = '''subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub==1.33.0", "PyYAML==6.0.3"],
               check=True)'''

LOGGED = '''def run_logged(args, log, env=None):
    """Run a command, print its output and append it to a log file (synced to the Hub)."""
    os.makedirs(os.path.dirname(log), exist_ok=True)
    with open(log, "a", encoding="utf-8") as f:
        p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             env=dict(env or os.environ, PYTHONUNBUFFERED="1"))
        for line in p.stdout:
            print(line, end="")
            f.write(line)
        return p.wait()'''

STATUS = '''# Progress: which runs of this list are trained and have an evaluation summary.
from pathlib import Path
from offload.config import load_runs, part
R, n_t, n_e = Path(WORK) / "runs", 0, 0
rl = part(load_runs(RUNS), PART)  # this account's part
for r in rl:
    t, e = (R / r.name / "run.json").exists(), (R / r.name / "eval" / "summary.json").exists()
    n_t, n_e = n_t + t, n_e + e
    print(f"{'trained' if t else '-------'}  {'evaluated' if e else '---------'}  {r.name}")
print(f"\\npart {PART}: {n_t}/{len(rl)} trained, {n_e}/{len(rl)} with an evaluation summary")
print("Not all done? Run this notebook again; it continues from the Hugging Face repo.")'''

LOGS = '''# Last lines of each worker's log (all logs: WORK/logs/ and the Hub repo's logs/)
for f in sorted(glob.glob(f"{WORK}/logs/*/worker*.log")):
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


def settings(colab: str = "T4 GPU (free) or L4 / A100 GPU (Pro)", kaggle: str = "GPU T4 x2") -> str:
    return SETTINGS.format(colab=colab, kaggle=kaggle)


PART_MD = """**One account or two?** With one account leave `PART = "1/1"`. To share this job between two
accounts (or Kaggle + Colab) at the same time, run this notebook in both: `PART = "1/2"` in one and
`PART = "2/2"` in the other. Each part trains and evaluates a different half of the runs, so they never
overlap, and each one resumes on its own. Keep the same `PART` in every rerun of that account."""


def job(runs: str, flags: str) -> list[dict]:
    return [md(PART_MD),
            code(f'RUNS = "{runs}"\n'
                 'PART = "1/1"  # two accounts: "1/2" in one, "2/2" in the other\n'
                 f'!{{sys.executable}} -I -X utf8 scripts/kaggle_job.py --runs {{RUNS}} --part {{PART}} '
                 f'--out {{WORK}}/runs --hours {{HOURS}} --hub {flags}'),
            code(LOGS), code(STATUS)]


def notebook(cells: list[dict], gpu: bool = True) -> dict:
    meta = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "colab": {"provenance": []},
            "kaggle": {"isInternetEnabled": True, "isGpuEnabled": gpu}}
    if gpu:
        meta["accelerator"] = "GPU"
        meta["colab"]["gpuType"] = "T4"
        meta["kaggle"]["accelerator"] = "nvidiaTeslaT4"
    return {"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}


HUB_START = '''# Pull what earlier sessions of this job left on the Hub, then push every 10 minutes from now on
from offload import hub
repo = hub.ensure_repo(hub.resolve_repo())
print("Hub repo:", repo, "- pulled", hub.pull(repo, WORK, {patterns}, {ignore}), "files")
sync = hub.HubSync(repo, WORK, include={include}).start()'''

HUB_STOP = '''# Final push (also run this cell by hand if you stop the notebook early)
sync.stop()
print("pushed to", sync.repo)'''


def notebooks() -> dict[str, list[dict]]:
    nb: dict[str, list[dict]] = {}
    nb["01_programs_and_checks"] = [
        md("# Job 1: condition-C programs and the GPU checks (~2-3 h on T4 x2, once)\n\n" + settings() + """

Writes `programs/` (programs.jsonl, programs_report.json, programs_review.md) to the Hub and the check logs to
`logs/checks/`. Generation saves its progress every 500 problems, so a rerun continues where it stopped; if the
programs are already on the Hub (e.g. from a Kaggle session) it is skipped.
**Read the check cells' PASS / WARN / FAIL lines before Job 2** (KAGGLE.md, "fp16 risk", says what to change)."""),
        setup(),
        code(HUB_START.format(patterns='["programs/*", "programs_smoke/*", "logs/checks/*"]', ignore="[]",
                              include='("programs", "programs_smoke", "logs")')),
        code(LOGGED),
        code('''# The program writer, Qwen2.5-Coder-7B-Instruct, is 14.2 GiB in fp16: split over 2 GPUs (Kaggle T4 x2), whole
# on one big GPU (L4, A100), or its official 4-bit AWQ version on one T4 (Colab free).
FORCE_AWQ = False  # set True if the smoke test's valid rate is far below 50% or it runs out of memory
TP = 2 if NGPU >= 2 else 1
fits = min(g["memory_mib"] for g in GPUS) / 1024 * 0.9 - 14.2 / TP >= 3
GEN = ["--backend", "vllm", "--tp", str(TP)] + ([] if fits and not FORCE_AWQ else ["--awq"])
print("program generation:", " ".join(GEN))'''),
        md("Smoke test on 20 problems. Add `--enforce-eager` to `GEN` if CUDA-graph capture runs out of memory."),
        code('''if not os.path.exists(f"{WORK}/programs_smoke/programs.jsonl") and not os.path.exists(f"{WORK}/programs/programs.jsonl"):
    run_logged(PY + ["scripts/generate_programs.py", *GEN, "--limit", "20", "--out", f"{WORK}/programs_smoke"],
               f"{WORK}/logs/checks/programs_smoke.log")
if os.path.exists(f"{WORK}/programs_smoke/programs_report.json"):
    print(open(f"{WORK}/programs_smoke/programs_report.json").read())'''),
        code('''if not os.path.exists(f"{WORK}/programs/programs.jsonl"):  # resumes from programs_partial.jsonl
    run_logged(PY + ["scripts/generate_programs.py", *GEN, "--out", f"{WORK}/programs"],
               f"{WORK}/logs/checks/programs.log")
print(open(f"{WORK}/programs/programs_report.json").read())
sync.push(settle=0)  # the programs are what Job 2 needs: push them now'''),
        md("## Checks: fp16 numerics, fp16 LoRA training + memory, generation speed\n"
           "Every GPU trains and evaluates in fp16 (a T4 has no bf16), so results from Kaggle and Colab are "
           "comparable. Note the `training throughput: N tokens/s` and `M tokens/s on one GPU` lines, then on your "
           "machine run `python3 -X utf8 scripts/estimate_gpu_hours.py --train-tps N --gen-tps M`. "
           "Each GPU type (T4, L4, A100) only needs these checks once."),
        code('ONE = dict(os.environ, CUDA_VISIBLE_DEVICES="0")\n'
             'tag = GPUS[0]["name"].split()[-1]  # e.g. T4, L4, A100-SXM4-40GB\n'
             'run_logged(PY + ["scripts/kaggle_check.py", "fp16", "--model", "qwen2.5-1.5b"], '
             'f"{WORK}/logs/checks/fp16_{tag}.log", ONE)'),
        code('run_logged(PY + ["scripts/kaggle_check.py", "train", "--model", "qwen2.5-1.5b", "--steps", "30"], '
             'f"{WORK}/logs/checks/train_{tag}.log", ONE)'),
        code('run_logged(PY + ["scripts/kaggle_check.py", "gen", "--model", "qwen2.5-1.5b"], '
             'f"{WORK}/logs/checks/gen_{tag}.log", ONE)'),
        code(HUB_STOP),
    ]
    nb["02_pilot"] = [
        md("# Job 2: the pilot gate - A, B, B' on GSM8K + ArithChain, seed 0, D1-D5 (~10 T4-hours)\n\n"
           + settings() + """

Needs Job 1's programs (it pulls them from the Hub). These six runs are the main grid's seed-0 runs, so later
jobs never train them again. Then decide the gate on your machine (README section 8, `scripts/pilot_gate.py`)."""),
        setup(), *job("configs/runs/pilot.yaml", "--base-model qwen2.5-1.5b"),
    ]
    nb["03_core"] = [
        md("# Job 3: the core grid with pass@k and teacher forcing (~44 T4-hours: run it several times)\n\n"
           + settings() + """

Qwen2.5-1.5B: A/B/B'/C on GSM8K and A/B/B' on ArithChain, 3 seeds, plus recovery from B (n = 16...1024).
Pilot runs are not retrained; they only get what the pilot left out (pass@k for seed 0, teacher forcing).
Recovery runs wait (`[defer]`) until their B adapters exist. **Rerun until the status cell shows all runs done (33/33 with one account; about half each with two).**"""),
        setup(), *job("configs/runs/core.yaml", "--passk --teacher-forced --base-model qwen2.5-1.5b"),
    ]
    mech_runs = [f"runs/qwen2.5-1.5b__arithchain__{c}__s0/*" for c in ("A", "B", "Bp")]
    nb["04_recovery_and_mech"] = [
        md("# Job 4: recovery checkpoints + mechanistic analysis (~5-10 T4-hours, after Job 3 is complete)\n\n"
           + settings() + """

Evaluates the recovery adapters saved at steps 48 and 96 (D2-D4, GSM8K), and runs the mechanistic analysis
(README section 7) on the seed-0 runs (ArithChain and GSM8K caches; the base model in B's format). With two GPUs
they run side by side, with one GPU one after the other. Every step skips what an earlier session finished, so a
rerun continues."""),
        setup(),
        code(HUB_START.format(patterns=repr(mech_runs + ["runs/qwen2.5-1.5b__base/*", "runs/*__recovery__*/*"]),
                              ignore='["*episodes.jsonl"]', include='("runs", "logs")')),
        code('''# Recovery checkpoints (adapters/step48, step96): in the background on GPU 1 if there are two GPUs, else now
import shlex
os.makedirs(f"{WORK}/logs/mech", exist_ok=True)
rec_log = open(f"{WORK}/logs/mech/recovery_ckpts.log", "a", encoding="utf-8")
cmds = [PY + ["scripts/evaluate.py", "--run", os.path.dirname(os.path.dirname(a)), "--checkpoint", ck,
              "--backend", "vllm", "--merge-lora", "--dtype", "float16", "--test-sets", "gsm8k",
              "--deployments", "D2", "D3", "D4", "--skip-existing"]
        for ck in ("step48", "step96")
        for a in sorted(glob.glob(f"{WORK}/runs/*/adapters/{ck}/adapter_config.json"))]
print(len(cmds), "checkpoint evaluations")
rec = subprocess.Popen(" ; ".join(shlex.join(c) for c in cmds) or "true", shell=True, stdout=rec_log,
                       stderr=subprocess.STDOUT,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES="1" if NGPU > 1 else "0", PYTHONUNBUFFERED="1"))
if NGPU < 2:
    rec.wait()  # one GPU: vLLM and the mechanistic analysis do not fit side by side'''),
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
with open(f"{WORK}/logs/mech/mech.log", "a", encoding="utf-8") as log:
    for s in steps:
        print(">>> mech.py", s, flush=True)
        log.write(f">>> mech.py {s}\\n")
        r = subprocess.run(PY + ["scripts/mech.py", *s.split(), "--skip-existing"], env=env, capture_output=True,
                           text=True)
        print(r.stdout[-2000:], r.stderr[-2000:] if r.returncode else "")
        log.write(r.stdout + r.stderr)'''),
        code('''rec.wait()
print("recovery checkpoints: exit code", rec.returncode)
print("".join(open(f"{WORK}/logs/mech/recovery_ckpts.log", encoding="utf-8").readlines()[-30:]))'''),
        code(HUB_STOP),
    ]
    nb["05_mixtures_native"] = [
        md("# Job 5: mixtures M-1/5/25/50 + native <tool_call> format, 3 seeds (~46 T4-hours: run it several "
           "times)\n\n" + settings() + "\n\nRerun until the status cell shows all runs done (21/21 with one account)."),
        setup(), *job("configs/runs/extras.yaml", ""),
    ]
    nb["06_second_family"] = [
        md("# Job 6: Llama-3.2-1B + SmolLM2-1.7B, A/B/B' on GSM8K + ArithChain, 3 seeds (~72 T4-hours: run it "
           "several times)\n\n" + settings() + """

`meta-llama/Llama-3.2-1B-Instruct` is gated: accept its licence on huggingface.co with the account whose token
is in `HF_TOKEN`, or set the model path in `configs/models/llama3.2-1b.yaml` to the ungated mirror
`unsloth/Llama-3.2-1B-Instruct` and push that change to GitHub. Rerun until the status cell shows all runs done (36/36 with one account)."""),
        setup(), *job("configs/runs/family2.yaml", "--base-model llama3.2-1b smollm2-1.7b"),
    ]
    nb["07_scale_3b"] = [
        md("# Job 7 (optional): Qwen2.5-3B scale check, A/B/B' on GSM8K, 3 seeds (~34 T4-hours)\n\n"
           + settings() + "\n\nRerun until the status cell shows all runs done (9/9 with one account)."),
        setup(), *job("configs/runs/scale.yaml", "--base-model qwen2.5-3b"),
    ]
    nb["08_report"] = [
        md("# Report: analysis, paper tables, verdicts and figures from everything on the Hub (CPU, minutes)\n\n"
           + settings("CPU", "None") + """

Pulls every run (without the raw episodes and the residual caches), then writes `results/final/` (analysis),
`results/final/report/` (LaTeX tables, number macros, mechanistic verdicts) and `results/final/figures/`,
and pushes them to the Hub. The same works on your machine: `scripts/hub_sync.py pull`, then README section 8."""),
        setup(gpu=False),
        code('''from offload import hub
repo = hub.resolve_repo()
print("pulled", hub.pull(repo, WORK, ["runs/*", "programs/*"]), "files from", repo)
F = f"{WORK}/results/final"
!{sys.executable} -I -X utf8 scripts/analyze.py --runs-dir {WORK}/runs --out {F}
!{sys.executable} -I -X utf8 scripts/report.py --analysis {F}/analysis.json --runs-dir {WORK}/runs --out {F}/report
!{sys.executable} -I -X utf8 scripts/make_figures.py --analysis {F}/analysis.json --runs-dir {WORK}/runs --out {F}/figures
print(hub.HubSync(repo, WORK, include=("results",)).push(settle=0), "files pushed")'''),
        code('print(open(f"{WORK}/results/final/report/mech.md", encoding="utf-8").read())'),
    ]
    nb["09_lookup"] = [
        md("# Job 9: lookup arm (second skill), A/B/B' with a lookup tool on two-hop factual questions, "
           f"3 seeds ({LOOKUP_HOURS} T4-hours)\n\n" + settings() + """

A generality check of the main result with a second tool (offload/lookup). **Step 1** runs once, in one place:
the known-facts filter asks the base Qwen2.5-1.5B each hop closed-book and keeps the questions it knows
(about 10 minutes), then pushes `lookup/` (splits and `filter_report.json`) to the Hub; every later session,
and a second account, uses those same splits. **Step 2** trains and evaluates the 9 runs under D1-D5 (results
in `runs/<run>/eval_lookup/`). With two accounts, run part `1/2` first until Step 1 has printed its report,
then start part `2/2`. Rerun until the status cell shows 9/9 (with one account)."""),
        setup(),
        code(LOOKUP_DATA),
        code(LOOKUP_JOB),
        code(LOGS),
        code(LOOKUP_STATUS),
    ]
    return nb


LOOKUP_DATA = '''# Step 1: the known-facts filter (once; later sessions pull its result from the Hub)
PART = "1/1"  # two accounts: "1/2" in one, "2/2" in the other (start "2/2" after part 1 has done this step)
from pathlib import Path
from offload import hub
repo = hub.ensure_repo(hub.resolve_repo())
L = Path(WORK) / "lookup"
hub.pull(repo, WORK, ["lookup/*"])
if not (L / "test.jsonl").exists():
    if PART not in ("1/1", "1/2"):
        raise SystemExit("run part 1/2 first: it builds the lookup splits that both parts must share")
    L.mkdir(parents=True, exist_ok=True)
    for f in ("candidates.jsonl", "facts.jsonl", "candidates_report.json", "source.json"):
        shutil.copy2(f"data/processed/lookup/{f}", L / f)
    subprocess.run(PY + ["scripts/build_lookup.py", "filter", "--backend", "vllm", "--dir", str(L)], check=True)
    print(hub.HubSync(repo, WORK, include=("lookup",)).push(settle=0), "files pushed to", repo)
for f in ("train.jsonl", "val.jsonl", "test.jsonl", "facts.jsonl", "filter_report.json"):
    shutil.copy2(L / f, f"data/processed/lookup/{f}")
rep = json.load(open(L / "filter_report.json", encoding="utf-8"))
print(json.dumps({"filter": rep["filter"], "splits": rep["splits"]}, indent=1))'''

LOOKUP_JOB = '''# Step 2: train and evaluate the 9 lookup runs (and the base model) under D1-D5; resumes from the Hub
RUNS = "configs/runs/lookup.yaml"
!{sys.executable} -I -X utf8 scripts/kaggle_job.py --runs {RUNS} --part {PART} --out {WORK}/runs --hours {HOURS} --hub --test-sets lookup --base-model qwen2.5-1.5b'''

LOOKUP_STATUS = '''# Progress: which lookup runs are trained and have a lookup evaluation summary.
from offload.config import load_runs, part
R, n_t, n_e = Path(WORK) / "runs", 0, 0
rl = part(load_runs(RUNS), PART)  # this account's part
for r in rl:
    t, e = (R / r.name / "run.json").exists(), (R / r.name / "eval_lookup" / "summary.json").exists()
    n_t, n_e = n_t + t, n_e + e
    print(f"{'trained' if t else '-------'}  {'evaluated' if e else '---------'}  {r.name}")
print(f"\\npart {PART}: {n_t}/{len(rl)} trained, {n_e}/{len(rl)} with a lookup evaluation summary")
print("Not all done? Run this notebook again; it continues from the Hugging Face repo.")'''

LOOKUP_HOURS = "~5-10"

TABLE = [("01_programs_and_checks", "once (~2-3 h on T4 x2; ~4-5 h on one T4)"),
         ("02_pilot", "~10 T4-hours"),
         ("03_core", "~44 T4-hours: rerun until 33/33"),
         ("04_recovery_and_mech", "~5-10 T4-hours, after 03 is complete"),
         ("05_mixtures_native", "~46 T4-hours: rerun until 21/21"),
         ("09_lookup", "~5-10 T4-hours (+ ~15 min once for the filter): rerun until 9/9"),
         ("06_second_family", "~72 T4-hours: rerun until 36/36"),
         ("07_scale_3b", "optional, ~34 T4-hours: rerun until 9/9; the first thing to drop if time runs short"),
         ("08_report", "CPU, minutes; any time")]

README = """# Notebooks: what to run, in order (Google Colab, Kaggle, or any Linux GPU machine)

Every notebook clones the code from GitHub (""" + REPO_URL + """) and keeps all of its state in a
private Hugging Face dataset repo (`<your HF user>/offload-study`): it pulls what earlier sessions left,
pushes every 10 minutes and at the end. **If a session crashes, disconnects or hits its time limit, run the
same notebook again - on Colab or on Kaggle - and it continues where it stopped.** Never run the same
notebook in two places at once.

**Once:** create a Hugging Face token with **write** access (huggingface.co -> Settings -> Access Tokens).

**Colab:** open a notebook from the links below (or File -> Open notebook -> GitHub -> this repo), then
Runtime -> Change runtime type -> a GPU (T4 on the free tier; with Colab Pro an L4, roughly 1.5-2x a
T4, or an A100, roughly 4-6x; rough estimates);
add the secret `HF_TOKEN` (key icon on the left) with *Notebook access* on; Runtime -> Run all. Keep the tab
open while it runs. **Kaggle:** Create -> New Notebook -> File -> Import Notebook, Accelerator GPU T4 x2,
Internet on, Add-ons -> Secrets -> `HF_TOKEN`, Save Version -> Save & Run All.

Every GPU trains and evaluates in fp16 (a T4 has no bf16) with the same effective batch, so runs from a
Colab T4, a Colab L4/A100 and Kaggle's T4s are comparable and can be mixed; a bigger GPU only uses a
bigger micro-batch. "T4-hours" below are hours on one T4; Kaggle's T4 x2 halves the wall-clock time.

| # | notebook | open in Colab | time |
|---|---|---|---|
""" + "".join(f"| {i} | {n} | [open]({COLAB}{n}.ipynb) | {t} |\n" for i, (n, t) in enumerate(TABLE, 1)) + """
Run them in the table's order: core (1-4), mixtures/native (5), the lookup arm (9), the second family (6),
then the optional 3B scale check (7), which is the first thing to drop if time runs short.

**Two accounts (or Kaggle + Colab) at once:** in notebooks 2, 3, 5, 6, 7 and 9 set `PART = "1/2"` in one place
and `PART = "2/2"` in the other; each does a different half of the runs (KAGGLE.md, "Two sessions at once").
In notebook 9, start part `2/2` only after part `1/2` has printed its filter report.
Notebooks 1 and 4 run in one place only.

Jobs 1-4 are the core result set. Read Job 1's check lines before Job 2.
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
