# Notebooks: what to run, in order (Google Colab, Kaggle, or any Linux GPU machine)

Every notebook clones the code from GitHub (https://github.com/Kishore-iitr/llm-fine-tuning-research) and keeps all of its state in a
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
| 1 | 01_programs_and_checks | [open](https://colab.research.google.com/github/Kishore-iitr/llm-fine-tuning-research/blob/main/notebooks/01_programs_and_checks.ipynb) | once (~2-3 h on T4 x2; ~4-5 h on one T4) |
| 2 | 02_pilot | [open](https://colab.research.google.com/github/Kishore-iitr/llm-fine-tuning-research/blob/main/notebooks/02_pilot.ipynb) | ~10 T4-hours |
| 3 | 03_core | [open](https://colab.research.google.com/github/Kishore-iitr/llm-fine-tuning-research/blob/main/notebooks/03_core.ipynb) | ~44 T4-hours: rerun until 33/33 |
| 4 | 04_recovery_and_mech | [open](https://colab.research.google.com/github/Kishore-iitr/llm-fine-tuning-research/blob/main/notebooks/04_recovery_and_mech.ipynb) | ~5-10 T4-hours, once 03 has trained its runs (its evaluation can still be running) |
| 5 | 05_mixtures_native | [open](https://colab.research.google.com/github/Kishore-iitr/llm-fine-tuning-research/blob/main/notebooks/05_mixtures_native.ipynb) | ~46 T4-hours: rerun until 21/21 |
| 6 | 10_mask_check | [open](https://colab.research.google.com/github/Kishore-iitr/llm-fine-tuning-research/blob/main/notebooks/10_mask_check.ipynb) | ~5-6 T4-hours, once 03 is done: rerun until 3/3 |
| 7 | 09_lookup | [open](https://colab.research.google.com/github/Kishore-iitr/llm-fine-tuning-research/blob/main/notebooks/09_lookup.ipynb) | ~5-10 T4-hours (+ ~15 min once for the filter): rerun until 9/9 |
| 8 | 06_second_family | [open](https://colab.research.google.com/github/Kishore-iitr/llm-fine-tuning-research/blob/main/notebooks/06_second_family.ipynb) | ~60 T4-hours: rerun until 36/36 |
| 9 | 07_scale_3b | [open](https://colab.research.google.com/github/Kishore-iitr/llm-fine-tuning-research/blob/main/notebooks/07_scale_3b.ipynb) | optional, ~34 T4-hours: rerun until 9/9; the first thing to drop if time runs short |
| 10 | 08_report | [open](https://colab.research.google.com/github/Kishore-iitr/llm-fine-tuning-research/blob/main/notebooks/08_report.ipynb) | CPU, minutes; any time |

Run them in the table's order: core (1-4), mixtures/native (5), the mask check (10), the lookup arm (9), the second family (6),
then the optional 3B scale check (7), which is the first thing to drop if time runs short.

**Two accounts (or Kaggle + Colab) at once:** in notebooks 2, 3, 5, 6, 7, 9 and 10 set `PART = "1/2"` in one place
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
