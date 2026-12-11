# Kaggle notebooks: what to run, in order

Every notebook clones the code from GitHub (https://github.com/Kishore-iitr/llm-fine-tuning-research) and keeps all of its state in a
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
