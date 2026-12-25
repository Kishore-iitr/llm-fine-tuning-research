# Running the GPU stages on Google Colab or Kaggle

**Notebooks:** `notebooks/01_…10_*.ipynb` (made by `scripts/make_notebooks.py`; order and Colab links in `notebooks/README.md`). The same notebooks run on Google Colab, on Kaggle and on any Linux GPU machine; the first cell finds out where it is. Each one clones the code from GitHub and keeps all its state on the Hugging Face Hub, so **a crashed, disconnected or timed-out session continues when you run the same notebook again**, on either platform. Never run the same notebook in two places at once.

Nothing here has run on a GPU yet (this laptop's 4 GB RTX 3050 is too small for the study). The first cell of every job is a check (`scripts/kaggle_check.py env`), so problems show up in the first minutes, not hours in.

## Google Colab

* **Open** a notebook from its link in `notebooks/README.md` (or File → Open notebook → GitHub → `Kishore-iitr/llm-fine-tuning-research`). Runtime → Change runtime type → a GPU: **T4** on the free tier; with Colab Pro an **L4** (roughly 1.5–2× a T4) or **A100** (roughly 4–6×; both rough estimates).
* **Secret:** the key icon on the left → Add new secret → name `HF_TOKEN`, value a Hugging Face token with **write** access → switch on *Notebook access*. Colab may also ask once to grant access when the first cell reads it.
* **Run:** Runtime → Run all. Keep the browser tab open: free Colab ends sessions whose tab is closed or idle, and caps GPU time per day without saying how much. That only costs time here: the job lost at most its last 10 minutes, so run the notebook again.
* **One GPU:** `kaggle_job.py` starts one worker per visible GPU, so on Colab one worker does every run in turn; the hours below double compared with Kaggle's T4 ×2. Job 1 writes the programs with the 4-bit AWQ version of the program writer on one T4 (the fp16 one needs 14.2 GiB), and with the fp16 one on an L4 or A100. Job 4 runs its two parts one after the other.
* **Same recipe on every GPU.** A T4 has no bf16, so every GPU trains and evaluates in **fp16** (`configs/kaggle_t4.yaml`; evaluation and the mechanistic analysis pass `float16`), with the same effective batch of 64. A GPU with ≥ 22 GiB only uses a bigger micro-batch and less gradient checkpointing (`configs/gpu_24gb.yaml`, `gpu_40gb.yaml`), which does not change the result. So runs from a Colab T4, a Colab L4/A100 and Kaggle T4s can be mixed in one grid, and a half-trained run can continue on another GPU.

## What Kaggle gives (checked 8 Dec 2026)

* **GPU:** T4 ×2, 16 GB each, compute capability 7.5, with 4 CPU cores and about 29 GB RAM. Several 2026 guides say the P100 was retired on 15 Sep 2026 and T4 ×2 is the only notebook GPU. The P100 would not matter anyway: vLLM needs compute capability 7.0 or higher, and the P100 is 6.0.
* **Sessions:** at most 12 hours. An interactive session also stops after a period of inactivity.
* **Weekly quota:** about 30 GPU-hours, "sometimes higher", and it floats with demand. It resets weekly (sources say Saturday 00:00 UTC). The notebook editor shows the quota that remains. These are secondary sources; Kaggle's own page gives no fixed number.
* **Quota accounting:** quota is charged per hour of session, whether a session uses one T4 or both. So every job here runs **one worker per GPU**. Check this on the quota meter after the first job.
* **No bf16 on a T4.** Training uses fp16 mixed precision with dynamic loss scaling (`configs/kaggle_t4.yaml`):
  * LoRA keeps the frozen base in fp16 and the adapters in fp32;
  * per-device batch 2 × accumulation 32 = 64, with Liger's Triton layer kernels;
  * no gradient checkpointing unless a micro-batch could exceed 2,048 tokens (only condition C).

  TRL computes the loss in chunks, so the vocabulary-sized logits are never stored whole.
* **vLLM on a T4.**
  * Mode: vLLM's V1 engine has no FlashAttention for compute capability 7.5. It selects its Triton attention backend and runs in fp16.
  * Prefill: Triton attention cannot use tensor cores below compute capability 8.0, so prefill is slower than on newer GPUs (fine for our ~300–500-token prompts).
  * Pinned version: **`vllm==0.31.0`**, the newest release whose pins accept the tested `transformers==5.12.0` (0.32+ need ≥5.16). See `requirements-gpu.txt`.
* **Outputs:** `/kaggle/working` (20 GB) is kept as the notebook's output only when a version is saved. Inputs under `/kaggle/input` are read-only.

Sources:

* Kaggle limits: [fastero.com](https://fastero.com/blog/kaggle-gpu), [dev.to](https://dev.to/amrendra_singh_c700783152/kaggle-gpu-free-limit-what-you-get-and-how-to-use-it-f8i), [gabrubuilds.com](https://gabrubuilds.com/guides/kaggle-free-gpu/), [gpuperhour.com](https://gpuperhour.com/blog/free-cloud-gpus-and-credits).
* vLLM on T4: [vllm#60821](https://github.com/vllm-project/vllm/issues/60821), [vllm#61015](https://github.com/vllm-project/vllm/pull/61015), [vllm#36802](https://github.com/vllm-project/vllm/issues/36802).
* vLLM pins: PyPI metadata for vllm 0.29–0.34.

### fp16 risk

Qwen2.5 has not been run in fp16 for this project, and fp16 overflows above 65,504. `kaggle_check.py` checks two things:

* `fp16`: the largest residual-stream value per layer, any inf/NaN, and the fp16 vs fp32 per-token loss on 32 training examples;
* `train`: a 30-step fp16 LoRA run (loss curve, steps the loss scaler skipped, and the training tokens/s). It then trains one step on the largest micro-batch that runs without gradient checkpointing (2 × 1,024 tokens) and reports peak memory.

If `fp16` or the training part of `train` prints FAIL, there are two ways out, both in `configs/kaggle_t4.yaml` (the recipe every GPU uses): `training.fp16: false` gives fp32 on every GPU, about 3–4× slower; or `bf16: true, fp16: false` gives bf16, which then needs an L4 or A100 for every run (a T4 refuses to train it). Decide before Job 2, so every run uses the same precision.

Two other failures have their own fixes in the same file:

* **Memory:** if `train` prints `FAIL memory` or `WARN memory`, lower `checkpointing_above_tokens` as the message says.
* **Liger:** if training stops with a Triton or Liger error, set `liger_kernel: false`. Liger runs on Triton, and I could not confirm it supports the T4.

### Full fine-tuning

Full fine-tuning does not fit a 16 GB T4: fp32 master weights plus AdamW states for 1.5B parameters come to about 25 GB. The full-FT control needs another GPU.

## One-time preparation

1. **Code:** the notebooks clone https://github.com/Kishore-iitr/llm-fine-tuning-research (the code and `data/processed/`). A change takes effect in the next session once it is pushed there.
2. **Hugging Face:** create a token with **write** access (huggingface.co → Settings → Access Tokens). In each Kaggle notebook add it as the secret `HF_TOKEN` (Add-ons → Secrets) and tick it for that notebook. The first job creates a private dataset repo `<your HF user>/offload-study` (another name: set `HF_REPO` in the notebook's first cell).
3. Your Kaggle account needs phone verification, both for GPU and for internet access in notebooks. Models download from the Hub (none is gated: Llama-3.2 comes from the mirror `unsloth/Llama-3.2-1B-Instruct`, the same weights).

Nothing is uploaded to Kaggle and no notebook takes another notebook's output as input. (`scripts/kaggle_bundle.py` still builds the old zip bundles if you prefer Kaggle datasets.)

## Where everything is stored: the Hugging Face repo

The repo mirrors `/kaggle/working` (`offload/hub.py`):

| path | what |
|---|---|
| `runs/<run>/` | `run.json` (= training finished), `model/` (adapter), `adapters/step48…`, `eval*/`, `mech/`; while a run is unfinished, its resumable `trainer/checkpoint-N/` |
| `programs/` | Job 1's condition-C programs (`programs_partial.jsonl` while generating) |
| `logs/<job>/` | worker logs, check logs |
| `results/<job>/` | the analysis each job ends with; `results/final/` from notebook 8 |

* **At the start** a job pulls what it needs: its runs (finished ones, half-trained checkpoints, finished evaluations), the base model's evaluation, the B adapters recovery starts from, and the programs. Raw `episodes.jsonl` files and residual caches are not pulled (resuming never reads them).
* **While it runs** a background thread pushes every 10 minutes: only files that changed, never a file still being written (`*.tmp`, or modified in the last 20 s). A training checkpoint goes up only once it is complete, all of it in one commit together with the deletion of the one it replaces; when a run finishes, its checkpoints are deleted from the repo.
* **At the end** (also after an error) it pushes once more.
* **After a crash** at most the last 10 minutes are lost: training resumes from the newest *complete* checkpoint (a partial one is skipped), finished (test set, deployment) evaluations are skipped, program generation continues from its last 500-problem chunk, and every mechanistic step whose output exists is skipped.
* Every result file is written atomically (temporary file, then rename), so neither a crash nor an upload ever sees half a file.
* `python3 -X utf8 scripts/hub_sync.py status` (on your machine, after `hf auth login`) lists finished runs, resumable checkpoints and complete evaluations.

## Two sessions at once (two accounts, or Kaggle + Colab)

Every run-list notebook (2, 3, 5, 6, 7, 9, 10) has `PART = "1/1"` in its job cell. To finish a job about twice as fast, run the same notebook in two places at the same time with `PART = "1/2"` in one and `PART = "2/2"` in the other (`kaggle_job.py --part`, `offload.config.split_parts`):

* the split depends on the run list alone, so both sessions agree on it; every run is in exactly one part, the parts are balanced by rough cost, and each recovery run is in the same part as the B run it starts from;
* each part pulls only its own runs, writes its own logs (`logs/core_part1of2/`, …) and results, and resumes on its own: rerun each account's notebook with the same `PART` until its status cell shows its part done;
* the base model is evaluated by part 1 only;
* both sessions push to the same Hugging Face repo, so both must use a token of the **same Hugging Face account** (`HF_TOKEN`). For a collaborator's Kaggle account, create a fine-grained token with write access to just the `offload-study` repo;
* notebook 9's Step 1 (the lookup filter) runs in part 1 only: start part `2/2` after part `1/2` has printed its filter report, so both parts use the same splits;
* notebooks 1 and 4 are not split: run each in one place only. Never run the same part in two places at once, and do not start a job that needs another job's results (4 needs 3) before both parts of that job are done.

## Kaggle notebook settings (every job)

* Accelerator: **GPU T4 ×2** (notebook 8: none). Internet: **on**. Secret: **HF_TOKEN**.
* Run with **Save Version → Save & Run All (Commit)**. That runs unattended for up to 12 hours. Every long step stops itself before its time budget, so the session ends on its own after a final push.

### Setup cell (first cell of every notebook)

It clones (or updates) the code into `/tmp/ICML2`, links `/tmp/ICML2/runs` to `/kaggle/working/runs`, reads `HF_TOKEN` from the Kaggle secrets, installs `requirements-gpu.txt` (vLLM 0.31.0, which brings torch 2.13.0, plus the pinned training stack; about 5 minutes) and runs `scripts/kaggle_check.py env` (the GPUs, native-bf16 support — no on a T4 — package versions and free disk).

## Job 1: condition-C programs (~2–3 session-hours) — `01_programs_and_checks`

The notebook runs, each logged to `logs/checks/` on the Hub:

```
scripts/generate_programs.py --backend vllm --tp 2 --limit 20 --out /kaggle/working/programs_smoke
scripts/generate_programs.py --backend vllm --tp 2 --out /kaggle/working/programs
scripts/kaggle_check.py fp16 --model qwen2.5-1.5b
scripts/kaggle_check.py train --model qwen2.5-1.5b --steps 30
scripts/kaggle_check.py gen --model qwen2.5-1.5b
```

* **Model and memory.** Qwen2.5-Coder-7B-Instruct in fp16 is 15.2 GB of weights. With `--tp 2` that is 7.6 GB per T4, plus KV cache under `--gpu-mem 0.90`.
* **If it does not fit or misbehaves in fp16:** out-of-memory errors, garbage output, or a validity rate on the 20-problem smoke far below 50%. Add `--awq` to use Qwen's official 4-bit checkpoint [`Qwen/Qwen2.5-Coder-7B-Instruct-AWQ`](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-AWQ), which fits one T4. Add `--enforce-eager` if CUDA-graph capture runs out of memory.
* **Resuming:** generation saves `programs_partial.jsonl` after every 500 problems; a rerun continues from it. Finished steps (smoke, full run) are skipped.
* **Outputs** in `programs/` on the Hub: `programs.jsonl`, `programs_report.json` (the valid rate and the reasons for rejection), `programs_review.md` (100 programs to check by hand). Every later job pulls `programs.jsonl` from there; `scripts/hub_sync.py pull` copies it into `data/processed/gsm8k/` on your machine.
* **The three check cells** answer the fp16 question, check memory without gradient checkpointing, and measure training and generation speed. Note the `training throughput: N tokens/s` and `M tokens/s on one GPU` lines, then rerun `scripts/estimate_gpu_hours.py --train-tps N --gen-tps M` on your machine for measured estimates.

## Job 2: the pilot and its D1–D5 evaluation (~5 session-hours expected, up to ~10) — `02_pilot`

The pilot is A, B and B′ on Qwen2.5-1.5B, GSM8K and ArithChain, seed 0 (`configs/runs/pilot.yaml`). It uses `require_programs: true`, so it trains on the main grid's problem set; its six runs are the main grid's seed-0 runs and are not trained again.

```python
!{sys.executable} -I -X utf8 scripts/kaggle_job.py --runs configs/runs/pilot.yaml --hours 11 --hub --base-model qwen2.5-1.5b
```

`kaggle_job.py --hub` pulls the job's state from the Hub, starts the 10-minute sync, and runs one worker per GPU. Worker *i*:

* **trains** runs *i*, *i*+2, … of the list with the fp16 recipe, with a resumable checkpoint every 25 steps;
* **evaluates** those runs with vLLM under D1–D5 on all eight test sets: GSM8K, GSM-Hard, MATH-500 levels 1–3, and ArithChain bands 2–6 (the first 400 problems of each).
  * The pilot skips pass@k and teacher forcing, to get results sooner. The core job adds them.
  * The LoRA adapter is merged into the base first. The HF backend merges the same way, so all evaluations take one path.
  * The base models given with `--base-model` are evaluated too, spread over the workers;
* **stops cleanly** before `--hours`: no new training step, test set or deployment starts after the budget.

At the end the job runs `analyze.py` into `results/pilot/` and pushes. Logs: `logs/pilot/worker{0,1}.log`.

If the session ends before everything is done, **run the same notebook again**:

* finished runs and finished (test set, deployment) results are skipped;
* an interrupted training run resumes from its newest complete checkpoint;
* a run is skipped only if its evaluation covers everything the command asks for, so a later command that asks for more fills in only what is missing.

For a faster first look at the pilot gate, add `--deployments D2 D4`. Add `D1 D3 D5` in the next session; it fills in only what is missing. Then decide the gate on your machine (README section 8):

```powershell
python3 -X utf8 scripts/hub_sync.py pull --runs configs/runs/pilot.yaml --base-model qwen2.5-1.5b
python3 -X utf8 scripts/analyze.py --out results/pilot --deployments D2 D4
python3 -X utf8 scripts/pilot_gate.py --analysis results/pilot/analysis.json
```

## GPU-hours per stage on T4 ×2

These come from `scripts/estimate_gpu_hours.py`. Rerun it with your measured throughputs (`--train-tps` from `kaggle_check.py train`, `--gen-tps` from `kaggle_check.py gen`).

* **Token counts** are measured on the data with the Qwen2.5 tokenizer: training examples average 269 tokens (GSM8K A), 299 (GSM8K B), 367 (ArithChain B) and 484 (native).
* **Generated tokens** are taken as 1.6× the gold trace, to allow for loops and truncation.
* **Assumptions:** "expected" is 1,700 training tokens/s (the T4 recipe without gradient checkpointing; C runs keep it and are 1.3× slower) and 1,500 generated tokens/s per T4 for a 1.5B model. "Slow" is half that. Both are assumptions until Job 1 measures them.
* **Sizes:** ArithChain trains on 5,000 problems and is scored on 400 per digit band; pass@k (500 × 64 samples under D4) runs for seed 0 and the base model only (`configs/base.yaml`).
* **Cost of one run:**
  * training: about 0.7 T4-hours for GSM8K and 1.0 for ArithChain;
  * evaluation on all test sets × D1–D5: 0.9;
  * pass@k for seed 0: 1.0 more.

| stage | runs | session-hours, expected | session-hours, slow |
|---|---:|---:|---:|
| Job 1: C programs (Coder-7B, TP 2) + checks | – | 2–3 | 4 |
| Job 2: pilot (= main grid's seed 0), without pass@k | 6 | 5 | 10 |
| Core: Qwen 1.5B GSM8K A/B/B′/C + ArithChain A/B/B′, 3 seeds (incl. pilot) | 21 | 22.5 | 45 |
| Recovery from B (n = 16…1024 × 3 seeds, 192 steps, 3 adapters each, D2–D4) | 12 | 3 | 6.5 |
| Base model eval + mechanistic analysis (seed 0) | – | 5 | 9 |
| **Core total** (`configs/runs/core.yaml` + C + base + mech) | 33 | **≈ 33** | **≈ 65** |
| Mixtures M-1/5/25/50 × 3 seeds | 12 | 12 | 23 |
| Native `<tool_call>` format × 3 seeds | 9 | 11 | 22 |
| Llama-3.2-1B + SmolLM2-1.7B, A/Bw/B′ on GSM8K + ArithChain × 3 seeds | 36 | 36 | 72 |
| Mask check: Qwen 1.5B, Bw on ArithChain × 3 seeds (`mask_check.yaml`) | 3 | 3 | 6 |
| Full fine-tuning control | 3 | – | – (does not fit a T4) |
| **Main grid without full FT** (`main.yaml` minus 3 runs, + C + base + mech) | 90 | **≈ 91** | **≈ 181** |
| Lookup arm (`lookup.yaml`): Qwen 1.5B A/Bw/B′ × 3 seeds, D1–D5 + filter (once) | 9 | 2.5 + 0.2 | 5 + 0.3 |
| Qwen2.5-3B scale check (first to drop) | 9 | 17 | 35 |

Before the four cuts (ArithChain 5,000 training problems, 400 test problems per band, pass@k on seed 0, the faster T4 recipe), the core total was about 55 / 110 and the main grid about 170 / 340.

### What fits before 22 Jan 2027

The weekly quota resets about six more times before mid-January, so at most about 180 session-hours remain. Realistically it is less, after failed sessions, reruns and the time needed to write up.

* **Fits even at half speed:**
  * the core set (≈ 33 h expected, ≈ 65 h slow);
  * the core set plus mixtures and the native format (≈ 56 h, ≈ 110 h).
* **Fits only if throughput is as expected:**
  * the whole main grid without full fine-tuning, which adds the second model family (≈ 91 h; slow ≈ 181 h, the whole quota);
  * the 3B scale check on top of that (≈ 108 h).
* **Does not fit:** the full-fine-tuning control (memory, not time).

Order the jobs so that the most important results come first: core, then mixtures and native, then the lookup arm (notebook 9), then the second family, then 3B. **The 3B scale check is the first thing to drop** if time runs short.

**If throughput turns out slow:**

* evaluate GSM-Hard and MATH-500 under D1 and D4 only;
* drop the ArithChain test to 200 per band (`eval.test_size`);
* rent one larger GPU (an A100 or H100) for the second family; it also fits the full-FT control.

## The mask check — `10_mask_check`

B masks only the value inside `<result>…</result>` and trains the tags. So after a digit the only thing B is ever trained to write is `</result>`, and in Job 3 about 35% of its single-step ArithChain numbers had too few digits (B′ 1%, the base model 25%). This job tests whether the mask causes that. **Bw** masks the whole tool output, tags included, as is usual and as nB already does. Jobs 6, 7 and 9 use Bw in place of B; the finished B runs stay as they are.

This job trains Bw on ArithChain with Qwen2.5-1.5B (3 seeds, ~5–6 T4-hours). Its last cell (`scripts/mask_check.py --hub`) compares Bw with Job 3's A, B and B′: if Bw comes close to B′, the B–B′ gap came mostly from training `</result>` alone; if Bw stays well below B′, masking the results costs arithmetic skill.

## The lookup arm (second skill) — `09_lookup`

A generality check: the same A / Bw / B′ contrast with a lookup tool instead of a calculator, on two-hop factual questions ("What is the capital of the country where Frida Kahlo was born?"). Code in `offload/lookup/`, data in `data/processed/lookup/`.

* **Data:** Wikidata (CC0), fetched through the QLever SPARQL mirror by `scripts/build_lookup.py download` and `candidates`: 196 sovereign states, five country relations (capital, currency, calling code, continent, top-level domain) and the 40 most-linked people born in each country. That gives 23,782 candidate questions about 5,274 people. `source.json` records the queries and the date.
* **Step 1, the known-facts filter (once):** the base Qwen2.5-1.5B answers every hop closed-book (greedy, a short neutral prompt, alias-aware matching). A question is kept only if both of its hops are right. The splits are entity-disjoint: whole countries go to test, so no test person or country is in train or val. There are 500 test questions (at most 20 per country), about 300 for val, and up to 5,000 for train. The results go to the Hub's `lookup/` folder (`filter_report.json`, `filter_answers.jsonl`).
* **Step 2:** `kaggle_job.py --runs configs/runs/lookup.yaml --test-sets lookup --base-model qwen2.5-1.5b`. There is no pass@k and no teacher forcing. Results go to `runs/<run>/eval_lookup/`, beside the arithmetic `eval/`, so nothing of the main study is overwritten.
* **Deployments:**
  * D1: answered from the table (an unknown key gives `not found`);
  * D2: silent removal;
  * D3: the lookup arm's own no-tools prompt;
  * D4: strings starting `<lookup` are banned;
  * D5: 20% of results are replaced by another value of the same relation.
* **Metrics:**
  * no-tool answer accuracy (alias-aware);
  * phantom-lookup rate;
  * phantom-lookup accuracy (an invented value is scored against the true value of the key the model itself wrote);
  * silent overrides under D5;
  * D4 leaks.
* **Analysis:** `analyze.py` adds the lookup family (A–Bw, Bw–B′, A–B′ with Holm) as its own section.

## Bringing results back

Everything is already on the Hub. On your machine (after `hf auth login`):

```powershell
python3 -X utf8 scripts/hub_sync.py pull
python3 -X utf8 scripts/analyze.py --out results/analysis
python3 -X utf8 scripts/report.py
python3 -X utf8 scripts/make_figures.py
```

or run notebook `08_report` on Kaggle (CPU), which writes the same into `results/final/` on the Hub. `scripts/collect_kaggle.py` still merges downloaded Kaggle outputs, if you ever have some.

## Later jobs

Notebooks 3–7 work like Job 2 (`kaggle_job.py --hub` with their run list). Job 3 runs `configs/runs/core.yaml` with pass@k and teacher forcing:

```python
!{sys.executable} -I -X utf8 scripts/kaggle_job.py --runs configs/runs/core.yaml --hours 11 --hub --passk --teacher-forced --base-model qwen2.5-1.5b
```

* **Pilot runs** are not trained again. Their evaluation gets only what the pilot left out: pass@k for seed 0, and teacher forcing.
* **pass@k** runs only for seed-0 runs and the base model (`eval.passk_seeds`).
* **Recovery runs** wait (`[defer]`) until their B adapters exist.

Job 4 evaluates the intermediate recovery adapters (`adapters/step48`, `step96`; D2–D4 on GSM8K) on one T4 while the mechanistic analysis (`scripts/mech_job.py`, README §7) runs on the other, both resumable. The residual caches (about 25 GB in all) stay outside the synced folder and are deleted after their last use, so at most about 10 GB exist at once.
