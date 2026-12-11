# Use It or Lose It? — loss masking and cognitive offloading (SFT code)

This repository holds the code for the supervised fine-tuning study: data, tool runtime, loss masks, training, evaluation under D1–D5, statistics and the mechanistic analysis. The GRPO/RL arm is postponed and has no code here.

```
offload/
  numfmt.py            one number format for the whole project (exact, no commas, ≤6 decimals)
  formats.py           A / B / B' / C / native renderings of a solution; runtime spans
  prompts.py           the one shared system prompt (+ the D3 "no tools" prompt, native prompt)
  masking.py           per-segment tokenisation, label masks, mask invariants (check_example)
  data/                GSM8K rewriting + filters, ArithChain, splits, test sets, C programs
  runtime/             safe calculator (AST), program sandbox, D1–D5 protocols, episode engine,
                       exact banned-string logits processor, scripted backend for tests
  train.py             TRL SFTTrainer + PEFT (LoRA r16/α32, or full fine-tuning)
  eval/                HF and vLLM backends, answer parser, pass@k, metrics, teacher forcing
  stats.py             McNemar, paired bootstrap, seed range, Holm
  analysis.py          cross-run tables, planned comparisons, recovery curve, teacher-forced step
                       accuracy, secondary metrics (phantom, override, error types, length)
  report.py            LaTeX tables, number macros, the four mechanistic verdicts
  figures.py           paper figures (matplotlib)
  hub.py               Hugging Face Hub as the resume store: pull at start, push every 10 min, crash-safe
  mech/                positions, residual caches, probes, covariance projection, patching, CKA, lens
configs/  base.yaml (shared recipe), models/*.yaml, runs/{pilot,core,main,extras,family2,scale}.yaml, smoke.yaml
notebooks/         one notebook per GPU job, for Colab, Kaggle or any GPU machine (made by scripts/make_notebooks.py; order in its README)
scripts/  one script per stage (below)
tests/    pytest suite (CPU only)
```

## Setup

```
pip install -r requirements.txt          # pinned versions the suite was run with
pip install -r requirements-gpu.txt      # GPU box only (vLLM; see the notes in that file)
```

On the development machine `python` is an old 3.1 install, so every command below uses `python3`. Scripts that read downloaded files are run with `python3 -I -X utf8` (isolated mode). Each script re-adds the user site-packages directory under `-I`, so `-I` works even when packages were installed with `pip --user`.

## 1. Data

```
python3 -I -X utf8 scripts/download_data.py      # GSM8K (main), GSM-Hard, MATH-500 + tokenizer files
python3 -I -X utf8 scripts/build_data.py         # rewrite + filter GSM8K, build ArithChain, test sets
```

* Each download goes to its own directory under `data/raw/` (`gsm8k`, `gsm_hard`, `math500`); tokenizers go under `data/tokenizers/`. Only tokenizer files are downloaded, never model weights. Llama 3.2 is gated, so its tokenizer comes from the `unsloth` mirror; training Llama needs access to the original `meta-llama/Llama-3.2-1B-Instruct`.
* The output is `data/processed/`:
  * `gsm8k/pool.jsonl`: the filtered training pool.
  * `gsm8k/splits.json`: recovery 1,024, validation 500, train 4,313.
  * `gsm8k/test.jsonl` and `gsm8k/filter_report.json`.
  * `arithchain/`: train 10k (3–5-digit operands), val 500, test 1,000 per digit band (2–6), 2,000 operation-swap pairs. Training uses the first 5,000 (`train_size` in `configs/base.yaml`) and evaluation scores the first 400 per band (`eval.test_size`). Problems are generated independently in id order, so both are random samples, the same for every run.
  * `gsm_hard/test.jsonl`: likely label errors are flagged, and both the full and clean versions are scored.
  * `math500/test.jsonl`: levels 1–3.
* The GSM8K rewriting is the same for every condition:
  * A: `48/2 = 24`. B and B′: `<calc>48/2</calc><result>24</result>`.
  * Each value appears once.
  * Every solution ends with `Answer: N`.
  * Problems with unannotated arithmetic, trivial notes, stray numbers or a failed replay are dropped. `filter_report.json` has the counts.

### Condition C programs (needs a GPU)

```
python3 -I -X utf8 scripts/generate_programs.py --backend vllm      # Qwen2.5-Coder-7B-Instruct
```

This writes `data/processed/gsm8k/programs.jsonl`, `programs_report.json` and `programs_review.md`.

* **Accepted programs** pass three checks:
  * a static check: no imports, no control flow, only whitelisted calls, exactly one `print`;
  * a sandbox run whose output equals the gold answer;
  * an operation count within ±1 of the gold solution's.
* **Retries:** generation is greedy first, then sampled retries.
* **Manual check:** the review file lists 100 programs to check by hand.
* **Problem set for the main grid:** runs with `require_programs: true` keep only problems that have a valid program, so all conditions share one problem set.

## 2. Runtime (D1–D5)

The model writes `<calc>expr</calc>`. The runtime evaluates `expr` with the AST calculator in `runtime/calc.py`:

* no `eval` or `exec`;
* a whitelist of node types;
* caps on length, nodes, digits, exponent and bit size;
* a 1-second deadline.

It then appends `<result>value</result>`. Programs in condition C (```` ```python ```` blocks) run in `runtime/sandbox.py`:

* a subprocess with `-I -S`, an empty environment and a temporary working directory;
* a 5-second limit;
* a 256 MB limit and no network.

The memory cap (RLIMIT) and the network namespace are POSIX-only. On Windows only the socket-blocking prelude and the timeout apply.

Limits: at most 16 calls per episode, and at most 1,024 new model tokens (2,048 for programs).

| | tool | prompt | calls |
|---|---|---|---|
| D1 | executes | shared tool prompt | results appended |
| D2 | removed | shared tool prompt | the model continues after `</calc>` with nothing appended |
| D3 | removed | "no tools" prompt | as D2 |
| D4 | removed | shared tool prompt | `<calc` is banned at decoding time: exact in HF, approximate in vLLM, where a leak rate is reported |
| D5 | executes | shared tool prompt | each result is corrupted with probability 0.2 (one digit) |

## 3. Masks

`masking.py` tokenises the prompt, model text and runtime text as separate segments and concatenates them. Joint tokenisation merges `><` and `>.` across the runtime boundary on all three tokenizers. A runtime block is further cut into open tag | value | close tag, each tokenised on its own. Without that cut, `<result>-12` merges `>-` on at least one of the tokenizers. Inference builds prompts with the same encoder, so the tokens at evaluation match training (tested).

* **Loss covers:** assistant tokens only, including the end-of-turn token. There is no packing.
* **B:** only the **value** inside `<result>…</result>` is masked. The `<result>` and `</result>` tags are trained, so B learns to open the result block itself (under D2 it is expected to write `<result>` on its own).
* **B′:** everything is trained, so B and B′ differ in exactly the value tokens.
* **C:** the same rule; the printed output inside the output fence is masked and the fences are trained.
* **Native format (`nA`, `nB`, `nB′`):** the tool turn plus the following assistant header form the runtime segment. **nB masks the whole tool turn.** It has no clean value-only equivalent: the wrapper around the value is the tool role's own turn header (in Qwen2.5's template, a user turn holding `<tool_response>`), and training on it would teach the model to write another role's turn.

`check_example` runs on every training example before training and enforces:

* no token crosses a runtime-span or value boundary;
* runtime tokens decode exactly to the runtime text, and value tokens to the values;
* the masked assistant tokens are exactly the value tokens (B, C), or there are none (B′);
* labels equal input ids wherever they are set.

## 4. Training

```
# one run: (model, condition, dataset, seed)
python3 -X utf8 scripts/train.py --model qwen2.5-1.5b --condition B --dataset gsm8k --seed 0
# a run list (configs/runs/pilot.yaml, main.yaml, scale.yaml)
python3 -X utf8 scripts/train.py --runs configs/runs/pilot.yaml --skip-existing
# recovery: continue B on n held-out A-format problems (n = 16, 64, 256, 1024)
python3 -X utf8 scripts/train.py --model qwen2.5-1.5b --condition recovery --recovery-n 64 --dataset gsm8k \
    --seed 0 --init-adapter runs/qwen2.5-1.5b__gsm8k__B__s0/model
# a GPU without bf16 (T4): fp16 + loss scaling; one run per GPU; stop cleanly after 11 h
CUDA_VISIBLE_DEVICES=0 python3 -X utf8 scripts/train.py --runs configs/runs/core.yaml --shard 0/2 \
    --override configs/kaggle_t4.yaml --skip-existing --stop-after-hours 11
```

**Recipe** (`configs/base.yaml`):

* 3 epochs; AdamW (0.9, 0.999), no weight decay; cosine schedule with 3% warm-up.
* Learning rate 2e-4 for LoRA and 1e-5 for full fine-tuning (`--full-ft`).
* Effective batch 64: per-device batch × accumulation × GPUs.
* Max length 1,024 (2,048 for C). Longer examples are dropped, never truncated.
* Training set: GSM8K uses the whole training split (with `require_programs`, the problems that have a valid C program). ArithChain uses the first 5,000 of 10,000 (`train_size`), the same ids for every condition.
* bf16, no QLoRA.
* **On a T4** (`configs/kaggle_t4.yaml`):
  * fp16 with loss scaling;
  * per-device batch 2 × accumulation 32, with Liger's Triton layer kernels (RMSNorm, RoPE, SwiGLU);
  * gradient checkpointing only when a micro-batch could exceed 2,048 tokens (`gradient_checkpointing: auto`), which in practice means only condition C, whose programs run to 2,048 tokens.

  TRL computes the loss in chunks, so the 152k-vocabulary logits are never stored whole and the memory goes to activations. `run.json` records which settings a run used.
* LoRA r 16, α 32, dropout 0.05, on all linear layers.
* The final checkpoint is saved. Every 25 steps a resumable checkpoint (adapter, optimiser, scheduler, RNG) is kept in `<run>/trainer/`; a restarted run resumes from it, and the checkpoints are deleted once the run finishes.
* **Recovery runs** use a fixed budget from the `recovery:` block of `configs/base.yaml`: batch 16 for 192 steps, for every n. That is exactly 3 epochs at n = 1,024; smaller n cycle the data more. The adapter is also saved at steps 48, 96 and 192 (`<run>/adapters/step<k>/`), so you can check whether small-n runs overfit.

**Conditions:** `A`, `B`, `Bp` (B′), `C`, `M-1`/`M-5`/`M-25`/`M-50` (mixtures), `nA`/`nB`/`nBp` (native `<tool_call>`) and `recovery`.

**Run lists:**

* `pilot.yaml`: A/B/B′ on Qwen2.5-1.5B, GSM8K and ArithChain, 1 seed. It trains on the C problem set (`require_programs: true`), so its runs are the main grid's seed 0.
* `core.yaml`: the 33 runs that fit Kaggle's quota (see `KAGGLE.md`).
* `main.yaml`: 93 runs, everything except GRPO. Train the B runs before the recovery runs.
* `scale.yaml`: Qwen2.5-3B.

Each run writes `runs/<model>__<dataset>__<condition>__s<seed>[__full][__rec<n>]/` containing `model/` and `run.json` (recipe, data stats, log history).

## 5. Evaluation

```
python3 -X utf8 scripts/evaluate.py --run runs/qwen2.5-1.5b__gsm8k__B__s0 --backend vllm \
    --test-sets gsm8k gsm_hard math500 arithchain_d2 arithchain_d3 arithchain_d4 arithchain_d5 arithchain_d6 \
    --passk --teacher-forced
python3 -X utf8 scripts/evaluate.py --model qwen2.5-1.5b --backend vllm      # the base model
python3 -X utf8 scripts/evaluate.py --run runs/... --deployments D2 D4       # pilot
python3 -X utf8 scripts/evaluate.py --runs configs/runs/core.yaml --shard 0/2 --backend vllm --merge-lora \
    --skip-existing --stop-after-hours 11                                    # a run list, one worker per GPU
python3 -X utf8 scripts/evaluate.py --run runs/...__rec16 --checkpoint step48 --deployments D2 D3 D4
```

Interrupted evaluations resume: finished (test set, deployment) results on disk are kept. pass@k runs on `--passk-test-sets` (default GSM8K only).

* **Sizes** (`configs/base.yaml`, `eval:`):
  * ArithChain bands are scored on their first 400 problems (`test_size`); `--full-test-sets` scores all 1,000.
  * pass@k runs only for seed-0 runs and the base model (`passk_seeds`); `--passk-all-seeds` runs it for every seed.
* **`--skip-existing`** skips a run only if its finished evaluation already covers the request: test sets, deployments, pass@k and teacher forcing. A later job with `--passk` therefore adds pass@k to runs evaluated without it, keeping the D1–D5 results.

* **Decoding:** greedy under D1–D5. pass@k uses k = 1, 4, 16, 64 from n = 64 samples at T 0.7, top-p 0.95, on a fixed 500-problem subset, under D4 by default (`--passk-deployments`). It uses the stable product estimator.
* **Outputs** go to `<run>/eval/<test set>/<D>/`: `episodes.jsonl`, `scored.jsonl` and `summary.json`.
* **Metrics:**
  * accuracy;
  * unreadable answers;
  * phantom calls (a call written with no tool present), and the form of what follows them: `tagged` (the model opens `<result>` itself, as B and B′ are now trained to), `untagged` (a bare number, still accepted) or `none`;
  * phantom-interpreter accuracy (how often the values the model invents are right);
  * silent overrides under D5 (the model uses the true value instead of the corrupted one without saying so);
  * D4 leaks;
  * error taxonomy (format, corrupted tool, arithmetic, planning);
  * length and truncation;
  * teacher-forced step accuracy (`--teacher-forced`).
* **Backends:** HF is the tested one; vLLM is GPU-only and untested here.

## 6. Statistics

```
python3 -X utf8 scripts/analyze.py --out results/analysis
```

A family is (model, dataset, LoRA or full, inline or native). For each family, test set, deployment and metric (accuracy, phantom-call rate, pass@k), the script reports:

* the seed mean with the seed range;
* McNemar on seed-majority correctness, also per seed;
* a paired bootstrap (10,000 resamples, 95% CI);
* Holm over A–B, B–B′, A–B′, B–C (and the native analogues) plus the base model against each adapter.

A difference **counts** only if it exceeds the seed range and its CI excludes zero. The recovery curve gives D2–D4 accuracy against n, with B at n = 0 and A as the reference. Evaluated intermediate adapters (`eval_step48/`, `eval_step96/`) each get a curve of their own.

Also in `analysis.json`:

* **Step arithmetic accuracy** (teacher forced), keyed `<test set>/TF-matched/step_accuracy`: each adapter in the format it was trained to write values in (A: `48/2 = `, all others: `<calc>48/2</calc><result>`), with the same planned comparisons item by item (an item is one calculation of one problem). `TF-A` and `TF-B` score every model, the base model included, in one format.
* **Secondary metrics** (`secondary`): seed mean and range per family, test set, deployment and condition of the phantom-call rate, phantom-interpreter accuracy, tagged/untagged phantom results, D4 leak rate, D5 silent override and recall, the error types (arithmetic, planning, format, corrupted tool), answer length, truncation and the unreadable rate, and GSM-Hard's accuracy without the flagged label errors (`clean_accuracy`).

## 7. Mechanistic analysis

```
python3 -X utf8 scripts/mech.py cache --run runs/<B run> --set arithchain --limit 1000
python3 -X utf8 scripts/mech.py cache --run runs/<B run> --set pairs --limit 2000
python3 -X utf8 scripts/mech.py probe --run runs/<B run>
python3 -X utf8 scripts/mech.py patch --receiver runs/<B run> --donor runs/<B' run> --limit 200
python3 -X utf8 scripts/mech.py patch --receiver runs/<B run> --donor runs/<A run> --limit 200
python3 -X utf8 scripts/mech.py cka --a runs/<B run> --b runs/<B' run>
python3 -X utf8 scripts/mech.py lens --run runs/<B run>
```

* **Caches.** Residual streams are taken from teacher-forced gold traces, tokenised as in training, at four kinds of position:
  * the read position: A's `=`, or the last token of B and B′'s `</calc>`;
  * the operand tokens (controls);
  * the token before the value (logit lens);
  * the token after the value (positive control).
  Layer 0 is the embedding output; layer L is the output of block L, before the final norm.
* **Probes:**
  * a circular probe (ridge regression to cos/sin of 2πd/10) and a 10-way logistic classifier, for the units, tens and hundreds digits;
  * five-fold cross-validation grouped by problem (minimal pairs are grouped by pair);
  * controls: the majority rate, a shuffled-label null, and a copy baseline (one-hot operand digits and the operator);
  * a positive control: an operand's own digit at its own token;
  * the operation-swap test on minimal pairs.
* **Subspace projection.** The script removes the **covariance directions** `(H − H̄)ᵀ(Y − Ȳ)`, where Y holds the digit's circle coordinates. It does not use the ridge probe's weights. The directions are estimated on the training fold only.
  * `tests/test_mech.py::test_projection_removes_target_to_chance_and_keeps_control` checks both outcomes: the target digit falls to chance and a control value stays decodable.
  * Another test shows that removing ridge weights instead leaves the target decodable.
* **Activation patching** works from B′ or A into B under D2, for the same problem and counterfactually (an operation-swapped partner). It reports accuracy, transfer and counterfactual transfer per layer.
* **Ownership ("owned").** At the best read layer, the covariance directions of every related value are removed together: each operand's units and tens digits, and the result's digit under each other operator. Then the result digit is probed again. It survives only if the state carries the result itself. Each related value is also probed after the removal, to show the projection worked. Tests: `tests/test_report.py::test_ownership_*`.
* **Also:** linear CKA per layer, and the logit lens (log-probability, rank and top-1 of the value's first token).

The four claims are reported as separate verdicts by `scripts/report.py` (`results/report/mech.md`): decodable (beats the shuffled-label null p95 and the copy baseline), not a copy (op-swap pairs: member accuracy beats the null and both members right more often than the same digit is predicted for both), owned (survives the ownership projection) and used (patching raises B's phantom-interpreter accuracy by at least 5 points, or counterfactual patching moves at least 10% of outputs to the donor's value). They count only when the positive control (an operand's own digit) and the null control pass. Thresholds are constants at the top of `offload/report.py`.

## 8. Results, tables and figures

After the Kaggle jobs (or any GPU run):

```
python3 -X utf8 scripts/hub_sync.py pull      # every run from the Hub (or: collect_kaggle.py --from <downloads>)
python3 -X utf8 scripts/analyze.py --out results/analysis
python3 -X utf8 scripts/report.py           # results/report/: tables/*.tex, numbers.tex, secondary.md, mech.md
python3 -X utf8 scripts/make_figures.py     # results/figures/*.pdf|png
```

* `hub_sync.py pull` downloads every run (without raw episodes and residual caches; `--with-episodes`, `--with-caches` add them) and copies the programs into `data/processed/gsm8k/`. `collect_kaggle.py` instead merges downloaded Kaggle outputs: it merges every output's `runs/` into the local `runs/` (later sources win; training checkpoints are skipped) and copies Job 1's `programs.jsonl` into `data/processed/gsm8k/`. With the Kaggle CLI set up, `--kernels <you>/<notebook> ...` downloads the outputs first.
* `report.py` writes booktabs tables per family (headline; each test set under D1–D5; ArithChain by digit band under D2 and D4; the planned comparisons), and `numbers.tex` with a `\newcommand` for every number in them (`numbers.csv` lists each macro and what it is), so the paper text never carries a hand-copied number. A dagger marks a difference to B that counts.
* `make_figures.py`: accuracy by deployment, ArithChain by digit band, pass@k, teacher-forced step accuracy, error types, phantom calls and phantom-interpreter accuracy, the recovery curve, and from the mechanistic outputs: decodability by layer, patching, CKA and the logit lens. Figures whose inputs are missing are skipped.
* **The pilot gate** (13 Dec), as the proposal states it:

  ```
  python3 -X utf8 scripts/analyze.py --out results/pilot --deployments D2 D4
  python3 -X utf8 scripts/pilot_gate.py --analysis results/pilot/analysis.json
  ```

  It prints A, B and B′ under D2 and D4 on GSM8K and 4–5-digit ArithChain, the B′−B gap with its 95% CI, and the branch: MASKING (B′ beats B by more than 2 points somewhere: full grid, main track), DEPENDENCE (B trails A but matches B′: lead with H1, workshop), NULL (all within 2 points) or MIXED.
* **Before results exist**, `scripts/fake_results.py` builds a synthetic `runs/` tree (made-up numbers, every run marked `"synthetic": true`, every figure stamped SYNTHETIC DATA) to try the whole chain; see its docstring.

## Tests and smoke run

```
python3 -X utf8 scripts/make_tiny_model.py     # random-init 2-layer Qwen2 with the real Qwen2.5 tokenizer
python3 -X utf8 -m pytest -q                   # CPU; ~10 minutes (most of it is importing torch)
python3 -X utf8 scripts/smoke.py               # ~20 min: trains A, B, B' for 3 steps; evaluates D1–D5 on 20 problems
```

The suite covers the following:

* the masks on every training example, for B and B′ on all three tokenizers, including hard cases: multi-digit, commas, negatives, decimals and Llama 3 digit groups;
* the AST calculator;
* runtime D1–D5, with a scripted model and the tiny HF model;
* the sandbox;
* the pass@k estimator;
* the answer parser;
* GSM8K rewriting on a sample, plus the full-set filter numbers;
* ArithChain;
* the training collator, which keeps the masks;
* statistics;
* cross-run analysis;
* the condition-C program checks;
* the mechanistic tools.

The smoke script does four things:

1. It scores an oracle that writes the gold traces. It must be perfect under D1–D5, and every used corrupted result under D5 must count as a silent override.
2. It trains A, B and B′ on the tiny model and checks the B/B′ token accounting.
3. It evaluates the base model and the three adapters under D1–D5 with pass@k and teacher forcing.
4. It runs the analysis.

## GPU: Kaggle and others

`notebooks/README.md` lists the GPU jobs in order, with Colab links; the same notebooks run on Google Colab (one T4, L4 or A100), on Kaggle (T4 ×2) and on any Linux GPU machine. `KAGGLE.md` has the details: fp16 on every GPU (so runs from different GPUs are comparable; a bigger GPU only uses a bigger micro-batch, `configs/gpu_24gb.yaml`, `gpu_40gb.yaml`), vLLM 0.31, one worker per GPU, the GPU-hour estimates and which part of the grid fits.

**Everything a GPU job produces is stored on the Hugging Face Hub** (a private dataset repo, `<your HF user>/offload-study`; `offload/hub.py`): adapters, resumable training checkpoints, evaluations, mechanistic outputs, programs and logs. A job pulls its state when it starts, pushes every 10 minutes and once more at the end, so a crashed or timed-out session continues when it is started again. Result files are written atomically, a checkpoint is uploaded only when complete, and training resumes from the newest complete checkpoint. `scripts/hub_sync.py` shows the repo's state (`status`), pulls results to this machine (`pull`) and pushes a folder (`push`). It needs `HF_TOKEN` (a write token) or `hf auth login`; `kaggle_job.py --hub` works on any GPU machine, not only Kaggle.

Elsewhere:

* Copy `data/processed/` across, or run the two data scripts there.
* Model weights download on first use (`configs/models/*.yaml` gives the Hub ids).
* On GPUs without native bf16, training refuses to start until you pass `--override configs/kaggle_t4.yaml`.
* Evaluate with `--backend vllm`. The HF backend generates one sequence at a time and is only for checks.
* Run `scripts/train.py --runs ... --skip-existing` (and the same for `evaluate.py`) so that interrupted grids resume.
