"""The Hugging Face Hub store by hand (offload/hub.py): see what is there, pull results to this
machine, push a folder.  Needs HF_TOKEN or `hf auth login` (a write token to push).

    python3 -X utf8 scripts/hub_sync.py status
    python3 -X utf8 scripts/hub_sync.py pull                      # every run (no episodes/caches) -> ./runs, ./programs
    python3 -X utf8 scripts/hub_sync.py pull --runs configs/runs/core.yaml --with-episodes
    python3 -X utf8 scripts/hub_sync.py push --root /kaggle/working --dirs runs logs
    python3 -X utf8 scripts/hub_sync.py push-data                 # archive data/processed + tokenizers

The repo is HF_REPO ("name" or "user/name"), default <your HF user>/offload-study (private dataset).
"""
from __future__ import annotations

import site
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if sys.flags.no_user_site:
    site.addsitedir(site.getusersitepackages())

import argparse  # noqa: E402
import shutil  # noqa: E402
from collections import Counter  # noqa: E402

from offload import hub  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", help="default $HF_REPO or <HF user>/offload-study")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    p = sub.add_parser("pull")
    p.add_argument("--to", default=str(ROOT))
    p.add_argument("--runs", help="only the runs of this run list (+ --base-model)")
    p.add_argument("--base-model", nargs="*", default=[])
    p.add_argument("--with-episodes", action="store_true", help="also the raw episodes.jsonl files")
    p.add_argument("--with-caches", action="store_true", help="also the mechanistic residual caches")
    p.add_argument("--programs-to-data", action="store_true", default=True,
                   help="copy programs/programs.jsonl to data/processed/gsm8k/ if missing (default on)")
    p = sub.add_parser("push")
    p.add_argument("--root", default="/kaggle/working")
    p.add_argument("--dirs", nargs="+", default=list(hub.SYNCED_DIRS))
    sub.add_parser("push-data")
    args = ap.parse_args()

    repo = hub.resolve_repo(args.repo)
    if args.cmd == "status":
        files = hub.remote_files(repo)
        if not files:
            print(f"{repo}: empty or not created yet")
            return
        top = Counter(f.split("/")[0] for f in files)
        size = sum(files.values()) / 2**30
        runs = {f.split("/")[1] for f in files if f.startswith("runs/") and f.endswith("/run.json")}
        partial = {f.split("/")[1] for f in files if "/trainer/checkpoint-" in f}
        evals = {f.split("/")[1] for f in files if f.startswith("runs/") and f.endswith("/eval/summary.json")}
        print(f"{repo}: {len(files)} files, {size:.2f} GiB; " + ", ".join(f"{k}: {v}" for k, v in sorted(top.items())))
        print(f"  finished training: {len(runs)} runs; mid-training checkpoints: {len(partial)}; "
              f"complete evaluations: {len(evals)}")
        for r in sorted(partial):
            print(f"  resumable: {r}")
    elif args.cmd == "pull":
        ignore = [] if args.with_episodes else ["*episodes.jsonl"]
        if not args.with_caches:
            ignore.append("*/mech/cache_*")
        if args.runs:
            from offload.config import load_runs

            allow = hub.run_patterns(load_runs(args.runs), args.base_model, extra=["programs/*"])
        else:
            allow = ["runs/*", "programs/*", "results/*", "logs/*"]
        n = hub.pull(repo, args.to, allow, ignore)
        print(f"[hub] pulled {n} files from {repo} into {args.to}")
        prog = Path(args.to) / "programs" / "programs.jsonl"
        target = ROOT / "data" / "processed" / "gsm8k" / "programs.jsonl"
        if args.programs_to_data and prog.exists() and not target.exists():
            shutil.copy2(prog, target)
            print(f"[hub] {prog} -> {target}")
    elif args.cmd == "push":
        hub.ensure_repo(repo)
        s = hub.HubSync(repo, args.root, include=args.dirs)
        n = s.push(settle=0)
        print(f"[hub] {n} operations pushed to {repo}")
    elif args.cmd == "push-data":
        from huggingface_hub import HfApi

        hub.ensure_repo(repo)
        api = HfApi()
        for sub_dir in ("processed", "tokenizers"):
            api.upload_folder(repo_id=repo, repo_type=hub.REPO_TYPE, folder_path=str(ROOT / "data" / sub_dir),
                              path_in_repo=f"data/{sub_dir}", commit_message=f"data/{sub_dir}")
            print(f"[hub] data/{sub_dir} -> {repo}")


if __name__ == "__main__":
    main()
