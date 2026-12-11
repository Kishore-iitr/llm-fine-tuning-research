"""Bring Kaggle job outputs back to this machine: merge every downloaded output's runs/ into
the local runs/, and copy Job 1's programs into data/.

    # download with the Kaggle CLI (your own credentials), then merge:
    python3 -X utf8 scripts/collect_kaggle.py --kernels <you>/01-programs-and-checks <you>/03-core ...
    # or merge folders you downloaded yourself (Notebook -> Output -> Download):
    python3 -X utf8 scripts/collect_kaggle.py --from kaggle_out/job2 kaggle_out/job3

Merging: sources are applied in the order given, so list older outputs first; a file in a later
source replaces the same file from an earlier one.  Resumable training checkpoints
(<run>/trainer/checkpoint-*) are skipped unless --keep-checkpoints, since finished runs do not need
them.  Nothing in runs/ is ever deleted.  Then run analyze.py, report.py and make_figures.py.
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
import subprocess  # noqa: E402


def find_dirs(root: Path, name: str, depth: int = 5) -> list[Path]:
    """Directories called ``name`` under ``root`` (not descending into a match)."""
    hits, stack = [], [(root, 0)]
    while stack:
        d, k = stack.pop()
        if k > depth or not d.is_dir():
            continue
        for c in sorted(d.iterdir()):
            if c.is_dir():
                if c.name == name:
                    hits.append(c)
                else:
                    stack.append((c, k + 1))
    return sorted(hits)


def merge_runs(src: Path, dst: Path, keep_checkpoints: bool = False) -> tuple[int, int]:
    """Copy every file of ``src`` (a runs/ folder) into ``dst``; returns (files copied, runs touched)."""
    n_files, runs = 0, set()
    for f in src.rglob("*"):
        if not f.is_file():
            continue
        rel = f.relative_to(src)
        if not keep_checkpoints and "trainer" in rel.parts and any(p.startswith("checkpoint-") for p in rel.parts):
            continue
        t = dst / rel
        t.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, t)
        n_files += 1
        runs.add(rel.parts[0])
    return n_files, len(runs)


def download(kernel: str, out: Path) -> Path:
    d = out / kernel.replace("/", "__")
    d.mkdir(parents=True, exist_ok=True)
    subprocess.run(["kaggle", "kernels", "output", kernel, "-p", str(d)], check=True)
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="sources", nargs="*", default=[], help="downloaded output folders, oldest first")
    ap.add_argument("--kernels", nargs="*", default=[], help="Kaggle notebooks (<user>/<slug>) to download first")
    ap.add_argument("--download-dir", default=str(ROOT / "kaggle_out"))
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--keep-checkpoints", action="store_true")
    ap.add_argument("--overwrite-programs", action="store_true")
    args = ap.parse_args()

    sources = [Path(s) for s in args.sources] + [download(k, Path(args.download_dir)) for k in args.kernels]
    if not sources:
        ap.error("give --from folders or --kernels to download")
    dst = Path(args.runs_dir)
    dst.mkdir(parents=True, exist_ok=True)
    for s in sources:
        for runs in find_dirs(s, "runs"):
            n, r = merge_runs(runs, dst, args.keep_checkpoints)
            print(f"[collect] {runs}: {n} files, {r} runs -> {dst}")
        for prog in find_dirs(s, "programs"):
            p = prog / "programs.jsonl"
            target = Path(args.data) / "processed" / "gsm8k" / "programs.jsonl"
            if p.exists() and (args.overwrite_programs or not target.exists()):
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, target)
                print(f"[collect] {p} -> {target}")
                for extra in ("programs_report.json", "programs_review.md"):
                    if (prog / extra).exists():
                        shutil.copy2(prog / extra, target.with_name(extra))
            elif p.exists():
                print(f"[collect] {target} exists; --overwrite-programs to replace it with {p}")
    print("[collect] next: scripts/analyze.py, scripts/report.py, scripts/make_figures.py")


if __name__ == "__main__":
    main()
