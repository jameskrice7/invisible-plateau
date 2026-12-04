"""
run_all.py -- reproduce the paper end to end.

Usage
-----
    python run_all.py                 # full pipeline, skipping cached downloads
    python run_all.py --force-download  # re-fetch every raw file
    python run_all.py --skip-download   # use the shipped data/raw/ as-is

Runtime is dominated by the Monte Carlo power analysis in step 4
(roughly 20-40 minutes on a laptop); every other step is a few minutes.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"

STEPS = [
    ("download_data.py",           "Download raw data"),
    ("make_manifest.py",           "Inventory raw data with hashes"),
    ("build_panels.py",            "Build analysis panels"),
    ("analysis_learning.py",       "Experience curves (Section 4)"),
    ("analysis_identification.py", "Identification and power (Section 5)"),
    ("analysis_ai.py",             "AI direction and panels (Section 6)"),
    ("projection_policy.py",       "Plateau projection and policy (Section 7)"),
    ("analysis_ai_topics.py",      "AI by research domain, de-duplicated (Section 5)"),
    ("analysis_robustness.py",     "Robustness and corroboration (Appendices)"),
    ("analysis_inference.py",      "Inference under serially dependent errors"),
    ("make_figures.py",            "Figures"),
    ("make_figures_appendix.py",   "Appendix figures"),
]


def run(script: str, extra: list[str]) -> None:
    cmd = [sys.executable, "-u", str(CODE / script), *extra]
    print(f"\n$ {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd, cwd=CODE)
    if r.returncode != 0:
        raise SystemExit(f"\n!! {script} failed with exit code {r.returncode}")


def main() -> None:
    force = "--force-download" in sys.argv
    skip = "--skip-download" in sys.argv
    t0 = time.time()

    print("=" * 74)
    print("The Invisible Plateau -- full replication")
    print("=" * 74)

    for script, label in STEPS:
        if script == "download_data.py":
            if skip:
                print("\n-- skipping download, using data/raw/ as shipped")
                continue
            run(script, ["--force"] if force else [])
        else:
            print(f"\n### {label}")
            run(script, [])

    print("\n" + "=" * 74)
    print(f"Pipeline complete in {(time.time()-t0)/60:.1f} minutes.")
    print("Tables : output/tables/")
    print("Figures: output/figures/")
    print("\nTo build the paper:")
    print("    cd paper && latexmk -pdf main.tex   (or: tectonic main.tex)")


if __name__ == "__main__":
    main()
