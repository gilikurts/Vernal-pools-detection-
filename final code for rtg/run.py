"""
Run the pipeline. Edit the lines below, then press Run (or: python run.py).
"""
# ---- edit here ----
STEPS = [3, 4, 5, 6, 7]      # which steps to run, in order (1-7)
WINTERS = ["2025-2026"]      # step 2: winters to extract (needs their Planet images)
DEM = None                   # step 1: path to a DEM .tif, only for a new area
# -------------------

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(folder, *args):
    """Run one script inside its folder; stop if it fails."""
    print(f"\n=== {folder}/{args[0]} {' '.join(args[1:])}", flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT / folder, check=True)


def step2():
    """NDWI from Planet, in chunks so memory stays low, then wet cores."""
    for winter in WINTERS:
        while True:
            out = subprocess.run([sys.executable, "01_extract_ndwi.py", winter, "30"], cwd=ROOT / "step2_planet/scripts",
                                 check=True, capture_output=True, text=True).stdout
            print(out, flush=True)
            if "ALL_DONE" in out:
                break
    run("step2_planet/scripts", "02_score_candidates.py", *WINTERS)


STEP = {
    1: lambda: ([run("step1_depressions", "run_depression_extraction.py", "--dem", str(DEM))] if DEM else [])
               + [run("step1_depressions", "clean_depressions.py")],
    2: step2,
    3: lambda: run("step3_merge_years", "merge_years.py", "--stats", "--rtg"),
    4: lambda: run("step4_filters", "filter_pools.py", "--rtg"),
    5: lambda: run("step5_tags", "tag_pools.py"),
    6: lambda: [run("step6_review", "get_images.py"), run("step6_review", "clip_score.py")]
               + ([run("step6_review", "train_probe.py")] if (ROOT / "step6_review/labels.csv").exists()
                  else [print("\nStep 6: open step6_review/review.html, label, save labels.csv there, run step 6 again.")]),
    7: lambda: run("step7_results", "build_results.py"),
}

if __name__ == "__main__":
    for s in STEPS:
        STEP[s]()
