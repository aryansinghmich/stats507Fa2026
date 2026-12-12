"""Run the DATASCI 507 analysis."""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

from common import RESULTS, ROOT, THREAD_ENV, TORCH_THREADS, save_json

STAGES = (
    "download_data.py", "parse_data.py", "extract_features.py",
    "compare_clusters.py", "plot_results.py",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-reference", type=Path, help="Optional 24-spot pilot embedding CSV")
    pilot = parser.parse_args().pilot_reference
    if pilot is not None:
        pilot = pilot.resolve()

    packages = [
        line.split("==")[0] for line in (ROOT / "requirements.txt").read_text().splitlines()
        if "==" in line
    ]

    installed = {name: version(name) for name in packages}

    RESULTS.mkdir(exist_ok=True)
    started = datetime.now(timezone.utc)
    start = perf_counter()
    times = {}
    for stage in STAGES:
        print(f"\nRunning {stage}", flush=True)
        stage_start = perf_counter()
        command = [sys.executable, str(ROOT / stage)]
        if stage == "extract_features.py" and pilot:
            command.extend(["--pilot-reference", str(pilot)])
        subprocess.run(command, cwd=ROOT, check=True)
        times[stage] = perf_counter() - stage_start

    elapsed = perf_counter() - start
    save_json(RESULTS / "run_metadata.json", {
        "started_utc": started.isoformat(),
        "elapsed_seconds": elapsed,
        "stage_seconds": times,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": installed,
        "thread_environment": THREAD_ENV,
        "torch_inference_threads": TORCH_THREADS,
        "torch_interop_threads": 1,
    })
    print(f"Completed in {elapsed:.1f} s. Results are in {RESULTS}", flush=True)


if __name__ == "__main__":
    main()
