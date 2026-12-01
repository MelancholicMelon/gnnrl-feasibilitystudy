"""Run matched seed pairs on CPU and keep completed results across invocations."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
from queue import SimpleQueue
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parent.parent
VARIANTS = ("baseline", "gnn")
SEEDS = range(5)
LAYOUT_FAMILIES = ("routing", "assignment")
LAYOUT_SEEDS = {"usual": 30_000, "shifted": 40_000}
EVAL_SEEDS = tuple(range(10_000, 10_020))
TEST_SEED_START = 20_000


def benchmarks():
    return tomllib.loads((ROOT / "benchmarks.toml").read_text())


def load_complete(directory, name, spec, variant, seed, *, smoke=False):
    """Require complete metadata and all expected evaluation rows."""
    if not (directory / "summary.json").is_file():
        return None
    config = json.loads((directory / "config.json").read_text())
    summary = json.loads((directory / "summary.json").read_text())
    with (directory / "evaluations.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    expected_steps = 128 if smoke else spec["steps"]
    interval = expected_steps if smoke else expected_steps // 20
    seeds = EVAL_SEEDS[:2] if smoke else EVAL_SEEDS
    expected = [(step, eval_seed)
                for step in range(interval, expected_steps + 1, interval) for eval_seed in seeds]
    observed = [(int(row["step"]), int(row["eval_seed"])) for row in rows]
    if (config["benchmark"], config["environment"], config["algorithm"], config["variant"],
        config["seed"], config["total_timesteps"], config["smoke"]) != (
            name, spec["env"], spec["algorithm"], variant, seed, expected_steps, smoke
        ) or summary["status"] != "complete" or summary["steps"] != expected_steps or (
            summary["optimizer_updates"] < 1 or observed != expected
        ):
        raise ValueError(f"Invalid or mismatched training data in {directory}")
    if "test_seed_start" in config:
        test_start = spec.get("test_seed_start", TEST_SEED_START)
        test_seeds = range(test_start, test_start + len(seeds))
        best_step = summary["best_step"]
        if (config["test_seed_start"] != test_start
                or best_step not in range(interval, expected_steps + 1, interval)):
            raise ValueError(f"Invalid held-out evaluation configuration in {directory}")
        with (directory / "test_evaluations.csv").open(newline="") as file:
            test_rows = list(csv.DictReader(file))
        actual = [(row["checkpoint"], int(row["step"]), int(row["eval_seed"])) for row in test_rows]
        expected_test = [(role, step, seed) for role, step in (("final", expected_steps), ("best", best_step))
                         for seed in test_seeds]
        if actual != expected_test or any(not (directory / f"{role}_model.pt").is_file()
                                          for role in ("final", "best")):
            raise ValueError(f"Missing or mismatched held-out evaluations in {directory}")
    return config, summary, rows


def run_one(name, spec, variant, seed, cpu, args):
    directory = args.output / name / variant / str(seed)
    script = ROOT / "benchmarks" / name / f"{variant}.py"
    script_hash = hashlib.sha256(script.read_bytes()).hexdigest()
    try:
        completed = load_complete(directory, name, spec, variant, seed, smoke=args.smoke)
        if completed and completed[0].get("script_sha256") != script_hash:
            raise ValueError(f"Training script changed since {directory} was written")
    except (ValueError, KeyError, OSError):
        if not args.retry_incomplete:
            raise
        completed = None
    if completed:
        return
    if directory.exists():
        if not args.retry_incomplete:
            raise FileExistsError(f"Incomplete run in {directory}. Use --retry-incomplete to archive and rerun.")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        archive = args.output / "_incomplete" / stamp / name / variant / str(seed)
        archive.parent.mkdir(parents=True, exist_ok=True)
        directory.rename(archive)
    log = args.output / "_logs" / name / variant / f"{seed}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "taskset", "-c", str(cpu), sys.executable, str(script),
        "--seed", str(seed), "--output-dir", str(directory),
    ]
    if "test_seed_start" in spec:
        command.extend(("--test-seed-start", str(spec["test_seed_start"])))
    if args.smoke:
        command.append("--smoke")
    environment = os.environ | {
        "MPLCONFIGDIR": str(args.output / "_matplotlib"),
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "GNNRL_CONCURRENT_PAIRS": str(args.jobs),
    }
    with log.open("w") as stdout:
        subprocess.run(command, cwd=ROOT, env=environment, stdout=stdout, stderr=subprocess.STDOUT,
                       check=True)
    if not load_complete(directory, name, spec, variant, seed, smoke=args.smoke):
        raise RuntimeError(f"Training exited without a completion record. See {log}")
    print(f"Complete {name}/{variant}/{seed} on CPU {cpu}", flush=True)


def main():
    affinity = sorted(os.sched_getaffinity(0))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=min(8, len(affinity)))
    parser.add_argument("--only", nargs="+", choices=benchmarks())
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--retry-incomplete", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.jobs <= len(affinity):
        parser.error(f"--jobs must be between 1 and {len(affinity)}")
    if args.output is None:
        args.output = ROOT / "runs" / ("smoke" if args.smoke else "full")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    # Prevent concurrent processes from writing into the same run matrix.
    with (args.output / ".matrix.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, f"A run matrix is already active in {args.output}\n")
        run_matrix(args, affinity)


def run_matrix(args, affinity):
    available = SimpleQueue()
    for cpu in affinity[:args.jobs]:
        available.put(cpu)
    specs = benchmarks()
    selected = args.only or [
        "graph_routing", "job_assignment",
        "highway_intersection", "highway_merge", "highway_fast", "simple_spread",
        "minigrid_doorkey", "minigrid_dynamic_obstacles", "reacher",
        "minigrid_empty", "acrobot", "cartpole",
    ]
    seeds = (0,) if args.smoke else SEEDS

    def run_pair(name, seed):
        cpu = available.get()
        failures = []
        try:
            # Alternate model order while keeping both runs in a seed pair on the same core.
            variants = VARIANTS if seed % 2 == 0 else VARIANTS[::-1]
            for variant in variants:
                try:
                    run_one(name, specs[name], variant, seed, cpu, args)
                except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError) as error:
                    failures.append(f"{name}/{variant}/{seed} failed: {error}")
        finally:
            available.put(cpu)
        return failures

    failed = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run_pair, name, seed) for name in selected for seed in seeds]
        for future in futures:
            failures = future.result()
            for failure in failures:
                print(failure, file=sys.stderr, flush=True)
            failed.extend(failures)
    if failed:
        raise SystemExit(f"{len(failed)} runs failed. See logs under {args.output / '_logs'}.")


if __name__ == "__main__":
    main()
