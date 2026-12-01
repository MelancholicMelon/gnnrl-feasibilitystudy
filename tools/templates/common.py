import argparse
import csv
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import random
import sys
import time

import gymnasium as gym
import numpy as np
import torch
from torch import nn


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--total-timesteps", type=int, default=TOTAL_TIMESTEPS)
    parser.add_argument("--eval-interval", type=int)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--eval-seed-start", type=int, default=10_000,
                        help="First evaluation seed used for checkpoint selection.")
    parser.add_argument("--test-seed-start", type=int, default=20_000,
                        help="First held-out seed used to score the saved checkpoints.")
    parser.add_argument("--checkpoint", type=Path,
                        help="Evaluate saved model weights on the test seeds.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--smoke", action="store_true",
        help="Use small training and evaluation budgets to check the script.",
    )
    args = parser.parse_args()
    if args.checkpoint is not None and args.smoke:
        parser.error("--checkpoint runs evaluation only; omit --smoke.")
    if args.smoke:
        args.total_timesteps = 128
        args.eval_interval = 128
        args.eval_episodes = 2
    elif args.eval_interval is None:
        args.eval_interval = max(1, args.total_timesteps // 20)
    if min(args.total_timesteps, args.eval_interval, args.eval_episodes) < 1:
        parser.error("Training steps, evaluation interval, and episode count must be positive.")
    if not 0 <= args.seed < 2**32:
        parser.error("Seed must be between 0 and 2**32 - 1.")
    starts = (args.eval_seed_start, args.test_seed_start)
    if (min(starts) < 0 or max(starts) + args.eval_episodes > 2**32
            or abs(starts[0] - starts[1]) < args.eval_episodes):
        parser.error("Validation and test must use disjoint 32-bit seed ranges.")
    if args.output_dir is None:
        run_group = "smoke" if args.smoke else "full"
        args.output_dir = Path("runs") / run_group / BENCHMARK / VARIANT / str(args.seed)
    return args


def seed_everything(seed):
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def tensor(observations):
    # Integer grids keep their category codes until one-hot encoding.
    return torch.as_tensor(observations)


def episode_outcome(info, total_return, length, terminated, truncated):
    if "crashed" in info:
        if info["crashed"]:
            return "collision"
        if BENCHMARK == "highway_intersection":
            return "success" if info["rewards"]["arrived_reward"] else "timeout"
        return "success" if terminated or truncated else ""
    if BENCHMARK.startswith("minigrid_"):
        return "success" if total_return > 0 else ("timeout" if truncated else "failure")
    if BENCHMARK == "cartpole":
        return "success" if length >= 500 else "failure"
    if BENCHMARK == "acrobot":
        return "success" if terminated else "timeout"
    return ""


def evaluate(model, env, episodes, seed_start):
    model.eval()
    try:
        with torch.inference_mode():
            for seed in range(seed_start, seed_start + episodes):
                obs, _ = env.reset(seed=seed)
                returns = 0.0
                length = 0
                done = False
                while not done:
                    action = evaluation_action(model, tensor(obs[None]))
                    obs, reward, terminated, truncated, info = env.step(action)
                    returns += float(np.mean(reward))
                    length += 1
                    done = terminated or truncated
                outcome = episode_outcome(info, returns, length, terminated, truncated)
                yield seed, returns, length, outcome
    finally:
        model.train()


def evaluate_checkpoint(args, model, env):
    model.load_state_dict(torch.load(args.checkpoint, weights_only=True))
    rows = list(evaluate(model, env, args.eval_episodes, args.test_seed_start))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("eval_seed", "return", "length", "outcome"))
    writer.writerows(rows)


class Run:
    def __init__(self, args, model, settings):
        self.args = args
        self.directory = args.output_dir
        self.directory.mkdir(parents=True, exist_ok=False)
        config = {
            "benchmark": BENCHMARK,
            "environment": ENV_ID,
            "variant": VARIANT,
            "algorithm": ALGORITHM,
            "seed": args.seed,
            "total_timesteps": args.total_timesteps,
            "eval_interval": args.eval_interval,
            "eval_episodes": args.eval_episodes,
            "eval_seed_start": args.eval_seed_start,
            "test_seed_start": args.test_seed_start,
            "smoke": args.smoke,
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "settings": settings,
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "concurrent_seed_pairs": int(os.environ.get("GNNRL_CONCURRENT_PAIRS", "1")),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "gymnasium": gym.__version__,
            "environment_package": {ENV_PACKAGE: version(ENV_PACKAGE)},
        }
        self.write_json("config.json", config)
        self.elapsed = 0.0
        self.started = time.perf_counter()
        self.updates = 0
        self.best_return = -float("inf")
        self.best_step = 0

    def save_model(self, name, model):
        path = self.directory / f"{name}_model.pt"
        temporary = path.with_suffix(".tmp")
        torch.save(model.state_dict(), temporary)
        temporary.replace(path)

    def write_json(self, name, content):
        path = self.directory / name
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)

    def checkpoint(self, step, model, env):
        self.elapsed += time.perf_counter() - self.started
        path = self.directory / "evaluations.csv"
        rows = list(evaluate(model, env, self.args.eval_episodes, self.args.eval_seed_start))
        returns = [row[1] for row in rows]
        if not np.isfinite(returns).all():
            raise FloatingPointError("Evaluation returned a non-finite reward.")
        has_header = path.exists()
        with path.open("a", newline="") as file:
            writer = csv.writer(file)
            if not has_header:
                writer.writerow(("step", "eval_seed", "return", "length", "train_seconds"))
            for seed, episode_return, length, _ in rows:
                writer.writerow((step, seed, episode_return, length, f"{self.elapsed:.6f}"))
        mean_return = float(np.mean(returns))
        if mean_return > self.best_return:
            self.best_return = mean_return
            self.best_step = step
            self.save_model("best", model)
        print(f"{BENCHMARK}/{VARIANT} seed={self.args.seed} step={step} "
              f"validation={mean_return:.3f} train_seconds={self.elapsed:.1f}", flush=True)
        self.started = time.perf_counter()

    def finish(self, step, model, env):
        self.save_model("final", model)
        scores = {}
        with (self.directory / "test_evaluations.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(("checkpoint", "step", "eval_seed", "return", "length", "outcome"))
            for name, checkpoint_step in (("final", step), ("best", self.best_step)):
                if name == "best":
                    state = torch.load(self.directory / "best_model.pt", weights_only=True)
                    model.load_state_dict(state)
                rows = list(evaluate(model, env, self.args.eval_episodes, self.args.test_seed_start))
                scores[f"{name}_test_return"] = float(np.mean([row[1] for row in rows]))
                if rows[0][3]:
                    scores[f"{name}_test_success_rate"] = sum(row[3] == "success" for row in rows) / len(rows)
                    if BENCHMARK.startswith("highway_"):
                        scores[f"{name}_test_collision_rate"] = (
                            sum(row[3] == "collision" for row in rows) / len(rows)
                        )
                writer.writerows((name, checkpoint_step, *row) for row in rows)
        self.write_json("summary.json", {
            "status": "complete",
            "steps": step,
            "optimizer_updates": self.updates,
            "train_seconds": self.elapsed,
            "best_step": self.best_step,
            "best_validation_return": self.best_return,
            **scores,
        })
        print(f"Test return: final={scores['final_test_return']:.3f}, "
              f"selected={scores['best_test_return']:.3f} (step {self.best_step})", flush=True)


