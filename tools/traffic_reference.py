"""Score a fixed IDLE action on the traffic benchmarks' held-out seeds."""

import argparse
import csv
from pathlib import Path

import gymnasium as gym
import highway_env  # Registers the traffic environments.

from run_matrix import ROOT, TEST_SEED_START, benchmarks


def idle_episode(env, seed):
    env.reset(seed=seed)
    idle = env.unwrapped.action_type.actions_indexes["IDLE"]
    episode_return = 0.0
    length = 0
    while True:
        _, reward, terminated, truncated, info = env.step(idle)
        episode_return += reward
        length += 1
        if terminated or truncated:
            return episode_return, length, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "full" / "traffic_reference.csv")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    with temporary.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("benchmark", "eval_seed", "action", "return", "length", "outcome"))
        for name, spec in benchmarks().items():
            if spec["family"] != "traffic":
                continue
            env = gym.make(spec["env"])
            try:
                start = spec.get("test_seed_start", TEST_SEED_START)
                for seed in range(start, start + 20):
                    score, length, info = idle_episode(env, seed)
                    outcome = "collision" if info["crashed"] else "success"
                    if name == "highway_intersection" and outcome == "success":
                        outcome = "success" if info["rewards"]["arrived_reward"] else "timeout"
                    writer.writerow((name, seed, "IDLE", score, length, outcome))
            finally:
                env.close()
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
