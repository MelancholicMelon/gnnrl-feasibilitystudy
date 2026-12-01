"""Compare saved policies with a simple rule and an exact solution on fresh layouts."""

import csv
from statistics import mean, stdev

import numpy as np

from replay import load_script
from run_matrix import LAYOUT_SEEDS, SEEDS, VARIANTS

FILES = ("layout_summary.csv", "layout_episodes.csv", "layout_comparison.png")
RULES = {"routing": "Unvisited exit", "assignment": "Greedy assignment",
         "node_choice": "Best immediate payoff"}
LABELS = {"baseline": "Conventional", "gnn": "Graph network", "rule": "Fixed rule"}
COLORS = {"baseline": "#255c88", "gnn": "#a54b25", "rule": "#666b72"}


def oracle_return(env, family):
    if family == "routing":
        return 1 - env.step_cost * int(env.distances[env.start])
    if family == "node_choice":
        return env.exact_return()

    from scipy.optimize import linear_sum_assignment

    workers, jobs = linear_sum_assignment(env.payoffs, maximize=True)
    return float(env.payoffs[workers, jobs].sum(dtype=np.float64))


def rule_action(env, family, rng):
    if family == "node_choice":
        return max(map(int, env.available_actions()), key=lambda node: env.immediate(env.mask, node))
    if family == "assignment":
        jobs = env.available_actions()
        return int(jobs[np.argmax(env.payoffs[env.worker, jobs])])
    exits = env.exits[env.node]
    goal = np.flatnonzero(exits == env.goal)
    if goal.size:
        return int(goal[0])
    fresh = np.flatnonzero(~np.isin(exits, env.path))
    return int(rng.choice(fresh if fresh.size else range(len(exits))))


def evaluate(env, family, seeds, action):
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        optimum = oracle_return(env, family)
        total = 0.0
        steps = 0
        while True:
            obs, reward, terminated, truncated, _ = env.step(action(obs, env, rng))
            total += reward
            steps += 1
            if terminated or truncated:
                break
        gap = optimum - total
        if gap < -1e-7:
            raise ValueError("The policy exceeded the oracle return.")
        yield {
            "env_seed": seed, "return": total, "oracle_return": optimum, "gap": max(gap, 0),
            "optimal": int(np.isclose(total, optimum, rtol=0, atol=1e-7)), "steps": steps,
            "arrived": int(terminated) if family == "routing" else "",
        }


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot(path, groups, family):
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(7.0, 3.7), layout="constrained")
    for offset, (variant, label) in zip((-.22, 0, .22), LABELS.items(), strict=True):
        positions = np.arange(len(LAYOUT_SEEDS)) + offset
        means = []
        for x, layout in zip(positions, LAYOUT_SEEDS, strict=True):
            values = list(groups[layout, variant].values())
            means.append(mean(values))
            jitter = np.linspace(-.035, .035, len(values)) if len(values) > 1 else [0]
            ax.scatter(x + jitter, values, s=20, color=COLORS[variant], alpha=.7, zorder=3)
        ax.scatter(positions, means, s=82, marker="_", linewidths=2.5, color=COLORS[variant],
                   label=RULES[family] if variant == "rule" else label, zorder=4)
    ax.set_xticks(range(len(LAYOUT_SEEDS)), ("New layouts", "Shifted layouts"))
    ax.set_ylabel("Average return lost vs. exact solution")
    ax.set_ylim(bottom=0)
    ax.set_xlim(-.52, 1.52)
    ax.grid(axis="y", color="#dbe3e9", linewidth=.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.savefig(path, dpi=145)
    plt.close(fig)


def write_layout_report(name, spec, runs, output):
    import torch

    torch.set_num_threads(1)
    family = spec["family"]
    rows, summary, groups = [], [], {}
    for layout, start in LAYOUT_SEEDS.items():
        seeds = range(start, start + 50)
        for variant in (*VARIANTS, "rule"):
            script = load_script(name, "baseline" if variant == "rule" else variant)
            env = script.make_env(shifted=layout == "shifted")
            records = []
            try:
                if variant == "rule":
                    records.extend({"train_seed": "", **row} for row in evaluate(
                        env, family, seeds, lambda _obs, env, rng: rule_action(env, family, rng)))
                else:
                    for train_seed in SEEDS:
                        obs, _ = env.reset(seed=start)
                        policy = script.make_model(obs.shape, env.action_space.n)
                        checkpoint = runs / name / variant / str(train_seed) / "best_model.pt"
                        policy.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
                        policy.eval()
                        with torch.inference_mode():
                            records.extend({"train_seed": train_seed, **row} for row in evaluate(
                                env, family, seeds,
                                lambda obs, _env, _rng: script.evaluation_action(policy, script.tensor(obs[None]))))
            finally:
                env.close()
            rows.extend({"layout": layout, "variant": variant, **row} for row in records)
            seeds_used = {row["train_seed"] for row in records}
            gaps = {seed: mean(row["gap"] for row in records if row["train_seed"] == seed)
                    for seed in sorted(seeds_used)}
            groups[layout, variant] = gaps
            summary.append({
                "layout": layout, "variant": variant, "episodes": len(records),
                "mean_return": f"{mean(row['return'] for row in records):.6f}",
                "mean_oracle_return": f"{mean(row['oracle_return'] for row in records):.6f}",
                "mean_gap": f"{mean(gaps.values()):.6f}",
                "gap_seed_sd": f"{stdev(gaps.values()):.6f}" if len(gaps) > 1 else "",
                "optimal_rate": f"{mean(row['optimal'] for row in records):.6f}",
                "arrival_rate": f"{mean(row['arrived'] for row in records):.6f}" if family == "routing" else "",
            })
    write_csv(output / FILES[0], summary)
    write_csv(output / FILES[1], rows)
    plot(output / FILES[2], groups, family)
