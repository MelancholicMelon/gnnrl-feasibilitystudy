"""Validate matched training records and generate one report folder per benchmark."""

import argparse
from collections import defaultdict
import csv
import os
from pathlib import Path
import shlex
from urllib.parse import quote

import numpy as np

from run_matrix import LAYOUT_FAMILIES, ROOT, SEEDS, TEST_SEED_START, VARIANTS, benchmarks, load_complete


LABELS = {"baseline": "Conventional", "gnn": "GNN"}
COLORS = {"baseline": "#255c88", "gnn": "#a54b25"}
LINE_STYLES = {"baseline": "-", "gnn": "--"}
MARKERS = {"baseline": "o", "gnn": "D"}
ALGORITHMS = {
    "dqn": "DQN", "ppo": "PPO", "ippo": "Independent PPO with shared parameters",
}
INPUTS = {
    "classic": "The MLP reads a state vector. The GNN groups the same measurements by physical part and passes messages between connected parts.",
    "grid": "The CNN reads the symbolic grid as an array. The GNN treats the same cells as nodes and passes messages between neighboring cells.",
    "traffic": "The MLP flattens the observed vehicle table. The GNN represents those same vehicles as nodes and connects nearby vehicles.",
    "reacher": "The MLP reads a state vector. The GNN groups the same measurements into two joint nodes and a target node.",
    "spread": "The MLP reads each agent’s local observation vector. The GNN represents the observed agents and landmarks as nodes.",
    "routing": "Both models get the whole map, the destination, and the three exits. The MLP flattens the map. The GNN passes messages along the roads and scores each exit with the same head.",
    "assignment": "Both models get all 36 payoffs, the current worker, and the remaining jobs. The GNN sends messages along worker–job edges and shares the scoring head across jobs.",
    "node_choice": "Both models see the full adjacency table and node features, use the same action mask, and share a scoring head across candidates. The GNN uses the links for message passing.",
}
SUCCESS = {
    "cartpole": "lasting 500 steps",
    "acrobot": "swinging the tip up to the target height",
    "minigrid_empty": "reaching the goal",
    "minigrid_dynamic_obstacles": "reaching the goal without a collision",
    "minigrid_doorkey": "reaching the goal beyond the locked door",
    "highway_fast": "completing the episode without a collision",
    "highway_merge": "passing the merge ramp without a collision",
    "highway_intersection": "reaching the destination without a collision",
    "graph_routing": "reaching the destination within 12 moves",
}


def algorithm_label(name, spec):
    return "Double DQN" if name == "highway_intersection" or spec.get("double_dqn") else ALGORITHMS[spec["algorithm"]]


def read_traffic_reference(runs, name, spec):
    path = runs / "traffic_reference.csv"
    if spec["family"] != "traffic" or not path.is_file():
        return []
    with path.open(newline="") as file:
        rows = [row for row in csv.DictReader(file) if row["benchmark"] == name]
    start = spec.get("test_seed_start", TEST_SEED_START)
    if [int(row["eval_seed"]) for row in rows] != list(range(start, start + 20)):
        raise ValueError(f"Traffic reference for {name} uses different test seeds")
    return rows


def load_benchmark(runs, name, spec):
    results = {
        variant: [load_complete(runs / name / variant / str(seed), name, spec, variant, seed)
                  for seed in SEEDS]
        for variant in VARIANTS
    }
    if any(record is None for records in results.values() for record in records):
        return None
    for variant, records in results.items():
        if len({record[0]["script_sha256"] for record in records}) != 1:
            raise ValueError(f"{name}/{variant} mixes different training scripts")
    for baseline, graph in zip(results["baseline"], results["gnn"], strict=True):
        for field in ("settings", "environment_package", "gymnasium", "numpy", "torch"):
            if baseline[0][field] != graph[0][field]:
                raise ValueError(f"{name} has mismatched {field} within a pair")
    return results


def checkpoint_data(variant, records):
    checkpoints = []
    for config, _, rows in records:
        returns = defaultdict(list)
        elapsed = {}
        for row in rows:
            step = int(row["step"])
            returns[step].append(float(row["return"]))
            elapsed[step] = float(row["train_seconds"])
        for step in sorted(returns):
            checkpoints.append({
                "variant": variant,
                "seed": config["seed"],
                "step": step,
                "mean_episode_return": float(np.mean(returns[step])),
                "training_seconds": elapsed[step],
            })
    return checkpoints


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_learning_curves(steps, returns, environment, step_label, directory):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import EngFormatter

    figure, axis = plt.subplots(figsize=(8.5, 4.5), layout="constrained")
    for variant in VARIANTS:
        mean = returns[variant].mean(axis=0)
        spread = returns[variant].std(axis=0, ddof=1)
        axis.plot(steps, mean, color=COLORS[variant], linestyle=LINE_STYLES[variant],
                  linewidth=2.4, label=LABELS[variant])
        axis.fill_between(steps, mean - spread, mean + spread, color=COLORS[variant],
                          alpha=0.16, linewidth=0)
    axis.set(xlabel=step_label, ylabel="Mean evaluation episode return")
    axis.set_title(f"{environment} · learning curves", loc="left", fontweight="bold")
    axis.xaxis.set_major_formatter(EngFormatter(sep=""))
    axis.legend(title="Mean ± 1 SD across training seeds", frameon=False)
    baseline = returns["baseline"]
    if np.array_equal(baseline, returns["gnn"]) and np.ptp(baseline) == 0:
        axis.text(0.5, 0.64, f"Both models stayed at {baseline[0, 0]:g}",
                  transform=axis.transAxes, ha="center", color="#475569")
    style_axis(axis)
    figure.savefig(directory / "learning_curve.png", dpi=170)
    plt.close(figure)


def format_duration(seconds):
    if seconds >= 3600:
        return f"{seconds / 3600:.2f} h"
    if seconds >= 60:
        return f"{seconds / 60:.1f} min"
    return f"{seconds:.1f} s"


def style_axis(axis):
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#dbe3e9", linewidth=0.8)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#a4afba")


def plot_paired_seeds(scores, durations, environment, return_title, directory):
    import matplotlib.pyplot as plt

    max_time = max(max(values) for values in durations.values())
    unit, divisor = ("seconds", 1)
    if max_time >= 3600:
        unit, divisor = ("hours", 3600)
    elif max_time >= 60:
        unit, divisor = ("minutes", 60)

    figure, axes = plt.subplots(1, 2, figsize=(9.5, 3.7), layout="constrained")
    figure.suptitle(environment, x=0.02, ha="left", fontweight="bold")
    seeds = np.asarray(SEEDS)
    left, right = seeds - 0.12, seeds + 0.12
    panels = (
        (scores, return_title, "Mean episode return"),
        ({key: values / divisor for key, values in durations.items()},
         "Training wall time", f"Training time ({unit})"),
    )
    for axis, (values, title, ylabel) in zip(axes, panels, strict=True):
        axis.plot([left, right], [values["baseline"], values["gnn"]],
                  color="#a4afba", linewidth=1.4, zorder=2)
        for variant, positions in zip(VARIANTS, (left, right), strict=True):
            axis.scatter(positions, values[variant], s=35, color=COLORS[variant], marker=MARKERS[variant],
                         label=LABELS[variant], zorder=3)
        axis.set(xlabel="Training seed", ylabel=ylabel, xticks=seeds, xlim=(-0.47, len(seeds) - 0.53))
        axis.set_title(title, loc="left", fontweight="bold")
        style_axis(axis)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside upper right",
                  ncols=2, frameon=False)
    figure.savefig(directory / "paired_seeds.png", dpi=170)
    plt.close(figure)


def write_comparison_guide(directory, name, spec, summaries, step_label, runs, held_out):
    code = quote(os.path.relpath(ROOT / "benchmarks" / name, directory))
    columns = ["Model", "Parameters"]
    show_success = held_out and summaries[0]["selected_test_success_rate"] != ""
    show_collision = held_out and summaries[0]["selected_test_collision_rate"] != ""
    if held_out:
        columns += ["Selected policy · test return", "Final policy · test return"]
        if show_success:
            columns.append("Selected policy · test success")
        if show_collision:
            columns.append("Selected policy · test collisions")
    else:
        columns.append("Final evaluation return")
    columns.append("Mean training time")
    rows = []
    for row in summaries:
        cells = [LABELS[row["variant"]], f"{row['parameters']:,}"]
        if held_out:
            cells += [f"{float(row[prefix + '_mean']):.3g} ± {float(row[prefix + '_seed_sd']):.3g}"
                      for prefix in ("selected_test_return", "final_test_return")]
            if show_success:
                cells.append(f"{float(row['selected_test_success_rate']):.0%}")
            if show_collision:
                cells.append(f"{float(row['selected_test_collision_rate']):.0%}")
        else:
            cells.append(f"{float(row['final_return_mean']):.3g} ± {float(row['final_return_seed_sd']):.3g}")
        cells.append(format_duration(float(row["mean_training_seconds"])))
        rows.append("| " + " | ".join(cells) + " |")
    left_panel = (
        "The left panel scores each model’s validation-selected checkpoint on fresh test seeds. "
        "The table also shows the last checkpoint on those same test seeds."
        if held_out else "The left panel shows mean episode return at the final checkpoint."
    )
    return_note = "Return values in the table are the mean ± one sample standard deviation across training seeds."
    if show_success:
        return_note += f" Test success means {SUCCESS[name]}."
    reference_note = []
    reference = read_traffic_reference(runs, name, spec) if held_out else []
    if reference:
        mean = np.mean([float(row["return"]) for row in reference])
        success = sum(row["outcome"] == "success" for row in reference) / len(reference)
        collisions = sum(row["outcome"] == "collision" for row in reference) / len(reference)
        data_link = quote(os.path.relpath(runs / "traffic_reference.csv", directory))
        reference_note = [
            f"A fixed policy that chooses IDLE every step averaged {mean:.3g} return, "
            f"with {success:.0%} success and {collisions:.0%} collisions on the same test seeds. "
            f"[Fixed-action episode data]({data_link})",
            "",
        ]
    inputs = INPUTS[spec["family"]]
    if name == "highway_intersection":
        inputs = ("The conventional model uses attention from the controlled vehicle to the observed "
                  "vehicle table. The GNN passes messages along edges between nearby vehicles. Both "
                  "receive the same kinematics and relative-motion features.")
    guide = [
        f"# {spec['env']}",
        "",
        f"{algorithm_label(name, spec)} · {len(SEEDS)} matched training seeds per model · "
        f"{spec['steps']:,} {step_label.lower()} per run.",
        "",
        inputs,
        "",
        "| " + " | ".join(columns) + " |",
        "|---|" + "---:|" * (len(columns) - 1),
        *rows,
        "",
        return_note,
        "",
        *reference_note,
        "## How the models learn",
        "",
        "![Learning curves for both models](learning_curve.png)",
        "",
        "Each point first averages the validation episodes within each training seed, "
        "then averages across training seeds. The shading shows one sample standard deviation across seeds.",
        "",
        "## What changes across seeds",
        "",
        "![Paired final returns and training times for each seed](paired_seeds.png)",
        "",
        "Each line connects the two models trained with the same seed. " + left_panel + " "
        "The right panel shows the full training wall time, excluding evaluation.",
        "",
        "## Run the pair",
        "",
        "Install from `requirements.txt` first. With the virtual environment active, run these commands from the repo root.",
        "",
        "~~~bash",
        "mkdir -p runs/quickstart",
        f"run_dir=$(mktemp -d runs/quickstart/{name}-XXXXXX)",
        f'python benchmarks/{name}/baseline.py --smoke --output-dir "$run_dir/baseline"',
        f'python benchmarks/{name}/gnn.py --smoke --output-dir "$run_dir/gnn"',
        "~~~",
        "",
    ]
    if held_out:
        best = runs / name / "baseline" / "0" / "best_model.pt"
        checkpoint = shlex.quote(os.path.relpath(best.resolve(), ROOT))
        graph = runs / name / "gnn" / "0" / "best_model.pt"
        conventional_link = quote(os.path.relpath(best, directory))
        graph_link = quote(os.path.relpath(graph, directory))
        test_options = f" --test-seed-start {spec['test_seed_start']}" if "test_seed_start" in spec else ""
        guide += [
            "To evaluate the saved conventional policy for seed 0:",
            "",
            "~~~bash",
            f"python benchmarks/{name}/baseline.py --checkpoint {checkpoint}{test_options}",
            "~~~",
            "",
            f"[Saved conventional policy, seed 0]({conventional_link}) · "
            f"[Saved GNN policy, seed 0]({graph_link}) · [Held-out data by seed](heldout.csv)",
            "",
        ]
    if (directory / "layout_summary.csv").is_file():
        guide += [
            "## New and shifted layouts",
            "",
            "The selected checkpoints play 50 episodes from each layout distribution. "
            "The plot shows return lost against an exact solution, with one dot per training seed for the learned policies.",
            "",
            "![Return lost on new and shifted layouts](layout_comparison.png)",
            "",
            "[Layout summary](layout_summary.csv) · [Episode data](layout_episodes.csv)",
            "",
        ]
    guide += [
        f"[Comparison index](../README.md) · "
        f"[Conventional script]({code}/baseline.py) · [GNN script]({code}/gnn.py) · "
        "[Checkpoint data](checkpoints.csv) · [Model summary](summary.csv)",
    ]
    (directory / "README.md").write_text("\n".join(guide) + "\n")


def render(results, name, spec, output, runs):
    directory = output / name
    directory.mkdir(exist_ok=True)
    checkpoints, summaries, returns, durations, heldout = [], [], {}, {}, []
    has_tests = ["best_test_return" in summary for records in results.values() for _, summary, _ in records]
    held_out = all(has_tests)
    if any(has_tests) and not held_out:
        raise ValueError(f"{name} has inconsistent held-out results across runs")
    paired_returns = {}
    for variant, records in results.items():
        data = checkpoint_data(variant, records)
        checkpoints.extend(data)
        steps = sorted({row["step"] for row in data})
        means = [row["mean_episode_return"] for row in data]
        returns[variant] = np.array(means).reshape(len(records), len(steps))
        durations[variant] = np.array([summary["train_seconds"] for _, summary, _ in records])
        if not np.isfinite(returns[variant]).all() or not np.isfinite(durations[variant]).all():
            raise ValueError(f"Non-finite return or training time in {name}/{variant}")
        final_returns = returns[variant][:, -1]
        paired_returns[variant] = final_returns
        summaries.append({
            "benchmark": name, "environment": spec["env"], "algorithm": spec["algorithm"],
            "variant": variant, "seeds": len(records), "parameters": records[0][0]["parameters"],
            "final_return_mean": f"{final_returns.mean():.6f}",
            "final_return_seed_sd": f"{final_returns.std(ddof=1):.6f}",
            "mean_training_seconds": f"{durations[variant].mean():.3f}",
            "selected_test_return_mean": "", "selected_test_return_seed_sd": "",
            "final_test_return_mean": "", "final_test_return_seed_sd": "",
            "selected_test_success_rate": "", "selected_test_collision_rate": "",
        })
        if held_out:
            for role, label in (("best", "selected"), ("final", "final")):
                scores = np.array([summary[f"{role}_test_return"] for _, summary, _ in records])
                summaries[-1][f"{label}_test_return_mean"] = f"{scores.mean():.6f}"
                summaries[-1][f"{label}_test_return_seed_sd"] = f"{scores.std(ddof=1):.6f}"
                if role == "best":
                    paired_returns[variant] = scores
                    for metric in ("success_rate", "collision_rate"):
                        key = f"best_test_{metric}"
                        if key in records[0][1]:
                            values = [summary[key] for _, summary, _ in records]
                            summaries[-1][f"selected_test_{metric}"] = f"{np.mean(values):.6f}"
                for (config, summary, _), score in zip(records, scores, strict=True):
                    heldout.append({
                        "variant": variant, "seed": config["seed"], "checkpoint": label,
                        "step": summary["best_step"] if role == "best" else summary["steps"],
                        "mean_episode_return": score,
                        "success_rate": summary.get(f"{role}_test_success_rate", ""),
                        "collision_rate": summary.get(f"{role}_test_collision_rate", ""),
                    })

    step_label = "Joint environment steps" if name == "simple_spread" else "Environment steps"
    plot_learning_curves(steps, returns, spec["env"], step_label, directory)
    return_title = "Selected policy · held-out return" if held_out else "Final evaluation return"
    plot_paired_seeds(paired_returns, durations, spec["env"], return_title, directory)
    write_csv(directory / "checkpoints.csv", checkpoints)
    write_csv(directory / "summary.csv", summaries)
    if held_out:
        write_csv(directory / "heldout.csv", heldout)
        if spec["family"] in LAYOUT_FAMILIES:
            from layout_eval import write_layout_report

            write_layout_report(name, spec, runs, directory)
    write_comparison_guide(directory, name, spec, summaries, step_label, runs, held_out)
    return summaries


def write_index(output, completed, specs, summaries):
    scores = {(row["benchmark"], row["variant"]): row["selected_test_return_mean"] for row in summaries}
    show_scores = any(scores.values())
    headings = "| Benchmark | Algorithm | Steps per run |"
    alignment = "|---|---|---:|"
    if show_scores:
        headings += " Conventional test return | GNN test return |"
        alignment += "---:|---:|"
    lines = [
        "# RL and GNN benchmark comparisons",
        "",
        "Open a benchmark folder for its learning curves, paired-seed plots, and reusable data.",
        "",
        headings,
        alignment,
    ]
    for name in completed:
        spec = specs[name]
        row = f"| [{spec['env']}]({name}/README.md) | {algorithm_label(name, spec)} | {spec['steps']:,} |"
        if show_scores:
            for variant in VARIANTS:
                value = scores[name, variant]
                row += f" {float(value):.3g} |" if value else " — |"
        lines.append(row)
    if show_scores:
        lines.extend(("", "Test returns are for validation-selected policies. Compare the two columns within each task."))
    lines.extend(("", "[Summary CSV for all completed comparisons](summary.csv)"))
    (output / "README.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs" / "full")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "report")
    parser.add_argument("--allow-partial", action="store_true", help="Plot only fully completed benchmarks.")
    args = parser.parse_args()
    specs = benchmarks()
    all_results = {name: load_benchmark(args.runs, name, spec) for name, spec in specs.items()}
    missing = [name for name, results in all_results.items() if results is None]
    if missing and not args.allow_partial:
        parser.exit(1, "Incomplete benchmarks: " + ", ".join(missing) + "\n")
    if len(missing) == len(all_results):
        parser.exit(1, "No benchmark has all ten completed runs.\n")

    args.output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(args.output / ".matplotlib"))
    os.environ.setdefault("MPLBACKEND", "Agg")
    completed = [name for name in specs if all_results[name] is not None]
    summaries = []
    for name in completed:
        summaries.extend(render(all_results[name], name, specs[name], args.output, args.runs))
    write_csv(args.output / "summary.csv", summaries)
    write_index(args.output, completed, specs, summaries)
    print(f"Rendered {len(completed)} benchmark comparison folders in {args.output}")
    if missing:
        print("Still incomplete: " + ", ".join(missing))


if __name__ == "__main__":
    main()
