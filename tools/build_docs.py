"""Build the GitHub Pages files from the saved benchmark comparisons."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from html import escape
import json
from pathlib import Path
import shutil
import subprocess
import sys

from layout_eval import FILES as LAYOUT_FILES, RULES
from lesson_data import write_lesson
from report import algorithm_label, format_duration
from run_matrix import LAYOUT_FAMILIES, LAYOUT_SEEDS, ROOT, TEST_SEED_START, VARIANTS, benchmarks


REPOSITORY = "https://github.com/MelancholicMelon/gnnrl-feasibilitystudy"
TOPICS = {
    "cartpole": ("CartPole", "Balance a pole by moving a cart along a track.",
                 "The first pushes go in opposite directions. Both poles stay up for 500 steps."),
    "acrobot": ("Acrobot", "Swing two linked arms until the tip reaches the line.",
                "Only the second joint has a motor. Watch the arm swing back and forth below the line to build up speed."),
    "minigrid_empty": ("MiniGrid Empty", "Find the green goal in an empty room.",
                      "Both agents take the same 11 actions here. The red triangle turns in place before it moves in the new direction."),
    "minigrid_dynamic_obstacles": ("MiniGrid Dynamic Obstacles", "Reach the goal while the blue obstacles move.",
                                  "The blue balls can move even when the red triangle only turns in place. Watch the space directly ahead of it."),
    "minigrid_doorkey": ("MiniGrid DoorKey", "Pick up a key, open the door, and reach the goal.",
                        "The agents approach the key from different sides. When the key disappears, they have it. Watch for the gap in the wall when they open the door."),
    "highway_fast": ("Highway Fast", "Keep moving on a multilane road without hitting another car.",
                    "Follow the car with the white ring. A single action can take several frames in the GIF."),
    "highway_merge": ("Highway Merge", "Pass the ramp while other cars merge into traffic.",
                     "Follow the ring as the car approaches the ramp. Both policies choose Slower twice. The graph policy chooses it a third time."),
    "highway_intersection": ("Highway Intersection", "Cross an intersection with traffic from other directions.",
                            "The conventional policy waits at first. The graph policy speeds up right away. The ring marks the car each policy controls."),
    "reacher": ("Reacher", "Move a two-joint arm toward the target.",
                "Watch the gap between the tip of the arm and the orange target. The shoulder and elbow each get their own torque."),
    "simple_spread": ("Simple Spread", "Send three agents to cover three landmarks.",
                      "The colored dots are agents. The pale rings are the spots they're trying to cover. Watch who heads for the same ring."),
    "graph_routing": ("Graph Routing", "Reach a destination on a new ten-node road map.",
                      "Follow the blue trail. The gold node is the destination, and the numbered rust dots are the exits you can take next."),
    "job_assignment": ("Job Assignment", "Assign six workers to six jobs for the highest total payoff.",
                       "Each row is a worker and each column is a job. A large payoff now can use up a job another worker needs later."),
}
TRACE_TIPS = {
    "cartpole": "Click Pole on the graph. Node embedding shows the pole's own features. Neighbor mean shows the values it gets from the cart.",
    "acrobot": "Select First link and open Neighbor mean. The passive joint has no motor, but its measurements still help the network pick a torque for the second joint.",
    "minigrid_empty": "Use the orange outline to find the agent's cell. Compare Convolution 1 on the left with Update 1 on the graph. Try the same cell on both sides.",
    "minigrid_dynamic_obstacles": "Pick a square one of the blue balls crosses. Leave that square selected and step forward to see how its activations change.",
    "minigrid_doorkey": "Watch for Pickup in the action readout. Step once to see the key disappear, then pick its old cell and check how the Observation row changed.",
    "highway_fast": "Select E to inspect the controlled car. Open Neighbor mean to see the average of the embeddings from the cars linked to it.",
    "highway_merge": "Watch the lines around E as the cars approach the ramp. Open Q-values on both sides to see when slowing down moves to the top of the list.",
    "highway_intersection": "Open Attention weights on the left and switch between the two heads. Then step forward and watch the links change on the right.",
    "reacher": "Click Actor mean to see the two torques the policy asks for. Then select Target on the graph and inspect Node features to see what the target node knows.",
    "simple_spread": "Switch agents without moving the decision slider. Open Observation to see what changes, or Edge messages to see what one node sends to another.",
    "graph_routing": "Select the goal node, then a node a few roads away. Step through Incoming 1, 2, and 3 to see what each round reads from its neighbors. Open Q-values to compare the three exits.",
    "job_assignment": "Select a worker to see a message it sends to an open job. Then select a job to see what it gets from the current worker and the workers still in line.",
}
RESULT_FILES = ("summary.csv", "checkpoints.csv", "heldout.csv", "learning_curve.png", "paired_seeds.png")


def code_block(command):
    return f'<div class="code"><pre><code>{escape(command)}</code></pre><button type="button" data-copy>Copy</button></div>'


def shell_page(title, body, prefix="", *, network=False, lesson=False, home=None):
    archive = f"{home}/tree/HEAD/benchmarks" if home else f"{prefix}benchmarks/index.html"
    home = home or f"{prefix}index.html"
    interactive = "network" if network else "lesson" if lesson else ""
    extra = (f'  <link rel="stylesheet" href="{prefix}{interactive}.css">\n'
             f'  <script defer src="{prefix}{interactive}.js"></script>\n') if interactive else ""
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{escape(title)}</title>
  <meta name="description" content="An animated comparison of reinforcement learning policies, with replays and results from twelve benchmarks.">
  <link rel="stylesheet" href="{prefix}site.css">
  <script defer src="{prefix}site.js"></script>
{extra}</head>
<body>
  <a class="skip" href="#content">Skip to content</a>
  <header class="site-header"><nav class="wrap" aria-label="Main navigation">
    <a class="wordmark" href="{home}">RL and graph networks</a>
    <div><a href="{archive}">Benchmarks</a><a href="{REPOSITORY}">GitHub</a></div>
  </nav></header>
  <main id="content" class="wrap">
{body}
  </main>
  <footer class="wrap site-footer"><a href="{home}#quick-start">Quick start</a>
    <a href="{REPOSITORY}/blob/HEAD/docs/implementation.md">Implementation guide</a></footer>
</body>
</html>
"""


def benchmark_archive(specs):
    cards = []
    order = sorted(specs, key=lambda name: specs[name]["family"] not in LAYOUT_FAMILIES)
    for name in order:
        spec = specs[name]
        title, task, _ = TOPICS[name]
        path = name
        method = algorithm_label(name, spec)
        cards.append(f"""    <a class="card" href="{path}/index.html">
      <img src="{path}/replay.png" width="752" height="326" alt="" loading="lazy">
      <div class="card-copy"><h3>{escape(title)}</h3><p>{escape(task)}</p><small>{escape(method)}</small></div>
    </a>""")
    body = f"""    <a class="back" href="../index.html#watch">← Watch the comparison</a>
    <section id="benchmarks" class="detail-head">
      <h1>Benchmark archive</h1>
      <p>Find the full episodes, decision traces, and results from all twelve comparisons.</p>
      <div class="gallery">
{chr(10).join(cards)}
      </div>
    </section>"""
    return shell_page("Benchmark archive · Standard RL vs. Graph RL", body, "../")


def homepage():
    quick_start = code_block(
        "python3.13 -m venv .venv\n"
        "source .venv/bin/activate\n"
        "python -m pip install -r requirements.txt\n"
        "python tools/replay.py cartpole"
    )
    train = code_block(
        "python tools/run_matrix.py --only cartpole --jobs 2 --output runs/cartpole-study\n"
        "python tools/report.py --runs runs/cartpole-study --output runs/cartpole-report --allow-partial"
    )
    body = f"""    <section id="watch" class="lesson">
      <header class="lesson-intro">
        <h1>How does a network find its way?</h1>
        <p>Give two trained agents the same map. Follow one decision from the roads each agent sees to the turn it takes.</p>
      </header>
      <div id="lesson-player" class="lesson-player">
        <div class="lesson-board" id="lesson-board">
          <canvas id="lesson-canvas" width="1120" height="400" aria-label="The starting map and goal" role="img"></canvas>
          <img class="lesson-poster" src="benchmarks/graph_routing/shifted/replay.png" width="752" height="326" alt="Side-by-side replay of both policies starting on the same road map">
        </div>
        <div class="lesson-caption" aria-live="polite">
          <h2 id="lesson-title">Same map, same goal</h2>
          <p id="lesson-description">Both agents start at the same node and get the same three exits.</p>
        </div>
        <div class="lesson-controls">
          <button class="lesson-play" id="lesson-play" type="button" disabled>Play</button>
          <button id="lesson-back" type="button" disabled>Back</button>
          <button id="lesson-next" type="button" disabled>Next</button>
          <output class="lesson-count" id="lesson-count"></output>
          <progress id="lesson-progress" aria-label="Lesson progress" max="1" value="0"></progress>
          <a class="lesson-source" id="lesson-source" href="benchmarks/graph_routing/index.html">Routing benchmark</a>
        </div>
      </div>
      <noscript><p><a href="benchmarks/graph_routing/shifted/replay.gif">Watch the recorded routing replay</a></p></noscript>
    </section>
    <section id="benchmarks" class="reading">
      <h2>Follow the runs yourself</h2>
      <p>The full viewers let you pause at a move and inspect its activations. The archive has the training curves and results across seeds.</p>
      <ul class="lesson-links">
        <li><a href="benchmarks/graph_routing/shifted/network.html">Step through Graph Routing</a></li>
        <li><a href="benchmarks/job_assignment/shifted/network.html">Step through Job Assignment</a></li>
        <li><a href="benchmarks/index.html">Browse all twelve benchmarks</a></li>
      </ul>
    </section>
    <section id="quick-start" class="reading">
      <h2>Watch a replay in Pygame</h2>
      <p>The repo includes the trained weights. Run these commands from the repo root on Linux x86-64 with Python 3.13.</p>
      {quick_start}
      <p>Press Space to pause, R to start over, or Esc to quit. Add <code>--gif runs/cartpole.gif</code> to save a copy without opening a window.</p>
    </section>
    <section class="reading">
      <h2>Train the CartPole pair</h2>
      <p>With the virtual environment active, run both models on seeds 0 through 4. On the machine used for the study, the MLP took about 10 seconds per seed and the graph network took about 16, plus evaluation.</p>
      {train}
      <p>Open <code>runs/cartpole-report/cartpole/README.md</code> to find the learning curves and the results for each seed.</p>
    </section>"""
    return shell_page("Standard RL vs. Graph RL", body, lesson=True)


def shifted_results(name, spec, destination):
    family = spec["family"]
    if family not in LAYOUT_FAMILIES:
        return ""
    changed = ("Two clusters share a single bridge. The number of nodes and exits stays the same."
               if family == "routing" else
               "Two jobs have high payoffs for every worker. Workers differ in what they can earn from the other jobs.")
    labels = {"baseline": "Conventional", "gnn": "Graph network", "rule": RULES[family]}
    with (destination / "layout_summary.csv").open(newline="") as file:
        entries = list(csv.DictReader(file))
    rows = []
    for row in entries:
        layout = "Shifted" if row["layout"] == "shifted" else "New"
        arrived = f"<td>{float(row['arrival_rate']):.1%}</td>" if family == "routing" else ""
        rows.append(f'<tr><th scope="row">{escape(labels[row["variant"]])}</th><td>{layout}</td>'
                    f'<td>{float(row["mean_return"]):.3f}</td><td>{float(row["mean_gap"]):.3f}</td>'
                    f'<td>{float(row["optimal_rate"]):.1%}</td>{arrived}</tr>')
    arrivals = '<th scope="col">Arrived</th>' if family == "routing" else ""
    seed = LAYOUT_SEEDS["shifted"]
    if family == "routing":
        reference = "The fixed rule takes the goal exit when it is adjacent. Otherwise it prefers an unvisited exit."
    else:
        reference = "The fixed rule gives the current worker whichever open job pays them the most."
    return f"""
    <section>
      <h2>When the layout changes</h2>
      <p>{changed} {reference}</p>
      <div class="detail-grid">
        <figure class="player">
          <img id="shifted-replay" src="shifted/replay.png" width="752" height="326" alt="Two policies on the same shifted layout" loading="lazy">
          <figcaption><button type="button" data-replay="shifted-replay" data-gif="shifted/replay.gif" data-poster="shifted/replay.png" aria-pressed="false">Play GIF</button>
          <a href="shifted/network.html">Inspect decisions on this layout</a></figcaption>
        </figure>
        <div>
          <p>The replay uses shifted seed {seed} and the same saved policies as above.</p>
          {code_block(f"python tools/replay.py {name} --shifted")}
        </div>
      </div>
      <p>Each of the five selected checkpoints plays 50 fresh episodes per distribution. The fixed rule plays those same 50 episodes once. The gap is the return left on the table compared with the exact solution for that episode.</p>
      <div class="table-scroll"><table>
        <thead><tr><th scope="col">Policy</th><th scope="col">Layout</th><th scope="col">Mean return</th><th scope="col">Mean gap</th><th scope="col">Optimal episodes</th>{arrivals}</tr></thead>
        <tbody>{chr(10).join(rows)}</tbody>
      </table></div>
      <div class="figures"><figure><a href="layout_comparison.png"><img src="layout_comparison.png" alt="Return lost against an exact solution on new and shifted layouts" loading="lazy"></a><figcaption>Dots show results by training seed. The fixed rule has one result per layout group. A smaller gap is better.</figcaption></figure></div>
      <ul class="download-list"><li><a href="layout_summary.csv">Layout summary CSV</a></li><li><a href="layout_episodes.csv">Episode CSV</a></li></ul>
    </section>"""


def benchmark_page(name, spec, destination):
    title, task, watch = TOPICS[name]
    method = algorithm_label(name, spec)
    seed = spec.get("test_seed_start", TEST_SEED_START)
    with (destination / "summary.csv").open(newline="") as file:
        results = list(csv.DictReader(file))
    rows = []
    for row in results:
        label = "Conventional" if row["variant"] == "baseline" else "Graph neural network"
        mean = float(row["selected_test_return_mean"])
        spread = float(row["selected_test_return_seed_sd"])
        elapsed = format_duration(float(row["mean_training_seconds"]))
        rows.append(f'<tr><th scope="row">{label}</th><td>{mean:.3g} ± {spread:.3g}</td>'
                    f'<td>{int(row["parameters"]):,}</td><td>{elapsed}</td></tr>')
    replay = code_block(f"python tools/replay.py {name}")
    gif = code_block(f"python tools/replay.py {name} --gif runs/{name}.gif")
    train = code_block(
        f"python tools/run_matrix.py --only {name} --jobs 2 --output runs/{name}-study"
    )
    recorded = (destination / "replay.txt").read_text().strip()
    unit = "joint environment steps" if name == "simple_spread" else "environment steps"
    body = f"""    <a class="back" href="../index.html#benchmarks">← All benchmarks</a>
    <section class="detail-head">
      <h1>{escape(title)}</h1>
      <p>{escape(task)}</p>
      <p class="metadata"><code>{escape(spec["env"])}</code> · {escape(method)} · {spec["steps"]:,} {unit} per run</p>
    </section>
    <div class="detail-grid">
      <section>
        <h2>Replay</h2>
        <figure class="player">
          <img id="replay-image" src="replay.png" width="752" height="326" alt="Side-by-side replay of the two {escape(title)} policies on environment seed {seed}">
          <figcaption><button type="button" data-replay="replay-image" data-gif="replay.gif" data-poster="replay.png" aria-pressed="false">Play GIF</button>
          <a href="replay.gif">Open GIF</a></figcaption>
        </figure>
        <p>{escape(watch)}</p>
        <p>Both policies start from environment seed {seed}. The weights come from training seed 0.</p>
        <p><a href="network.html">Step through the two networks</a></p>
        <pre class="output" aria-label="Recorded replay output"><code>{escape(recorded)}</code></pre>
      </section>
      <section class="details">
        <h2>Run it yourself</h2>
        <p>From the repo root, activate the <a href="../../index.html#quick-start">Python environment</a> and open the pair in Pygame.</p>
        {replay}
        <p>To save a GIF and a still image without opening a window, use <code>--gif</code>.</p>
        {gif}
        <p>To train both models from scratch, run the five-seed comparison.</p>
        {train}
        <ul class="download-list">
          <li><a href="{REPOSITORY}/tree/HEAD/benchmarks/{name}">Training scripts</a></li>
          <li><a href="baseline.pt" download>Conventional weights</a></li>
          <li><a href="gnn.pt" download>GNN weights</a></li>
        </ul>
      </section>
    </div>
    <section>
      <h2>Results across five training seeds</h2>
      <div class="table-scroll"><table>
        <thead><tr><th scope="col">Model</th><th scope="col">Test return (mean ± SD)</th><th scope="col">Parameters</th><th scope="col">Training time per seed</th></tr></thead>
        <tbody>{chr(10).join(rows)}</tbody>
      </table></div>
      <p>For each seed, the checkpoint with the highest mean validation return gets 20 fresh test episodes. The table averages those episodes within each seed, then reports the mean and standard deviation of the five seed scores. Training time excludes validation and testing.</p>
      <div class="figures">
        <figure><a href="learning_curve.png"><img src="learning_curve.png" alt="Validation learning curves for both models" loading="lazy"></a><figcaption>Validation return as training progresses</figcaption></figure>
        <figure><a href="paired_seeds.png"><img src="paired_seeds.png" alt="Paired held-out return and elapsed training time for each seed" loading="lazy"></a><figcaption>Held-out return and training time by seed</figcaption></figure>
      </div>
      <ul class="download-list"><li><a href="summary.csv">Summary CSV</a></li><li><a href="checkpoints.csv">Validation CSV</a></li><li><a href="heldout.csv">Held-out CSV</a></li></ul>
    </section>{shifted_results(name, spec, destination)}"""
    return shell_page(f"{title} · Standard RL vs. Graph RL", body, "../../")


def network_page(name, prefix="../../", back="index.html", back_label=None, home=None, *, shifted=False):
    title, _, _ = TOPICS[name]
    title = escape(title)
    back_label = escape(back_label or f"{TOPICS[name][0]} benchmark")
    flag = " --shifted" if shifted else ""
    output = f"runs/{name}{'-shifted' if shifted else ''}-trace"
    example = code_block(f"python tools/network_trace.py {name}{flag} --output {output}\n"
                         f"python3 -m http.server 8001 --directory {output}")
    body = f"""    <a class="back" href="{escape(back, quote=True)}">← {back_label}</a>
    <section class="detail-head network-heading">
      <h1>Inside {title}</h1>
      <p>Each frame shows the state just before the move. The reward beside it comes from taking that move.</p>
      <p id="trace-source" class="metadata"></p>
    </section>
    <p id="trace-status" role="status">Loading the episode…</p>
    <noscript><p>Enable JavaScript to browse the trace, or download the recorded data below.</p></noscript>
    <div id="trace" hidden>
      <div class="trace-controls">
        <label class="trace-range" for="trace-step"><output id="trace-count" for="trace-step">Decision 1</output>
          <input id="trace-step" type="range" min="1" max="1" value="1">
        </label>
        <div class="trace-buttons">
          <button id="trace-prev" type="button">Previous</button>
          <button id="trace-next" type="button">Next</button>
          <button id="trace-play" type="button">Play</button>
        </div>
        <label id="trace-agent-control" hidden>View agent <select id="trace-agent"></select></label>
      </div>
      <p class="trace-guide">{escape(TRACE_TIPS[name])}</p>
      <div class="trace-comparison" id="trace-comparison"></div>
      <p class="trace-note">The agents start from the same state. Once they take different actions, they may see different things. Each layer keeps its own color scale, so check the numbers when comparing across layers.</p>
    </div>
    <section class="reading trace-download">
      <h2>Record your own trace</h2>
      <p>With the virtual environment active, run these from the repo root and open <a href="http://localhost:8001/network.html">localhost:8001/network.html</a>. Add <code>--env-seed</code> to the first command to try a different start.</p>
      {example}
      <p><a href="network.json" download>Download the trace data</a> · <a href="{REPOSITORY}/blob/HEAD/tools/network_trace.py">Recorder source</a></p>
    </section>"""
    return shell_page(f"Inside {TOPICS[name][0]} · Standard RL vs. Graph RL", body,
                      prefix, network=True, home=home)


def export_episode(name, runs, target, *, shifted=False):
    target.mkdir(parents=True, exist_ok=True)
    flags = ["--shifted"] if shifted else []
    replay = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "replay.py"), name,
         "--runs", str(runs), "--gif", str(target / "replay.gif"), *flags],
        check=True, text=True, stdout=subprocess.PIPE,
    )
    (target / "replay.txt").write_text(replay.stdout)
    subprocess.run(
        [sys.executable, str(ROOT / "tools" / "network_trace.py"), name,
         "--runs", str(runs), "--output", str(target), "--assets-only", *flags], check=True,
    )


def export_benchmark(name, args):
    target = args.output / "benchmarks" / name
    target.mkdir(parents=True, exist_ok=True)
    spec = args.specs[name]
    has_shift = spec["family"] in LAYOUT_FAMILIES
    if not args.html_only:
        for file in (*RESULT_FILES, *(LAYOUT_FILES if has_shift else ())):
            shutil.copyfile(args.report / name / file, target / file)
        for variant in VARIANTS:
            source = ROOT / "benchmarks" / name / f"{variant}.py"
            run = args.runs / name / variant / "0"
            config = json.loads((run / "config.json").read_text())
            if hashlib.sha256(source.read_bytes()).hexdigest() != config["script_sha256"]:
                raise ValueError(f"Source for {name}/{variant} changed since these weights were trained")
            shutil.copyfile(run / "best_model.pt", target / f"{variant}.pt")
        export_episode(name, args.runs, target)
        if has_shift:
            export_episode(name, args.runs, target / "shifted", shifted=True)
    (target / "index.html").write_text(benchmark_page(name, spec, target), encoding="utf-8")
    (target / "network.html").write_text(network_page(name), encoding="utf-8")
    if has_shift:
        (target / "shifted" / "network.html").write_text(
            network_page(name, prefix="../../../", back="../index.html", shifted=True), encoding="utf-8")
    print(f"Wrote {target / 'index.html'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs" / "full")
    parser.add_argument("--report", type=Path, default=ROOT / "runs" / "report")
    parser.add_argument("--output", type=Path, default=ROOT / "docs")
    parser.add_argument("--html-only", action="store_true",
                        help="Refresh the pages using the assets already in the output folder.")
    args = parser.parse_args()
    args.specs = benchmarks()
    if args.output.resolve() != (ROOT / "docs").resolve():
        args.output.mkdir(parents=True, exist_ok=True)
        for file in ("site.css", "site.js", "network.css", "network.js", "lesson.css", "lesson.js", "implementation.md"):
            shutil.copyfile(ROOT / "docs" / file, args.output / file)
    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(lambda name: export_benchmark(name, args), args.specs))
    (args.output / ".nojekyll").touch()
    write_lesson(args.output)
    (args.output / "index.html").write_text(homepage(), encoding="utf-8")
    (args.output / "benchmarks" / "index.html").write_text(benchmark_archive(args.specs), encoding="utf-8")


if __name__ == "__main__":
    main()
