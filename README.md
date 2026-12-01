# Standard RL vs. Graph RL

Documentation website: https://melancholicmelon.github.io/gnnrl-feasibilitystudy/

Two agents get the same map, start at the same junction, and take different exits. In the recorded Graph Routing example, one follows a loop until time runs out. The other crosses the bridge in three moves. The homepage animates that decision and follows it with an assignment problem where the conventional model scores higher.

The study contains ten benchmark pairs. Within a pair, both models use the same observations, reward rules, training budget, and evaluation seeds. Each benchmark folder has a standalone `baseline.py` and `gnn.py`.

## Open a replay

Use Python 3.13 on Linux x86-64. The requirements file pins the CPU version of PyTorch and the other packages used in the study. The repo includes the weights for every replay.

~~~bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/replay.py graph_routing --shifted
~~~

Press **Space** to pause, **R** to start over, and **Esc** to quit. Add `--gif runs/routing.gif` to save the animation and a PNG without opening a window.

~~~bash
python tools/replay.py relay_repair --shifted --gif runs/relay-repair.gif
python tools/replay.py minigrid_doorkey
~~~

## Watch a guided comparison

Start a local server from the repo root.

~~~bash
python3 -m http.server 8000 --directory docs
~~~

Open the [animated lesson](http://localhost:8000/#watch). It shows how the graph model passes messages, which exits each model scores highest, and the routes they actually take. The [benchmark archive](http://localhost:8000/benchmarks/) has a guided demo for every task. Each demo links to its results and a viewer that lets you pause and inspect any recorded layer.

To record a trace from a new start, set the environment seed.

~~~bash
python tools/network_trace.py graph_routing --shifted --env-seed 40003 --output runs/routing-trace
python3 -m http.server 8001 --directory runs/routing-trace
~~~

Open [the new trace](http://localhost:8001/network.html). The [implementation guide](docs/implementation.md#record-a-network-trace) shows how to use your own weights and read the saved tensors.

## The ten benchmarks

| Environment | Training algorithm | What to watch | Replay |
|---|---|---|---|
| Graph Routing | Double DQN | How goal information can travel along a route | [GIF](docs/benchmarks/graph_routing/shifted/replay.gif) |
| Job Assignment | Double DQN | How a decision can use up another worker's best option | [GIF](docs/benchmarks/job_assignment/shifted/replay.gif) |
| Sensor Placement | Double DQN | Which sites get covered by each sensor | [GIF](docs/benchmarks/sensor_placement/shifted/replay.gif) |
| Relay Repair | Double DQN | When fixing several linked relays reconnects a cluster | [GIF](docs/benchmarks/relay_repair/shifted/replay.gif) |
| Task Scheduling | Double DQN | How choosing a prerequisite can unlock a higher-value task | [GIF](docs/benchmarks/task_scheduling/shifted/replay.gif) |
| Conflict Selection | Double DQN | Which alternatives a high-value project blocks | [GIF](docs/benchmarks/conflict_selection/shifted/replay.gif) |
| MiniGrid DoorKey | PPO | How the agents reach the same key from different sides | [GIF](docs/benchmarks/minigrid_doorkey/replay.gif) |
| Highway Fast | DQN | How nearby cars change the policy's input | [GIF](docs/benchmarks/highway_fast/replay.gif) |
| Highway Intersection | Double DQN | How attention and a proximity graph read the same traffic | [GIF](docs/benchmarks/highway_intersection/replay.gif) |
| Simple Spread | Shared independent PPO | How three agents divide up the landmarks | [GIF](docs/benchmarks/simple_spread/replay.gif) |

The six custom tasks also test fresh and shifted layouts. For example, the routing test joins two groups of nodes by a single bridge. Task Scheduling moves the largest payoffs toward the end of long prerequisite chains. Those comparisons include a simple decision rule and an exact solution so it is possible to see how much reward each learned policy leaves on the table.

## Train one pair

Graph Routing is a short run to start with. These commands train both models on seeds 0 through 4, plot the results, and replay seed 2 on a shifted map.

~~~bash
python tools/run_matrix.py --only graph_routing --jobs 2 --output runs/routing-study
python tools/report.py --runs runs/routing-study --output runs/routing-report --allow-partial
python tools/replay.py graph_routing --shifted --runs runs/routing-study --train-seed 2
~~~

Open `runs/routing-report/graph_routing/README.md` for the plots. For a quick check of one training script, try the [128-step example](docs/implementation.md#run-one-script).

## Run the full study

~~~bash
python tools/run_matrix.py --jobs 8
python tools/traffic_reference.py
python tools/report.py
~~~

The ten comparisons use 29 million training environment steps across 100 runs. Each run gets a folder under `runs/full/` with weights and episode logs. The figures and tables go in `runs/report/`. Add `--retry-incomplete` to restart a run that stopped early.

The training script tests the final checkpoint and the checkpoint with the highest validation score on fresh evaluation seeds. Each replay uses the best validation checkpoint from training seed 0. Open a benchmark's results to compare all five seeds.
