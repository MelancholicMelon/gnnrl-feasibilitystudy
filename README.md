# Standard RL vs. Graph RL

Documentation website: https://melancholicmelon.github.io/gnnrl-feasibilitystudy/

The two carts in the replay start in the same spot, with their poles leaning at the same angle. The MLP pushes right. The graph network pushes left. Both keep the pole up for 500 steps.

There are twelve pairs in the repo. Within each benchmark, the two agents use the same simulator, reward rules, training budget, and evaluation seeds. Open `baseline.py` and `gnn.py` side by side to see what each agent does with the observation. You can run either file on its own.

![Two CartPole agents balance their poles from the same starting state.](docs/benchmarks/cartpole/replay.gif)

## Open a replay

Use Python 3.13 on Linux x86-64. The requirements file pins the versions used in the study, including the CPU build of PyTorch. The repo already has the weights for each replay.

~~~bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/replay.py cartpole
~~~

Run these commands from the repo root. Activate `.venv` again when you open a new terminal for training or replay.

In the Pygame window, press **Space** to pause, **R** to start over, and **Esc** to quit. Add `--gif` to save the replay and a PNG preview without opening a window.

~~~bash
python tools/replay.py minigrid_doorkey --gif runs/doorkey.gif
python tools/replay.py highway_intersection --env-seed 70003 --gif runs/intersection.gif
~~~

DoorKey prints these two lines before saving the GIF. Both agents finish in 13 actions. In the replay, you can see them pick up the key from different sides.

~~~text
baseline: 13 steps, return 0.967500 (Success)
gnn: 13 steps, return 0.967500 (Success)
~~~

## Follow the first CartPole decision

Start a local server from the repo root.

~~~bash
python3 -m http.server 8000 --directory docs
~~~

Open the [CartPole trace](http://localhost:8000/benchmarks/cartpole/network.html). At decision 1, **Observation** shows the same four numbers on both sides. Select **Dense 1** to see what the MLP does with them. Then click **Pole** on the graph and switch between **Node embedding** and **Neighbor mean**. The first shows the pole's own features after the embedding layer. The second shows what came over from the cart.

Open **Actor logits** on both sides. The highlighted row is the action that agent took. Press **Next** to see what those two pushes did to the carts.

To try another starting state, record a trace with a different environment seed.

~~~bash
python tools/network_trace.py cartpole --env-seed 20003 --output runs/cartpole-trace
python3 -m http.server 8001 --directory runs/cartpole-trace
~~~

Open [the new trace](http://localhost:8001/network.html). The [implementation guide](docs/implementation.md#record-a-network-trace) shows how to use your own weights and read the saved tensors.

## Benchmarks

In MiniGrid Empty, both agents take the same route all the way to the goal. In Highway Intersection, you can watch the graph gain and lose connections as the cars move. The trace links below use the local server. You can also browse from the [docs home page](http://localhost:8000).

| Environment | Training algorithm | Replay | Network trace | Training scripts |
|---|---|---|---|---|
| CartPole | PPO | [GIF](docs/benchmarks/cartpole/replay.gif) | [Trace](http://localhost:8000/benchmarks/cartpole/network.html) | [Code](benchmarks/cartpole/) |
| Acrobot | DQN | [GIF](docs/benchmarks/acrobot/replay.gif) | [Trace](http://localhost:8000/benchmarks/acrobot/network.html) | [Code](benchmarks/acrobot/) |
| MiniGrid Empty | PPO | [GIF](docs/benchmarks/minigrid_empty/replay.gif) | [Trace](http://localhost:8000/benchmarks/minigrid_empty/network.html) | [Code](benchmarks/minigrid_empty/) |
| MiniGrid Dynamic Obstacles | PPO | [GIF](docs/benchmarks/minigrid_dynamic_obstacles/replay.gif) | [Trace](http://localhost:8000/benchmarks/minigrid_dynamic_obstacles/network.html) | [Code](benchmarks/minigrid_dynamic_obstacles/) |
| MiniGrid DoorKey | PPO | [GIF](docs/benchmarks/minigrid_doorkey/replay.gif) | [Trace](http://localhost:8000/benchmarks/minigrid_doorkey/network.html) | [Code](benchmarks/minigrid_doorkey/) |
| Highway Fast | DQN | [GIF](docs/benchmarks/highway_fast/replay.gif) | [Trace](http://localhost:8000/benchmarks/highway_fast/network.html) | [Code](benchmarks/highway_fast/) |
| Highway Merge | DQN | [GIF](docs/benchmarks/highway_merge/replay.gif) | [Trace](http://localhost:8000/benchmarks/highway_merge/network.html) | [Code](benchmarks/highway_merge/) |
| Highway Intersection | Double DQN | [GIF](docs/benchmarks/highway_intersection/replay.gif) | [Trace](http://localhost:8000/benchmarks/highway_intersection/network.html) | [Code](benchmarks/highway_intersection/) |
| Reacher | Continuous-action PPO | [GIF](docs/benchmarks/reacher/replay.gif) | [Trace](http://localhost:8000/benchmarks/reacher/network.html) | [Code](benchmarks/reacher/) |
| Simple Spread | Shared independent PPO | [GIF](docs/benchmarks/simple_spread/replay.gif) | [Trace](http://localhost:8000/benchmarks/simple_spread/network.html) | [Code](benchmarks/simple_spread/) |
| Graph Routing | Double DQN | [GIF](docs/benchmarks/graph_routing/replay.gif) | [Trace](http://localhost:8000/benchmarks/graph_routing/network.html) | [Code](benchmarks/graph_routing/) |
| Job Assignment | Double DQN | [GIF](docs/benchmarks/job_assignment/replay.gif) | [Trace](http://localhost:8000/benchmarks/job_assignment/network.html) | [Code](benchmarks/job_assignment/) |

### Try a changed layout

In Graph Routing, the graph agent found the shortest path in all 250 evaluations on fresh maps from the training distribution. The MLP did so in 17.2%. The shifted maps put a single bridge between two groups of nodes. In Job Assignment, two jobs suddenly become valuable to every worker. On those shifted problems, the MLP averaged 4.49 out of an exact optimum of 4.99. The graph agent averaged 3.78. Both pages show how the learned policies compare with a simple rule and an exact solver.

~~~bash
python tools/replay.py graph_routing --shifted
python tools/replay.py job_assignment --shifted
~~~

## Train one pair

CartPole is a quick pair to train. On the machine used for these runs, a single seed took about 10 seconds for the MLP and 16 seconds for the GNN, plus evaluation. The commands below train both models on seeds 0 through 4, plot the results, and replay the pair from seed 2.

~~~bash
python tools/run_matrix.py --only cartpole --jobs 2 --output runs/cartpole-study
python tools/report.py --runs runs/cartpole-study --output runs/cartpole-report --allow-partial
python tools/replay.py cartpole --runs runs/cartpole-study --train-seed 2
~~~

Open `runs/cartpole-report/cartpole/README.md` to find the plots. For a quick check of a single training script, try the [128-step example](docs/implementation.md#run-one-script).

## Run the full study

~~~bash
python tools/run_matrix.py --jobs 8
python tools/traffic_reference.py
python tools/report.py
~~~

Training the full set takes 47 million environment steps. Each run gets a folder under `runs/full/` with its weights and episode logs. The figures and tables go in `runs/report/`. If a run stops early, add `--retry-incomplete` to restart it. The runner skips finished runs.

At the end of each run, the training script tests two sets of weights on fresh seeds. One comes from the final checkpoint and the other from the checkpoint that did best on validation. Each GIF and trace shows one of those test episodes, using the best validation checkpoint from training seed 0.
