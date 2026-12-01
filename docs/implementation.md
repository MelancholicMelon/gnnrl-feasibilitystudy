# Implementation guide

Set up the Python environment from the repo root before running these examples. [Install the requirements](../README.md#open-a-replay)

## Replay a saved policy

From the repo root, run `python tools/replay.py cartpole`. Pygame starts the two carts from the same state using the weights shipped with the repo. Press **Space** to pause, **R** to start over, or **Esc** to quit.

Add `--env-seed 20003` to reset the carts in a different position, or `--gif runs/cartpole.gif` to save a GIF and PNG without opening a window. To replay a pair you trained, pass `--runs runs/full --train-seed 2`. The player loads each run's `best_model.pt` and uses the same action rule as evaluation. On the traffic tasks it also draws the physics ticks between actions, so a lane change takes several frames.

## Record a network trace

The trace stops at every decision so you can see the inputs and outputs that go with a frame. The frame is from just before the move. The reward beside it comes from taking that move.

~~~bash
python tools/network_trace.py minigrid_doorkey --output runs/doorkey-trace
python3 -m http.server 8000 --directory runs/doorkey-trace
~~~

Open [localhost:8000/network.html](http://localhost:8000/network.html). In DoorKey, start with the orange-outlined square on the graph. That's where the agent is standing. Click the next square to inspect the same layer at that cell. In Simple Spread, **View agent** switches between the three agents' views of the world.

Use `--env-seed` to change the start, `--steps` to record fewer decisions, or `--runs runs/full --train-seed 2` to load another pair of checkpoints. The page lists both seeds and the hash of each weight file.

In an activation grid, each square is one number. ReLU sets negative inputs to zero, so you'll see some units sit at zero for one observation and light up for the next. A layer uses the same color scale for the whole episode. Read the number under the grid if you're comparing values across layers.

### Read the saved data

`network.json` contains the actions, rewards, and tensors. The WebP files hold the frames as tiled images. Tensors are base64-encoded little-endian float32, in row-major order with shape `[agents, rows, units]`. This example reads the graph policy's observation at decision 1 and prints the first cell.

~~~python
from base64 import b64decode
import json
from pathlib import Path

import numpy as np

trace = json.loads(Path("runs/doorkey-trace/network.json").read_text())
model = trace["models"]["gnn"]
stage = next(stage for stage in model["stages"] if stage["id"] == "observation")
data = model["steps"][0]["values"]["observation"]
observation = np.frombuffer(b64decode(data), dtype="<f4").reshape(stage["shape"])
print(observation[0, 0])
~~~

Frame index 0 is the view before decision 1. The frames run left to right, then top to bottom, with up to `tile.page_size` per image. The last frame shows the state after the final recorded action.

For discrete tasks, look up each `action` in that model's `actions` table. PPO stores one index per agent. Reacher stores the Gaussian means in `action` and the torques actually sent to the simulator in `applied_action`. In Simple Spread, `reward` is the mean of the three agents' rewards for that step.

## Run one script

If you've just edited a training script, run it for 128 steps first. This example writes to a temporary folder so you can repeat it without picking a new run name.

~~~bash
run_dir=$(mktemp -d)
python benchmarks/cartpole/baseline.py --smoke --output-dir "$run_dir/cartpole"
~~~

Both scripts in a pair take the same flags.

| Option | Default and behavior |
|---|---|
| `--seed` | `0`. Seeds the training process and its environment resets. |
| `--total-timesteps` | The benchmark budget in [benchmarks.toml](../benchmarks.toml). A Simple Spread step advances all three agents once. |
| `--eval-interval` | One-twentieth of the training budget, rounded down to a minimum of one step. The final step always includes an evaluation. |
| `--eval-episodes` | `20` episodes per validation checkpoint and per tested policy. |
| `--eval-seed-start` | `10000`. First seed in the validation range used for checkpoint selection. |
| `--test-seed-start` | `20000`. First seed in the separate test range. |
| `--checkpoint` | Loads a saved `.pt` file and prints episode returns on the test seeds as CSV. |
| `--output-dir` | `runs/full/<benchmark>/<variant>/<seed>` for regular runs or `runs/smoke/...` for smoke tests, relative to the working directory. Choose a new directory for each run. |
| `--smoke` | Uses 128 training steps, one checkpoint, two evaluation episodes, and shorter update settings to exercise training and evaluation. |

During evaluation, DQN picks the action with the highest Q-value and categorical PPO picks the highest logit. For Reacher, PPO sends the mean torque, clipped to the simulator's action bounds.

## Read a benchmark pair

Put the two CartPole files side by side and find `Encoder.forward()` in each. Start with the four numbers from the simulator. Follow those numbers through the encoder until you reach the two action logits and the critic's value estimate. [MLP](../benchmarks/cartpole/baseline.py) · [GNN](../benchmarks/cartpole/gnn.py)

| Section | What to look for |
|---|---|
| `make_env()` | Creates the simulator and applies the observation format used by both models. |
| `Encoder` | Converts a batch of observations into feature vectors. This is where the implementations differ. |
| `make_model()` or `ActorCritic` | Predicts one Q-value per action for DQN, or an action distribution and value estimate for PPO. |
| `train()` | Steps the environment, updates the network, and invokes evaluation at checkpoints. |
| `Run` | Records settings and evaluation episodes and saves the selected and final model weights. |

For DQN, find `replay.add()` in Acrobot. Check which observation goes into `next_obs` when the timer runs out. The target network can still assign a value to that last state, so the replay buffer needs the observation from before the reset. When the tip reaches the goal and the episode terminates, the target is just the reward. [CleanRL DQN reference](https://docs.cleanrl.dev/rl-algorithms/dqn/)

For PPO, start at `collect()` to see what gets saved before the optimizer runs. The masks in `generalized_advantage()` handle the end of an episode. Reacher clips the sample it sends to MuJoCo and keeps the original for the log probability calculation. In Simple Spread, one step moves all three agents and the episode ends after 25 such steps. [CleanRL PPO reference](https://docs.cleanrl.dev/rl-algorithms/ppo/)

## How observations become graphs

| Family | Conventional model input | Graph construction and readout |
|---|---|---|
| CartPole and Acrobot | The default state vector. | CartPole groups position and velocity on the cart node, and angle and angular velocity on the pole node. Acrobot groups sine, cosine, and angular velocity by joint. Each graph joins its two nodes bidirectionally, then reads out both nodes in order. |
| MiniGrid | The fully observable symbolic grid. The CNN sees one-hot object, color, and state channels plus normalized grid coordinates. | Each cell is a node with those same features. Messages use separate slots for the four cardinal directions, with out-of-bounds edges masked. The readout combines the agent's cell with the mean over all cells. |
| HighwayEnv | Highways and merges flatten the vehicle table for an MLP. Intersection uses the controlled vehicle as the attention query over the vehicle table. | Each present vehicle is a node. Edges join vehicles within 60 metres of each other, and padded rows are masked. The readout combines the controlled vehicle's node with the mean over present vehicles. |
| Reacher | The default MuJoCo state vector. | A chain joins the two joint nodes and the target node. The target node includes the target location and the fingertip position minus the target position. The readout preserves the order of the three nodes. |
| Simple Spread | Each agent's local observation vector. One policy and value network is shared across all three agents. | Each agent's observation creates a graph of itself, three landmarks, and two other agents. The graph passes messages on all edges between distinct nodes, using relative offsets as edge features. The readout combines the observing agent with the mean over the other nodes. |
| Graph Routing | The whole road map, the current node, the goal, and the three exits. The MLP flattens the table. | The GNN takes the maximum incoming value for each feature across the three neighbors. After three updates, one shared head scores the three exits. |
| Job Assignment | The full payoff table, the workers still waiting, and the jobs still open. The MLP flattens the table. | An edge represents one worker–job pair. Each job combines a message from the worker choosing now with messages from the workers still waiting. A shared head scores the jobs, and both models exclude jobs that are already assigned. |

HighwayEnv recomputes edges from each observation. MiniGrid keeps its grid connectivity fixed while cell features change. Simple Spread keeps its set of nodes fixed while their relative positions change.

### Evaluate a change in distribution

Graph Routing and Job Assignment also test each selected checkpoint on 50 new layouts from the training distribution (seeds 30000–30049) and 50 shifted layouts (40000–40049). The shifted maps have two clusters joined by one bridge. In shifted assignment, two jobs pay well for every worker. Both models get the same layouts and use the same reward rules.

`python tools/report.py` writes `layout_episodes.csv`, `layout_summary.csv`, and a plot for each comparison. Routing uses breadth-first search to find the exact shortest path. Assignment uses maximum-weight matching to find the exact maximum payoff. The gap is the difference between that episode's exact return and the policy's return. Both comparisons also include a simple rule, either preferring exits not yet visited or taking the highest-paying open job for the current worker.

Pass `--shifted` to `tools/replay.py` or `tools/network_trace.py` to inspect one of these layouts with the bundled weights.

### Rebuild the guided comparison

The homepage lesson uses the shifted Graph Routing and Job Assignment traces. The routing wave illustrates how far a message can travel in each round. The feature strips, action scores, routes and assignments come from the saved policies. To rebuild the lesson from the bundled traces and result tables, run `python tools/build_docs.py --html-only`.

## Training recipes

Look in `benchmarks.toml` for rollout lengths, update rates, and step budgets. CartPole uses short PPO rollouts. The Acrobot encoders have similar parameter counts. Highway Fast takes its discount and update schedule from the simulator's DQN example, with the longitudinal position centered on the controlled car. [RL Baselines3 Zoo PPO settings](https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/ppo.yml) · [RL Baselines3 Zoo DQN settings](https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/dqn.yml) · [HighwayEnv DQN example](https://highway-env.farama.org/quickstart/#training-an-agent)

Both MiniGrid models use the same training rewards. Empty and Dynamic Obstacles add 0.04 times the decrease in Manhattan distance to the goal, with a 0.004 cost per step. DoorKey adds one-time rewards for picking up the key and opening its door. Validation and test episodes use the simulator’s original rewards.

Intersection uses two-head ego-attention for the conventional model. Both models use Double DQN and receive the normalized vehicle table and the relative position and velocity of each vehicle. During training, both get an extra 2 points for arrival and an extra 4-point penalty for a collision. Evaluation uses the simulator’s original rewards. [Leurent and Mercat’s ego-attention example](https://eleurent.github.io/social-attention/)

## Interpret the results

Each model trains five times, on seeds `0` through `4`. To pick weights from a run, the runner tests each of the 20 checkpoints on validation seeds `10000–10019`. The highest mean return wins, with the earlier checkpoint winning ties. The runner then scores those weights and the final weights on test seeds `20000–20019`. The Acrobot and Intersection comparisons use test ranges starting at `50000` and `70000`. Both members of a seed pair train on the same CPU core when run together.

| File | Contents |
|---|---|
| `config.json` | Environment ID, algorithm, training seed, budgets, training settings, parameter count, dependency versions, CPU affinity, and script hash. |
| `evaluations.csv` | One row per validation episode and checkpoint, with step, seed, return, length, and cumulative training seconds. Simple Spread reports the mean of the three agent returns. |
| `test_evaluations.csv` | One row per held-out episode for each saved policy, with return, length, and the task outcome where defined. |
| `best_model.pt` and `final_model.pt` | PyTorch weights for the validation-selected and final policies. |
| `summary.json` | Step and update counts, training time, selection step, and test scores. |
| `runs/report/summary.csv` | Validation and test means and standard deviations, parameter counts, and mean training seconds by model and benchmark. |
| `runs/report/<benchmark>/heldout.csv` | Test means for each model, policy checkpoint, and training seed, with success and collision rates where defined. |
| `runs/report/<benchmark>/checkpoints.csv` | One row per model, training seed, and checkpoint. Includes mean episode return and cumulative training seconds. Use this table to build your own learning curves. |
| `runs/report/<benchmark>/summary.csv` | The two model summary rows for one comparison. |
| `runs/full/traffic_reference.csv` | Episode results for choosing the fixed IDLE action on each traffic task’s held-out seeds. Regenerate with `python tools/traffic_reference.py`. |

Open a benchmark's folder under `runs/report/` to see its two plots. The learning curve averages the validation episodes for each seed, then shows the mean and sample standard deviation across seeds. In the paired plot, each line joins the MLP, CNN, or attention policy to the graph policy trained with the same seed. The training timer counts simulator steps and optimizer updates. It pauses for validation and ends before testing.

## Change and verify the code

For a one-off experiment, copy one of the files under `benchmarks/` and edit the copy. For a change you want to keep across benchmarks, edit the source in `tools/templates/` and rebuild.

~~~mermaid
flowchart LR
    A[Benchmark manifest] --> C[Build scripts]
    B[Training and encoder templates] --> C
    C --> D[Standalone benchmark pairs]
    D --> E[Run records]
    E --> F[Plots and summary CSV]
~~~

- [benchmarks.toml](../benchmarks.toml) defines simulator IDs, algorithm families, step budgets, and fixed node feature mappings.
- [tools/templates/](../tools/templates/) contains the canonical environment adapters, encoders, and training loops. [tools/build_scripts.py](../tools/build_scripts.py) assembles the appropriate sections for each pair.
- [tools/run_matrix.py](../tools/run_matrix.py) schedules seed pairs and checks complete run records. [tools/report.py](../tools/report.py) aggregates and plots benchmarks with all five seeds per model.
- [tests/](../tests/) covers generated script consistency, matched observations, graph edges and masks, target calculations, joint-step counting, and report aggregation.

~~~bash
python tools/build_scripts.py
python tools/build_scripts.py --check
python -m pytest -q
python tools/run_matrix.py --smoke --jobs 4
~~~
