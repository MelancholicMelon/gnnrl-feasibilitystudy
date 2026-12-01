"""Record layer activations and Pygame frames from two saved benchmark policies."""

from __future__ import annotations

import argparse
from base64 import b64encode
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path

import numpy as np

from replay import (DOCS, HEIGHT, NODE_LABELS, PAPER, PLAYBACK, STATUS, WIDTH, environment_renderer,
                    fit, load_script, node_task_positions, routing_positions)
from run_matrix import LAYOUT_FAMILIES, LAYOUT_SEEDS, ROOT, TEST_SEED_START, VARIANTS, benchmarks

TILE_WIDTH, TILE_HEIGHT = 261, 168
ATLAS_COLUMNS, ATLAS_ROWS = 8, 8
VECTOR_NODES = {
    "cartpole": ["Cart", "Pole"],
    "acrobot": ["First link", "Second link"],
    "reacher": ["Shoulder", "Elbow", "Target"],
}
VECTOR_FIELDS = {
    "cartpole": ["Cart position", "Cart velocity", "Pole angle", "Pole angular velocity"],
    "acrobot": ["First joint cos", "First joint sin", "Second joint cos", "Second joint sin",
                "First joint velocity", "Second joint velocity"],
    "reacher": ["Shoulder cos", "Elbow cos", "Shoulder sin", "Elbow sin", "Target x",
                "Target y", "Shoulder velocity", "Elbow velocity", "Tip − target x",
                "Tip − target y"],
    "simple_spread": ["Own velocity x", "Own velocity y", "Own position x", "Own position y",
                      "Landmark 1 relative x", "Landmark 1 relative y",
                      "Landmark 2 relative x", "Landmark 2 relative y",
                      "Landmark 3 relative x", "Landmark 3 relative y",
                      "Other agent 1 relative x", "Other agent 1 relative y",
                      "Other agent 2 relative x", "Other agent 2 relative y",
                      "Other agent 1 message 1", "Other agent 1 message 2",
                      "Other agent 2 message 1", "Other agent 2 message 2"],
}
SPREAD_NODES = ["Self", "Landmark 1", "Landmark 2", "Landmark 3", "Other agent 1", "Other agent 2"]


def cells(width, height):
    return [f"Cell ({x}, {y})" for x in range(width) for y in range(height)]


def actions_for(name, family, raw):
    if family == "traffic":
        return {index: label.replace("_", " ").capitalize()
                for index, label in raw.action_type.actions.items()}
    if family == "grid":
        return {action.value: action.name.replace("_", " ").capitalize()
                for action in raw.actions if action.value < raw.action_space.n}
    if family in LAYOUT_FAMILIES:
        label = NODE_LABELS[name][0] if name in NODE_LABELS else "Exit" if family == "routing" else "Job"
        return {index: f"{label} {index + 1}" for index in range(raw.action_space.n)}
    if name == "cartpole":
        return {0: "Push left", 1: "Push right"}
    if name == "acrobot":
        return {0: "Torque −1", 1: "Torque 0", 2: "Torque +1"}
    if name == "simple_spread":
        return {0: "Stay", 1: "Move −x", 2: "Move +x", 3: "Move −y", 4: "Move +y"}
    return {0: "Shoulder torque", 1: "Elbow torque"}


class Activations:
    """Hooks read the tensors of the evaluation forward pass in the training script."""

    def __init__(self, policy, spec, name, variant, raw, shape, action_labels):
        import torch

        self.torch = torch
        self.stages = {}
        self.values = {}
        self.hooks = []
        self.topology = None
        self.edges = None
        self.visible = None
        self.network = "MLP"
        family = spec["family"]
        dqn = spec["algorithm"] == "dqn"
        encoder = policy[0] if dqn else policy.encoder

        rows = []
        units = VECTOR_FIELDS.get(name, [])
        if family == "grid":
            rows = cells(*shape[:2])
            units = ["Object ID", "Color ID", "State ID"]
        if family == "traffic":
            rows = ["Ego vehicle"] + [f"Vehicle slot {i}" for i in range(1, shape[0])]
            units = raw.config["observation"].get("features", ["presence", "x", "y", "vx", "vy"])
            if name == "highway_intersection":
                units = [*units, "Relative x", "Relative y", "Relative vx", "Relative vy"]
        if family == "routing":
            rows = [f"Node {i}" for i in range(1, raw.size + 1)]
            units = ["Current node", "Goal", *action_labels.values(), *[f"Road to {node}" for node in rows]]
        if family == "assignment":
            rows = [f"Worker {i}" for i in range(1, raw.size + 1)]
            units = [*[f"{job} payoff" for job in action_labels.values()],
                     "Current worker", "Later worker", "Matching job still available"]
        if family == "node_choice":
            rows = list(action_labels.values())
            units = ["Value", "Chosen", "Available", NODE_LABELS[name][1], "Moves left (fraction)",
                     *[f"Link to {node}" for node in rows]]
        self.add("observation", "Observation", "The numbers the policy starts with for this move.",
                 rows=rows, units=units)

        if variant == "gnn":
            self.network = "Graph neural network"
            if family in LAYOUT_FAMILIES:
                self.relational(encoder, family, name, raw, rows, list(action_labels.values()))
            else:
                self.graph(encoder, family, name, rows, shape)
        elif family == "grid":
            self.network = "Convolutional neural network"
            self.add("grid_features", "Cell features",
                     "The object, color, and state each get a one-hot code. The last two values are the cell's coordinates.",
                     encoder.features, rows=rows)
            self.add("conv1", "Convolution 1", "At this cell, each of the 24 filters looks at a 3 × 3 patch. ReLU keeps the positive outputs.",
                     encoder.layers[1], rows=rows, projection=lambda a: a.permute(0, 2, 3, 1))
            self.add("conv2", "Convolution 2", "The second set of filters looks at a 3 × 3 patch of the first layer's outputs.",
                     encoder.layers[3], rows=rows, projection=lambda a: a.permute(0, 2, 3, 1))
            self.add("encoded", "Readout", "Put every cell's features in one vector and feed it through a dense layer with ReLU.",
                     encoder.layers[6])
        elif name == "highway_intersection":
            self.network = "Vehicle attention"
            self.add("embed1", "Vehicle embedding 1", "Each car's row goes through the same dense layer and ReLU.",
                     encoder.embed[1], rows=rows)
            self.add("embed2", "Vehicle embedding 2", "A second dense layer with ReLU updates the features for each car.",
                     encoder.embed[3], rows=rows)
            self.add("attention", "Attention weights",
                     "The controlled car looks at every car in the table, including itself. Each head divides its attention among those rows.",
                     rows=["Head 1", "Head 2"], units=rows)
            self.add("context", "Attention context", "The vector the attention layer sends back to the controlled car.")
            self.hooks.append(encoder.attention.register_forward_hook(self.attention, with_kwargs=True))
            self.add("encoded", "Readout", "Add the attention output to the controlled car's own features. That sum goes through a dense layer with ReLU.",
                     encoder.readout)
        else:
            self.add("dense1", "Dense 1", "Each unit takes a weighted sum of the whole input vector, adds a bias, and sets negative results to zero.",
                     encoder.layers[2])
            self.add("dense2", "Dense 2", "This layer does the same thing with the first layer's outputs as its inputs.",
                     encoder.layers[4])
            if family == "node_choice":
                self.add("encoded", "Candidate features",
                         "Combine a node's own features with the same dense summary of the whole observation.",
                         encoder.output, rows=rows, projection=torch.relu)

        labels = list(action_labels.values())
        if dqn:
            rule = ("The policy picks the highest score among available jobs. An assigned job still has a raw score, but it cannot be picked."
                    if family == "assignment" else
                    "The policy picks the highest score among legal nodes. An unavailable node cannot be picked."
                    if family == "node_choice" else "Each action has an estimated return. The policy picks the highest one.")
            self.add("decision", "Q-values", rule,
                     policy[1], units=labels)
        else:
            self.add("decision", "Actor mean" if policy.continuous else "Actor logits",
                     "These two numbers are the means of the torque distributions. During evaluation, the policy clips them to the simulator's limits."
                     if policy.continuous
                     else "These are the actor's scores before softmax. During evaluation, the policy takes the action with the highest score.",
                     policy.actor, units=labels)
            self.add("critic", "Critic value", "The critic reads the same encoder output as the actor and estimates the return from here.",
                     policy.critic, units=["Value"])

    def add(self, key, label, detail, module=None, *, rows=(), units=(), projection=None, source="output"):
        self.stages[key] = {"id": key, "label": label, "detail": detail,
                            "rows": list(rows), "units": list(units)}
        if module is not None:
            if source == "input":
                self.hooks.append(module.register_forward_pre_hook(
                    lambda _module, args: self.put(key, projection(args[0]))))
            else:
                self.hooks.append(module.register_forward_hook(
                    lambda _module, _args, output: self.put(key, projection(output) if projection else output)))

    def put(self, key, array):
        # Hooks return None so they never replace the model's inputs or outputs.
        self.values[key] = array

    def attention(self, layer, args, kwargs, output):
        self.put("context", output[0].squeeze(1))
        # The original fast path skips returning weights. Ask the same module for
        # the per-head softmax from the same query, keys, values and padding mask.
        _, weights = layer.forward(*args, **(kwargs | {"need_weights": True, "average_attn_weights": False}))
        self.put("attention", weights.squeeze(2))

    def relational(self, encoder, family, name, raw, rows, actions):
        relu = self.torch.relu
        if family == "routing":
            positions = routing_positions(raw.layout)
            self.topology = {
                "kind": family, "nodes": rows,
                "positions": [[100 * positions[i][0] / WIDTH, 100 * positions[i][1] / HEIGHT]
                              for i in range(raw.size)],
            }
            self.edges = np.argwhere(np.triu(raw.edges, k=1)).tolist()
            self.add("embed", "Node embedding", "Every node starts with flags for the current position, goal, and exits.",
                     encoder.input, rows=rows, projection=relu)
            width = encoder.input.out_features
            for i, layer in enumerate(encoder.messages, start=1):
                self.add(f"incoming{i}", f"Incoming {i}",
                         "For each feature, take the largest value sent by any of the three neighboring nodes.",
                         layer, rows=rows, projection=lambda a: a[..., width:], source="input")
                self.add(f"update{i}", f"Update {i}",
                         "Combine the node's features with the incoming values, then apply ReLU.",
                         layer, rows=rows, projection=relu)
            self.add("encoded", "Exit features", "Each exit uses the features of the node it leads to.",
                     encoder.output, rows=actions, projection=relu)
        elif family == "assignment":
            self.topology = {"kind": family, "nodes": rows + actions}
            pairs = [f"{worker} → {job}" for worker in rows for job in actions]
            self.add("edge_input", "Edge input",
                     "Each edge has a payoff and flags that describe its worker and job.",
                     encoder.edge, rows=pairs,
                     units=["Payoff", "Current worker", "Later worker", "Job available"],
                     projection=lambda a: a, source="input")
            self.add("edge_embed", "Edge embedding", "The same dense layer reads each worker–job pair.",
                     encoder.edge, rows=pairs, projection=relu)
            self.add("messages", "Worker messages",
                     "A worker sends a message based on this pair and its average embedding over available jobs.",
                     encoder.message, rows=pairs, projection=relu)
            self.add("encoded", "Job features",
                     "For each job, combine the current worker's message with the average and maximum from later workers.",
                     encoder.output, rows=actions, projection=relu)
        else:
            positions = node_task_positions(raw, name)
            self.topology = {
                "kind": family, "nodes": rows, "directed": raw.directed,
                "positions": [[100 * positions[i][0] / WIDTH, 100 * positions[i][1] / HEIGHT]
                              for i in range(raw.size)],
            }
            self.edges = np.argwhere(raw.edges if raw.directed else np.triu(raw.edges, k=1)).tolist()
            self.add("embed", "Node embedding", "The same layer encodes the features at each node.",
                     encoder.input, rows=rows, projection=relu)
            width = encoder.input.out_features
            for i, layer in enumerate(encoder.messages, start=1):
                self.add(f"incoming{i}", f"Neighbors {i}",
                         "Read the average from outgoing neighbors, followed by the average from incoming neighbors.",
                         layer, rows=rows, projection=lambda a: a[..., width:], source="input")
                self.add(f"update{i}", f"Update {i}", "Combine both neighbor averages with the node's own features.",
                         layer, rows=rows, projection=relu)
            self.add("encoded", "Candidate features", "Combine the updated node with the mean of all updated nodes.",
                     encoder.output, rows=rows, projection=relu)

    def graph(self, encoder, family, name, rows, shape):
        torch = self.torch
        if family == "grid":
            self.topology = {"kind": "grid", "dimensions": list(shape[:2]), "nodes": rows}
            self.edges = [[i, j] for i, (indices, mask) in enumerate(zip(
                encoder.neighbors.tolist(), encoder.neighbor_mask.tolist(), strict=True))
                for j, valid in zip(indices, mask, strict=True) if valid and i < j]
            self.add("node_features", "Cell features",
                     "Every square becomes a node. It starts with one-hot codes for the object, color, and state, plus its coordinates.",
                     encoder.features, rows=rows)
            self.add("embed", "Cell embedding", "The same dense layer and ReLU turn each square's inputs into 24 features.",
                     encoder.input, rows=rows, projection=torch.relu)
            for i, layer in enumerate(encoder.messages, start=1):
                self.add(f"neighbors{i}", f"Incoming {i}",
                         "Read these values in groups of 24. The groups come from the left, right, upper, and lower neighbors. A missing neighbor contributes zeros.",
                         layer, rows=rows, projection=lambda a: a[..., 24:], source="input")
                self.add(f"message{i}", f"Update {i}",
                         "The square updates its own features using the four incoming vectors, then applies ReLU.",
                         layer, rows=rows, projection=torch.relu)
            detail = "The agent's square and the average of all squares go into a dense layer with ReLU."
        else:
            rows = SPREAD_NODES if family == "spread" else rows if family == "traffic" else VECTOR_NODES[name]
            self.topology = {"kind": family, "nodes": rows}
            if family in ("classic", "reacher"):
                self.edges = self.undirected(encoder.neighbors)
            elif family == "spread":
                self.edges = self.undirected(encoder.adjacency)
            self.add("node_features", "Node features", {
                "traffic": "Each row becomes a node. The last value is 1 for the controlled car and 0 for the other rows.",
                "spread": "From this agent's point of view there are six nodes. One is itself, three are landmarks, and two are teammates.",
                "classic": "Each part gets its own measurements, followed by a one-hot code for its node type.",
                "reacher": "The shoulder, elbow, and target each get their own measurements and a one-hot code for their type.",
            }[family], encoder.input, rows=rows, projection=lambda a: a, source="input")
            self.add("embed", "Node embedding", "Every node uses the same dense layer and ReLU to turn its inputs into features.",
                     encoder.input, rows=rows, projection=torch.relu)
            if family == "spread":
                edge_rows = [f"{receiver} ← {sender}" for receiver in rows for sender in rows
                             if receiver != sender]
                self.add("edges", "Edge messages",
                         "A message depends on who sends it, who receives it, and the offset between them. The layer adds those three contributions and applies ReLU.",
                         rows=edge_rows)
                self.add("incoming", "Incoming mean",
                         "Pick a node to see the average of its five incoming messages.",
                         rows=rows)
                for key in ("receiver", "sender", "edge"):
                    self.hooks.append(getattr(encoder, key).register_forward_hook(
                        lambda _module, _args, output, key=key: self.put(key, output)))
                self.hooks.append(encoder.register_forward_hook(self.spread_messages))
                detail = "The dense layer takes the self node's message average and the mean of the other five nodes' averages, then applies ReLU."
            else:
                width = encoder.input.out_features
                self.add("incoming", "Neighbor mean",
                         "This is the average of the embeddings from cars linked to this node. With no links, every value is zero."
                         if family == "traffic" else "This is the average of the embeddings from the nodes linked to this one.",
                         encoder.message, rows=rows, projection=lambda a: a[..., width:], source="input")
                self.add("message", "Node update", "The node's own embedding and its neighbor average go through a dense layer with ReLU.",
                         encoder.message, rows=rows, projection=torch.relu)
                detail = ("The controlled car's new features and the average across present cars go through a dense layer with ReLU."
                          if family == "traffic" else
                          "Put the updated nodes in order in one vector and run it through a dense layer with ReLU.")
            if family == "traffic":
                self.hooks.append(encoder.register_forward_pre_hook(self.traffic_topology))

        self.add("readout_input", "Readout input", "The vector just before the last dense layer in the encoder.",
                 encoder.output, projection=lambda a: a, source="input")
        self.add("encoded", "Readout", detail, encoder.output, projection=torch.relu)

    @staticmethod
    def undirected(adjacency):
        return adjacency.triu(diagonal=1).nonzero().tolist()

    def traffic_topology(self, encoder, args):
        present, adjacency = encoder.graph(args[0].float())
        self.visible = present[0].nonzero().flatten().tolist()
        self.edges = self.undirected(adjacency[0])

    def spread_messages(self, encoder, _args, _output):
        # Recover the functional intermediates from the projections captured in this pass.
        pair_messages = (self.values["receiver"][:, :, None] + self.values["sender"][:, None, :]
                         + self.values["edge"]).relu()
        mask = encoder.adjacency
        self.put("edges", pair_messages[:, mask])
        self.put("incoming", (pair_messages * mask[None, :, :, None]).sum(dim=2) / (mask.shape[0] - 1))

    def record(self, observation, slots):
        self.put("observation", observation)
        result = {}
        for key, stage in self.stages.items():
            values = self.values[key]
            if self.torch.is_tensor(values):
                values = values.detach().numpy()
            values = np.asarray(values, dtype="<f4").reshape(slots, len(stage["rows"]) or 1, -1)
            if stage["units"] and len(stage["units"]) != values.shape[-1]:
                raise ValueError(f"The unit labels for {key} do not match the recorded tensor.")
            stage.setdefault("shape", list(values.shape))
            stage["min"] = min(stage.get("min", 0), float(values.min()))
            stage["max"] = max(stage.get("max", 0), float(values.max()))
            result[key] = b64encode(values.tobytes()).decode("ascii")
        self.values.clear()
        return result

    def close(self):
        for hook in self.hooks:
            hook.remove()


def rollout_trace(pg, name, variant, spec, weights, seed, steps, *, shifted=False):
    from PIL import Image
    import torch

    script = load_script(name, variant)
    env = script.make_env(shifted=True) if shifted else script.make_env()
    try:
        observation, _ = env.reset(seed=seed)
        dqn = spec["algorithm"] == "dqn"
        if dqn:
            policy = script.make_model(observation.shape, env.action_space.n)
            shape = observation.shape
        else:
            shape = observation.shape[1:]
            policy = script.ActorCritic(shape, env.action_space)
        path_data = weights.read_bytes()
        policy.load_state_dict(torch.load(BytesIO(path_data), map_location="cpu", weights_only=True))
        policy.eval()
        raw, draw = environment_renderer(pg, env, name, spec["family"])
        labels = actions_for(name, spec["family"], raw)
        agents = list(env.agents) if spec["family"] == "spread" else []
        slots = len(agents) or 1
        continuous = not dqn and policy.continuous
        recorder = Activations(policy, spec, name, variant, raw, shape, labels)

        def frame():
            surface = pg.Surface((TILE_WIDTH, TILE_HEIGHT))
            surface.fill(PAPER)
            image = fit(pg, draw(), surface.get_rect())
            surface.blit(image, image.get_rect(center=surface.get_rect().center))
            return Image.frombytes("RGB", surface.get_size(), pg.image.tobytes(surface, "RGB"))

        frames, decisions = [], []
        total_return = 0.0
        status = "Trace limit"
        try:
            with torch.inference_mode():
                for step in range(1, steps + 1):
                    frames.append(frame())
                    action = script.evaluation_action(policy, script.tensor(observation[None]))
                    values = recorder.record(observation, slots)
                    cell = None
                    if spec["family"] == "grid":
                        matches = np.flatnonzero(observation[0, ..., 0] == script.OBJECT_TO_IDX["agent"])
                        if matches.size:
                            cell = int(matches[0])
                    display = {}
                    if spec["family"] == "routing":
                        display.update(current_node=raw.node, goal=raw.goal, exits=raw.exits[raw.node].tolist())
                    elif spec["family"] == "assignment":
                        available = raw.available_actions().tolist()
                        display.update(current_node=raw.worker, available_actions=available)
                        if recorder.topology is not None:
                            display["edges"] = [[worker, raw.size + job]
                                                for worker in range(raw.worker, raw.size) for job in available]
                    elif spec["family"] == "node_choice":
                        display.update(available_actions=raw.available_actions().tolist(),
                                       selected_nodes=raw.chosen.copy(),
                                       context_nodes=np.flatnonzero(raw.context(raw.mask) >= 1).tolist())
                    observation, reward, terminated, truncated, info = env.step(action)
                    reward = float(np.mean(reward))
                    total_return += reward
                    decision = {"action": np.asarray(action).tolist(), "reward": reward,
                                "return": total_return, "values": values, **display}
                    if continuous:
                        decision["applied_action"] = np.clip(
                            action, env.action_space.low, env.action_space.high).tolist()
                    if cell is not None:
                        decision["agent_cell"] = cell
                    if recorder.topology is not None and spec["family"] == "traffic":
                        decision.update(edges=recorder.edges, visible=recorder.visible)
                    decisions.append(decision)
                    if terminated or truncated:
                        status = STATUS[script.episode_outcome(info, total_return, step, terminated, truncated)]
                        break
            frames.append(frame())
        finally:
            recorder.close()
        if recorder.topology is not None and spec["family"] not in ("traffic", "assignment"):
            recorder.topology["edges"] = recorder.edges
        data = {"network": recorder.network, "stages": list(recorder.stages.values()),
                "topology": recorder.topology, "actions": labels, "agents": agents,
                "continuous": continuous,
                "sha256": sha256(path_data).hexdigest(), "steps": decisions,
                "return": total_return, "status": status}
        return data, frames
    finally:
        env.close()


def save_atlases(frames, variant, output):
    from PIL import Image

    page_size = ATLAS_COLUMNS * ATLAS_ROWS
    files = []
    for first in range(0, len(frames), page_size):
        batch = frames[first:first + page_size]
        rows = (len(batch) + ATLAS_COLUMNS - 1) // ATLAS_COLUMNS
        atlas = Image.new("RGB", (ATLAS_COLUMNS * TILE_WIDTH, rows * TILE_HEIGHT), PAPER)
        for tile, image in enumerate(batch):
            atlas.paste(image, (tile % ATLAS_COLUMNS * TILE_WIDTH, tile // ATLAS_COLUMNS * TILE_HEIGHT))
        name = f"network-{variant}-{len(files)}.webp"
        atlas.save(output / name, lossless=True)
        files.append(name)
    return files


def export_trace(name, spec, weights, output, seed, train_seed, steps, *, shifted=False):
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "runs" / ".matplotlib"))
    import pygame as pg
    import torch

    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=True)
    stale = set(output.glob("network-*.webp"))
    data = {"version": 1, "benchmark": name, "env_seed": seed, "train_seed": train_seed,
            "weights": "Validation-selected checkpoint",
            "tile": {"width": TILE_WIDTH, "height": TILE_HEIGHT, "columns": ATLAS_COLUMNS,
                     "page_size": ATLAS_COLUMNS * ATLAS_ROWS}, "models": {}}
    if shifted:
        data["layout"] = "shifted"
    try:
        for variant in VARIANTS:
            entry, frames = rollout_trace(pg, name, variant, spec, weights[variant], seed, steps, shifted=shifted)
            entry["atlases"] = save_atlases(frames, variant, output)
            stale.difference_update(output / file for file in entry["atlases"])
            data["models"][variant] = entry
            print(f"{variant}: {len(entry['steps'])} steps, return {entry['return']:.6f} ({entry['status']})")
    finally:
        pg.quit()
    (output / "network.json").write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
    for file in stale:
        file.unlink()


def main():
    import shutil

    from build_docs import REPOSITORY, network_page

    specs = benchmarks()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=specs)
    parser.add_argument("--output", type=Path, required=True, help="Folder for the interactive page and recorded data.")
    parser.add_argument("--env-seed", type=int, help="Override the default held-out environment seed.")
    parser.add_argument("--shifted", action="store_true", help="Use the shifted routing or assignment layouts.")
    parser.add_argument("--runs", type=Path, help="Load best_model.pt from this training directory.")
    parser.add_argument("--train-seed", type=int, default=0, help="Training seed to load with --runs.")
    parser.add_argument("--steps", type=int, help="Maximum recorded decisions for each policy.")
    parser.add_argument("--assets-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    spec = specs[args.benchmark]
    steps = args.steps if args.steps is not None else PLAYBACK[args.benchmark][0]
    if args.shifted and spec["family"] not in LAYOUT_FAMILIES:
        parser.error("--shifted is available for benchmarks with shifted layouts.")
    default_seed = (spec.get("replay_shift_seed", LAYOUT_SEEDS["shifted"]) if args.shifted
                    else spec.get("test_seed_start", TEST_SEED_START))
    seed = args.env_seed if args.env_seed is not None else default_seed
    if not 1 <= steps <= 2000 or not 0 <= seed < 2**32 or args.train_seed < 0:
        parser.error("Use 1–2000 steps, an unsigned 32-bit environment seed, and a nonnegative training seed.")
    if args.runs is None and args.train_seed != 0:
        parser.error("Set --runs to load a different training seed.")
    weights = {variant: DOCS / args.benchmark / f"{variant}.pt" if args.runs is None else
               args.runs / args.benchmark / variant / str(args.train_seed) / "best_model.pt"
               for variant in VARIANTS}
    for path in weights.values():
        if not path.is_file():
            parser.error(f"Missing checkpoint {path}")
    export_trace(args.benchmark, spec, weights, args.output, seed, args.train_seed, steps, shifted=args.shifted)
    if not args.assets_only:
        for asset in ("site.css", "site.js", "network.css", "network.js"):
            source = ROOT / "docs" / asset
            target = args.output / asset
            if target.resolve() != source.resolve():
                shutil.copyfile(source, target)
        (args.output / "network.html").write_text(network_page(
            args.benchmark, prefix="", back=f"{REPOSITORY}/tree/HEAD/benchmarks/{args.benchmark}",
            back_label="Benchmark code", home=REPOSITORY, shifted=args.shifted), encoding="utf-8")


if __name__ == "__main__":
    main()
