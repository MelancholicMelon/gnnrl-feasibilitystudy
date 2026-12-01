"""Assemble the small dataset used by the guided comparison."""

import base64
import csv
import json
import struct


def stage_values(model, step, stage_id):
    stage = next(stage for stage in model["stages"] if stage["id"] == stage_id)
    _, rows, units = stage["shape"]
    encoded = model["steps"][step]["values"][stage_id]
    values = struct.unpack(f"<{rows * units}f", base64.b64decode(encoded))
    return [list(values[i:i + units]) for i in range(0, len(values), units)]


def trace(root, name):
    bench = root / "benchmarks" / name
    data = json.loads((bench / "shifted" / "network.json").read_text())
    with (bench / "layout_summary.csv").open(newline="") as file:
        results = {row["variant"]: row for row in csv.DictReader(file) if row["layout"] == "shifted"}
    return data, results


def routing_lesson(root):
    data, results = trace(root, "graph_routing")
    models = data["models"]
    graph = models["gnn"]
    start = graph["steps"][0]
    follow = start["exits"][start["action"]]
    topology = graph["topology"]
    paths = {}
    for key, model in models.items():
        steps = model["steps"]
        last = steps[-1]
        paths[key] = {
            "nodes": [*[step["current_node"] for step in steps], last["exits"][last["action"]]],
            "arrived": model["status"] == "Success",
            "scores": stage_values(model, 0, "decision")[0],
            "chosen": steps[0]["action"],
            "optimal_rate": float(results[key]["optimal_rate"]),
        }
    assert paths["baseline"]["nodes"][0] == start["current_node"]
    assert models["baseline"]["steps"][0]["exits"] == start["exits"]
    return {
        "seed": data["env_seed"], "start": start["current_node"], "goal": start["goal"],
        "exits": start["exits"], "edges": topology["edges"], "positions": topology["positions"],
        "follow": follow, "paths": paths, "rule_optimal_rate": float(results["rule"]["optimal_rate"]),
        "features": [stage_values(graph, 0, stage)[follow] for stage in ("embed", "update1", "update2", "update3")],
    }


def assignment_lesson(root):
    data, results = trace(root, "job_assignment")
    models = data["models"]
    board = stage_values(models["baseline"], 0, "observation")
    assert board == stage_values(models["gnn"], 0, "observation")
    count = len(board)
    return {
        "seed": data["env_seed"], "payoffs": [row[:count] for row in board],
        "policies": {key: {"jobs": [step["action"] for step in model["steps"]],
                           "return": model["return"], "shifted_return": float(results[key]["mean_return"])}
                     for key, model in models.items()},
        "rule_return": float(results["rule"]["mean_return"]),
        "exact_return": float(results["baseline"]["mean_oracle_return"]),
    }


def write_lesson(root):
    data = {"routing": routing_lesson(root), "assignment": assignment_lesson(root)}
    (root / "lesson.json").write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
