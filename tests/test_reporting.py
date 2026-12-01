import csv
import json
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


def write_run(root, variant, seed, held_out):
    directory = root / "highway_fast" / variant / str(seed)
    directory.mkdir(parents=True)
    config = {
        "benchmark": "highway_fast", "environment": "highway-fast-v0", "variant": variant,
        "algorithm": "dqn", "seed": seed, "total_timesteps": 40_000, "smoke": False,
        "settings": {"gamma": 0.99}, "environment_package": {"gymnasium": "test"},
        "gymnasium": "test", "numpy": "test", "torch": "test", "parameters": 2,
        "script_sha256": variant,
    }
    summary = {"status": "complete", "steps": 40_000, "optimizer_updates": 1,
               "train_seconds": 5}
    if held_out:
        config["test_seed_start"] = 20_000
        summary.update(best_step=30_000, best_test_return=seed + 10, final_test_return=seed + 3)
        with (directory / "test_evaluations.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(("checkpoint", "step", "eval_seed", "return", "length", "outcome"))
            for role, step in (("final", 40_000), ("best", 30_000)):
                for episode_seed in range(20_000, 20_020):
                    writer.writerow((role, step, episode_seed, summary[f"{role}_test_return"], 10, ""))
                (directory / f"{role}_model.pt").touch()
    (directory / "config.json").write_text(json.dumps(config))
    (directory / "summary.json").write_text(json.dumps(summary))
    with (directory / "evaluations.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("step", "eval_seed", "return", "length", "train_seconds"))
        for step in range(2_000, 40_001, 2_000):
            for episode in range(20):
                writer.writerow((step, 10_000 + episode, seed + episode, 10, 5))


@pytest.mark.parametrize("held_out", (False, True))
def test_report_validates_and_plots_five_seed_sets(tmp_path, monkeypatch, held_out):
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    runs = tmp_path / "runs"
    output = tmp_path / "report"
    for variant in ("baseline", "gnn"):
        for seed in range(5):
            write_run(runs, variant, seed, held_out)
    command = [sys.executable, str(ROOT / "tools" / "report.py"),
               "--runs", str(runs), "--output", str(output)]
    strict = subprocess.run(command, capture_output=True, text=True)
    assert strict.returncode != 0
    assert "Incomplete benchmarks" in strict.stderr
    subprocess.run([*command, "--allow-partial"], check=True, capture_output=True)
    comparison = output / "highway_fast"
    for name in ("learning_curve.png", "paired_seeds.png"):
        assert (comparison / name).read_bytes().startswith(b"\x89PNG")
    guide = (comparison / "README.md").read_text()
    assert all(name in guide for name in ("learning_curve.png", "paired_seeds.png", "baseline.py", "gnn.py"))
    assert "(highway_fast/README.md)" in (output / "README.md").read_text()
    assert not (output / "job_assignment").exists()
    with (output / "summary.csv").open() as file:
        results = list(csv.DictReader(file))
    assert (comparison / "summary.csv").read_bytes() == (output / "summary.csv").read_bytes()
    assert [row["variant"] for row in results] == ["baseline", "gnn"]
    assert float(results[0]["final_return_mean"]) == 11.5
    assert float(results[0]["final_return_seed_sd"]) == pytest.approx(1.581139)
    with (comparison / "checkpoints.csv").open() as file:
        checkpoints = list(csv.DictReader(file))
    assert len(checkpoints) == 2 * 5 * 20
    assert checkpoints[0] == {
        "variant": "baseline", "seed": "0", "step": "2000",
        "mean_episode_return": "9.5", "training_seconds": "5.0",
    }
    if held_out:
        assert results[0]["selected_test_return_mean"] == "12.000000"
        assert results[0]["final_test_return_mean"] == "5.000000"
        assert "fresh test seeds" in guide
        with (comparison / "heldout.csv").open() as file:
            assert len(list(csv.DictReader(file))) == 2 * 5 * 2
    else:
        assert not (comparison / "heldout.csv").exists()
