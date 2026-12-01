import csv
import importlib.util
from pathlib import Path
import subprocess
import sys
import tomllib

import numpy as np
import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS = tomllib.loads((ROOT / "benchmarks.toml").read_text())


@pytest.fixture(scope="session", autouse=True)
def one_cpu_thread():
    torch.set_num_threads(1)


def load(name, variant):
    path = ROOT / "benchmarks" / name / f"{variant}.py"
    spec = importlib.util.spec_from_file_location(f"{name}_{variant}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_standalone_sources_are_current():
    subprocess.run([sys.executable, str(ROOT / "tools" / "build_scripts.py"), "--check"],
                   check=True)


@pytest.mark.parametrize("name", BENCHMARKS)
def test_matched_environment_and_model_shapes(name):
    baseline = load(name, "baseline")
    graph = load(name, "gnn")
    left, right = baseline.make_env(), graph.make_env()
    try:
        left_obs, _ = left.reset(seed=74)
        right_obs, _ = right.reset(seed=74)
        assert baseline.environment_settings() == graph.environment_settings()
        assert left.action_space == right.action_space
        np.testing.assert_array_equal(left_obs, right_obs)
        if baseline.ALGORITHM == "dqn":
            action = left.action_space.sample()
            for module, observation in ((baseline, left_obs), (graph, right_obs)):
                model = module.make_model(observation.shape, left.action_space.n)
                output = model(module.tensor(observation[None]))
                assert output.shape == (1, left.action_space.n)
                assert torch.isfinite(output).all()
        else:
            action = np.asarray([left.action_space.sample() for _ in range(left.agents_per_env)])
            for module, observation in ((baseline, left_obs), (graph, right_obs)):
                model = module.ActorCritic(observation.shape[1:], left.action_space)
                policy, value = model(module.tensor(observation))
                assert value.shape == (left.agents_per_env,)
                assert policy.sample().shape == action.shape
                assert torch.isfinite(value).all()
        for _ in range(3):
            if hasattr(left, "available_actions"):
                action = int(left.available_actions()[0])
            left_step = left.step(action)
            right_step = right.step(action)
            np.testing.assert_array_equal(left_step[0], right_step[0])
            np.testing.assert_array_equal(left_step[1], right_step[1])
            assert left_step[2:4] == right_step[2:4]
            if left_step[2] or left_step[3]:
                break
    finally:
        left.close()
        right.close()


@pytest.mark.parametrize("shifted", (False, True))
def test_routing_is_connected_and_graph_scores_ignore_node_labels(shifted):
    module = load("graph_routing", "gnn")
    env = module.make_env(shifted=shifted)
    obs, info = env.reset(seed=286)
    np.testing.assert_array_equal(env.edges.sum(axis=1), 3)
    assert (env.distances < env.size).all()
    if shifted:
        assert env.edges[np.ix_(*env.layout)].sum() == 1
    policy = module.make_model(obs.shape, env.action_space.n)
    permutation = np.random.default_rng(45).permutation(env.size)
    reordered = obs[permutation].copy()
    reordered[:, 5:] = reordered[:, 5:][:, permutation]
    torch.testing.assert_close(policy(module.tensor(obs[None])), policy(module.tensor(reordered[None])))
    for step in range(info["optimal_hops"]):
        action = int(env.distances[env.exits[env.node]].argmin())
        _, reward, terminated, truncated, _ = env.step(action)
        assert not truncated
        assert terminated == (step + 1 == info["optimal_hops"])
        assert reward == int(terminated) - env.step_cost


@pytest.mark.parametrize("variant", ("baseline", "gnn"))
def test_assignment_excludes_used_jobs_from_action_selection(variant):
    module = load("job_assignment", variant)
    env = module.make_env(shifted=True)
    obs, _ = env.reset(seed=286)
    policy = module.make_model(obs.shape, env.action_space.n)
    used = set()
    for _ in range(env.size):
        action = module.evaluation_action(policy, module.tensor(obs[None]))
        assert action not in used
        used.add(action)
        obs, _, terminated, truncated, _ = env.step(action)
        assert not truncated
    assert terminated and len(used) == env.size
    assert torch.isfinite(policy(module.tensor(obs[None]))).all()


def test_assignment_graph_scores_follow_job_permutation():
    module = load("job_assignment", "gnn")
    env = module.make_env()
    env.reset(seed=286)
    obs, *_ = env.step(2)
    order = [4, 2, 1, 5, 0, 3]
    reordered = obs.copy()
    reordered[:, :env.size] = obs[:, order]
    reordered[:, -1] = obs[order, -1]
    policy = module.make_model(obs.shape, env.action_space.n)
    torch.testing.assert_close(policy(module.tensor(reordered[None])), policy(module.tensor(obs[None]))[:, order])


def test_traffic_graph_masks_absent_and_distant_nodes():
    encoder = load("highway_fast", "gnn").Encoder((4, 5))
    rows = torch.tensor([[[1, 0, 0, 0, 0], [1, 0.5, 0, 0, 0],
                          [0, 0, 0, 0, 0], [1, 2, 0, 0, 0]]], dtype=torch.float32)
    present, edges = encoder.graph(rows)
    assert present.tolist() == [[True, True, False, True]]
    assert {tuple(edge) for edge in edges[0].nonzero().tolist()} == {(0, 1), (1, 0)}
    altered = rows.clone()
    altered[:, 2, 1:] = 900
    torch.testing.assert_close(encoder(rows), encoder(altered))


def test_grid_edges_at_boundaries():
    module = load("minigrid_doorkey", "gnn")
    encoder = module.Encoder((6, 6, 3))
    assert encoder.neighbors[0][encoder.neighbor_mask[0]].tolist() == [6, 1]
    assert encoder.neighbors[7][encoder.neighbor_mask[7]].tolist() == [1, 13, 6, 8]
    assert encoder.neighbor_mask.sum().item() == 120


def test_dqn_bootstraps_through_time_limit_only():
    module = load("graph_routing", "baseline")
    expected = module.dqn_targets(torch.tensor([1., 1.]), torch.tensor([True, False]),
                                  torch.tensor([10., 10.]), 0.9)
    torch.testing.assert_close(expected, torch.tensor([1., 10.]))


def test_doorkey_uses_pickup_shaping_only_during_training():
    module = load("minigrid_doorkey", "baseline")
    training, evaluation = module.make_env(training=True), module.make_env()
    try:
        for env in (training, evaluation):
            env.reset(seed=20_000)
            env.step(np.array([1]))  # Facing the key after the initial right turn.
        train_step = training.step(np.array([3]))
        eval_step = evaluation.step(np.array([3]))
        np.testing.assert_array_equal(train_step[0], eval_step[0])
        assert train_step[1][0] == pytest.approx(.25)
        assert eval_step[1][0] == 0
    finally:
        training.close()
        evaluation.close()


def test_intersection_shaping_preserves_observations_and_native_outcomes():
    module = load("highway_intersection", "baseline")
    training, evaluation = module.make_env(training=True), module.make_env()
    try:
        training.reset(seed=70_000)
        evaluation.reset(seed=70_000)
        for _ in range(20):
            left = training.step(1)
            right = evaluation.step(1)
            np.testing.assert_array_equal(left[0], right[0])
            assert left[2:4] == right[2:4]
            info = right[4]
            assert left[1] == pytest.approx(
                right[1] + 2 * info["rewards"]["arrived_reward"] - 4 * info["crashed"]
            )
            if right[2] or right[3]:
                break
        assert right[2] or right[3]
    finally:
        training.close()
        evaluation.close()


def test_intersection_attention_ignores_padded_rows():
    module = load("highway_intersection", "baseline")
    model = module.Encoder((4, 11)).eval()
    observations = torch.randn(2, 4, 11)
    observations[..., 0] = 1
    observations[:, 3, 0] = 0
    altered = observations.clone()
    altered[:, 3, 1:] *= 50
    torch.testing.assert_close(model(observations), model(altered[:, [0, 2, 1, 3]]))


@pytest.mark.parametrize("name", ("graph_routing", "minigrid_doorkey"))
def test_saved_policy_replays_heldout_episodes(name, tmp_path):
    script = ROOT / "benchmarks" / name / "baseline.py"
    output = tmp_path / "run"
    subprocess.run([sys.executable, str(script), "--smoke", "--output-dir", str(output)],
                   check=True, capture_output=True)
    with (output / "test_evaluations.csv").open() as source:
        selection = [[row[key] for key in ("eval_seed", "return", "length", "outcome")]
                     for row in csv.DictReader(source) if row["checkpoint"] == "best"]
    assert [row[0] for row in selection] == ["20000", "20001"]
    replay = subprocess.check_output([
        sys.executable, str(script), "--checkpoint", str(output / "best_model.pt"),
        "--eval-episodes", "2",
    ], text=True)
    assert list(csv.reader(replay.splitlines()))[1:] == selection


def test_ppo_advantage_does_not_cross_episode_boundaries():
    module = load("minigrid_doorkey", "baseline")
    advantage = module.generalized_advantage(
        torch.tensor([1., 1., 50.]), torch.zeros(3), torch.tensor([1., 10., 100.]),
        torch.tensor([False, False, True]), torch.tensor([False, True, True]), 0.9, 1.0,
    )
    torch.testing.assert_close(advantage, torch.tensor([10.9, 10., 50.]))


def test_simple_spread_has_three_agent_slots_per_joint_step():
    module = load("simple_spread", "gnn")
    env = module.make_env()
    try:
        observations, _ = env.reset(seed=12)
        model = module.ActorCritic(observations.shape[1:], env.action_space)
        _, rollout = module.collect(model, [env], observations[None], 25)
        assert rollout["rewards"].shape == (25, 1, 3)
        assert rollout["actions"].shape == (25, 3)
        assert rollout["done"].nonzero().tolist() == [[24, 0]]
        assert rollout["terminated"].nonzero().tolist() == [[24, 0]]
    finally:
        env.close()


@pytest.mark.parametrize("name", ("sensor_placement", "relay_repair", "task_scheduling", "conflict_selection"))
def test_node_choice_legal_actions_exact_return_and_graph_permutation(name):
    module = load(name, "gnn")
    env = module.make_env(shifted=True)
    obs, _ = env.reset(seed=40000)
    optimum = env.exact_return()
    assert optimum > 0
    order = np.random.default_rng(4).permutation(env.size)
    relabeled = obs[order].copy()
    relabeled[:, env.feature_count:] = relabeled[:, env.feature_count:][:, order]
    model = module.make_model(obs.shape, env.action_space.n)
    values = model(module.tensor(obs[None]))
    torch.testing.assert_close(model(module.tensor(relabeled[None])), values[:, order])
    total = 0
    for _ in range(env.budget):
        action = module.evaluation_action(model, module.tensor(obs[None]))
        assert action in env.available_actions()
        obs, reward, done, truncated, _ = env.step(action)
        total += reward
        assert not truncated
        if done:
            break
    assert done and total <= optimum + 1e-7
    assert not obs[:, 2].any()
    assert torch.isfinite(model(module.tensor(obs[None]))).all()
