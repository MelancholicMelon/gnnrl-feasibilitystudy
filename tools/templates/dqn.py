def dqn_targets(rewards, terminated, next_values, gamma):
    return rewards + gamma * next_values * (~terminated)


class Replay:
    def __init__(self, capacity, example):
        shape = (capacity, *example.shape)
        self.observations = np.empty(shape, dtype=example.dtype)
        self.next_observations = np.empty_like(self.observations)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.terminated = np.empty(capacity, dtype=np.bool_)
        self.index = 0
        self.size = 0

    def add(self, obs, action, reward, next_obs, terminated):
        i = self.index
        self.observations[i] = obs
        self.next_observations[i] = next_obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.terminated[i] = terminated
        self.index = (i + 1) % len(self.actions)
        self.size = min(self.size + 1, len(self.actions))

    def sample(self, rng, batch_size):
        indices = rng.integers(self.size, size=batch_size)
        return (
            tensor(self.observations[indices]), tensor(self.actions[indices]),
            tensor(self.rewards[indices]), tensor(self.next_observations[indices]),
            tensor(self.terminated[indices]),
        )


def evaluation_action(model, observations):
    return int(model(observations).argmax(dim=-1).item())


def main():
    args = arguments()
    seed_everything(args.seed)
    rng = np.random.default_rng(args.seed)
    env = DQN_TRAIN_ENV
    eval_env = make_env()
    try:
        if args.checkpoint is None:
            train(args, rng, env, eval_env)
        else:
            observation, _ = eval_env.reset(seed=args.test_seed_start)
            model = make_model(observation.shape, eval_env.action_space.n)
            evaluate_checkpoint(args, model, eval_env)
    finally:
        env.close()
        eval_env.close()


def train(args, rng, env, eval_env):
    obs, _ = env.reset(seed=args.seed)
    env.action_space.seed(args.seed)
    model = make_model(obs.shape, env.action_space.n)
    target = make_model(obs.shape, env.action_space.n)
    target.load_state_dict(model.state_dict())
    target.requires_grad_(False)
    settings = {
        "gamma": 0.99,
        "learning_rate": 0.00025,
        "replay_capacity": 50_000,
        "learning_starts": 2_000,
        "batch_size": 64,
        "train_frequency": 4,
        "target_frequency": 500,
        "epsilon_start": 1.0,
        "epsilon_end": 0.05,
        "epsilon_fraction": 0.35,
        **TRAINING,
        **environment_settings(),
    }
    if args.smoke:
        settings["learning_starts"] = 32
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    replay = Replay(min(settings["replay_capacity"], args.total_timesteps), obs)
    run = Run(args, model, settings)
    for step in range(1, args.total_timesteps + 1):
        fraction = min(1.0, (step - 1) / (settings["epsilon_fraction"] * args.total_timesteps))
        epsilon = settings["epsilon_start"] + fraction * (
            settings["epsilon_end"] - settings["epsilon_start"]
        )
        if rng.random() < epsilon:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                action = evaluation_action(model, tensor(obs[None]))
        next_obs, reward, terminated, truncated, _ = env.step(action)
        # Save the observation before reset. Time-limit transitions still bootstrap.
        replay.add(obs, action, reward, next_obs, terminated)
        obs = env.reset()[0] if terminated or truncated else next_obs
        if step >= settings["learning_starts"] and step % settings["train_frequency"] == 0:
            states, actions, rewards, next_states, terminals = replay.sample(
                rng, settings["batch_size"]
            )
            with torch.no_grad():
                DQN_NEXT_VALUES
                expected = dqn_targets(rewards, terminals, next_values, settings["gamma"])
            predicted = model(states).gather(1, actions[:, None]).squeeze(1)
            loss = nn.functional.smooth_l1_loss(predicted, expected)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True)
            optimizer.step()
            run.updates += 1
        if step % settings["target_frequency"] == 0:
            target.load_state_dict(model.state_dict())
        if step % args.eval_interval == 0 or step == args.total_timesteps:
            run.checkpoint(step, model, eval_env)
    run.finish(step, model, eval_env)
