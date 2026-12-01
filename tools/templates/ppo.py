class ActorCritic(nn.Module):
    def __init__(self, observation_shape, action_space):
        super().__init__()
        self.encoder = Encoder(observation_shape)
        self.continuous = isinstance(action_space, gym.spaces.Box)
        actions = action_space.shape[0] if self.continuous else int(action_space.n)
        if self.continuous:
            self.log_std = nn.Parameter(torch.full((actions,), TRAINING.get("log_std_init", 0.0)))
        self.actor = nn.Linear(ENCODER_FEATURES, actions)
        self.critic = nn.Linear(ENCODER_FEATURES, 1)
        for layer, gain in ((self.actor, 0.01), (self.critic, 1.0)):
            nn.init.orthogonal_(layer.weight, gain=gain)
            nn.init.zeros_(layer.bias)

    def forward(self, observations):
        features = self.encoder(observations)
        logits = self.actor(features)
        if self.continuous:
            normal = torch.distributions.Normal(logits, self.log_std.exp().expand_as(logits))
            policy = torch.distributions.Independent(normal, 1)
        else:
            policy = torch.distributions.Categorical(logits=logits)
        return policy, self.critic(features).squeeze(-1)

    def value(self, observations):
        return self.critic(self.encoder(observations)).squeeze(-1)


def evaluation_action(model, observations):
    policy, _ = model(observations[0])
    action = policy.mean if model.continuous else policy.logits.argmax(dim=-1)
    return action.numpy()


def generalized_advantage(rewards, values, next_values, terminated, done, gamma, gae_lambda):
    advantages = torch.empty_like(rewards)
    carry = torch.zeros_like(rewards[0])
    for index in reversed(range(len(rewards))):
        delta = rewards[index] + gamma * next_values[index] * (~terminated[index]) - values[index]
        # A time-limit transition may bootstrap but must never link to the next episode.
        carry = delta + gamma * gae_lambda * carry * (~done[index])
        advantages[index] = carry
    return advantages


def collect(model, envs, observations, ticks):
    shape = observations.shape[2:]
    fields = {name: [] for name in (
        "observations", "actions", "log_probs", "values",
        "rewards", "next_observations", "terminated", "done",
    )}
    with torch.no_grad():
        for _ in range(ticks):
            policy, values = model(tensor(observations.reshape(-1, *shape)))
            samples = policy.sample()
            action_shape = samples.shape[1:]
            actions = samples.numpy().reshape(*observations.shape[:2], *action_shape)
            fields["observations"].append(observations)
            fields["actions"].append(samples)
            fields["log_probs"].append(policy.log_prob(samples))
            fields["values"].append(values)
            next_observations, next_batch = [], []
            rewards, terminals, dones = [], [], []
            for env, env_actions in zip(envs, actions, strict=True):
                next_obs, reward, terminated, truncated, _ = env.step(env_actions)
                done = terminated or truncated
                next_observations.append(next_obs)
                rewards.append(reward)
                terminals.append(terminated)
                dones.append(done)
                next_batch.append(env.reset()[0] if done else next_obs)
            fields["rewards"].append(np.stack(rewards))
            fields["next_observations"].append(np.stack(next_observations))
            fields["terminated"].append(terminals)
            fields["done"].append(dones)
            observations = np.stack(next_batch)

        for name in ("observations", "rewards", "next_observations", "terminated", "done"):
            fields[name] = tensor(np.stack(fields[name]))
        for name in ("actions", "log_probs", "values"):
            fields[name] = torch.stack(fields[name])
        next_flat = fields.pop("next_observations").reshape(-1, *shape)
        next_values = torch.cat([model.value(batch) for batch in next_flat.split(256)])
        fields["next_values"] = next_values.reshape_as(fields["rewards"])
    return observations, fields


def update(model, optimizer, rollout, settings, clip, run):
    rewards = rollout["rewards"]
    values = rollout["values"].reshape_as(rewards)
    advantages = generalized_advantage(
        rewards, values, rollout["next_values"], rollout["terminated"][:, :, None],
        rollout["done"][:, :, None], settings["gamma"], settings["gae_lambda"],
    )
    returns = (values + advantages).flatten()
    advantages = advantages.flatten()
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    shape = rollout["observations"].shape[3:]
    observations = rollout["observations"].reshape(-1, *shape)
    actions = rollout["actions"].flatten(0, 1)
    old_log_probs = rollout["log_probs"].flatten()
    for _ in range(settings["epochs"]):
        batches = torch.randperm(len(returns)).split(settings["batch_size"])
        for indices in batches:
            policy, prediction = model(observations[indices])
            ratios = (policy.log_prob(actions[indices]) - old_log_probs[indices]).exp()
            advantage = advantages[indices]
            clipped = ratios.clamp(1 - clip, 1 + clip)
            policy_loss = -torch.minimum(advantage * ratios, advantage * clipped).mean()
            value_loss = 0.5 * (prediction - returns[indices]).square().mean()
            entropy = policy.entropy().mean()
            loss = policy_loss + settings["value_coef"] * value_loss - settings["entropy_coef"] * entropy
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
            optimizer.step()
            run.updates += 1


def main():
    args = arguments()
    seed_everything(args.seed)
    if args.checkpoint is not None:
        env = make_env()
        try:
            observation, _ = env.reset(seed=args.test_seed_start)
            evaluate_checkpoint(args, ActorCritic(observation.shape[1:], env.action_space), env)
        finally:
            env.close()
        return
    # Choose a divisor so each evaluation and the final rollout land on exact steps.
    count = next(n for n in (8, 4, 2, 1)
                 if args.total_timesteps % n == 0 and args.eval_interval % n == 0)
    envs = [make_env(training=True) for _ in range(count)]
    eval_env = make_env()
    try:
        train(args, envs, eval_env)
    finally:
        for env in [*envs, eval_env]:
            env.close()


def train(args, envs, eval_env):
    observations = np.stack([
        env.reset(seed=(args.seed + index * 101) % 2**32)[0]
        for index, env in enumerate(envs)
    ])
    model = ActorCritic(observations.shape[2:], envs[0].action_space)
    settings = {
        "parallel_envs": len(envs),
        "rollout_ticks": 128,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "epochs": 4,
        "batch_size": 128,
        "learning_rate": 0.0003,
        "clip": 0.2,
        "value_coef": 0.5,
        "entropy_coef": 0.0 if model.continuous else 0.01,
        **TRAINING,
        **environment_settings(),
    }
    if args.smoke:
        settings.update(rollout_ticks=16, epochs=1)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"], eps=1e-5)
    run = Run(args, model, settings)
    step = 0
    while step < args.total_timesteps:
        checkpoint = min(args.total_timesteps, (step // args.eval_interval + 1) * args.eval_interval)
        ticks = min(settings["rollout_ticks"], (checkpoint - step) // len(envs))
        observations, rollout = collect(model, envs, observations, ticks)
        remaining = 1 - step / args.total_timesteps
        optimizer.param_groups[0]["lr"] = settings["learning_rate"] * remaining
        clip = settings["clip"] * remaining if settings.get("anneal_clip") else settings["clip"]
        update(model, optimizer, rollout, settings, clip, run)
        step += ticks * len(envs)
        if step == checkpoint:
            run.checkpoint(step, model, eval_env)
    run.finish(step, model, eval_env)
