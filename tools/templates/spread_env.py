from mpe2 import simple_spread_v4


class SpreadSlots:
    """Translate the parallel API to fixed agent slots in a joint environment."""

    agents_per_env = 3

    def __init__(self):
        self.env = simple_spread_v4.parallel_env(
            N=self.agents_per_env, max_cycles=25, local_ratio=0.5,
            continuous_actions=False, curriculum=False,
        )
        self.agents = tuple(self.env.possible_agents)
        self.action_space = self.env.action_space(self.agents[0])

    def stack(self, observations):
        return np.stack([observations[name] for name in self.agents])

    def reset(self, seed=None):
        observations, info = self.env.reset(seed=seed)
        return self.stack(observations), info

    def step(self, actions):
        action_dict = {name: int(action) for name, action in zip(self.agents, actions, strict=True)}
        observations, rewards, terminated, truncated, info = self.env.step(action_dict)
        # This 25-step benchmark has a fixed task horizon, with zero continuation value.
        done = all(terminated[name] or truncated[name] for name in self.agents)
        rewards = np.array([rewards[name] for name in self.agents], dtype=np.float32)
        return self.stack(observations), rewards, done, False, info

    def close(self):
        self.env.close()


def make_env(*, training=False):
    return SpreadSlots()


def environment_settings():
    return {"agents": 3, "horizon": 25, "local_ratio": 0.5, "step_unit": "joint",
            "observation": "local to each agent", "policy": "shared between agents"}
