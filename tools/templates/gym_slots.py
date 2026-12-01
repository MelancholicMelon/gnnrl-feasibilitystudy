class GymSlots:
    """Give single-agent Gymnasium observations the same agent axis as IPPO."""

    agents_per_env = 1

    def __init__(self, env, *, image=False):
        self.env = env
        self.action_space = env.action_space
        self.image = image

    def agent_observation(self, observation):
        data = observation["image"] if self.image else observation
        return data[None]

    def reset(self, seed=None):
        observation, info = self.env.reset(seed=seed)
        return self.agent_observation(observation), info

    def step(self, actions):
        action = actions[0]
        if isinstance(self.action_space, gym.spaces.Box):
            action = np.clip(action, self.action_space.low, self.action_space.high)
        else:
            action = int(action)
        observation, reward, terminated, truncated, info = self.env.step(action)
        return (self.agent_observation(observation), np.array([reward], dtype=np.float32),
                terminated, truncated, info)

    def close(self):
        self.env.close()
