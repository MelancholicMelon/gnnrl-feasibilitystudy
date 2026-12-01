class Assignment(gym.Env):
    """Assign each of six workers to one distinct job to maximize total payoff."""

    size = 6

    def __init__(self, *, shifted=False):
        self.shifted = shifted
        self.action_space = gym.spaces.Discrete(self.size)
        self.observation_space = gym.spaces.Box(0, 1, (self.size, self.size + 3), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        self.payoffs = rng.uniform(0, 1, (self.size, self.size)).astype(np.float32)
        if self.shifted:
            # Two jobs are attractive to everyone. Workers differ in their alternatives.
            scarce = rng.choice(self.size, size=2, replace=False)
            self.payoffs *= 0.65
            self.payoffs[:, scarce] = rng.uniform(0.8, 1, (self.size, 2))
            for worker, job in zip(rng.permutation(self.size)[:3], rng.permutation(
                    np.setdiff1d(np.arange(self.size), scarce))[:3], strict=True):
                self.payoffs[worker, job] = rng.uniform(0.72, 0.99)
        self.worker = 0
        self.available = np.ones(self.size, dtype=np.bool_)
        self.assigned = []
        return self.observe(), {}

    def available_actions(self):
        return np.flatnonzero(self.available)

    def observe(self):
        obs = np.zeros(self.observation_space.shape, self.observation_space.dtype)
        obs[:, :self.size] = self.payoffs
        if self.worker < self.size:
            obs[self.worker, self.size] = 1
            obs[self.worker + 1:, self.size + 1] = 1
        obs[:, -1] = self.available
        return obs

    def step(self, action):
        if not self.available[action]:
            raise ValueError("Choose a job that is still available.")
        reward = float(self.payoffs[self.worker, action])
        self.available[action] = False
        self.assigned.append(int(action))
        self.worker += 1
        return self.observe(), reward, self.worker == self.size, False, {}


def make_env(*, shifted=False):
    return Assignment(shifted=shifted)


def environment_settings():
    return {"workers": 6, "jobs": 6, "available_actions_only": True,
            "training_layout": "independent uniform payoffs",
            "shifted_layout": "competition for two high-payoff jobs"}
