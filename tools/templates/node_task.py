class NodeTask(gym.Env):
    """Base environment for tasks that choose one admissible graph node per move."""

    size = 10
    feature_count = 5
    directed = False
    node_bits = np.left_shift(1, np.arange(size))
    all_nodes = (1 << size) - 1

    def __init__(self, *, shifted=False):
        self.shifted = shifted
        self.action_space = gym.spaces.Discrete(self.size)
        self.observation_space = gym.spaces.Box(
            0, 1, (self.size, self.feature_count + self.size), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.weights = self.np_random.uniform(0.2, 1, self.size).astype(np.float32)
        self.make_layout()
        self.links = self.edges.astype(np.int64) @ self.node_bits
        self.chosen = []
        self.mask = 0
        return self.observe(), {}

    def cycle(self, order, density):
        edges = np.eye(self.size, dtype=bool)[order].T @ np.eye(self.size, dtype=bool)[np.roll(order, 1)]
        shortcuts = np.triu(self.np_random.random((self.size, self.size)) < density, k=1)
        edges |= shortcuts
        return edges | edges.T

    def indices(self, mask):
        return np.flatnonzero((self.node_bits & mask) != 0)

    def total(self, mask):
        return float(self.weights[self.indices(mask)].sum(dtype=np.float64))

    def available_actions(self):
        return self.indices(self.legal(self.mask))

    def legal(self, mask):
        return self.all_nodes ^ mask

    def observe(self):
        observation = np.zeros(self.observation_space.shape, dtype=np.float32)
        observation[:, 0] = self.weights
        observation[self.indices(self.mask), 1] = 1
        if self.mask.bit_count() < self.budget:
            observation[self.available_actions(), 2] = 1
        observation[:, 3] = self.context(self.mask)
        observation[:, 4] = 1 - self.mask.bit_count() / self.budget
        observation[:, self.feature_count:] = self.edges
        return observation

    def immediate(self, mask, node):
        return self.value(mask | (1 << node)) - self.value(mask)

    def step(self, action):
        if not self.action_space.contains(action) or not self.legal(self.mask) & (1 << action):
            raise ValueError("Choose an available node.")
        action = int(action)
        reward = self.immediate(self.mask, action)
        self.mask |= 1 << action
        self.chosen.append(action)
        done = len(self.chosen) == self.budget or not self.legal(self.mask)
        return self.observe(), reward, done, False, {}

    def exact_return(self):
        from functools import cache

        @cache
        def best(mask):
            legal = self.legal(mask)
            if mask.bit_count() == self.budget or not legal:
                return 0.0
            return max(self.immediate(mask, int(node)) + best(mask | (1 << int(node)))
                       for node in self.indices(legal))

        return best(0)


def make_env(*, shifted=False):
    return Task(shifted=shifted)


def environment_settings():
    return {"nodes": NodeTask.size, "moves": Task.budget, "normal": Task.normal, "shift": Task.shift}
