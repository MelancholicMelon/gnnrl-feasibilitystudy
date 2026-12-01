class Routing(gym.Env):
    """Route to a marked destination. The three actions take the three local exits."""

    size = 10
    horizon = 12
    step_cost = 0.06

    def __init__(self, *, shifted=False):
        self.shifted = shifted
        self.action_space = gym.spaces.Discrete(3)
        self.observation_space = gym.spaces.Box(0, 1, (self.size, 5 + self.size), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        labels = rng.permutation(self.size)
        self.layout = labels.reshape(2, -1) if self.shifted else labels.reshape(1, -1)
        cycles = np.stack((self.layout, np.roll(self.layout, -1, axis=1)), axis=-1).reshape(-1, 2)
        edges = np.zeros((self.size, self.size), dtype=np.bool_)
        edges[cycles[:, 0], cycles[:, 1]] = True
        edges |= edges.T

        def match(group):
            # Pick a perfect matching that does not duplicate any cycle edge.
            while True:
                pairs = rng.permutation(group).reshape(-1, 2)
                if not edges[pairs[:, 0], pairs[:, 1]].any():
                    edges[pairs[:, 0], pairs[:, 1]] = True
                    edges[pairs[:, 1], pairs[:, 0]] = True
                    return

        if self.shifted:
            left, right = (rng.permutation(group) for group in self.layout)
            edges[left[0], right[0]] = edges[right[0], left[0]] = True
            match(left[1:])
            match(right[1:])
        else:
            match(labels)
        self.exits = np.stack([rng.permutation(np.flatnonzero(row)) for row in edges])
        self.edges = edges
        self.goal = int(rng.integers(self.size))
        self.distances = np.full(self.size, self.size, dtype=np.int64)
        self.distances[self.goal] = 0
        queue = [self.goal]
        for source in queue:
            for target in self.exits[source]:
                if self.distances[target] == self.size:
                    self.distances[target] = self.distances[source] + 1
                    queue.append(target)
        self.node = int(rng.choice(np.flatnonzero(self.distances >= 2)))
        self.start = self.node
        self.path = [self.node]
        return self.observe(), {"optimal_hops": int(self.distances[self.node])}

    def observe(self):
        obs = np.zeros(self.observation_space.shape, self.observation_space.dtype)
        obs[self.node, 0] = 1
        obs[self.goal, 1] = 1
        obs[self.exits[self.node], np.arange(2, 5)] = 1
        obs[:, 5:] = self.edges
        return obs

    def step(self, action):
        self.node = int(self.exits[self.node, action])
        self.path.append(self.node)
        arrived = self.node == self.goal
        timed_out = not arrived and len(self.path) - 1 == self.horizon
        return self.observe(), float(arrived) - self.step_cost, arrived, timed_out, {}


def make_env(*, shifted=False):
    return Routing(shifted=shifted)


def environment_settings():
    return {"nodes": 10, "exits_per_node": 3, "horizon": 12, "step_cost": 0.06,
            "training_layout": "cycle with randomly matched shortcuts",
            "shifted_layout": "two cycles joined by one bridge"}
