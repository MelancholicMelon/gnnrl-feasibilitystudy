class Task(NodeTask):
    """Complete up to five tasks, with prerequisites and a premium for earlier work."""

    budget = 5
    directed = True
    normal = "short prerequisite chains"
    shift = "two long chains with valuable jobs near the end"

    def make_layout(self):
        self.order = self.np_random.permutation(self.size)
        self.edges = np.zeros((self.size, self.size), dtype=bool)
        if self.shifted:
            for chain in self.order.reshape(2, -1):
                self.edges[chain[:-1], chain[1:]] = True
            self.weights *= 0.54
            self.weights[self.order[[3, 4, 8, 9]]] = self.np_random.uniform(0.83, 1, 4)
        else:
            for i in range(2, self.size):
                if self.np_random.random() < .75:
                    parents = self.order[max(0, i - 4):i]
                    count = int(self.np_random.choice((1, 2), p=(.8, .2)))
                    prior = self.np_random.choice(parents, count, replace=False)
                    self.edges[prior, self.order[i]] = True
        self.prerequisites = self.edges.T.astype(np.int64) @ self.node_bits

    def legal(self, mask):
        ready = (self.prerequisites & ~mask) == 0
        return int(self.node_bits[ready].sum()) & ~mask

    def immediate(self, mask, node):
        return float(self.weights[node]) * (1 - .16 * mask.bit_count())

    def context(self, mask):
        pending = self.edges[self.indices(self.all_nodes ^ mask)].sum(axis=0)
        prerequisites = self.edges.sum(axis=0)
        return 1 - pending / np.maximum(prerequisites, 1)
