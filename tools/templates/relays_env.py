class Task(NodeTask):
    """Restore three relays to reconnect customers to a source."""

    budget = 3
    normal = "scattered outages on a ring with shortcuts"
    shift = "a bridge connects two clusters and both bridge endpoints are down"

    def make_layout(self):
        self.order = self.np_random.permutation(self.size)
        if self.shifted:
            self.edges = np.zeros((self.size, self.size), dtype=bool)
            for group in self.order.reshape(2, -1):
                self.edges[group, np.roll(group, 1)] = True
            a, b = self.order[0], self.order[5]
            self.edges[a, b] = True
            self.edges |= self.edges.T
            self.source = int(self.order[2])
            others = self.order[[1, 3, 4, 6, 7, 8, 9]]
            failed = np.concatenate(([a, b], self.np_random.choice(others, 3, replace=False)))
        else:
            self.edges = self.cycle(self.order, 0.12)
            self.source = int(self.order[0])
            failed = self.np_random.choice(self.order[1:], 5, replace=False)
        self.failed = int(self.node_bits[failed].sum())
        self.weights[self.source] = 0
        self.demand = float(self.weights.sum(dtype=np.float64))

    def legal(self, mask):
        return self.failed & ~mask

    def reachable(self, mask):
        active = (self.all_nodes ^ self.failed) | mask
        seen = 1 << self.source
        frontier = seen
        while frontier:
            next_nodes = 0
            for node in self.indices(frontier):
                next_nodes |= int(self.links[node])
            frontier = next_nodes & active & ~seen
            seen |= frontier
        return seen

    def value(self, mask):
        return self.total(self.reachable(mask)) / self.demand

    def context(self, mask):
        return (self.node_bits & self.reachable(mask)) != 0
