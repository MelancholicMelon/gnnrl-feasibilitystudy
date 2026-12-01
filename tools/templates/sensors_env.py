class Task(NodeTask):
    """Place sensors to maximize newly covered demand within one road of a sensor."""

    budget = 3
    normal = "scattered demand on a ring with shortcuts"
    shift = "demand concentrated at three neighboring sites"

    def make_layout(self):
        self.order = self.np_random.permutation(self.size)
        self.edges = self.cycle(self.order, 0.15)
        if self.shifted:
            self.weights *= 0.30
            self.weights[self.order[:3]] = self.np_random.uniform(0.85, 1, 3)
        self.demand = float(self.weights.sum(dtype=np.float64))

    def covered(self, mask):
        covered = mask
        for node in self.indices(mask):
            covered |= int(self.links[node])
        return covered

    def value(self, mask):
        return self.total(self.covered(mask)) / self.demand

    def context(self, mask):
        return (self.node_bits & self.covered(mask)) != 0
