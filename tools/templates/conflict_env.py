class Task(NodeTask):
    """Choose up to four projects. Adjacent projects cannot both be selected."""

    budget = 4
    normal = "sparse conflicts on a ring with shortcuts"
    shift = "denser conflicts around high-value projects"

    def make_layout(self):
        self.order = self.np_random.permutation(self.size)
        self.edges = self.cycle(self.order, 0.09)
        if self.shifted:
            hubs = self.order[[0, self.size // 2]]
            for hub in hubs:
                others = self.np_random.choice(np.setdiff1d(self.order, hub), 6, replace=False)
                self.edges[hub, others] = self.edges[others, hub] = True
            self.weights[hubs] = self.np_random.uniform(.86, 1, len(hubs))

    def legal(self, mask):
        blocked = mask
        for node in self.indices(mask):
            blocked |= int(self.links[node])
        return self.all_nodes ^ blocked

    def value(self, mask):
        return self.total(mask)

    def context(self, mask):
        return (self.node_bits & (self.all_nodes ^ self.legal(mask)) & ~mask) != 0
