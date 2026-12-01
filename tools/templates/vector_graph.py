class Encoder(nn.Module):
    def __init__(self, observation_shape):
        super().__init__()
        if observation_shape != (max(max(row) for row in NODE_FEATURES) + 1,):
            raise ValueError(f"Unexpected observation shape: {observation_shape}")
        indices = torch.tensor(NODE_FEATURES)
        self.register_buffer("feature_indices", indices.clamp_min(0))
        self.register_buffer("feature_mask", indices >= 0)
        self.register_buffer("node_types", torch.eye(len(NODE_FEATURES)))
        adjacency = torch.eye(len(NODE_FEATURES)).roll(1, dims=0)
        adjacency = torch.maximum(adjacency, adjacency.T)
        # This is a chain, so remove the wraparound edge for Reacher.
        if len(NODE_FEATURES) > 2:
            adjacency[0, -1] = adjacency[-1, 0] = 0
        self.register_buffer("neighbors", adjacency / adjacency.sum(dim=1, keepdim=True))
        self.input = nn.Linear(indices.shape[1] + len(NODE_FEATURES), GRAPH_NODE_WIDTH)
        self.message = nn.Linear(GRAPH_PAIR_WIDTH, GRAPH_NODE_WIDTH)
        self.output = nn.Linear(GRAPH_NODE_WIDTH * len(NODE_FEATURES), GRAPH_WIDTH)

    def graph(self, observations):
        measurements = observations.float()[:, self.feature_indices] * self.feature_mask
        types = self.node_types.expand(len(observations), -1, -1)
        return torch.cat((measurements, types), dim=-1)

    def forward(self, observations):
        nodes = self.input(self.graph(observations)).relu()
        messages = self.neighbors @ nodes
        nodes = self.message(torch.cat((nodes, messages), dim=-1)).relu()
        return self.output(nodes.flatten(1)).relu()
