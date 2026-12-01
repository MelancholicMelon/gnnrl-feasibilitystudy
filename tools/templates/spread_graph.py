class Encoder(nn.Module):
    def __init__(self, observation_shape):
        super().__init__()
        if observation_shape != (18,):
            raise ValueError(f"Unexpected Simple Spread observation shape: {observation_shape}")
        self.input = nn.Linear(7, 48)
        self.receiver = nn.Linear(48, 48, bias=False)
        self.sender = nn.Linear(48, 48, bias=False)
        self.edge = nn.Linear(2, 48)
        self.output = nn.Linear(96, 64)
        types = torch.tensor([0, 1, 1, 1, 2, 2])
        self.register_buffer("types", nn.functional.one_hot(types, 3))
        self.register_buffer("adjacency", ~torch.eye(len(types), dtype=torch.bool))

    def graph(self, observations):
        obs = observations.float()
        batch = len(obs)
        # Relative positions from this agent's observation define its local graph.
        relative = torch.cat((obs.new_zeros(batch, 1, 2), obs[:, 4:14].reshape(batch, 5, 2)), dim=1)
        features = obs.new_zeros(batch, 6, 4)
        features[:, 0] = obs[:, :4]
        features[:, 1:, :2] = relative[:, 1:]
        features[:, 4:, 2:] = obs[:, 14:18].reshape(batch, 2, 2)
        edge_offsets = relative[:, None, :, :] - relative[:, :, None, :]
        return torch.cat((features, self.types.expand(batch, -1, -1)), dim=-1), edge_offsets

    def forward(self, observations):
        features, offsets = self.graph(observations)
        nodes = self.input(features).relu()
        count = nodes.shape[1]
        messages = (
            self.receiver(nodes)[:, :, None] + self.sender(nodes)[:, None, :] + self.edge(offsets)
        ).relu()
        messages = (messages * self.adjacency[None, :, :, None]).sum(dim=2) / (count - 1)
        return self.output(torch.cat((messages[:, 0], messages[:, 1:].mean(dim=1)), dim=-1)).relu()
