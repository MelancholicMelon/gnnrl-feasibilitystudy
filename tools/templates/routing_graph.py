class Encoder(nn.Module):
    def __init__(self, observation_shape):
        super().__init__()
        width = 24
        self.input = nn.Linear(5, width)
        self.messages = nn.ModuleList(nn.Linear(2 * width, width) for _ in range(3))
        self.output = nn.Linear(width, ENCODER_FEATURES)

    def forward(self, observations):
        obs = observations.float()
        # All nodes have exactly three neighbors. Gather only those rows.
        edges = obs[..., 5:].topk(3, dim=-1).indices
        batch = torch.arange(len(obs), device=obs.device)[:, None, None]
        nodes = self.input(obs[..., :5]).relu()
        for layer in self.messages:
            neighbor_max = nodes[batch, edges].amax(dim=2)
            nodes = layer(torch.cat((nodes, neighbor_max), dim=-1)).relu()
        # Each action takes one exit. The same readout scores all exit nodes.
        destinations = obs[..., 2:5].transpose(1, 2) @ nodes
        return self.output(destinations).relu()
