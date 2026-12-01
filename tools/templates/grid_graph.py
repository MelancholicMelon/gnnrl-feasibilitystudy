class Encoder(nn.Module):
    def __init__(self, observation_shape):
        super().__init__()
        self.features = GridFeatures(observation_shape)
        width, height, _ = observation_shape
        x, y = torch.meshgrid(torch.arange(width), torch.arange(height), indexing="ij")
        neighbor_indices = []
        neighbor_masks = []
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nx, ny = x + dx, y + dy
            valid = (nx >= 0) & (nx < width) & (ny >= 0) & (ny < height)
            indices = nx.clamp(0, width - 1) * height + ny.clamp(0, height - 1)
            neighbor_indices.append(indices.flatten())
            neighbor_masks.append(valid.flatten())
        self.register_buffer("neighbors", torch.stack(neighbor_indices, dim=1))
        self.register_buffer("neighbor_mask", torch.stack(neighbor_masks, dim=1))
        self.input = nn.Linear(self.features.channels, 24)
        self.messages = nn.ModuleList(nn.Linear(24 * 5, 24) for _ in range(2))
        self.output = nn.Linear(48, 64)

    def forward(self, observations):
        nodes = self.input(self.features(observations).flatten(1, 2)).relu()
        for layer in self.messages:
            messages = nodes[:, self.neighbors] * self.neighbor_mask[None, :, :, None]
            nodes = layer(torch.cat((nodes, messages.flatten(2)), dim=-1)).relu()
        agent = observations[..., 0].flatten(1) == OBJECT_TO_IDX["agent"]
        local = (nodes * agent[:, :, None]).sum(dim=1)
        return self.output(torch.cat((local, nodes.mean(dim=1)), dim=-1)).relu()
