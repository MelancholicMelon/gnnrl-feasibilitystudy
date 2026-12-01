class Encoder(nn.Module):
    def __init__(self, observation_shape):
        super().__init__()
        self.input = nn.Linear(observation_shape[1] + 1, 48)
        self.message = nn.Linear(96, 48)
        self.output = nn.Linear(96, 64)

    @staticmethod
    def graph(rows):
        present = rows[:, :, 0] > 0
        xy = rows[:, :, 1:3]
        offsets = xy[:, :, None, :] - xy[:, None, :, :]
        close = offsets.square().sum(dim=-1) <= 0.6**2
        self_edges = torch.eye(rows.shape[1], dtype=torch.bool, device=rows.device)
        adjacency = close & present[:, :, None] & present[:, None, :] & ~self_edges
        return present, adjacency

    def forward(self, observations):
        rows = observations.float()
        present, adjacency = self.graph(rows)
        ego = torch.zeros_like(rows[:, :, :1])
        ego[:, 0] = 1
        nodes = self.input(torch.cat((rows, ego), dim=-1)).relu()
        weights = adjacency.to(nodes.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1)
        nodes = self.message(torch.cat((nodes, weights @ nodes), dim=-1)).relu()
        pooled = (nodes * present[:, :, None]).sum(dim=1) / present.sum(dim=1, keepdim=True).clamp_min(1)
        return self.output(torch.cat((nodes[:, 0], pooled), dim=-1)).relu()
