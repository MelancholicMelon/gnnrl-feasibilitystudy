class Encoder(nn.Module):
    def __init__(self, observation_shape):
        super().__init__()
        width = 32
        self.edge = nn.Linear(4, width)
        self.message = nn.Linear(2 * width, width)
        self.output = nn.Linear(3 * width, ENCODER_FEATURES)

    def forward(self, observations):
        obs = observations.float()
        size = obs.shape[1]
        current, later, available = (obs[..., size + i] for i in range(3))
        pair_features = torch.stack((
            obs[..., :size],
            current[:, :, None].expand(-1, -1, size),
            later[:, :, None].expand(-1, -1, size),
            available[:, None, :].expand(-1, size, -1),
        ), dim=-1)
        edges = self.edge(pair_features).relu()

        # Each worker summarizes its remaining choices, then sends a message to every job.
        options = (edges * available[:, None, :, None]).sum(dim=2)
        options = options / available.sum(dim=1)[:, None, None].clamp_min(1)
        messages = self.message(torch.cat((edges, options[:, :, None].expand_as(edges)), dim=-1)).relu()
        acting = (messages * current[:, :, None, None]).sum(dim=1)
        future = messages * later[:, :, None, None]
        mean = future.sum(dim=1) / later.sum(dim=1)[:, None, None].clamp_min(1)
        return self.output(torch.cat((acting, mean, future.amax(dim=1)), dim=-1)).relu()
