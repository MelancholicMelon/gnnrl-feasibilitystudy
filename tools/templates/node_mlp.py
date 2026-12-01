class Encoder(nn.Module):
    """Read the whole observation with dense layers, then score each candidate."""

    def __init__(self, observation_shape):
        super().__init__()
        width = 48
        self.layers = nn.Sequential(
            nn.Flatten(), nn.Linear(int(np.prod(observation_shape)), width), nn.ReLU(),
            nn.Linear(width, width), nn.ReLU(),
        )
        self.output = nn.Linear(width + NodeTask.feature_count, ENCODER_FEATURES)

    def forward(self, observations):
        nodes = observations[..., :NodeTask.feature_count]
        context = self.layers(observations)[:, None].expand(-1, observations.shape[1], -1)
        return self.output(torch.cat((nodes, context), dim=-1)).relu()
