class Encoder(nn.Module):
    def __init__(self, observation_shape):
        super().__init__()
        self.features = GridFeatures(observation_shape)
        self.layers = nn.Sequential(
            nn.Conv2d(self.features.channels, 24, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(24, 24, 3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(24 * observation_shape[0] * observation_shape[1], 64),
            nn.ReLU(),
        )

    def forward(self, observations):
        return self.layers(self.features(observations).permute(0, 3, 1, 2).contiguous())
