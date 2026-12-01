class Encoder(nn.Module):
    def __init__(self, observation_shape):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(int(np.prod(observation_shape)), ENCODER_FEATURES),
            nn.ReLU(),
            nn.Linear(ENCODER_FEATURES, ENCODER_FEATURES),
            nn.ReLU(),
        )

    def forward(self, observations):
        return self.layers(observations.float())
