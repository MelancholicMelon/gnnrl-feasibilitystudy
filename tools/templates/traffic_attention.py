class Encoder(nn.Module):
    def __init__(self, observation_shape):
        super().__init__()
        width = ENCODER_FEATURES
        self.embed = nn.Sequential(nn.Linear(observation_shape[1], width), nn.ReLU(),
                                   nn.Linear(width, width), nn.ReLU())
        self.attention = nn.MultiheadAttention(width, 2, batch_first=True)
        self.readout = nn.Sequential(nn.Linear(width, width), nn.ReLU())

    def forward(self, observations):
        vehicles = self.embed(observations)
        ego = vehicles[:, :1]
        padding = observations[:, :, 0] == 0
        # Only the controlled vehicle queries the table, with two attention heads.
        context, _ = self.attention(ego, vehicles, vehicles, key_padding_mask=padding,
                                    need_weights=False)
        return self.readout((ego + context).squeeze(1))
