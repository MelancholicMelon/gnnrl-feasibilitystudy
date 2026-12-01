class ActionScores(nn.Linear):
    def forward(self, features):
        return super().forward(features).squeeze(-1)


class NodeValues(nn.Sequential):
    def forward(self, observations):
        scores = super().forward(observations)
        available = observations[..., 2] > 0
        # Keep terminal scores finite for the Bellman target.
        invalid = ~available & available.any(dim=1, keepdim=True)
        return scores.masked_fill(invalid, torch.finfo(scores.dtype).min)


def make_model(observation_shape, actions):
    return NodeValues(Encoder(observation_shape), ActionScores(ENCODER_FEATURES, 1))
