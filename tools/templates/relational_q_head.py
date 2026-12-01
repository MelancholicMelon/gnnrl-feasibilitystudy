class SharedActionValues(nn.Linear):
    """A single scorer applied to each candidate's feature vector."""

    def forward(self, features):
        return super().forward(features).squeeze(-1)


class AssignmentValues(nn.Sequential):
    def forward(self, observations):
        scores = super().forward(observations)
        available = observations[..., -1] > 0
        # At the terminal observation there are no candidates and the target ignores these scores.
        invalid = ~available & available.any(dim=1, keepdim=True)
        return scores.masked_fill(invalid, torch.finfo(scores.dtype).min)


def make_model(observation_shape, actions):
    head = SharedActionValues(ENCODER_FEATURES, 1) if VARIANT == "gnn" else nn.Linear(ENCODER_FEATURES, actions)
    policy = AssignmentValues if BENCHMARK == "job_assignment" else nn.Sequential
    return policy(Encoder(observation_shape), head)
