class Encoder(nn.Module):
    """Pass messages along incoming and outgoing edges before scoring each node."""

    def __init__(self, observation_shape):
        super().__init__()
        width = 32
        self.input = nn.Linear(NodeTask.feature_count, width)
        self.messages = nn.ModuleList(nn.Linear(3 * width, width) for _ in range(3))
        self.output = nn.Linear(2 * width, ENCODER_FEATURES)

    def forward(self, observations):
        edges = observations[..., NodeTask.feature_count:]
        outgoing = edges / edges.sum(dim=2, keepdim=True).clamp_min(1)
        incoming = edges.transpose(1, 2)
        incoming = incoming / incoming.sum(dim=2, keepdim=True).clamp_min(1)
        nodes = self.input(observations[..., :NodeTask.feature_count]).relu()
        for layer in self.messages:
            messages = torch.cat((nodes, outgoing @ nodes, incoming @ nodes), dim=-1)
            nodes = layer(messages).relu()
        context = nodes.mean(dim=1, keepdim=True).expand_as(nodes)
        return self.output(torch.cat((nodes, context), dim=-1)).relu()
