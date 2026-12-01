class GridFeatures(nn.Module):
    channels = len(OBJECT_TO_IDX) + len(COLOR_TO_IDX) + 4 + 2

    def __init__(self, shape):
        super().__init__()
        x, y = torch.meshgrid(torch.linspace(-1, 1, shape[0]),
                              torch.linspace(-1, 1, shape[1]), indexing="ij")
        self.register_buffer("coordinates", torch.stack((x, y), dim=-1))

    def forward(self, grid):
        categories = grid.long()
        one_hot = nn.functional.one_hot
        return torch.cat((
            one_hot(categories[..., 0], len(OBJECT_TO_IDX)),
            one_hot(categories[..., 1], len(COLOR_TO_IDX)),
            one_hot(categories[..., 2], 4),
            self.coordinates.expand(len(grid), -1, -1, -1),
        ), dim=-1).float()
