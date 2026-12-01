def make_model(observation_shape, actions):
    return nn.Sequential(Encoder(observation_shape), nn.Linear(ENCODER_FEATURES, actions))
