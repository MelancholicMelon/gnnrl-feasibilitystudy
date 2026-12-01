def make_env(*, training=False):
    return GymSlots(gym.make(ENV_ID))


def environment_settings():
    return {"observation": "default Reacher-v5 state", "actions": "clipped Gaussian"}
