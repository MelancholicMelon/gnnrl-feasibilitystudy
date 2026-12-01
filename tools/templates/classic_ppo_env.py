def make_env(*, training=False):
    return GymSlots(gym.make(ENV_ID))


def environment_settings():
    return {}
