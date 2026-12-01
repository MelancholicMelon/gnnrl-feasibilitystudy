class CrossingReward(gym.Wrapper):
    """Give arrival and collision more weight during training."""

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        arrived = info["rewards"]["arrived_reward"]
        reward += 2.0 * arrived - 4.0 * info["crashed"]
        return observation, reward, terminated, truncated, info


def make_env(*, training=False):
    import highway_env

    env = gym.make(ENV_ID)

    def transform(rows):
        rows = rows.astype(np.float32)
        present = rows[:, :1]
        relative_motion = (rows[:, 1:5] - rows[:1, 1:5]) * present
        return np.concatenate((rows, relative_motion), axis=1)

    width, channels = env.observation_space.shape
    space = gym.spaces.Box(-np.inf, np.inf, (width, channels + 4), dtype=np.float32)
    env = gym.wrappers.TransformObservation(env, transform, space)
    return CrossingReward(env) if training else env


def environment_settings():
    return {
        "training_reward": "native + 2 for arrival − 4 for collision",
        "evaluation_reward": "native",
        "observation": "normalized kinematics with relative motion",
        "target": "Double DQN",
    }
