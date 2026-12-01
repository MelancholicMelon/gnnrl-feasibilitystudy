def make_env():
    import highway_env  # Registers the environments with Gymnasium.

    env = gym.make(ENV_ID)
    observation = env.unwrapped.config["observation"] | {
        "absolute": True,
        "normalize": False,
        "order": "sorted",
    }
    env.unwrapped.configure({"observation": observation})
    columns = observation.get("features", ["presence", "x", "y", "vx", "vy"])
    scales = {"x": 100.0, "y": 100.0, "vx": 20.0, "vy": 20.0}
    scale = np.array([scales.get(column, 1.0) for column in columns], dtype=np.float32)
    env.reset()

    def transform(rows):
        rows = rows.astype(np.float32) / scale
        if BENCHMARK == "highway_fast":
            # Progress on the road does not change the task. Preserve the lane coordinate.
            rows[:, 1] = (rows[:, 1] - rows[0, 1]) * rows[:, 0]
        return rows

    space = gym.spaces.Box(-np.inf, np.inf, env.observation_space.shape, dtype=np.float32)
    return gym.wrappers.TransformObservation(env, transform, space)


def environment_settings():
    coordinates = "ego-relative x, absolute y" if BENCHMARK == "highway_fast" else "absolute"
    return {"coordinates": coordinates, "position_scale_m": 100, "velocity_scale_mps": 20,
            "vehicle_order": "sorted by distance from ego"}
