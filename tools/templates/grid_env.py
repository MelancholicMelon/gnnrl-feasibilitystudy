from minigrid.core.constants import COLOR_TO_IDX, OBJECT_TO_IDX
from minigrid.wrappers import FullyObsWrapper


class TrainingReward(gym.Wrapper):
    """Add progress signals during training; evaluate on the original reward."""

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.distance = self.goal_distance()
        self.picked_key = False
        self.opened_door = False
        return observation, info

    def goal_distance(self):
        env = self.unwrapped
        x, y = env.agent_pos
        return abs(env.width - 2 - x) + abs(env.height - 2 - y)

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        if BENCHMARK in ("minigrid_empty", "minigrid_dynamic_obstacles"):
            distance = self.goal_distance()
            reward += 0.04 * (self.distance - distance) - 0.004
            self.distance = distance
        else:
            env = self.unwrapped
            carrying = env.carrying
            if not self.picked_key and carrying is not None and carrying.type == "key":
                self.picked_key = True
                reward += 0.25
            if not self.opened_door and any(cell and cell.type == "door" and cell.is_open
                                            for cell in env.grid.grid):
                self.opened_door = True
                reward += 0.35
        return observation, reward, terminated, truncated, info


def make_env(*, training=False):
    env = gym.make(ENV_ID)
    if training:
        env = TrainingReward(env)
    return GymSlots(FullyObsWrapper(env), image=True)


def environment_settings():
    reward = {
        "minigrid_empty": "native + 0.04 × Manhattan progress − 0.004 per step",
        "minigrid_dynamic_obstacles": "native + 0.04 × Manhattan progress − 0.004 per step",
        "minigrid_doorkey": "native + 0.25 for first key pickup + 0.35 for first door opening",
    }.get(BENCHMARK, "native")
    return {"observation": "FullyObsWrapper symbolic grid", "mission": "fixed per task",
            "training_reward": reward, "evaluation_reward": "native"}
