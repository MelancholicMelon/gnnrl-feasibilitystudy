"""Watch the two trained policies on the same environment seed."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from importlib.util import module_from_spec, spec_from_file_location
from math import ceil, cos, sin, tau
import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from run_matrix import LAYOUT_FAMILIES, LAYOUT_SEEDS, ROOT, TEST_SEED_START, VARIANTS, benchmarks

if TYPE_CHECKING:
    from pygame import Surface


DOCS = ROOT / "docs" / "benchmarks"
WIDTH, HEIGHT = 348, 224
INK = "#243140"
MUTED = "#555d66"
PAPER = "#faf7f0"
WASH = "#eee9df"
SURFACE = "#fffdfa"
BLUE = "#255c88"
RUST = "#a54b25"
# Step caps bound replay time even for unsuccessful policies.
PLAYBACK = {
    "cartpole": (500, 16), "acrobot": (180, 16),
    "minigrid_empty": (45, 5), "minigrid_dynamic_obstacles": (70, 6),
    "minigrid_doorkey": (90, 5), "highway_fast": (30, 12),
    "highway_merge": (35, 14), "highway_intersection": (16, 14),
    "reacher": (50, 20), "simple_spread": (25, 9),
    "graph_routing": (12, 3), "job_assignment": (6, 2),
    "sensor_placement": (3, 2), "relay_repair": (3, 2), "task_scheduling": (5, 2),
    "conflict_selection": (4, 2),
}
NODE_LABELS = {
    "sensor_placement": ("Site", "Covered", "Place a sensor"),
    "relay_repair": ("Relay", "Connected", "Repair a relay"),
    "task_scheduling": ("Task", "Prerequisites met", "Choose a ready task"),
    "conflict_selection": ("Project", "Blocked", "Choose a compatible project"),
}
STATUS = {"success": "Success", "failure": "Failed", "collision": "Collision",
          "timeout": "Time limit", "": "Episode complete"}


@dataclass
class Frame:
    surface: Surface
    step: int
    reward: float
    status: str = ""


def load_script(benchmark, variant):
    path = ROOT / "benchmarks" / benchmark / f"{variant}.py"
    spec = spec_from_file_location(f"{benchmark}_{variant}", path)
    script = module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


def road_renderer(pg, env, benchmark):
    from highway_env.road.graphics import RoadGraphics, WorldSurface

    view = WorldSurface((WIDTH, HEIGHT), 0, pg.Surface((WIDTH, HEIGHT)))
    view.scaling = {"highway_fast": 5.0, "highway_merge": 3.0,
                    "highway_intersection": 3.1}[benchmark]
    view.centering_position = (0.5, 0.53)

    def draw():
        ego = env.vehicle.position
        # Show more of the approaching traffic near the intersection.
        center = ego * 0.42 if benchmark == "highway_intersection" else ego + (18, 0)
        view.move_display_window_to(center)
        RoadGraphics.display(env.road, view)
        RoadGraphics.display_road_objects(env.road, view, offscreen=True)
        RoadGraphics.display_traffic(env.road, view, simulation_frequency=env.config["simulation_frequency"],
                                     offscreen=True)
        position = view.pos2pix(*ego)
        pg.draw.circle(view, "#ffffff", position, 13, 2)
        return view.copy()

    return draw


def fit(pg, source, bounds, *, smooth=True):
    scale = min(bounds.width / source.get_width(), bounds.height / source.get_height())
    size = tuple(max(1, round(value * scale)) for value in source.get_size())
    resize = pg.transform.smoothscale if smooth else pg.transform.scale
    return resize(source, size)


def grid_frame(pg, env):
    tile = 48
    canvas = pg.Surface((env.width * tile, env.height * tile))
    canvas.fill(PAPER)
    for y in range(env.height):
        for x in range(env.width):
            bounds = pg.Rect(x * tile + 1, y * tile + 1, tile - 2, tile - 2)
            center = bounds.center
            item = env.grid.get(x, y)
            if item is None:
                pg.draw.rect(canvas, WASH, bounds, border_radius=4)
            elif item.type == "wall":
                pg.draw.rect(canvas, "#454f5e", bounds, border_radius=4)
            elif item.type == "goal":
                pg.draw.rect(canvas, "#367648", bounds, border_radius=4)
                pg.draw.circle(canvas, PAPER, center, 13, 3)
            elif item.type == "ball":
                pg.draw.rect(canvas, WASH, bounds, border_radius=4)
                pg.draw.circle(canvas, "#3c69a8", center, 15)
                pg.draw.circle(canvas, "#a5c1e6", (center[0] - 4, center[1] - 4), 4)
            elif item.type == "key":
                pg.draw.rect(canvas, WASH, bounds, border_radius=4)
                pg.draw.circle(canvas, "#9a671d", (center[0] - 9, center[1]), 7, 4)
                pg.draw.line(canvas, "#9a671d", center, (center[0] + 13, center[1]), 4)
                pg.draw.line(canvas, "#9a671d", (center[0] + 10, center[1]),
                             (center[0] + 10, center[1] + 7), 4)
            elif item.type == "door":
                pg.draw.rect(canvas, WASH, bounds, border_radius=4)
                door = bounds.inflate(-8, -6)
                if item.is_open:
                    door.width = 7
                pg.draw.rect(canvas, "#ac7628", door, border_radius=3)
                if not item.is_open:
                    pg.draw.circle(canvas, "#fbf4df", (door.right - 8, center[1]), 3)
    x, y = env.agent_pos
    center = pg.Vector2((x + .5) * tile, (y + .5) * tile)
    points = [center + pg.Vector2(dx, dy).rotate(env.agent_dir * 90)
              for dx, dy in ((18, 0), (-12, -13), (-12, 13))]
    pg.draw.polygon(canvas, "#ad3d33", points)
    pg.draw.polygon(canvas, "#fbf3e9", points, 2)
    return canvas


def routing_positions(layout):
    positions = {}
    groups = len(layout)
    for group, nodes in enumerate(layout):
        center = WIDTH * (group + .5) / groups
        for index, node in enumerate(nodes):
            angle = tau * index / len(nodes) - tau / 4
            positions[node] = (round(center + (62 if groups == 2 else 113) * cos(angle)),
                               round(106 + 68 * sin(angle)))
    return positions


def node_task_positions(env, name):
    if env.directed:
        return {node: (42 + 66 * (i % 5), 69 + 73 * (i // 5)) for i, node in enumerate(env.order)}
    group_count = 2 if name == "relay_repair" and env.shifted else 1
    return routing_positions(env.order.reshape(group_count, -1))


def layout_renderer(pg, env, family, name):
    pg.font.init()
    font = pg.font.Font(None, 20)
    small = pg.font.Font(None, 17)

    def label(surface, text, position, *, color=INK, face=font):
        image = face.render(text, True, color)
        surface.blit(image, image.get_rect(center=position))

    def routing(surface):
        positions = routing_positions(env.layout)
        for a, b in zip(*np.nonzero(np.triu(env.edges, k=1)), strict=True):
            pg.draw.line(surface, "#a9a196", positions[a], positions[b], 1)
        if len(env.path) > 1:
            pg.draw.lines(surface, BLUE, False, [positions[node] for node in env.path], 3)
        exits = {node: port + 1 for port, node in enumerate(env.exits[env.node])}
        for node, position in positions.items():
            fill = BLUE if node == env.node else "#f4d391" if node == env.goal else SURFACE
            pg.draw.circle(surface, fill, position, 15)
            pg.draw.circle(surface, INK, position, 15, 1)
            label(surface, str(node + 1), position, color=SURFACE if node == env.node else INK)
            if node in exits and env.node != env.goal:
                x, y = position
                pg.draw.circle(surface, RUST, (x + 14, y - 12), 8)
                label(surface, str(exits[node]), (x + 14, y - 12), color=SURFACE, face=small)
        label(surface, f"Start {env.start + 1} · Goal {env.goal + 1} · Best route {env.distances[env.start]} moves",
              (WIDTH // 2, 17))
        label(surface, "Blue: current node and trail · numbered dots: exits", (WIDTH // 2, 207), face=small)

    def assignment(surface):
        left, top = 71, 45
        column, row = 42, 24
        for job in range(env.size):
            x = left + job * column + column // 2
            label(surface, f"J{job + 1}", (x, top - 10), color=INK if env.available[job] else MUTED, face=small)
        for worker in range(env.size):
            y = top + worker * row
            current = worker == env.worker
            if current:
                pg.draw.rect(surface, "#e7edf3", (14, y, left - 16, row - 1))
            label(surface, f"W{worker + 1}", (43, y + row // 2), color=BLUE if current else INK, face=small)
            for job in range(env.size):
                payoff = float(env.payoffs[worker, job])
                selected = worker < len(env.assigned) and env.assigned[worker] == job
                if selected:
                    fill = RUST
                elif env.available[job] and worker >= env.worker:
                    fill = tuple(round(a + payoff * (b - a)) for a, b in zip(
                        (249, 244, 234), (173, 194, 211), strict=True))
                else:
                    fill = WASH
                x = left + job * column
                pg.draw.rect(surface, fill, (x, y, column - 2, row - 2))
                label(surface, f"{payoff:.2f}", (x + column // 2, y + row // 2),
                      color=SURFACE if selected else INK, face=small)
        title = f"Worker {env.worker + 1} picks next" if env.worker < env.size else "All workers assigned"
        label(surface, title, (WIDTH // 2, 17))
        total = sum(float(env.payoffs[worker, job]) for worker, job in enumerate(env.assigned))
        label(surface, f"Assignment payoff so far: {total:.2f}", (WIDTH // 2, 207))

    def node_choice(surface):
        positions = node_task_positions(env, name)
        available = set(env.available_actions()) if len(env.chosen) < env.budget else set()
        context = env.context(env.mask)
        edges = env.edges if env.directed else np.triu(env.edges, k=1)
        for a, b in zip(*np.nonzero(edges), strict=True):
            start = pg.Vector2(positions[a])
            end = pg.Vector2(positions[b])
            pg.draw.line(surface, "#a9a196", start, end, 1)
            if env.directed:
                vector = (end - start).normalize()
                point = end - 18 * vector
                pg.draw.polygon(surface, MUTED, (point, point - 6 * vector.rotate(28),
                                                      point - 6 * vector.rotate(-28)))
        for node, (x, y) in positions.items():
            picked = node in env.chosen
            fill = RUST if picked else "#ead6a9" if context[node] >= 1 else SURFACE
            pg.draw.circle(surface, fill, (x, y), 15)
            pg.draw.circle(surface, BLUE if node in available else MUTED, (x, y), 15,
                           2 if node in available else 1)
            text = "S" if getattr(env, "source", None) == node else str(node + 1)
            label(surface, text, (x, y), color=SURFACE if picked else INK)
            label(surface, f"{env.weights[node]:.2f}", (x, y + 23), face=small)
        remaining = env.budget - len(env.chosen)
        _, state, instruction = NODE_LABELS[name]
        label(surface, f"{instruction} · {remaining} moves left", (WIDTH // 2, 17))
        label(surface, f"Blue ring: available · rust: chosen · gold: {state.lower()}",
              (WIDTH // 2, 207), face=small)

    def draw():
        surface = pg.Surface((WIDTH, HEIGHT))
        surface.fill(PAPER)
        if family == "routing":
            routing(surface)
        elif family == "assignment":
            assignment(surface)
        else:
            node_choice(surface)
        return surface

    return draw


def environment_renderer(pg, env, benchmark, family):
    """Read simulator state for display. Policy observations still come from the training script."""
    raw = env.env.unwrapped if hasattr(env, "agents_per_env") else env.unwrapped
    if family == "traffic":
        return raw, road_renderer(pg, raw, benchmark)
    if family == "grid":
        return raw, lambda: grid_frame(pg, raw)
    if family in LAYOUT_FAMILIES:
        return raw, layout_renderer(pg, raw, family, benchmark)

    def draw():
        # Draw at double resolution so joints and thin lines stay legible in the GIF.
        canvas = pg.Surface((WIDTH * 2, HEIGHT * 2))
        canvas.fill(PAPER)

        def point(x, y):
            return round(x * 2), round(y * 2)

        def line(color, start, end, width=1):
            pg.draw.line(canvas, color, point(*start), point(*end), width * 2)

        def circle(color, position, radius, width=0):
            pg.draw.circle(canvas, color, point(*position), radius * 2, width * 2)

        def arm(points, color):
            for start, end in zip(points, points[1:]):
                line(color, start, end, 6)
            for position in points:
                circle(INK, position, 5)
                circle("#ffffff", position, 2)

        if benchmark == "cartpole":
            x, _, angle, _ = raw.state
            cart_x = WIDTH / 2 + x * 59
            rail_y = 177
            line("#8c8377", (22, rail_y + 8), (WIDTH - 22, rail_y + 8), 2)
            for tick in range(-2, 3):
                tick_x = WIDTH / 2 + tick * 59
                line("#8c8377", (tick_x, rail_y + 8), (tick_x, rail_y + 15))
            for offset in (-10, 10):
                circle(INK, (cart_x + offset, rail_y + 3), 5)
            pg.draw.rect(canvas, BLUE, (round((cart_x - 21) * 2), (rail_y - 13) * 2, 84, 31),
                         border_radius=8)
            pivot = (cart_x, rail_y - 10)
            end = (cart_x + 110 * sin(angle), rail_y - 10 - 110 * cos(angle))
            arm((pivot, end), RUST)
        elif benchmark == "acrobot":
            first, second, _, _ = raw.state
            pivot = (WIDTH / 2, 109)
            joint = (pivot[0] + 48 * sin(first), pivot[1] + 48 * cos(first))
            tip = (joint[0] + 48 * sin(first + second), joint[1] + 48 * cos(first + second))
            for start in range(19, WIDTH - 24, 12):
                line("#748190", (start, 61), (start + 6, 61))
            arm((pivot, joint, tip), BLUE)
        elif family == "reacher":
            def location(body):
                x, y, _ = raw.data.body(body).xpos
                return WIDTH / 2 + x * 445, HEIGHT / 2 - y * 445

            circle("#d2c8ba", (WIDTH / 2, HEIGHT / 2), 94, 1)
            target = location("target")
            circle("#d9b5a1", target, 12)
            circle(RUST, target, 9, 2)
            arm(tuple(location(name) for name in ("body0", "body1", "fingertip")), BLUE)
        else:
            # A single viewport is used for both teams, so their positions can be compared.
            world = raw.world
            scale = 48
            for entity in world.landmarks + world.agents:
                x, y = entity.state.p_pos
                position = (WIDTH / 2 + x * scale, HEIGHT / 2 - y * scale)
                if entity in world.landmarks:
                    circle("#e9e2d7", position, 11)
                    circle("#8c8377", position, 11, 1)
                else:
                    color = (BLUE, RUST, "#615781")[world.agents.index(entity)]
                    circle(color, position, 10)
                    circle(PAPER, position, 2)
        return pg.transform.smoothscale(canvas, (WIDTH, HEIGHT))

    return raw, draw


def rollout(pg, script, weights, benchmark, spec, seed, max_steps, *, shifted=False):
    import torch

    env = script.make_env(shifted=True) if shifted else script.make_env()
    try:
        observation, _ = env.reset(seed=seed)
        if spec["algorithm"] == "dqn":
            policy = script.make_model(observation.shape, env.action_space.n)
        else:
            policy = script.ActorCritic(observation.shape[1:], env.action_space)
        policy.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        policy.eval()
        raw, render_frame = environment_renderer(pg, env, benchmark, spec["family"])
        per_step = (raw.config["simulation_frequency"] // raw.config["policy_frequency"]
                    if spec["family"] == "traffic" else 1)
        stride = max(1, ceil(max_steps * per_step / 140))
        frames = [Frame(render_frame(), 0, 0.0)]
        step, reward = 0, 0.0

        def intermediate_frame():
            if raw.steps % stride == 0:
                frames.append(Frame(render_frame(), step - 1, reward))

        if spec["family"] == "traffic":
            # HighwayEnv calls this hook between physics ticks of a single action.
            raw._automatic_rendering = intermediate_frame
        with torch.inference_mode():
            for step in range(1, max_steps + 1):
                action = script.evaluation_action(policy, script.tensor(observation[None]))
                observation, value, terminated, truncated, info = env.step(action)
                reward += float(np.mean(value))
                done = terminated or truncated
                if done:
                    status = STATUS[script.episode_outcome(info, reward, step, terminated, truncated)]
                else:
                    status = "Preview limit" if step == max_steps else ""
                if done or step == max_steps or step * per_step % stride == 0:
                    frames.append(Frame(render_frame(), step, reward, status))
                if done:
                    break
        return frames
    finally:
        env.close()


class Screen:
    size = (752, 326)

    def __init__(self, pg, environment, seed):
        self.pg = pg
        pg.font.init()
        self.heading = pg.font.Font(None, 29)
        self.label = pg.font.Font(None, 24)
        self.small = pg.font.Font(None, 19)
        self.environment = environment
        self.seed = seed
        self.surface = pg.Surface(self.size)

    def compose(self, pair, tick):
        self.surface.fill(WASH)
        self.surface.blit(self.heading.render(self.environment, True, INK), (19, 13))
        seed = self.small.render(f"Environment seed {self.seed}", True, MUTED)
        self.surface.blit(seed, seed.get_rect(top=18, right=self.size[0] - 19))
        for index, (column, label, color) in enumerate(
            zip(pair, ("Conventional", "Graph neural network"), (BLUE, RUST), strict=True)
        ):
            x = 14 + index * 365
            frame = column[min(tick, len(column) - 1)]
            self.pg.draw.rect(self.surface, SURFACE, (x, 47, 359, 267))
            self.pg.draw.circle(self.surface, color, (x + 14, 61), 4)
            self.surface.blit(self.label.render(label, True, INK), (x + 25, 53))
            bounds = self.pg.Rect(x + 5, 72, WIDTH, HEIGHT - 10)
            image = fit(self.pg, frame.surface, bounds, smooth=frame.surface.get_width() == WIDTH)
            self.surface.blit(image, image.get_rect(center=bounds.center))
            value = self.small.render(f"Step {frame.step}   Return {frame.reward:.2f}", True, MUTED)
            self.surface.blit(value, (x + 9, 296))
            outcome = self.small.render(frame.status, True, color)
            self.surface.blit(outcome, outcome.get_rect(top=296, right=x + 350))
        return self.surface


def save_gif(pg, screen, pair, fps, path):
    from PIL import Image

    count = max(len(clip) for clip in pair)
    images = [
        Image.fromarray(pg.surfarray.array3d(screen.compose(pair, i)).swapaxes(0, 1))
        for i in range(count)
    ]
    palette_source = Image.new("RGB", (screen.size[0], screen.size[1] * 3))
    for offset, image in enumerate((images[0], images[count // 2], images[-1])):
        palette_source.paste(image, (0, offset * screen.size[1]))
    palette = palette_source.quantize(colors=144)
    indexed = [image.quantize(palette=palette, dither=Image.Dither.NONE) for image in images]
    duration = round(100 / fps) * 10
    delays = [duration] * count
    delays[-1] += 1100

    path.parent.mkdir(parents=True, exist_ok=True)
    indexed[0].save(path, save_all=True, append_images=indexed[1:], duration=delays, loop=0)
    images[count // 2].save(path.with_suffix(".png"), optimize=True)


def play(pg, screen, pair, fps):
    pg.display.init()
    window = pg.display.set_mode(screen.size)
    pg.display.set_caption(f"{screen.environment}  |  Space: pause, R: replay, Esc: close")
    clock = pg.time.Clock()
    last = max(len(clip) for clip in pair) - 1
    tick = 0
    paused = False
    while True:
        for event in pg.event.get():
            if event.type == pg.QUIT or (event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE):
                return
            if event.type == pg.KEYDOWN and event.key == pg.K_SPACE:
                paused = not paused
            if event.type == pg.KEYDOWN and event.key == pg.K_r:
                tick, paused = 0, False
        window.blit(screen.compose(pair, tick), (0, 0))
        pg.display.flip()
        if not paused and tick < last:
            tick += 1
        clock.tick(fps)


def main():
    specs = benchmarks()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=specs)
    parser.add_argument("--env-seed", type=int, help="Override the default held-out environment seed.")
    parser.add_argument("--shifted", action="store_true", help="Use the shifted routing or assignment layouts.")
    parser.add_argument("--runs", type=Path, help="Use checkpoints from this training directory.")
    parser.add_argument("--train-seed", type=int, default=0, help="Training seed to load with --runs.")
    parser.add_argument("--gif", type=Path, help="Save a headless GIF and a PNG poster with this basename.")
    parser.add_argument("--steps", type=int, help="Cap the rollout at this number of environment steps.")
    parser.add_argument("--fps", type=int, help="Override playback speed, from 1 to 50 frames per second.")
    args = parser.parse_args()
    spec = specs[args.benchmark]
    default_steps, default_fps = PLAYBACK[args.benchmark]
    steps = default_steps if args.steps is None else args.steps
    fps = default_fps if args.fps is None else args.fps
    if args.shifted and spec["family"] not in LAYOUT_FAMILIES:
        parser.error("--shifted is available for benchmarks with shifted layouts.")
    default_seed = (spec.get("replay_shift_seed", LAYOUT_SEEDS["shifted"]) if args.shifted
                    else spec.get("test_seed_start", TEST_SEED_START))
    seed = default_seed if args.env_seed is None else args.env_seed
    if not 1 <= steps <= 2000 or not 1 <= fps <= 50 or not 0 <= seed < 2**32:
        parser.error("Use 1–2000 steps, 1–50 fps, and an unsigned 32-bit environment seed.")
    if args.runs is None and args.train_seed != 0:
        parser.error("Set --runs when loading a training seed other than the bundled seed 0.")
    if args.train_seed < 0:
        parser.error("--train-seed must be nonnegative.")
    if args.gif is not None and args.gif.suffix.lower() != ".gif":
        parser.error("--gif requires a .gif output path.")

    if args.gif:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "runs" / ".matplotlib"))
    import pygame as pg
    import torch

    torch.set_num_threads(1)
    try:
        clips = []
        for variant in VARIANTS:
            if args.runs is None:
                path = DOCS / args.benchmark / f"{variant}.pt"
            else:
                path = args.runs / args.benchmark / variant / str(args.train_seed) / "best_model.pt"
            if not path.is_file():
                parser.exit(1, f"Missing checkpoint {path}\n")
            script = load_script(args.benchmark, variant)
            clips.append(rollout(pg, script, path, args.benchmark, spec, seed, steps, shifted=args.shifted))
            last = clips[-1][-1]
            print(f"{variant}: {last.step} steps, return {last.reward:.6f} ({last.status})")
        screen = Screen(pg, spec["env"], seed)
        if args.gif:
            save_gif(pg, screen, clips, fps, args.gif)
        else:
            play(pg, screen, clips, fps)
    finally:
        pg.quit()


if __name__ == "__main__":
    main()
