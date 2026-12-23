"""Vibrant classic 2D Flappy Bird visualization with live RL telemetry HUD.

Renders the decoupled 2D environment in true orthographic 2D mode (Ursina)
using crisp procedural Pillow sprites:
  - Vibrant daylight sky gradient & parallax clouds, city skyline, and bushes
  - Glossy emerald-green arcade pipes with dark outlines & overhanging rims
  - Iconic diagonal chevron-striped scrolling ground
  - 3-frame animated golden Flappy Bird that tilts up on flap and nose-dives
  - Classic top-center arcade score with drop shadow + live RL debug HUD

Modes:
  watch : Load a trained Q-table and watch the greedy agent fly at 60 FPS.
  train : Train live in 2D (fresh or resuming a Q-table) with TD updates.

Hotkeys:
  [1] 1x speed   [2] 5x speed   [3] Fast (25x)   [Space/P] Pause
  [M] Watch / Train   [R] Reset   [S] Save Q-table   [G] Gap Bonus   [Esc] Quit
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from agent import AGENT_CONFIG, QLearningAgent
from env import PHYSICS_CONFIG, REWARD_CONFIG, STATE_CONFIG, FlappyBirdEnv

CAMERA_X = 3.5
CAMERA_Y = 4.5
RIM_HEIGHT = 0.44


# ---------------------------------------------------------------------------
# 1. Procedural 2D Arcade Sprite Builders (pure PIL, headless-testable)
# ---------------------------------------------------------------------------
def _rgba(hex_str: str, alpha: int = 255) -> tuple[int, int, int, int]:
    h = hex_str.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), alpha)


def _lerp_rgb(
    c1: tuple[int, int, int],
    c2: tuple[int, int, int],
    t: float,
) -> tuple[int, int, int, int]:
    return (
        int(round(c1[0] + (c2[0] - c1[0]) * t)),
        int(round(c1[1] + (c2[1] - c1[1]) * t)),
        int(round(c1[2] + (c2[2] - c1[2]) * t)),
        255,
    )


def make_sky_texture(width: int = 64, height: int = 512) -> Image.Image:
    """Vibrant daylight sky vertical gradient: cyan -> turquoise -> luminous horizon."""
    top, mid, horizon = (29, 181, 228), (79, 216, 235), (184, 245, 240)
    img = Image.new("RGBA", (width, height))
    pixels = img.load()
    for y in range(height):
        t = y / max(height - 1, 1)
        col = _lerp_rgb(top, mid, t / 0.58) if t < 0.58 else _lerp_rgb(mid, horizon, (t - 0.58) / 0.42)
        for x in range(width):
            pixels[x, y] = col
    return img


def make_clouds_texture(width: int = 512, height: int = 140) -> Image.Image:
    """Horizontally tileable fluffy bright-white arcade clouds."""
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    puffs = [
        (36, 98, 42), (76, 82, 50), (120, 94, 42), (156, 108, 30),
        (228, 104, 34), (266, 88, 48), (308, 76, 46), (348, 92, 42),
        (382, 108, 30), (452, 98, 36), (488, 86, 44),
    ]
    base_col, top_col = _rgba("#dbf7fc", 245), _rgba("#ffffff", 255)
    for cx, cy, r in puffs:
        for ox in (-width, 0, width):
            draw.ellipse((cx + ox - r, cy - r, cx + ox + r, cy + r), fill=base_col)
    for cx, cy, r in puffs:
        rr = int(r * 0.92)
        for ox in (-width, 0, width):
            draw.ellipse((cx + ox - rr, cy - r - 4, cx + ox + rr, cy + int(r * 0.65)), fill=top_col)
    draw.rectangle((0, height - 32, width, height), fill=top_col)
    draw.rectangle((0, height - 10, width, height), fill=base_col)
    return img


def make_city_texture(width: int = 512, height: int = 160) -> Image.Image:
    """Horizontally tileable pastel cyan/mint city skyline."""
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    far_col, near_col = _rgba("#9ceae6"), _rgba("#7dd8d3")
    trim_col, win_col = _rgba("#c6f8f5"), _rgba("#e5fdfb")

    far_towers = [
        (0, 72, 44), (48, 46, 52), (104, 62, 42), (150, 34, 58), (212, 58, 46),
        (262, 42, 48), (314, 68, 44), (362, 30, 56), (422, 56, 48), (474, 48, 38),
    ]
    for bx, top_y, bw in far_towers:
        draw.rectangle((bx, top_y, bx + bw, height), fill=far_col)
        draw.rectangle((bx, top_y, bx + bw, top_y + 4), fill=trim_col)

    near_towers = [
        (14, 96, 48), (74, 78, 56), (144, 102, 44), (200, 84, 52),
        (268, 92, 58), (340, 74, 50), (402, 98, 54), (468, 86, 40),
    ]
    for bx, top_y, bw in near_towers:
        draw.rectangle((bx, top_y, bx + bw, height), fill=near_col)
        draw.rectangle((bx, top_y, bx + bw, top_y + 4), fill=trim_col)
        for wy in range(top_y + 12, height - 10, 14):
            for wx in range(bx + 7, bx + bw - 9, 12):
                draw.rectangle((wx, wy, wx + 6, wy + 8), fill=win_col)
    return img


def make_bushes_texture(width: int = 512, height: int = 96) -> Image.Image:
    """Horizontally tileable lush emerald/mint overlapping bush domes."""
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    rim, base, mid, hi = _rgba("#207a32"), _rgba("#2ba841"), _rgba("#3ec754"), _rgba("#6be86b")
    domes = [
        (28, 66, 36), (76, 54, 44), (128, 64, 38), (180, 50, 46), (232, 62, 40),
        (284, 52, 44), (336, 66, 38), (388, 50, 46), (440, 62, 40), (488, 56, 42),
    ]
    layers = [
        (rim, lambda cx, cy, r: (cx - r - 2, cy - r - 2, cx + r + 2, cy + r + 2)),
        (base, lambda cx, cy, r: (cx - r, cy - r, cx + r, cy + r)),
        (mid, lambda cx, cy, r: (cx - r + 4, cy - r + 3, cx + r - 4, cy + r - 10)),
        (hi, lambda cx, cy, r: (cx - int(r * 0.55), cy - r + 7, cx + int(r * 0.35), cy - int(r * 0.1))),
    ]
    for col, box_fn in layers:
        for cx, cy, r in domes:
            for ox in (-width, 0, width):
                draw.ellipse(box_fn(cx + ox, cy, r), fill=col)
    draw.rectangle((0, height - 24, width, height), fill=mid)
    draw.rectangle((0, height - 10, width, height), fill=base)
    return img


def make_ground_texture(width: int = 256, height: int = 128) -> Image.Image:
    """Horizontally tileable iconic Flappy Bird chevron-striped ground."""
    img = Image.new("RGBA", (width, height), _rgba("#ebd98c"))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, height - 22, width, height), fill=_rgba("#d9c36a"))

    rng = np.random.default_rng(7)
    for _ in range(110):
        sx, sy = int(rng.integers(0, width - 6)), int(rng.integers(42, height - 6))
        sw, sh = int(rng.integers(4, 9)), int(rng.integers(3, 6))
        col = _rgba("#dcc46c") if rng.random() < 0.65 else _rgba("#f7ecad")
        draw.rectangle((sx, sy, sx + sw, sy + sh), fill=col)

    grass_top, grass_bot, stripe_w = 4, 32, 32
    draw.rectangle((0, grass_top, width, grass_bot), fill=_rgba("#62bd27"))
    for x0 in range(-height, width + stripe_w * 2, stripe_w * 2):
        draw.polygon(
            [(x0, grass_bot), (x0 + stripe_w, grass_bot), (x0 + stripe_w + 18, grass_top), (x0 + 18, grass_top)],
            fill=_rgba("#a4ee4b"),
        )
    draw.rectangle((0, 0, width, 4), fill=_rgba("#243612"))
    draw.rectangle((0, 4, width, 8), fill=_rgba("#c9ff78"))
    draw.rectangle((0, grass_bot, width, grass_bot + 4), fill=_rgba("#3d7818"))
    draw.rectangle((0, grass_bot + 4, width, grass_bot + 8), fill=_rgba("#f5e8aa"))
    return img


def _fill_pipe_gradient(img: Image.Image, border_px: int = 5) -> None:
    """Apply glossy horizontal arcade green pipe shading with crisp dark outlines."""
    w, h = img.size
    pixels = img.load()
    outline = _rgba("#1e330e")
    stops = [
        (0.00, (66, 168, 28)),
        (0.16, (169, 240, 66)),
        (0.24, (220, 255, 138)),
        (0.32, (169, 240, 66)),
        (0.46, (94, 201, 38)),
        (0.72, (62, 166, 24)),
        (0.92, (40, 118, 16)),
        (1.00, (32, 92, 12)),
    ]

    def sample(u: float) -> tuple[int, int, int, int]:
        for i in range(len(stops) - 1):
            u0, c0 = stops[i]
            u1, c1 = stops[i + 1]
            if u0 <= u <= u1:
                return _lerp_rgb(c0, c1, (u - u0) / max(u1 - u0, 1e-6))
        return (*stops[-1][1], 255)

    inner_w = max(w - 2 * border_px, 1)
    for x in range(w):
        col = outline if (x < border_px or x >= w - border_px) else sample((x - border_px) / inner_w)
        for y in range(h):
            pixels[x, y] = col


def make_pipe_shaft_texture(width: int = 96, height: int = 64) -> Image.Image:
    """Glossy 2D emerald-green pipe shaft with crisp dark side outlines."""
    img = Image.new("RGBA", (width, height))
    _fill_pipe_gradient(img, border_px=5)
    return img


def make_pipe_rim_texture(width: int = 112, height: int = 48) -> Image.Image:
    """Overhanging glossy pipe cap with dark border on all four edges."""
    img = Image.new("RGBA", (width, height))
    _fill_pipe_gradient(img, border_px=5)
    draw = ImageDraw.Draw(img)
    outline = _rgba("#1e330e")
    draw.rectangle((5, 5, width - 6, 9), fill=_rgba("#c8ff78", 220))
    draw.rectangle((5, height - 10, width - 6, height - 6), fill=_rgba("#24660c", 200))
    for box in ((0, 0, width - 1, 4), (0, height - 5, width - 1, height - 1), (0, 0, 4, height - 1), (width - 5, 0, width - 1, height - 1)):
        draw.rectangle(box, fill=outline)
    return img


def make_bird_textures() -> list[Image.Image]:
    """Create 3 vibrant classic Flappy Bird sprite frames: wing up, mid, down."""
    outline = _rgba("#221e1f")
    gold, lemon, tangerine = _rgba("#ffd919"), _rgba("#fff566"), _rgba("#ff9414")
    white, wing_cream, wing_shade = _rgba("#ffffff"), _rgba("#fff9db"), _rgba("#f2cc5a")
    beak_top, beak_bot = _rgba("#ff4e2a"), _rgba("#e03516")

    frames: list[Image.Image] = []
    for wx0, wy0, wx1, wy1 in ((16, 22, 62, 54), (14, 40, 62, 68), (18, 54, 62, 82)):
        img = Image.new("RGBA", (128, 96), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)

        # Tail feather + plump golden body
        draw.polygon([(20, 48), (6, 36), (12, 58)], fill=gold, outline=outline)
        draw.line([(20, 48), (6, 36), (12, 58), (20, 48)], fill=outline, width=4)
        draw.ellipse((18, 12, 102, 84), fill=gold, outline=outline, width=5)
        draw.pieslice((22, 26, 98, 80), start=12, end=168, fill=tangerine)
        draw.ellipse((28, 17, 86, 46), fill=lemon)
        draw.ellipse((18, 12, 102, 84), outline=outline, width=5)

        # Eye + two-part coral-red beak
        draw.ellipse((66, 14, 100, 48), fill=white, outline=outline, width=4)
        draw.ellipse((81, 23, 93, 39), fill=outline)
        draw.ellipse((85, 25, 90, 30), fill=white)
        draw.rounded_rectangle((82, 56, 118, 70), radius=7, fill=beak_bot, outline=outline, width=4)
        draw.rounded_rectangle((80, 45, 123, 60), radius=7, fill=beak_top, outline=outline, width=4)
        draw.line([(85, 58), (118, 58)], fill=outline, width=3)

        # Animated wing
        draw.ellipse((wx0, wy0, wx1, wy1), fill=wing_cream, outline=outline, width=4)
        draw.pieslice((wx0 + 4, wy0 + 8, wx1 - 4, wy1 - 3), start=10, end=170, fill=wing_shade)
        draw.ellipse((wx0, wy0, wx1, wy1), outline=outline, width=4)
        frames.append(img)
    return frames


# ---------------------------------------------------------------------------
# 2. CLI Parsing & Agent Loader
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Vibrant classic 2D visualization for Simplified Flappy Bird Q-learning."
    )
    parser.add_argument("--mode", choices=("watch", "train"), default="watch", help="Greedy watch or live train mode.")
    parser.add_argument("--load-path", type=str, default="q_table.csv", help="Saved Q-table path (.csv, .pkl, or .npy).")
    parser.add_argument("--save-path", type=str, default="q_table.csv", help="Save destination when pressing [S] (.csv, .pkl, or .npy).")
    parser.add_argument("--speed", type=float, default=1.0, help="Initial speed multiplier (e.g. 1, 5, 25).")
    parser.add_argument("--use-vy", action="store_true", help="Use 3-feature state (dx, dy, vy) in fresh train mode.")
    parser.add_argument("--gap-bonus", action="store_true", help="Enable gap_alignment_bonus shaping term.")
    parser.add_argument("--epsilon", type=float, default=None, help="Override starting epsilon in train mode.")
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed.")
    return parser.parse_args()


def load_or_create_agent(
    args: argparse.Namespace,
) -> tuple[QLearningAgent, dict[str, Any], dict[str, Any], int]:
    """Load a saved Q-table checkpoint or initialize a fresh agent for live training."""
    state_config = dict(STATE_CONFIG)
    reward_config = dict(REWARD_CONFIG)
    episodes_offset = 0
    load_file = Path(args.load_path)

    if load_file.exists():
        agent, metadata = QLearningAgent.load(load_file, seed=args.seed)
        state_config.update(metadata.get("state_config", {}))
        reward_config.update(metadata.get("reward_config", {}))
        episodes_offset = int(metadata.get("episodes_trained", 0))
        verb = "Loaded" if args.mode == "watch" else "Resuming from"
        print(f"{verb} Q-table '{load_file}' ({agent.num_states} states, {episodes_offset} ep trained).")
    elif args.mode == "watch":
        print(
            f"Error: Q-table file '{load_file}' not found.\n"
            f"Train one first with:  python train.py --episodes 5000 --save-path {load_file}\n"
            f"Or train live with:    python visualize_2d.py --mode train"
        )
        sys.exit(1)
    else:
        if args.use_vy:
            state_config["use_vy"] = True
        agent = QLearningAgent(
            n_actions=2,
            alpha=AGENT_CONFIG["alpha"],
            gamma=AGENT_CONFIG["gamma"],
            epsilon_start=AGENT_CONFIG["epsilon_start"],
            epsilon_min=AGENT_CONFIG["epsilon_min"],
            epsilon_decay=AGENT_CONFIG["epsilon_decay"],
            seed=args.seed,
        )
        print("Starting fresh live training in 2D.")

    if args.mode == "train" and args.epsilon is not None:
        agent.epsilon = float(args.epsilon)
    if args.gap_bonus:
        reward_config["use_gap_alignment_bonus"] = True

    return agent, state_config, reward_config, episodes_offset


# ---------------------------------------------------------------------------
# 3. 2D Scene & HUD Builders
# ---------------------------------------------------------------------------
def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _build_scene(env: FlappyBirdEnv, u: dict[str, Any]) -> dict[str, Any]:
    """Instantiate all orthographic 2D background, pipe, ground, and bird entities."""
    Entity, Texture, color = u["Entity"], u["Texture"], u["color"]
    p = env.physics_config
    ground_y, ceiling_y = float(p["ground_y"]), float(p["ceiling_y"])
    bird_x, bird_radius = float(p["bird_x"]), float(p["bird_radius"])
    pipe_width = float(p["pipe_width"])
    rim_width = pipe_width + 0.26

    tex = {
        "sky": Texture(make_sky_texture(), filtering=None),
        "clouds": Texture(make_clouds_texture(), filtering=None),
        "city": Texture(make_city_texture(), filtering=None),
        "bushes": Texture(make_bushes_texture(), filtering=None),
        "ground": Texture(make_ground_texture(), filtering=None),
        "pipe_shaft": Texture(make_pipe_shaft_texture(), filtering=None),
        "pipe_rim": Texture(make_pipe_rim_texture(), filtering=None),
    }
    bird_textures = [Texture(frame, filtering=None) for frame in make_bird_textures()]

    def make_strip(texture: Any, w: float, h: float, bottom_y: float, z: float, speed_mult: float):
        cy, start_x = bottom_y + h / 2.0, CAMERA_X - w / 2.0
        a = Entity(model="quad", texture=texture, position=(start_x, cy, z), scale=(w, h), unlit=True)
        b = Entity(model="quad", texture=texture, position=(start_x + w, cy, z), scale=(w, h), unlit=True)
        return [(a, w, speed_mult), (b, w, speed_mult)]

    # Sky backdrop (Z=10), parallax scenery (Z=8, 6, 4), and subtle ceiling line (Z=1)
    Entity(model="quad", texture=tex["sky"], position=(CAMERA_X, CAMERA_Y, 10.0), scale=(46.0, 14.0), unlit=True)
    parallax = (
        make_strip(tex["clouds"], 26.0, 3.6, 1.8, 8.0, 0.12)
        + make_strip(tex["city"], 26.0, 4.2, ground_y, 6.0, 0.20)
        + make_strip(tex["bushes"], 26.0, 2.3, ground_y, 4.0, 0.40)
    )
    Entity(
        model="quad",
        position=(CAMERA_X, ceiling_y + 0.04, 1.0),
        scale=(46.0, 0.08),
        color=color.rgba(1.0, 1.0, 1.0, 0.45),
        unlit=True,
    )

    # Pipes with overhanging rims & active gap-center marker (Z=2)
    marker_color = color.rgba(1.0, 0.90, 0.16, 0.55)
    pipes = []
    for _ in env.pipes:
        root = Entity(z=2.0)
        pipes.append(
            {
                "root": root,
                "bot_shaft": Entity(parent=root, model="quad", texture=tex["pipe_shaft"], unlit=True),
                "bot_rim": Entity(parent=root, model="quad", texture=tex["pipe_rim"], scale=(rim_width, RIM_HEIGHT), unlit=True),
                "top_rim": Entity(parent=root, model="quad", texture=tex["pipe_rim"], scale=(rim_width, RIM_HEIGHT), unlit=True),
                "top_shaft": Entity(parent=root, model="quad", texture=tex["pipe_shaft"], unlit=True),
                "gap_marker": Entity(
                    parent=root, model="quad", z=-0.5, scale=(rim_width + 0.2, 0.08),
                    color=marker_color, unlit=True, enabled=False,
                ),
            }
        )

    # Scrolling chevron ground (Z=1) & 3-frame animated bird (Z=0)
    ground = make_strip(tex["ground"], 24.0, 1.8, ground_y - 1.8, 1.0, 1.0)
    bird = Entity(
        model="quad",
        texture=bird_textures[1],
        position=(bird_x, env.bird_y, 0.0),
        scale=(bird_radius * 3.1, bird_radius * 2.35),
        unlit=True,
    )
    return {"parallax": parallax, "ground": ground, "pipes": pipes, "bird": bird, "bird_textures": bird_textures}


def _build_hud(u: dict[str, Any]) -> dict[str, Any]:
    """Create the top-center arcade score, top-left RL telemetry card, and hotkey bar."""
    Entity, Text, camera, color = u["Entity"], u["Text"], u["camera"], u["color"]
    panel_bg = color.rgba(0.05, 0.08, 0.14, 0.78)

    # Render backgrounds/shadow in fixed bin 10 and foreground text in fixed bin 20
    # so translucent panels or shadows can never draw over opaque UI text.
    score_shadow = Text(
        parent=camera.ui,
        text="0",
        origin=(0, 0),
        position=(0.0025, 0.3975, 0.02),
        scale=3.2,
        color=color.hex("#141e28"),
    )
    score_shadow.setBin("fixed", 10)

    score_big = Text(
        parent=camera.ui,
        text="0",
        origin=(0, 0),
        position=(0.0, 0.40, -0.02),
        scale=3.2,
        color=color.hex("#ffffff"),
    )
    score_big.setBin("fixed", 20)

    top_panel = Entity(parent=camera.ui, model="quad", scale=(0.64, 0.31), position=(-0.55, 0.33, 0.05), color=panel_bg)
    top_panel.setBin("fixed", 10)

    hud_x = -0.85
    hud = {
        "score_shadow": score_shadow,
        "score_big": score_big,
        "header": Text(parent=camera.ui, text="", position=(hud_x, 0.46, -0.02), scale=1.05, color=color.hex("#4dabf7")),
        "scores": Text(parent=camera.ui, text="", position=(hud_x, 0.415, -0.02), scale=1.0, color=color.hex("#ffffff")),
        "rl": Text(parent=camera.ui, text="", position=(hud_x, 0.37, -0.02), scale=0.95, color=color.hex("#dee2e6")),
        "state": Text(parent=camera.ui, text="", position=(hud_x, 0.325, -0.02), scale=0.95, color=color.hex("#ffd43b")),
        "qvals": Text(parent=camera.ui, text="", position=(hud_x, 0.28, -0.02), scale=0.92, color=color.hex("#e9ecef")),
        "action": Text(parent=camera.ui, text="", position=(hud_x, 0.235, -0.02), scale=1.02, color=color.hex("#69db7c")),
        "status": Text(parent=camera.ui, text="", position=(0.25, 0.46, -0.02), scale=0.95, color=color.hex("#ffe066")),
    }
    for key, text_item in hud.items():
        if key != "score_shadow":
            text_item.setBin("fixed", 20)

    bot_panel = Entity(parent=camera.ui, model="quad", scale=(1.76, 0.055), position=(0.0, -0.465, 0.05), color=panel_bg)
    bot_panel.setBin("fixed", 10)

    hotkeys = Text(
        parent=camera.ui,
        text=(
            "[1] 1x   [2] 5x   [3] Fast (25x)   [Space/P] Pause   "
            "[M] Train/Watch   [R] Reset   [S] Save   [G] Gap Bonus   [Esc] Quit"
        ),
        origin=(0, 0),
        position=(0.0, -0.465, -0.02),
        scale=0.78,
        color=color.hex("#f8f9fa"),
    )
    hotkeys.setBin("fixed", 20)
    return hud


# ---------------------------------------------------------------------------
# 4. Main Application Loop & Controller
# ---------------------------------------------------------------------------
def run_visualizer(args: argparse.Namespace) -> None:
    """Import Ursina lazily, assemble the 2D scene & HUD, and run the game loop."""
    try:
        from ursina import Entity, Text, Texture, Ursina, application, camera, color, time as ursina_time, window
    except ImportError as exc:
        print(f"Error: 'ursina' is not installed ({exc}).\nInstall dependencies with: pip install -r requirements.txt")
        sys.exit(1)

    agent, state_config, reward_config, episodes_offset = load_or_create_agent(args)
    env = FlappyBirdEnv(
        state_config=state_config,
        reward_config=reward_config,
        physics_config=PHYSICS_CONFIG,
        max_steps=None if args.mode == "watch" else 1000,
        seed=args.seed,
    )

    app = Ursina(title="Flappy Bird RL — Classic 2D Q-Learning", borderless=False, vsync=True)
    window.color = color.hex("#4fd8eb")
    window.exit_button.visible = False
    window.fps_counter.enabled = True

    camera.orthographic = True
    camera.fov = 12.2
    camera.position = (CAMERA_X, CAMERA_Y, -20.0)

    ursina_mods = {"Entity": Entity, "Text": Text, "Texture": Texture, "camera": camera, "color": color}
    scene = _build_scene(env, ursina_mods)
    hud = _build_hud(ursina_mods)

    p = env.physics_config
    ground_y, pipe_top_limit = float(p["ground_y"]), float(p["ceiling_y"]) + 1.5
    pipe_width, pipe_gap, pipe_speed = float(p["pipe_width"]), float(p["pipe_gap"]), float(p["pipe_speed"])

    class Flappy2DController(Entity):
        def __init__(self) -> None:
            super().__init__()
            self.mode = args.mode
            self.speed = float(args.speed)
            self.paused = False
            self.episode = episodes_offset + 1
            self.best_score = 0
            self.accumulator = 0.0
            self.anim_phase = 0.0
            self.flap_timer = 0.0
            self.status_timer = 0.0
            self.last_action = env.ACTION_NOOP
            self._reset_episode()
            self._sync_sprites(1.0)
            self._sync_hud()

        def _flash(self, message: str, duration: float = 2.0) -> None:
            hud["status"].text = message
            self.status_timer = duration

        def _reset_episode(self) -> None:
            self.current_state = env.reset()
            self.prev_snap = env.get_snapshot()
            self.curr_snap = env.get_snapshot()
            self.last_q = agent.get_q_values(self.current_state, readonly=True)
            self.accumulator = 0.0

        def _step_logic(self) -> None:
            self.prev_snap = self.curr_snap
            self.last_q = agent.get_q_values(self.current_state, readonly=True)
            action = agent.select_action(self.current_state, greedy=(self.mode == "watch"))
            self.last_action = action
            if action == env.ACTION_FLAP:
                self.flap_timer = 0.22

            next_state, reward, done, info = env.step(action)
            if self.mode == "train":
                agent.update(self.current_state, action, reward, next_state, terminated=bool(info["terminated"]))

            self.best_score = max(self.best_score, int(info["score"]))
            if done:
                if self.mode == "train":
                    agent.decay_epsilon()
                self.episode += 1
                self._reset_episode()
            else:
                self.current_state = next_state
                self.curr_snap = env.get_snapshot()

        def _sync_sprites(self, alpha: float) -> None:
            t = max(0.0, min(1.0, alpha))
            prev_by, curr_by = self.prev_snap["bird_y"], self.curr_snap["bird_y"]
            prev_vy, curr_vy = self.prev_snap["bird_vy"], self.curr_snap["bird_vy"]
            vis_y, vis_vy = (curr_by, curr_vy) if abs(curr_by - prev_by) > 3.5 else (_lerp(prev_by, curr_by, t), _lerp(prev_vy, curr_vy, t))

            bird = scene["bird"]
            bird.y = vis_y
            # Negative rotation_z pitches beak UP when rising; positive dives DOWN.
            target_rot = float(np.clip(-vis_vy * 7.5, -28.0, 80.0))
            bird.rotation_z = _lerp(bird.rotation_z, target_rot, min(1.0, float(ursina_time.dt) * 16.0))

            dt_frame = float(ursina_time.dt)
            if self.flap_timer > 0.0:
                self.flap_timer = max(0.0, self.flap_timer - dt_frame)
                self.anim_phase += dt_frame * 24.0
                frame_idx = (0, 1, 2, 1)[int(self.anim_phase) % 4]
            else:
                frame_idx = 0 if vis_vy > 1.0 else (2 if vis_vy < -3.0 else 1)
            bird.texture = scene["bird_textures"][frame_idx]

            next_px = self.curr_snap["next_pipe_x"]
            for idx, vis in enumerate(scene["pipes"]):
                px_prev, gap_prev, _ = self.prev_snap["pipes"][idx]
                px_curr, gap_curr, _ = self.curr_snap["pipes"][idx]
                px, gap_y = (px_curr, gap_curr) if px_curr - px_prev > 3.0 else (_lerp(px_prev, px_curr, t), _lerp(gap_prev, gap_curr, t))

                gap_bottom, gap_top = gap_y - pipe_gap / 2.0, gap_y + pipe_gap / 2.0
                bot_h = max(0.05, gap_bottom - ground_y - RIM_HEIGHT)
                top_start = gap_top + RIM_HEIGHT
                top_h = max(0.05, pipe_top_limit - top_start)

                vis["root"].x = px
                vis["bot_shaft"].scale = (pipe_width, bot_h)
                vis["bot_shaft"].y = ground_y + bot_h / 2.0
                vis["bot_rim"].y = gap_bottom - RIM_HEIGHT / 2.0
                vis["top_rim"].y = gap_top + RIM_HEIGHT / 2.0
                vis["top_shaft"].scale = (pipe_width, top_h)
                vis["top_shaft"].y = top_start + top_h / 2.0
                vis["gap_marker"].enabled = abs(px_curr - next_px) < 1e-4
                vis["gap_marker"].y = gap_y

        def _sync_hud(self) -> None:
            score_str = str(env.score)
            hud["score_big"].text = score_str
            hud["score_shadow"].text = score_str

            mode_lbl = "WATCH (GREEDY)" if self.mode == "watch" else "LIVE TRAIN"
            speed_lbl = f"FAST {int(self.speed)}x" if self.speed >= 20 else f"{self.speed:g}x"
            gap_lbl = "ON" if env.reward_config["use_gap_alignment_bonus"] else "OFF"
            pause_lbl = "  [PAUSED]" if self.paused else ""
            hud["header"].text = f"{mode_lbl}  |  {speed_lbl}  |  Gap Bonus: {gap_lbl}{pause_lbl}"

            hud["scores"].text = f"Episode: {self.episode}  |  Score: {env.score}  |  Best: {self.best_score}"
            eps = 0.0 if self.mode == "watch" else agent.epsilon
            hud["rl"].text = f"Epsilon: {eps:.4f}  |  Q-Table States: {agent.num_states}"
            names = "dx, dy, vy" if env.state_config["use_vy"] else "dx, dy"
            hud["state"].text = f"State ({names}): {self.current_state}"
            hud["qvals"].text = f"Q [Do Nothing, Flap]: [{float(self.last_q[0]):+.2f}, {float(self.last_q[1]):+.2f}]"

            flapped = self.last_action == env.ACTION_FLAP
            hud["action"].text = f"Picked Action: {'FLAP' if flapped else 'DO NOTHING'}"
            hud["action"].color = color.hex("#ff922b" if flapped else "#69db7c")

        def _scroll_strips(self, strips: list[tuple[Any, float, float]], dt: float, max_mult: float) -> None:
            for entity, width, factor in strips:
                entity.x -= pipe_speed * factor * dt * min(self.speed, max_mult)
                if entity.x <= CAMERA_X - width:
                    entity.x += width * 2.0

        def update(self) -> None:
            frame_dt = min(float(ursina_time.dt), 0.1)
            if self.status_timer > 0.0:
                self.status_timer -= frame_dt
                if self.status_timer <= 0.0:
                    hud["status"].text = ""

            if not self.paused:
                self.accumulator += frame_dt * self.speed
                steps = 0
                while self.accumulator >= env.dt and steps < 40:
                    self._step_logic()
                    self.accumulator -= env.dt
                    steps += 1
                if steps == 40:
                    self.accumulator = min(self.accumulator, env.dt)

                self._scroll_strips(scene["parallax"], frame_dt, max_mult=6.0)
                self._scroll_strips(scene["ground"], frame_dt, max_mult=8.0)
                self._sync_sprites(self.accumulator / env.dt if self.speed <= 5.0 else 1.0)

            self._sync_hud()

        def input(self, key: str) -> None:
            if key == "escape":
                application.quit()
            elif key in ("1", "2", "3"):
                speeds = {"1": (1.0, "Speed: 1x"), "2": (5.0, "Speed: 5x"), "3": (25.0, "Speed: Fast (25x)")}
                self.speed, label = speeds[key]
                self._flash(label)
            elif key in ("space", "p"):
                self.paused = not self.paused
                self._flash("Paused" if self.paused else "Resumed")
            elif key == "m":
                self.mode = "train" if self.mode == "watch" else "watch"
                env.max_steps = 1000 if self.mode == "train" else None
                self._flash(f"Switched to {'LIVE TRAIN' if self.mode == 'train' else 'WATCH (GREEDY)'}")
            elif key == "r":
                self._reset_episode()
                self._flash("Episode Reset")
            elif key == "s":
                meta = {
                    "state_config": env.state_config,
                    "reward_config": env.reward_config,
                    "episodes_trained": self.episode,
                    "best_score": self.best_score,
                }
                saved = agent.save(args.save_path, metadata=meta)
                self._flash(f"Saved -> {saved.name}")
            elif key == "g":
                enabled = not bool(env.reward_config["use_gap_alignment_bonus"])
                env.reward_config["use_gap_alignment_bonus"] = enabled
                self._flash(f"Gap Bonus: {'ON' if enabled else 'OFF'}")

    Flappy2DController()
    app.run()


def main() -> None:
    run_visualizer(parse_args())


if __name__ == "__main__":
    main()
