"""Headless tabular Q-learning trainer for Simplified Flappy Bird.

Runs high-speed training without rendering, logs progress every N episodes,
evaluates the greedy policy, saves the Q-table (.csv, .pkl, or .npy), exports a
plain-text training report (.txt), and plots a 2-panel matplotlib learning curve.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np

from agent import AGENT_CONFIG, QLearningAgent
from env import REWARD_CONFIG, STATE_CONFIG, FlappyBirdEnv


def moving_average(values: list[float], window: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute a valid moving average and its aligned 1-based episode x-axis."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return np.array([]), np.array([])
    w = max(1, min(int(window), arr.size))
    kernel = np.ones(w, dtype=np.float64) / float(w)
    ma = np.convolve(arr, kernel, mode="valid")
    xs = np.arange(w, arr.size + 1)
    return xs, ma


def evaluate_agent(
    agent: QLearningAgent,
    state_config: dict[str, Any],
    reward_config: dict[str, Any],
    episodes: int = 50,
    max_steps: int = 3000,
    seed: int = 1000,
) -> dict[str, float]:
    """Evaluate the agent greedily (epsilon = 0) over multiple episodes."""
    env = FlappyBirdEnv(
        state_config=state_config,
        reward_config=reward_config,
        max_steps=max_steps,
        seed=seed,
    )
    scores: list[int] = []
    rewards: list[float] = []

    for _ in range(episodes):
        state = env.reset()
        ep_reward = 0.0
        done = False
        while not done:
            action = agent.select_action(state, greedy=True)
            next_state, reward, done, info = env.step(action)
            ep_reward += reward
            state = next_state
        scores.append(int(info["score"]))
        rewards.append(ep_reward)

    scores_arr = np.asarray(scores, dtype=np.float64)
    rewards_arr = np.asarray(rewards, dtype=np.float64)
    return {
        "mean_score": float(np.mean(scores_arr)),
        "std_score": float(np.std(scores_arr)),
        "median_score": float(np.median(scores_arr)),
        "min_score": float(np.min(scores_arr)),
        "max_score": float(np.max(scores_arr)),
        "mean_reward": float(np.mean(rewards_arr)),
    }


def save_training_results(
    results_path: str | Path,
    args: argparse.Namespace,
    state_config: dict[str, Any],
    state_info: dict[str, Any],
    reward_config: dict[str, Any],
    agent: QLearningAgent,
    milestones: list[tuple[int, float, int, float, float, int, float]],
    total_time: float,
    best_score: int,
    eval_stats: dict[str, float],
    q_table_path: Path,
    plot_path: Path,
) -> Path:
    """Write a clean, presentation-ready plain-text summary of training & evaluation."""
    target = Path(results_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    features = ", ".join(state_info["features"])
    coverage = 100.0 * agent.num_states / max(int(state_info["total_states"]), 1)
    final_avg_score = milestones[-1][1] if milestones else 0.0
    final_avg_rew = milestones[-1][3] if milestones else 0.0

    lines = [
        "=" * 76,
        "SIMPLIFIED FLAPPY BIRD — TABULAR Q-LEARNING TRAINING RESULTS",
        "=" * 76,
        "",
        "1. ENVIRONMENT & STATE SPACE",
        "-" * 76,
        f"  Features           : {len(state_info['features'])}-feature ({features})",
        f"  dx_bin_size        : {state_config['dx_bin_size']}  (range [{state_config['dx_min']}, {state_config['dx_max']}], {state_info['dx_bins']} bins)",
        f"  dy_bin_size        : {state_config['dy_bin_size']}  (range [{state_config['dy_min']}, {state_config['dy_max']}], {state_info['dy_bins']} bins)",
    ]
    if state_config["use_vy"]:
        lines.append(
            f"  vy_bin_size        : {state_config['vy_bin_size']}  (range [{state_config['vy_min']}, {state_config['vy_max']}], {state_info['vy_bins']} bins)"
        )
    lines.extend(
        [
            f"  Theoretical States : {state_info['total_states']}",
            f"  Visited States     : {agent.num_states} ({coverage:.1f}% coverage)",
            "",
            "2. REWARD SHAPING CONFIGURATION",
            "-" * 76,
            f"  alive_reward            : {reward_config['alive_reward']:+.2f}",
            f"  pass_pipe_reward        : {reward_config['pass_pipe_reward']:+.2f}",
            f"  collision_penalty       : {reward_config['collision_penalty']:+.2f}",
            f"  use_gap_alignment_bonus : {'ON' if reward_config['use_gap_alignment_bonus'] else 'OFF'}",
            f"  gap_alignment_bonus     : {reward_config['gap_alignment_bonus']:+.2f}  (scale={reward_config['gap_alignment_scale']})",
            "",
            "3. Q-LEARNING HYPERPARAMETERS",
            "-" * 76,
            f"  Episodes           : {args.episodes}  (max_steps={args.max_steps}, eval_max_steps={args.eval_max_steps})",
            f"  Seed               : {args.seed}",
            f"  Learning Rate (a)  : {agent.alpha}",
            f"  Discount (gamma)   : {agent.gamma}",
            f"  Epsilon Schedule   : {agent.epsilon_start} -> {agent.epsilon_min} (decay={agent.epsilon_decay}/episode)",
            "",
            "4. TRAINING PROGRESS MILESTONES",
            "-" * 76,
            f"  {'Episode':>8} | {'Avg Score':>9} | {'Max':>4} | {'Avg Reward':>10} | {'Epsilon':>8} | {'States':>6} | {'Time':>7}",
            f"  {'-' * 8}-+-{'-' * 9}-+-{'-' * 4}-+-{'-' * 10}-+-{'-' * 8}-+-{'-' * 6}-+-{'-' * 7}",
        ]
    )

    for ep, avg_s, max_s, avg_r, eps, n_st, elapsed in milestones:
        lines.append(
            f"  {ep:8d} | {avg_s:9.2f} | {max_s:4d} | {avg_r:10.1f} | {eps:8.4f} | {n_st:6d} | {elapsed:6.1f}s"
        )

    lines.extend(
        [
            "",
            "5. TRAINING SUMMARY",
            "-" * 76,
            f"  Total Episodes     : {args.episodes}",
            f"  Total Runtime      : {total_time:.2f} s",
            f"  Best Train Score   : {best_score} pipes",
            f"  Final Window Avg   : {final_avg_score:.2f} pipes  (Avg Reward: {final_avg_rew:.1f})",
            f"  Final Q-Table Size : {agent.num_states} visited states",
            "",
            f"6. GREEDY EVALUATION ({args.eval_episodes} EPISODES, EPSILON = 0.0)",
            "-" * 76,
            f"  Mean Score         : {eval_stats['mean_score']:.2f} +/- {eval_stats['std_score']:.2f} pipes",
            f"  Median Score       : {eval_stats['median_score']:.1f} pipes",
            f"  Min / Max Score    : {eval_stats['min_score']:.0f} / {eval_stats['max_score']:.0f} pipes",
            f"  Mean Total Reward  : {eval_stats['mean_reward']:.1f}",
            "",
            "7. OUTPUT ARTIFACTS",
            "-" * 76,
            f"  Q-Table            : {q_table_path}",
            f"  Learning Curve     : {plot_path}",
            f"  Results Report     : {target}",
            "=" * 76,
            "",
        ]
    )

    target.write_text("\n".join(lines), encoding="utf-8")
    return target


def save_learning_curve(
    scores: list[int],
    rewards: list[float],
    plot_path: str | Path,
    state_info: dict[str, Any],
    reward_config: dict[str, Any],
    num_states: int,
    eval_mean_score: float,
    ma_window: int = 100,
    show: bool = False,
) -> Path:
    """Create and save a 2-panel matplotlib plot of episode scores and rewards."""
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    target = Path(plot_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    episodes = np.arange(1, len(scores) + 1)
    ma_x_score, ma_score = moving_average([float(s) for s in scores], ma_window)
    ma_x_rew, ma_rew = moving_average(rewards, ma_window)

    features_label = ", ".join(state_info["features"])
    n_feat = len(state_info["features"])
    gap_label = "ON" if reward_config["use_gap_alignment_bonus"] else "OFF"

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True)
    fig.suptitle(
        f"Simplified Flappy Bird — Tabular Q-Learning\n"
        f"{n_feat}-feature ({features_label}) | Gap Bonus: {gap_label} | "
        f"Q-table: {num_states} states | Greedy Eval Mean: {eval_mean_score:.1f}",
        fontsize=12,
        fontweight="bold",
    )

    # Top panel: Score
    ax1.plot(episodes, scores, color="#64b5f6", alpha=0.35, linewidth=0.8, label="Episode Score")
    if ma_score.size > 0:
        ax1.plot(
            ma_x_score,
            ma_score,
            color="#0d47a1",
            linewidth=2.0,
            label=f"Moving Avg ({min(ma_window, len(scores))} ep)",
        )
    ax1.set_ylabel("Score (Pipes Cleared)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left")

    # Bottom panel: Reward
    ax2.plot(episodes, rewards, color="#81c784", alpha=0.35, linewidth=0.8, label="Episode Reward")
    if ma_rew.size > 0:
        ax2.plot(
            ma_x_rew,
            ma_rew,
            color="#1b5e20",
            linewidth=2.0,
            label=f"Moving Avg ({min(ma_window, len(rewards))} ep)",
        )
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Total Reward")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left")

    plt.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(target, dpi=140)
    if show:
        plt.show()
    plt.close(fig)
    return target


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fast headless tabular Q-learning trainer for Simplified Flappy Bird."
    )
    parser.add_argument("--episodes", type=int, default=5000, help="Number of training episodes.")
    parser.add_argument("--print-every", type=int, default=100, help="Progress log interval.")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=1000,
        help="Max steps per training episode (~30 pipes; truncated, still bootstraps).",
    )
    parser.add_argument(
        "--eval-max-steps",
        type=int,
        default=3000,
        help="Max steps per greedy evaluation episode (~92 pipes).",
    )

    # State discretization experiments
    parser.add_argument(
        "--use-vy",
        action="store_true",
        help="Enable 3rd state feature (vertical velocity vy).",
    )
    parser.add_argument("--dx-bin", type=float, default=None, help="Override dx_bin_size.")
    parser.add_argument("--dy-bin", type=float, default=None, help="Override dy_bin_size.")
    parser.add_argument("--vy-bin", type=float, default=None, help="Override vy_bin_size.")

    # Reward shaping experiments
    parser.add_argument(
        "--gap-bonus",
        action="store_true",
        help="Enable gap_alignment_bonus reward shaping.",
    )

    # Hyperparameters
    parser.add_argument("--alpha", type=float, default=None, help="Override learning rate alpha.")
    parser.add_argument("--gamma", type=float, default=None, help="Override discount factor gamma.")
    parser.add_argument("--epsilon-start", type=float, default=None, help="Override epsilon_start.")
    parser.add_argument("--epsilon-min", type=float, default=None, help="Override epsilon_min.")
    parser.add_argument("--epsilon-decay", type=float, default=None, help="Override epsilon_decay.")

    # Reproducibility & outputs
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--save-path", type=str, default="q_table.csv", help="Output Q-table path (.csv, .pkl, or .npy).")
    parser.add_argument("--plot-path", type=str, default="learning_curve.png", help="Output matplotlib PNG path.")
    parser.add_argument("--results-path", type=str, default="training_results.txt", help="Output plain-text training report path.")
    parser.add_argument("--eval-episodes", type=int, default=50, help="Greedy evaluation episodes after training.")
    parser.add_argument("--ma-window", type=int, default=100, help="Moving-average window for the plot.")
    parser.add_argument("--show", action="store_true", help="Display matplotlib plot interactively.")
    return parser.parse_args()


def _build_configs(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, float]]:
    """Apply CLI overrides onto copies of the default config dictionaries."""
    state_config = dict(STATE_CONFIG)
    if args.use_vy:
        state_config["use_vy"] = True
    for cli_attr, key in (("dx_bin", "dx_bin_size"), ("dy_bin", "dy_bin_size"), ("vy_bin", "vy_bin_size")):
        val = getattr(args, cli_attr)
        if val is not None:
            state_config[key] = val

    reward_config = dict(REWARD_CONFIG)
    if args.gap_bonus:
        reward_config["use_gap_alignment_bonus"] = True

    agent_config = dict(AGENT_CONFIG)
    for key in ("alpha", "gamma", "epsilon_start", "epsilon_min", "epsilon_decay"):
        val = getattr(args, key)
        if val is not None:
            agent_config[key] = val

    return state_config, reward_config, agent_config


def main() -> None:
    args = parse_args()
    state_config, reward_config, agent_config = _build_configs(args)

    env = FlappyBirdEnv(
        state_config=state_config,
        reward_config=reward_config,
        max_steps=args.max_steps,
        seed=args.seed,
    )
    agent = QLearningAgent(
        n_actions=env.n_actions,
        alpha=agent_config["alpha"],
        gamma=agent_config["gamma"],
        epsilon_start=agent_config["epsilon_start"],
        epsilon_min=agent_config["epsilon_min"],
        epsilon_decay=agent_config["epsilon_decay"],
        seed=args.seed,
    )

    state_info = env.describe_state_space()
    print("=" * 72)
    print("Simplified Flappy Bird — Headless Tabular Q-Learning Training")
    print("=" * 72)
    print(f"Episodes      : {args.episodes}  (max_steps={args.max_steps}, seed={args.seed})")
    print(
        f"State Space   : {len(state_info['features'])}-feature {state_info['features']} "
        f"| dx_bin={state_config['dx_bin_size']}, dy_bin={state_config['dy_bin_size']}"
        + (f", vy_bin={state_config['vy_bin_size']}" if state_config["use_vy"] else "")
    )
    print(f"Max States    : ~{state_info['total_states']} theoretical bins")
    print(
        f"Reward Config : alive={reward_config['alive_reward']}, "
        f"pass={reward_config['pass_pipe_reward']}, "
        f"collision={reward_config['collision_penalty']}, "
        f"gap_bonus={'ON' if reward_config['use_gap_alignment_bonus'] else 'OFF'}"
    )
    print(
        f"Hyperparams   : alpha={agent.alpha}, gamma={agent.gamma}, "
        f"eps={agent.epsilon_start}->{agent.epsilon_min} (decay={agent.epsilon_decay})"
    )
    print("-" * 72)

    scores: list[int] = []
    rewards: list[float] = []
    milestones: list[tuple[int, float, int, float, float, int, float]] = []
    best_score = 0
    start_time = time.perf_counter()

    for episode in range(1, args.episodes + 1):
        state = env.reset()
        ep_reward = 0.0
        done = False

        while not done:
            action = agent.select_action(state, greedy=False)
            next_state, reward, done, info = env.step(action)
            agent.update(
                state=state,
                action=action,
                reward=reward,
                next_state=next_state,
                terminated=bool(info["terminated"]),
            )
            ep_reward += reward
            state = next_state

        agent.decay_epsilon()
        ep_score = int(info["score"])
        scores.append(ep_score)
        rewards.append(ep_reward)
        if ep_score > best_score:
            best_score = ep_score

        if episode % args.print_every == 0 or episode == args.episodes:
            w = min(args.print_every, len(scores))
            recent_scores = scores[-w:]
            recent_rewards = rewards[-w:]
            avg_s = float(np.mean(recent_scores))
            max_s = int(max(recent_scores))
            avg_r = float(np.mean(recent_rewards))
            elapsed = time.perf_counter() - start_time
            milestones.append((episode, avg_s, max_s, avg_r, agent.epsilon, agent.num_states, elapsed))
            print(
                f"Ep {episode:5d}/{args.episodes} | "
                f"Avg Score: {avg_s:6.2f} | "
                f"Max: {max_s:3d} | "
                f"Avg Rew: {avg_r:7.1f} | "
                f"Eps: {agent.epsilon:.4f} | "
                f"Q-States: {agent.num_states:4d} | "
                f"{elapsed:5.1f}s"
            )

    total_time = time.perf_counter() - start_time
    print("-" * 72)
    print(f"Training completed in {total_time:.2f}s | Best train score: {best_score} | Q-table size: {agent.num_states}")

    # Save Q-table with experiment metadata
    metadata = {
        "state_config": state_config,
        "reward_config": reward_config,
        "agent_config": agent_config,
        "episodes_trained": args.episodes,
        "best_score": best_score,
        "seed": args.seed,
    }
    saved_path = agent.save(args.save_path, metadata=metadata)
    print(f"Saved Q-table to: {saved_path}")

    # Greedy evaluation
    eval_stats = evaluate_agent(
        agent=agent,
        state_config=state_config,
        reward_config=reward_config,
        episodes=args.eval_episodes,
        max_steps=args.eval_max_steps,
        seed=args.seed + 1000,
    )
    print(
        f"Greedy Eval ({args.eval_episodes} ep) -> "
        f"Mean: {eval_stats['mean_score']:.2f} | "
        f"Median: {eval_stats['median_score']:.1f} | "
        f"Min: {eval_stats['min_score']:.0f} | "
        f"Max: {eval_stats['max_score']:.0f} | "
        f"Mean Rew: {eval_stats['mean_reward']:.1f}"
    )

    # Save learning curve plot
    plot_file = save_learning_curve(
        scores=scores,
        rewards=rewards,
        plot_path=args.plot_path,
        state_info=state_info,
        reward_config=reward_config,
        num_states=agent.num_states,
        eval_mean_score=eval_stats["mean_score"],
        ma_window=args.ma_window,
        show=args.show,
    )
    print(f"Saved learning curve plot to: {plot_file}")

    # Save plain-text training report
    results_file = save_training_results(
        results_path=args.results_path,
        args=args,
        state_config=state_config,
        state_info=state_info,
        reward_config=reward_config,
        agent=agent,
        milestones=milestones,
        total_time=total_time,
        best_score=best_score,
        eval_stats=eval_stats,
        q_table_path=saved_path,
        plot_path=plot_file,
    )
    print(f"Saved training results to: {results_file}")
    print("=" * 72)


if __name__ == "__main__":
    main()
