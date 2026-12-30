"""Pre-train the key MountainCar-v0 Q-Learning models and save Q-tables for instant web demo."""

import json
import random
import time
from pathlib import Path
import gymnasium as gym
import numpy as np

from agent import GOAL_POSITION, StateDiscretizer, TabularQLearningAgent

MODELS_DIR = Path(__file__).parent / "saved_models"


def evaluate_q_table(q_table: np.ndarray | None, n_bins: int, n_episodes: int = 100, seed: int = 1042) -> dict:
    env = gym.make("MountainCar-v0", disable_env_checker=True)
    disc = StateDiscretizer.from_env(env, n_bins=n_bins)
    rng = np.random.default_rng(seed)
    rewards = np.zeros(n_episodes, dtype=np.float64)
    successes = np.zeros(n_episodes, dtype=bool)
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed if ep == 0 else None)
        done, total_r, reached = False, 0.0, False
        while not done:
            if q_table is None:
                action = int(rng.integers(3))
            else:
                s = disc.discretize(obs)
                action = int(np.argmax(q_table[s[0], s[1]]))
            obs, r, terminated, truncated, _ = env.step(action)
            total_r += float(r)
            if terminated or float(obs[0]) >= GOAL_POSITION:
                reached = True
            done = terminated or truncated
        rewards[ep] = total_r
        successes[ep] = reached
    env.close()
    return {
        "test_success_rate_pct": round(float(np.mean(successes) * 100.0), 1),
        "test_avg_reward": round(float(np.mean(rewards)), 2),
        "test_std_reward": round(float(np.std(rewards)), 2),
        "test_best_reward": round(float(np.max(rewards)), 1),
    }


def train_and_save(cfg: dict, episodes: int = 15000, seed: int = 42) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    env = gym.make("MountainCar-v0", disable_env_checker=True)
    env.action_space.seed(seed)
    disc = StateDiscretizer.from_env(env, n_bins=cfg["n_bins"])
    agent = TabularQLearningAgent(
        state_shape=disc.state_shape,
        n_actions=env.action_space.n,
        alpha=cfg["alpha"],
        alpha_min=cfg.get("alpha_min", 0.008),
        alpha_decay=cfg.get("alpha_decay", 1.0),
        alpha_decay_mode=cfg.get("alpha_decay_mode", "none"),
        gamma=cfg["gamma"],
        epsilon=cfg["epsilon"],
        epsilon_min=cfg["epsilon_min"],
        epsilon_decay=cfg["epsilon_decay"],
        epsilon_decay_mode=cfg["epsilon_decay_mode"],
        seed=seed,
    )

    t0 = time.perf_counter()
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed if ep == 0 else None)
        state = disc.discretize(obs)
        done = False
        while not done:
            action = agent.select_action(state, greedy=False)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            next_state = disc.discretize(next_obs)
            agent.update(state, action, float(reward), next_state, terminated)
            state = next_state
            done = terminated or truncated
        agent.step_decay(ep, episodes)
    train_sec = round(time.perf_counter() - t0, 2)
    env.close()

    np.save(MODELS_DIR / f"{cfg['id']}.npy", agent.q_table)
    metrics = evaluate_q_table(agent.q_table, cfg["n_bins"])
    metrics.update({
        "id": cfg["id"],
        "label": cfg["label"],
        "n_bins": cfg["n_bins"],
        "alpha": cfg["alpha_desc"],
        "gamma": cfg["gamma"],
        "epsilon": cfg["eps_desc"],
        "train_time_sec": train_sec,
        "description": cfg["description"],
    })
    return metrics


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    configs = [
        {
            "id": "best_n20_tuned",
            "label": "Best Tuned (N=20, alpha=0.15->0.01)",
            "n_bins": 20,
            "alpha": 0.15,
            "alpha_min": 0.01,
            "alpha_decay": 1.0,
            "alpha_decay_mode": "linear",
            "gamma": 0.99,
            "epsilon": 1.0,
            "epsilon_min": 0.0,
            "epsilon_decay": 0.6,
            "epsilon_decay_mode": "linear",
            "alpha_desc": "0.15 -> 0.01 (linear)",
            "eps_desc": "1.0 -> 0.0 (60% linear)",
            "description": "Our best tuned agent: 20x20 grid with annealed learning rate. Beats -110 solved threshold.",
        },
        {
            "id": "baseline_n12",
            "label": "Baseline (N=12, alpha=0.1)",
            "n_bins": 12,
            "alpha": 0.1,
            "gamma": 0.99,
            "epsilon": 1.0,
            "epsilon_min": 0.0,
            "epsilon_decay": 0.7,
            "epsilon_decay_mode": "linear",
            "alpha_desc": "0.1 (fixed)",
            "eps_desc": "1.0 -> 0.0 (70% linear)",
            "description": "Paper grid (12x12) with practical alpha=0.1 and linear epsilon decay.",
        },
        {
            "id": "gamma_055_paper",
            "label": "Myopic Paper (N=12, gamma=0.55)",
            "n_bins": 12,
            "alpha": 0.1,
            "gamma": 0.55,
            "epsilon": 1.0,
            "epsilon_min": 0.0,
            "epsilon_decay": 0.7,
            "epsilon_decay_mode": "linear",
            "alpha_desc": "0.1 (fixed)",
            "eps_desc": "1.0 -> 0.0 (70% linear)",
            "description": "Low discount factor gamma=0.55 from Chavali et al. (2022) Table II: fails delayed credit.",
        },
    ]

    summary = []
    for cfg in configs:
        print(f"Training {cfg['label']}...")
        m = train_and_save(cfg)
        print(f"  -> Test Success: {m['test_success_rate_pct']}%, Avg Reward: {m['test_avg_reward']} ({m['train_time_sec']}s)")
        summary.append(m)

    random_metrics = evaluate_q_table(None, n_bins=12)
    random_metrics.update({
        "id": "random_baseline",
        "label": "Random Baseline",
        "n_bins": 12,
        "alpha": "-",
        "gamma": "-",
        "epsilon": "1.0 (uniform random)",
        "train_time_sec": 0.0,
        "description": "Picks Push Left, No Push, or Push Right uniformly at random every step.",
    })
    summary.append(random_metrics)

    with open(MODELS_DIR / "models_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("All models saved to", MODELS_DIR)


if __name__ == "__main__":
    main()
