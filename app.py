"""Streamlit Web Interface for MountainCar-v0 Tabular Q-Learning Demo."""

import json
import time
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np
import pandas as pd
import streamlit as st

from agent import StateDiscretizer, rollout_episode

MODELS_DIR = Path(__file__).parent / "saved_models"
ACTION_NAMES = {0: "0: Push Left", 1: "1: No Push", 2: "2: Push Right"}

st.set_page_config(
    page_title="MountainCar-v0 Q-Learning Demo",
    page_icon="🏔️",
    layout="wide",
)


@st.cache_data
def load_summary():
    with open(MODELS_DIR / "models_summary.json", "r", encoding="utf-8") as f:
        return json.load(f)


def load_q_table(model_id: str) -> np.ndarray | None:
    if model_id == "random_baseline":
        return None
    return np.load(MODELS_DIR / f"{model_id}.npy")


def plot_xai_heatmaps(q_table: np.ndarray | None, n_bins: int, positions: list, velocities: list):
    fig, (ax_pol, ax_val) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=130)
    extent = [-1.2, 0.6, -0.07, 0.07]

    if q_table is None:
        policy_grid = np.ones((n_bins, n_bins))
        value_grid = np.zeros((n_bins, n_bins))
    else:
        policy_grid = np.argmax(q_table, axis=2).T
        value_grid = np.max(q_table, axis=2).T

    cmap_act = ListedColormap(["#d95f02", "#e0e0e0", "#1b9e77"])
    norm_act = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap_act.N)
    im_pol = ax_pol.imshow(policy_grid, origin="lower", aspect="auto", extent=extent, cmap=cmap_act, norm=norm_act)
    cbar = fig.colorbar(im_pol, ax=ax_pol, ticks=[0, 1, 2], fraction=0.046, pad=0.04)
    cbar.ax.set_yticklabels(["Left (0)", "Coast (1)", "Right (2)"])
    ax_pol.axhline(0.0, color="black", linestyle="--", linewidth=0.9, alpha=0.6)
    ax_pol.axvline(0.5, color="#b2182b", linestyle="--", linewidth=1.2, label="Goal (x=0.5)")
    if positions:
        ax_pol.plot(positions, velocities, color="cyan", linewidth=1.8, label="Episode Trajectory")
        ax_pol.scatter([positions[0]], [velocities[0]], color="yellow", s=35, zorder=5, label="Start")
    ax_pol.set_title("Global XAI: Learned Greedy Policy π*(s)")
    ax_pol.set_xlabel("Position")
    ax_pol.set_ylabel("Velocity")
    ax_pol.legend(loc="upper left", fontsize=7.5)

    im_val = ax_val.imshow(value_grid, origin="lower", aspect="auto", extent=extent, cmap="viridis")
    fig.colorbar(im_val, ax=ax_val, fraction=0.046, pad=0.04, label="Max Q(s, a)")
    ax_val.axhline(0.0, color="white", linestyle="--", linewidth=0.9, alpha=0.6)
    ax_val.axvline(0.5, color="#ff6b6b", linestyle="--", linewidth=1.2)
    if positions:
        ax_val.plot(positions, velocities, color="white", linewidth=1.5, alpha=0.85)
    ax_val.set_title("State-Value Surface V*(s) = max_a Q(s,a)")
    ax_val.set_xlabel("Position")
    ax_val.set_ylabel("Velocity")

    fig.tight_layout()
    return fig


def main():
    st.title("🏔️ MountainCar-v0 — Tabular Q-Learning Deployment & XAI Demo")
    st.caption("Interactive web interface comparing Chavali et al. (2022) baselines vs. our tuned N=20 Q-Learning agent.")

    if not (MODELS_DIR / "models_summary.json").exists():
        st.error("Pre-trained models not found. Please run `python train_models.py` first.")
        return

    summary = load_summary()
    by_id = {m["id"]: m for m in summary}
    model_labels = {m["label"]: m["id"] for m in summary}

    # Sidebar controls
    st.sidebar.header("Simulation Controls")
    selected_label = st.sidebar.selectbox("Select Agent Model", list(model_labels.keys()), index=0)
    model_id = model_labels[selected_label]
    meta = by_id[model_id]

    seed = st.sidebar.number_input("Test Episode Seed", min_value=0, max_value=99999, value=1042, step=1)
    playback_delay = st.sidebar.slider("Animation Frame Delay (ms)", min_value=5, max_value=80, value=20, step=5)
    run_btn = st.sidebar.button("▶️ Run Live Episode", type="primary", use_container_width=True)

    st.sidebar.markdown("---")
    st.sidebar.markdown(f"**Model Details:**\n- Grid: `{meta['n_bins']}×{meta['n_bins']}`\n- α: `{meta['alpha']}`\n- γ: `{meta['gamma']}`\n- ε: `{meta['epsilon']}`")
    st.sidebar.info(meta["description"])

    # Top KPI row
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("100-Ep Test Success", f"{meta['test_success_rate_pct']}%")
    k2.metric("100-Ep Avg Reward", f"{meta['test_avg_reward']}")
    k3.metric("Solved Threshold", "-110.0")
    k4.metric("Training Time", f"{meta['train_time_sec']}s")

    tab_live, tab_bench = st.tabs(["🎮 Live Agent & XAI Inspection", "📊 Benchmark Comparison"])

    with tab_live:
        if run_btn or "last_rollout" not in st.session_state or st.session_state.get("last_model") != model_id or st.session_state.get("last_seed") != seed:
            q_table = load_q_table(model_id)
            env = gym.make("MountainCar-v0", render_mode="rgb_array", disable_env_checker=True)
            disc = StateDiscretizer.from_env(env, n_bins=meta["n_bins"])
            rollout = rollout_episode(env, disc, q_table, seed=int(seed))
            env.close()
            st.session_state["last_rollout"] = rollout
            st.session_state["last_model"] = model_id
            st.session_state["last_seed"] = seed
        else:
            rollout = st.session_state["last_rollout"]
            q_table = load_q_table(model_id)

        col_sim, col_xai = st.columns([1.0, 1.35])

        with col_sim:
            st.subheader("Live Environment Simulation")
            frame_slot = st.empty()
            telemetry_slot = st.empty()

            if run_btn:
                for i, frame in enumerate(rollout["frames"]):
                    frame_slot.image(frame, caption=f"Step {i}/{rollout['steps']}", use_container_width=True)
                    act_txt = ACTION_NAMES[rollout["actions"][i - 1]] if i > 0 else "Initial State"
                    telemetry_slot.markdown(
                        f"**Position:** `{rollout['positions'][i]:.3f}` | "
                        f"**Velocity:** `{rollout['velocities'][i]:.4f}` | "
                        f"**Action:** `{act_txt}` | "
                        f"**Reward:** `{-i}`"
                    )
                    time.sleep(playback_delay / 1000.0)
            else:
                last_idx = len(rollout["frames"]) - 1
                frame_slot.image(rollout["frames"][last_idx], caption=f"Final Frame (Step {rollout['steps']})", use_container_width=True)

            if rollout["reached"]:
                st.success(f"🏁 Goal Reached! Total Reward: {rollout['total_reward']:.0f} ({rollout['steps']} steps)")
            else:
                st.error(f"⏱️ Timed Out at 200 Steps! Total Reward: {rollout['total_reward']:.0f}")

        with col_xai:
            st.subheader("Explainable AI (XAI) — Policy & Value Heatmaps")
            fig = plot_xai_heatmaps(q_table, meta["n_bins"], rollout["positions"], rollout["velocities"])
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            if q_table is not None and rollout["steps"] > 0:
                step_inspect = st.slider("Inspect Local Q-Values at Step:", 0, rollout["steps"] - 1, 0)
                q_vals = rollout["q_history"][step_inspect]
                chosen = rollout["actions"][step_inspect]
                q_df = pd.DataFrame({
                    "Action": ["0: Push Left", "1: No Push", "2: Push Right"],
                    "Q-Value": q_vals,
                })
                st.markdown(f"**Local XAI (Step {step_inspect}):** Pos=`{rollout['positions'][step_inspect]:.3f}`, Vel=`{rollout['velocities'][step_inspect]:.4f}` → Chosen: **`{ACTION_NAMES[chosen]}`**")
                st.bar_chart(q_df.set_index("Action"), height=180)

    with tab_bench:
        st.subheader("Model Comparison Summary (100 Greedy Test Episodes)")
        df = pd.DataFrame(summary)[["label", "n_bins", "alpha", "gamma", "epsilon", "test_success_rate_pct", "test_avg_reward", "test_best_reward", "train_time_sec"]]
        df.columns = ["Model", "Grid N", "Alpha (α)", "Gamma (γ)", "Epsilon (ε)", "Test Success (%)", "Test Avg Reward", "Test Best Reward", "Train Time (s)"]
        st.dataframe(df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
