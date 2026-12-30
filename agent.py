"""Core StateDiscretizer, TabularQLearningAgent, and episode rollout helpers."""

from typing import Dict, List, Literal, Sequence, Tuple
import numpy as np

GOAL_POSITION = 0.5
DecayMode = Literal["none", "linear", "exponential", "inverse"]


class StateDiscretizer:
    """Maps continuous [position, velocity] observations to discrete (pos_idx, vel_idx)."""

    def __init__(
        self,
        n_bins: int = 12,
        low: Sequence[float] = (-1.2, -0.07),
        high: Sequence[float] = (0.6, 0.07),
    ) -> None:
        self.n_pos_bins = self.n_vel_bins = int(n_bins)
        self.low = np.asarray(low, dtype=np.float64)
        self.high = np.asarray(high, dtype=np.float64)
        self._pos_low = float(self.low[0])
        self._vel_low = float(self.low[1])
        self._pos_scale = self.n_pos_bins / float(self.high[0] - self.low[0])
        self._vel_scale = self.n_vel_bins / float(self.high[1] - self.low[1])

    @classmethod
    def from_env(cls, env, n_bins: int = 12) -> "StateDiscretizer":
        return cls(n_bins=n_bins, low=env.observation_space.low, high=env.observation_space.high)

    @property
    def state_shape(self) -> Tuple[int, int]:
        return (self.n_pos_bins, self.n_vel_bins)

    def discretize(self, observation: Sequence[float]) -> Tuple[int, int]:
        pos_idx = int((float(observation[0]) - self._pos_low) * self._pos_scale)
        pos_idx = max(0, min(self.n_pos_bins - 1, pos_idx))
        vel_idx = int((float(observation[1]) - self._vel_low) * self._vel_scale)
        vel_idx = max(0, min(self.n_vel_bins - 1, vel_idx))
        return (pos_idx, vel_idx)


class TabularQLearningAgent:
    """Tabular Q-Learning agent matching the project notebook."""

    def __init__(
        self,
        state_shape: Tuple[int, int] = (12, 12),
        n_actions: int = 3,
        alpha: float = 0.1,
        alpha_min: float = 0.008,
        alpha_decay: float = 1.0,
        alpha_decay_mode: DecayMode = "none",
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.7,
        epsilon_decay_mode: DecayMode = "linear",
        initial_q: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.state_shape = tuple(state_shape)
        self.n_actions = int(n_actions)
        self.alpha_start = float(alpha)
        self.alpha = float(alpha)
        self.alpha_min = float(alpha_min)
        self.alpha_decay = float(alpha_decay)
        self.alpha_decay_mode = alpha_decay_mode
        self.gamma = float(gamma)
        self.epsilon_start = float(epsilon)
        self.epsilon = float(epsilon)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)
        self.epsilon_decay_mode = epsilon_decay_mode
        self.rng = np.random.default_rng(seed)
        self.q_table = np.full((*self.state_shape, self.n_actions), float(initial_q), dtype=np.float64)

    def select_action(self, state: Tuple[int, int], greedy: bool = False) -> int:
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        q_values = self.q_table[state[0], state[1]]
        q0, q1, q2 = float(q_values[0]), float(q_values[1]), float(q_values[2])
        if q0 >= q1 and q0 >= q2:
            return 0
        return 1 if q1 >= q2 else 2

    def update(self, state, action, reward, next_state, terminated) -> float:
        s_pos, s_vel = state
        current_q = float(self.q_table[s_pos, s_vel, action])
        if terminated:
            td_target = float(reward)
        else:
            next_row = self.q_table[next_state[0], next_state[1]]
            n0, n1, n2 = float(next_row[0]), float(next_row[1]), float(next_row[2])
            best_next_q = n0 if (n0 >= n1 and n0 >= n2) else (n1 if n1 >= n2 else n2)
            td_target = float(reward) + self.gamma * best_next_q
        td_error = td_target - current_q
        self.q_table[s_pos, s_vel, action] = current_q + self.alpha * td_error
        return td_error

    @staticmethod
    def _compute_decayed_value(start_val, current_val, min_val, decay_param, mode, episode, total_episodes):
        if mode == "none":
            return start_val
        if mode == "exponential":
            return max(min_val, current_val * decay_param)
        if mode == "linear":
            decay_steps = max(1, int(total_episodes * decay_param))
            progress = min(1.0, (episode + 1) / decay_steps)
            return start_val - progress * (start_val - min_val)
        if mode == "inverse":
            scale = max(1e-8, decay_param)
            return max(min_val, start_val / (1.0 + (episode + 1) / scale))
        raise ValueError(f"Unsupported decay mode: {mode}")

    def step_decay(self, episode: int, total_episodes: int) -> None:
        self.epsilon = self._compute_decayed_value(
            self.epsilon_start, self.epsilon, self.epsilon_min,
            self.epsilon_decay, self.epsilon_decay_mode, episode, total_episodes,
        )
        self.alpha = self._compute_decayed_value(
            self.alpha_start, self.alpha, self.alpha_min,
            self.alpha_decay, self.alpha_decay_mode, episode, total_episodes,
        )

    def greedy_policy_grid(self) -> np.ndarray:
        return np.argmax(self.q_table, axis=2)

    def state_value_grid(self) -> np.ndarray:
        return np.max(self.q_table, axis=2)


def rollout_episode(env, discretizer: StateDiscretizer, q_table: np.ndarray | None, seed: int = 1042) -> Dict:
    """Run one episode with greedy Q-table policy (or random if q_table is None) and capture frames."""
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    frames: List[np.ndarray] = []
    positions: List[float] = [float(obs[0])]
    velocities: List[float] = [float(obs[1])]
    actions: List[int] = []
    q_history: List[List[float]] = []
    total_reward = 0.0
    reached = False

    frame = env.render()
    if frame is not None:
        frames.append(frame)

    done = False
    while not done:
        state = discretizer.discretize(obs)
        if q_table is None:
            action = int(rng.integers(3))
            q_vals = [0.0, 0.0, 0.0]
        else:
            row = q_table[state[0], state[1]]
            action = int(np.argmax(row))
            q_vals = [float(row[0]), float(row[1]), float(row[2])]

        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += float(reward)
        actions.append(action)
        q_history.append(q_vals)
        positions.append(float(obs[0]))
        velocities.append(float(obs[1]))
        if terminated or float(obs[0]) >= GOAL_POSITION:
            reached = True
        done = terminated or truncated

        frame = env.render()
        if frame is not None:
            frames.append(frame)

    return {
        "frames": frames,
        "positions": positions,
        "velocities": velocities,
        "actions": actions,
        "q_history": q_history,
        "total_reward": total_reward,
        "steps": len(actions),
        "reached": reached,
    }
