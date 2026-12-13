"""Replay buffer, a small balance task, and a DQN training loop."""

from __future__ import annotations

import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .models import DeepQNetwork


class ExperienceReplay:
    def __init__(self, capacity: int = 8000):
        self.buffer: deque = deque(maxlen=capacity)

    def push(self, experience) -> None:
        self.buffer.append(experience)

    def __len__(self) -> int:
        return len(self.buffer)

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.asarray(states, dtype=np.float32),
            np.asarray(actions, dtype=np.int64),
            np.asarray(rewards, dtype=np.float32),
            np.asarray(next_states, dtype=np.float32),
            np.asarray(dones, dtype=np.float32),
        )


class BalanceEnv:
    """Lightweight cart-pole style task derived from the earlier demo."""

    def __init__(self, max_steps: int = 120):
        self.max_steps = max_steps
        self.steps = 0
        self.state = np.zeros(4, dtype=np.float32)

    def reset(self):
        self.steps = 0
        self.state = np.random.uniform(-0.05, 0.05, 4).astype(np.float32)
        return self.state.copy()

    def step(self, action: int):
        force = 1.0 if action == 1 else -1.0
        position, velocity, angle, angular_velocity = self.state
        angular_velocity = angular_velocity + 0.12 * angle + 0.08 * force
        angle = angle + angular_velocity
        velocity = velocity + 0.05 * force
        position = position + velocity
        self.state = np.array([position, velocity, angle, angular_velocity], dtype=np.float32)
        self.steps += 1
        failed = abs(angle) > 0.6 or abs(position) > 2.4
        done = failed or self.steps >= self.max_steps
        reward = -1.0 if failed else 1.0
        return self.state.copy(), reward, done


def train_dqn(
    device: torch.device,
    episodes: int = 80,
    batch_size: int = 64,
    gamma: float = 0.98,
    seed: int = 42,
) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    env = BalanceEnv()
    policy = DeepQNetwork(4, 2).to(device)
    target = DeepQNetwork(4, 2).to(device)
    target.load_state_dict(policy.state_dict())
    optimizer = optim.Adam(policy.parameters(), lr=1e-3)
    replay = ExperienceReplay()
    epsilon = 1.0
    returns: list[float] = []

    for episode in range(episodes):
        state = env.reset()
        total = 0.0
        done = False
        while not done:
            if random.random() < epsilon:
                action = random.randrange(2)
            else:
                with torch.no_grad():
                    q = policy(torch.from_numpy(state).unsqueeze(0).to(device))
                    action = int(q.argmax(dim=1).item())
            next_state, reward, done = env.step(action)
            replay.push((state, action, reward, next_state, float(done)))
            state = next_state
            total += reward

            if len(replay) >= batch_size:
                states, actions, rewards, next_states, dones = replay.sample(batch_size)
                states_t = torch.from_numpy(states).to(device)
                actions_t = torch.from_numpy(actions).to(device)
                rewards_t = torch.from_numpy(rewards).to(device)
                next_t = torch.from_numpy(next_states).to(device)
                dones_t = torch.from_numpy(dones).to(device)
                q_values = policy(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    next_q = target(next_t).max(dim=1).values
                    expected = rewards_t + gamma * next_q * (1.0 - dones_t)
                loss = nn.functional.smooth_l1_loss(q_values, expected)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        epsilon = max(0.05, epsilon * 0.97)
        if episode % 10 == 0:
            target.load_state_dict(policy.state_dict())
        returns.append(total)

    window = returns[-10:] if len(returns) >= 10 else returns
    return {
        "returns": returns,
        "mean_last": float(np.mean(window)),
        "best": float(np.max(returns)),
    }
