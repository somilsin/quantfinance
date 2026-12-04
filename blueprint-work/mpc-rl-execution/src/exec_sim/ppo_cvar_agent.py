"""Clipped actor-critic PPO with a trajectory-level CVaR loss."""

import numpy as np
import torch
from torch import nn
from torch.distributions import Bernoulli, Beta

from .env import ExecutionSimulator
from .evaluation import episode_seed, rollout, tail_loss
from .market_impact import REGIMES


class ActorCritic(nn.Module):
    def __init__(self, horizon):
        super().__init__()
        self.horizon = horizon
        self.register_buffer("feature_scale", torch.tensor([1, 1, 8, 1, 12, 20]))
        self.trunk = nn.Sequential(nn.Linear(6, 48), nn.Tanh(), nn.Linear(48, 48), nn.Tanh())
        self.actor = nn.Linear(48, 3)
        self.critic = nn.Linear(48, 1)
        nn.init.normal_(self.actor.weight, std=0.01)
        with torch.no_grad():
            self.actor.bias.copy_(torch.tensor([0.0, 1.0, -1.0]))

    def forward(self, observations):
        hidden = self.trunk(observations / self.feature_scale)
        timing, precision, placement = self.actor(hidden).unbind(-1)
        time_left = observations[..., 1] * self.horizon
        twap = time_left.clamp_min(1).reciprocal().clamp(0.01, 0.98)
        mean = torch.sigmoid(torch.logit(twap) + timing).clamp(0.005, 0.995)
        concentration = 4 + 40 * torch.sigmoid(precision)
        fraction = Beta(mean * concentration, (1 - mean) * concentration)
        passive = Bernoulli(logits=placement)
        return fraction, passive, self.critic(hidden).squeeze(-1)

    @torch.no_grad()
    def policy(self, simulator, observation):
        fraction, passive, _ = self(torch.as_tensor(observation))
        return {"fraction": float(fraction.mean), "passive": int(passive.probs >= 0.5)}


@torch.no_grad()
def collect(model, scenarios, seed, quantity, alpha, risk_weight):
    simulators = [
        ExecutionSimulator(horizon=model.horizon, quantity=quantity, sigma_bps=REGIMES[regime])
        for _, regime in scenarios
    ]
    observations = [
        simulator.reset(seed=episode_seed(seed, day, regime))[0]
        for simulator, (day, regime) in zip(simulators, scenarios)
    ]
    transitions = []
    for _ in range(model.horizon):
        state = torch.as_tensor(np.stack(observations))
        fraction_distribution, placement_distribution, value = model(state)
        fraction = fraction_distribution.sample().clamp(1e-6, 1 - 1e-6)
        passive = placement_distribution.sample()
        old_log_prob = fraction_distribution.log_prob(fraction) + placement_distribution.log_prob(passive)
        outcomes = [
            simulator.step({"fraction": size, "passive": placement})
            for simulator, size, placement in zip(simulators, fraction.tolist(), passive.tolist())
        ]
        observations = [outcome[0] for outcome in outcomes]
        rewards = torch.tensor([outcome[1] for outcome in outcomes], dtype=torch.float32)
        transitions.append((state, fraction, passive, old_log_prob, value, rewards))

    state, fraction, passive, old_log_prob, values, rewards = [
        torch.stack(column) for column in zip(*transitions)
    ]
    costs = np.array([outcome[4]["shortfall_bps"] for outcome in outcomes])
    threshold, cvar = tail_loss(costs, alpha)
    # The batch-common VaR term has no action-dependent policy gradient.
    # Reward only the differentiating per-trajectory excess above the threshold.
    excess = torch.tensor(np.maximum(costs - threshold, 0), dtype=torch.float32)
    rewards[-1] -= risk_weight * excess / (1 - alpha)
    # A fixed scale preserves the risk objective while tempering value gradients.
    rewards = rewards / 20.0
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros_like(rewards[-1])
    next_value = torch.zeros_like(gae)
    for step in reversed(range(model.horizon)):
        gae = rewards[step] + next_value - values[step] + 0.95 * gae
        advantages[step] = gae
        next_value = values[step]
    targets = advantages + values
    flat_advantages = advantages.flatten()
    flat_advantages = (flat_advantages - flat_advantages.mean()) / flat_advantages.std(unbiased=False).clamp_min(1e-6)
    batch = (state.flatten(0, 1), fraction.flatten(), passive.flatten(), old_log_prob.flatten(),
             flat_advantages, targets.flatten())
    return batch, float(costs.mean()), cvar


def update(model, optimizer, batch, epochs=4, minibatch=128):
    for _ in range(epochs):
        indices = torch.randperm(batch[0].shape[0])
        for idx in indices.split(minibatch):
            observation, fraction, passive, old_log_prob, advantages, target = [item[idx] for item in batch]
            frac_dist, pass_dist, value = model(observation)
            log_prob = frac_dist.log_prob(fraction) + pass_dist.log_prob(passive)
            ratio = (log_prob - old_log_prob).exp()
            actor_loss = -torch.minimum(ratio * advantages, ratio.clamp(0.8, 1.2) * advantages).mean()
            critic_loss = nn.functional.smooth_l1_loss(value, target)
            entropy = (frac_dist.entropy() + pass_dist.entropy()).mean()
            loss = actor_loss + 0.5 * critic_loss - 0.005 * entropy
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()


def validation_objective(model, days, seed, quantity, alpha, risk_weight):
    costs = [
        rollout(model.policy, regime, episode_seed(seed, day, regime), horizon=model.horizon,
                quantity=quantity)["shortfall_bps"]
        for day in days for regime in REGIMES
    ]
    return float(np.mean(costs) + risk_weight * tail_loss(costs, alpha)[1])


def train(fold, *, seed, horizon, quantity, updates, batch_episodes, alpha, risk_weight):
    if updates < 1 or batch_episodes < 2 or risk_weight < 0 or not 0 < alpha < 1:
        raise ValueError("invalid training configuration")
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    training_rng = np.random.default_rng(seed)
    model = ActorCritic(horizon)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    regimes = tuple(REGIMES)
    best_score = float("inf")
    history = []
    for iteration in range(1, updates + 1):
        days = training_rng.choice(fold.train, size=batch_episodes, replace=batch_episodes > len(fold.train))
        scenarios = [(int(day), regimes[(index + iteration) % len(regimes)]) for index, day in enumerate(days)]
        batch, mean, cvar = collect(model, scenarios, seed, quantity, alpha, risk_weight)
        update(model, optimizer, batch)
        record = {"update": iteration, "train_mean_bps": mean, "train_cvar_bps": cvar}
        if iteration % 5 == 0 or iteration in {1, updates}:
            score = validation_objective(model, fold.validation, seed, quantity, alpha, risk_weight)
            record["validation_objective_bps"] = score
            if score < best_score:
                best_score = score
                best_iteration = iteration
                best_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
        history.append(record)
    return best_state, best_iteration, history
