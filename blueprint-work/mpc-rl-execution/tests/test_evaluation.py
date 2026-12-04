import numpy as np
import pytest
import torch

from exec_sim.evaluation import episode_seed, metrics, tail_loss, walk_forward
from exec_sim.ppo_cvar_agent import ActorCritic, collect, update


def test_tail_mean_with_fractional_tail_mass():
    assert tail_loss(np.arange(1, 21), alpha=0.95) == pytest.approx((19, 20))
    assert tail_loss([1, 3, 9], alpha=0.5) == pytest.approx((3, 7))


def test_paired_sharpe_and_undefined_reference():
    def episodes(costs):
        return [dict(shortfall_bps=cost, fill_rate=1, pre_sweep_fill_rate=0.8) for cost in costs]

    candidate, reference = episodes([1, 1, 4]), episodes([2, 3, 4])
    assert metrics(candidate, reference)["savings_sharpe"] == pytest.approx(1)
    assert metrics(reference, reference)["savings_sharpe"] is None


def test_walk_forward_no_overlap_within_each_fold():
    folds = list(walk_forward(10, 3, 6, 2))
    for fold in folds:
        assert fold.train.stop == fold.validation.start < fold.validation.stop == fold.test.start
        seeds = [episode_seed(17, day, "high") for day in range(fold.test.stop)]
        assert len(seeds) == len(set(seeds))
    assert folds[0].test.stop == folds[1].test.start
    assert folds[0].train.stop < folds[1].train.stop


def test_ppo_update_uses_finite_joint_action_likelihood_and_tail_penalty():
    torch.manual_seed(0)
    torch.set_num_threads(1)
    model = ActorCritic(horizon=4)
    scenarios = [(n, "normal") for n in range(6)]
    torch.manual_seed(1)
    batch, _, cvar = collect(model, scenarios, 21, 100, 0.80, 0.5)
    assert np.isfinite(cvar)
    assert all(torch.isfinite(column).all() for column in batch)
    torch.manual_seed(1)
    baseline_batch, _, _ = collect(model, scenarios, 21, 100, 0.80, 0)
    assert all(torch.equal(left, right) for left, right in zip(batch[:4], baseline_batch[:4]))
    assert not torch.equal(batch[-1], baseline_batch[-1])
    old_weights = model.actor.weight.detach().clone()
    update(model, torch.optim.Adam(model.parameters()), batch)
    assert not torch.equal(old_weights, model.actor.weight)
