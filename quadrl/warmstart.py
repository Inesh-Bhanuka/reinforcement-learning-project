"""Warm-start a PPO policy whose observation has extra entries appended.

``GateRaceEnv`` observes the hover policy's 111 entries followed by 5 racing
entries. :func:`expand_policy_obs` copies every parameter of the old policy into
a new one built for the wider observation; the first linear layer of each MLP
(policy and value), the only tensors whose shape depends on the observation size,
get the old weights in their first ``n_old`` input columns and zeros in the new
columns. With zero weights the new inputs have no effect, so the new network
computes exactly the same actions and values as the old one on the shared
entries, and training decides how much to use the new inputs.

Only plain MLP policies without observation normalisation are supported (all the
policies in this project).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def expand_state_dict(old: dict, new: dict) -> dict:
    """Return ``new``'s state dict filled from ``old``; input layers widened with zero columns."""
    out = {}
    for k, v_new in new.items():
        if k not in old:
            raise KeyError(f"parameter {k} missing from the old policy")
        v_old = old[k]
        if v_old.shape == v_new.shape:
            out[k] = v_old.clone()
        elif v_old.dim() == 2 and v_old.shape[0] == v_new.shape[0] and v_old.shape[1] < v_new.shape[1]:
            w = torch.zeros_like(v_new)
            w[:, : v_old.shape[1]] = v_old
            out[k] = w
        else:
            raise ValueError(f"cannot map {k}: {tuple(v_old.shape)} -> {tuple(v_new.shape)}")
    return out


def expand_policy_obs(old_policy: torch.nn.Module, new_policy: torch.nn.Module) -> None:
    """Load ``old_policy``'s weights into ``new_policy`` (in place), zero-initialising new input columns."""
    new_policy.load_state_dict(expand_state_dict(old_policy.state_dict(), new_policy.state_dict()))


def warm_start_ppo(old_path: str | Path, env: Any, **ppo_kwargs: Any) -> Any:
    """New ``PPO`` for ``env`` with the architecture of the saved model at ``old_path`` and its weights.

    ``ppo_kwargs`` are passed to ``PPO`` (learning rate, n_steps, ...). The policy's
    ``net_arch``, activation and ``log_std`` are taken from the old model.
    """
    from stable_baselines3 import PPO

    old = PPO.load(str(old_path), device=ppo_kwargs.get("device", "cpu"))
    pk = dict(old.policy_kwargs)
    pk.update(ppo_kwargs.pop("policy_kwargs", {}))
    model = PPO("MlpPolicy", env, policy_kwargs=pk, **ppo_kwargs)
    expand_policy_obs(old.policy, model.policy)
    return model
