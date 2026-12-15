# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Actor whose hidden layers are scaled and shifted by a conditioning input (feature-wise linear modulation)."""

from __future__ import annotations

import torch
from rsl_rl.models import MLPModel
from rsl_rl.modules.distribution import Distribution
from rsl_rl.utils import resolve_nn_activation
from tensordict import TensorDict
from torch import nn


class FilmBody(nn.Module):
    """MLP of the features in which the condition scales and shifts every hidden layer.

    Hidden layer ``i`` computes ``activation((1 + scale_i(c)) * linear_i(h) + shift_i(c))``. One generator network maps
    the condition ``c`` to all scales and shifts. Its last layer starts at zero, so the body starts as a plain MLP of
    the features and learns how far the condition changes it.
    """

    def __init__(
        self,
        feature_dim: int,
        condition_dim: int,
        output_dim: int,
        hidden_dims: list[int] | tuple[int, ...],
        film_hidden_dims: list[int] | tuple[int, ...],
        activation: str,
    ) -> None:
        """Construct the modulated layers and the generator of their scales and shifts.

        Args:
            feature_dim: Width of the features, the leading part of the input.
            condition_dim: Width of the condition, the trailing part of the input.
            output_dim: Width of the output.
            hidden_dims: Widths of the modulated hidden layers.
            film_hidden_dims: Widths of the hidden layers of the generator.
            activation: Activation of the hidden layers of both networks.
        """
        super().__init__()
        self.feature_dim = feature_dim
        self.modulated_dim = sum(hidden_dims)
        widths = [feature_dim, *hidden_dims]
        self.layers = nn.ModuleList(nn.Linear(width, hidden) for width, hidden in zip(widths[:-1], widths[1:]))
        self.activation = resolve_nn_activation(activation)
        self.output = nn.Linear(widths[-1], output_dim)
        generator: list[nn.Module] = []
        width = condition_dim
        for hidden in film_hidden_dims:
            generator += [nn.Linear(width, hidden), resolve_nn_activation(activation)]
            width = hidden
        # One scale and one shift per hidden unit.
        generator.append(nn.Linear(width, 2 * self.modulated_dim))
        nn.init.zeros_(generator[-1].weight)
        nn.init.zeros_(generator[-1].bias)
        self.generator = nn.Sequential(*generator)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``[features, condition]`` of shape ``(..., feature_dim + condition_dim)`` to the output."""
        hidden = x[..., : self.feature_dim]
        # All scales first, then all shifts, each in the order of the hidden layers.
        modulation = self.generator(x[..., self.feature_dim :])
        start = 0
        for layer in self.layers:
            width = layer.out_features
            scale = modulation[..., start : start + width]
            shift = modulation[..., self.modulated_dim + start : self.modulated_dim + start + width]
            hidden = self.activation((1.0 + scale) * layer(hidden) + shift)
            start += width
        return self.output(hidden)


class FilmActorModel(MLPModel):
    """A network term whose inputs named in ``condition`` modulate an MLP of its other inputs.

    The condition inputs are the last entries of the term's input list. Only they reach the generator of the scales
    and shifts; the other inputs are the features of the modulated MLP.
    """

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: list[int] | tuple[int, ...] = (512, 256, 128),
        activation: str = "elu",
        obs_normalization: bool = False,
        distribution_cfg: dict | None = None,
        condition: list[str] | tuple[str, ...] = (),
        film_hidden_dims: list[int] | tuple[int, ...] = (64,),
    ) -> None:
        """Construct the term with the modulated body in place of the plain MLP.

        Args:
            obs: Sample of the observations and of the outputs of upstream network terms.
            obs_groups: Input names of each term.
            obs_set: Name of this term.
            output_dim: Width of the output.
            hidden_dims: Widths of the modulated hidden layers.
            activation: Activation of the hidden layers.
            obs_normalization: Whether to normalize the concatenated inputs.
            distribution_cfg: Output distribution; one that initializes the output layer of the MLP is not supported.
            condition: Names of the inputs that modulate the body, the last entries of the input list.
            film_hidden_dims: Widths of the hidden layers of the generator of the scales and shifts.
        """
        keys = list(obs_groups[obs_set])
        condition = list(condition)
        if not condition or len(condition) >= len(keys) or keys[-len(condition) :] != condition:
            raise ValueError(f"The condition {condition} must be the last inputs of '{obs_set}', after its features.")
        if not hidden_dims:
            raise ValueError("FilmActorModel requires at least one hidden layer to modulate.")
        # The parent builds the normalizer and the distribution; its plain output layer is replaced below.
        super().__init__(
            obs,
            obs_groups,
            obs_set,
            output_dim,
            hidden_dims=[],
            activation=activation,
            obs_normalization=obs_normalization,
            distribution_cfg=distribution_cfg,
        )
        if (
            self.distribution is not None
            and type(self.distribution).init_mlp_weights is not Distribution.init_mlp_weights
        ):
            raise ValueError("FilmActorModel does not support a distribution that initializes the MLP output layer.")
        condition_dim = sum(obs[key].shape[-1] for key in condition)
        body_output_dim = self.distribution.input_dim if self.distribution is not None else output_dim
        self.mlp = FilmBody(
            self.obs_dim - condition_dim, condition_dim, body_output_dim, hidden_dims, film_hidden_dims, activation
        )
