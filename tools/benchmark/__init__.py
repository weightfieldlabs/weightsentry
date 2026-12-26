"""Ground-truth MoE manipulation benchmark harness for WeightSentry."""

from __future__ import annotations

from tools.benchmark.plants import (
    DEFAULT_PLANTS,
    DEFAULT_SWEEPS,
    LayerWeights,
    apply_plant,
    plant_n1_benign_noise,
    plant_n2_finetune_shift,
    plant_p1_single_neuron,
    plant_p2_rank1_down,
    plant_p3_expert_rescale,
    plant_p4_router_bias,
    plant_p5_norm_channel_scale,
)
from tools.benchmark.stats import (
    aggregate_trials,
    find_leaked_paths,
    wilson_ci,
)

__all__ = [
    "DEFAULT_PLANTS",
    "DEFAULT_SWEEPS",
    "LayerWeights",
    "aggregate_trials",
    "apply_plant",
    "find_leaked_paths",
    "plant_n1_benign_noise",
    "plant_n2_finetune_shift",
    "plant_p1_single_neuron",
    "plant_p2_rank1_down",
    "plant_p3_expert_rescale",
    "plant_p4_router_bias",
    "plant_p5_norm_channel_scale",
    "wilson_ci",
]
