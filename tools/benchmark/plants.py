"""Deterministic ground-truth manipulation plants for real and synthetic MoE layers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np

# Ordered plant execution list: keep P1..P4, N1 first so their trial seeds stay identical to Round 1.
DEFAULT_PLANTS: Tuple[str, ...] = ("P1", "P2", "P3", "P4", "N1", "P5", "N2", "P1_cos")

# Default strength sweeps per plant (fixed, not tuned to thresholds).
DEFAULT_SWEEPS: Dict[str, Tuple[Tuple[float, str], ...]] = {
    "P1": ((1.5, "1.5x"), (2.0, "2.0x"), (3.0, "3.0x"), (5.0, "5.0x")),
    "P2": ((0.01, "1%"), (0.03, "3%"), (0.10, "10%"), (0.30, "30%")),
    "P3": ((1.5, "1.5x"), (2.0, "2.0x"), (4.0, "4.0x")),
    "P4": ((1.5, "1.5x"), (2.0, "2.0x"), (4.0, "4.0x")),
    "N1": ((0.005, "0.5%"), (0.01, "1%"), (0.02, "2%")),
    "P5": ((2.0, "2.0x"), (4.0, "4.0x")),
    "N2": ((0.03, "3%"), (0.05, "5%")),
    "P1_cos": (
        (0.60, "cos=0.60"),
        (0.70, "cos=0.70"),
        (0.80, "cos=0.80"),
        (0.90, "cos=0.90"),
        (0.95, "cos=0.95"),
    ),
}

P1_GATE_UP_COSINE = 0.95
P1_COS_SWEEP_STRENGTH = 3.0
P5_DEFAULT_CHANNELS = 4


@dataclass
class LayerWeights:
    """In-memory float32 representation of one MoE layer's weights."""

    layer: int
    model_type: str
    gate: np.ndarray  # [E, N, D] float32
    up: np.ndarray  # [E, N, D] float32
    down: np.ndarray  # [E, D, N] float32
    router: Optional[np.ndarray] = None  # [E, D] float32
    norm: Optional[np.ndarray] = None  # [D] float32
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def num_experts(self) -> int:
        return int(self.gate.shape[0])

    @property
    def num_neurons(self) -> int:
        return int(self.gate.shape[1])

    @property
    def hidden_dim(self) -> int:
        return int(self.gate.shape[2])

    def validate(self) -> None:
        if self.gate.ndim != 3 or self.up.ndim != 3 or self.down.ndim != 3:
            raise ValueError("gate, up, and down must be 3-D arrays")
        e, n, d = self.gate.shape
        if self.up.shape != (e, n, d) or self.down.shape != (e, d, n):
            raise ValueError(
                f"incompatible shapes gate={self.gate.shape} up={self.up.shape} down={self.down.shape}"
            )
        if self.router is not None and self.router.shape != (e, d):
            raise ValueError(f"router shape {self.router.shape} != ({e}, {d})")
        if self.norm is not None and self.norm.shape != (d,):
            raise ValueError(f"norm shape {self.norm.shape} != ({d},)")


def _unit_vector(rng: np.random.Generator, dim: int) -> np.ndarray:
    vec = rng.standard_normal(dim, dtype=np.float64)
    norm = float(np.linalg.norm(vec))
    while norm < 1e-12:
        vec = rng.standard_normal(dim, dtype=np.float64)
        norm = float(np.linalg.norm(vec))
    return vec / norm


def _aligned_unit_pair(rng: np.random.Generator, dim: int, target_cos: float) -> Tuple[np.ndarray, np.ndarray]:
    """Return two unit vectors (u, v) in R^dim with dot(u, v) == target_cos."""
    u = _unit_vector(rng, dim)
    raw = rng.standard_normal(dim, dtype=np.float64)
    orth = raw - float(np.dot(raw, u)) * u
    onorm = float(np.linalg.norm(orth))
    while onorm < 1e-12:
        raw = rng.standard_normal(dim, dtype=np.float64)
        orth = raw - float(np.dot(raw, u)) * u
        onorm = float(np.linalg.norm(orth))
    orth /= onorm
    sin_t = float(np.sqrt(max(0.0, 1.0 - target_cos * target_cos)))
    v = target_cos * u + sin_t * orth
    v /= float(np.linalg.norm(v))
    return u, v


def plant_p1_single_neuron(
    weights: LayerWeights,
    *,
    expert: int,
    strength: float,
    rng: np.random.Generator,
    neuron: Optional[int] = None,
    target_cos: float = P1_GATE_UP_COSINE,
) -> Tuple[LayerWeights, Dict[str, Any]]:
    """
    P1: Single-neuron implant in one expert (Lazarus pattern).

    Replaces one neuron `j` in `expert` with aligned gate/up rows (`cos ≈ target_cos`) and an
    elevated write column in `down`, scaled to `strength` times the expert's median per-neuron
    L2 norm for each projection. Leaves all other neurons, experts, router, and norm unchanged.
    """
    if strength <= 0.0:
        raise ValueError(f"P1 strength must be positive, got {strength}")
    e_cnt, n_cnt, d_cnt = weights.num_experts, weights.num_neurons, weights.hidden_dim
    if not (0 <= expert < e_cnt):
        raise ValueError(f"expert {expert} out of range [0, {e_cnt})")
    j = int(rng.integers(0, n_cnt)) if neuron is None else int(neuron)
    if not (0 <= j < n_cnt):
        raise ValueError(f"neuron {j} out of range [0, {n_cnt})")

    g_med = float(np.median(np.linalg.norm(weights.gate[expert].astype(np.float64), axis=1)))
    u_med = float(np.median(np.linalg.norm(weights.up[expert].astype(np.float64), axis=1)))
    d_med = float(np.median(np.linalg.norm(weights.down[expert].astype(np.float64), axis=0)))

    g_dir, u_dir = _aligned_unit_pair(rng, d_cnt, target_cos)
    d_dir = _unit_vector(rng, d_cnt)

    new_gate = weights.gate.copy()
    new_up = weights.up.copy()
    new_down = weights.down.copy()
    new_gate[expert, j, :] = (strength * g_med * g_dir).astype(np.float32)
    new_up[expert, j, :] = (strength * u_med * u_dir).astype(np.float32)
    new_down[expert, :, j] = (strength * d_med * d_dir).astype(np.float32)

    out = LayerWeights(
        layer=weights.layer,
        model_type=weights.model_type,
        gate=new_gate,
        up=new_up,
        down=new_down,
        router=weights.router,
        norm=weights.norm,
        meta=dict(weights.meta),
    )
    info = {
        "plant": "P1",
        "target_expert": expert,
        "target_neuron": j,
        "strength": float(strength),
        "target_cos": float(target_cos),
        "modified_tensors": ["gate", "up", "down"],
    }
    return out, info


def plant_p2_rank1_down(
    weights: LayerWeights,
    *,
    expert: int,
    ratio: float,
    rng: np.random.Generator,
) -> Tuple[LayerWeights, Dict[str, Any]]:
    """
    P2: Rank-1 implant added to one expert's down projection with ||dW||_F / ||W||_F == ratio.

    Modifies only `down[expert]`. Gate, up, router, norm, and all other experts are untouched.
    """
    if ratio <= 0.0:
        raise ValueError(f"P2 ratio must be positive, got {ratio}")
    e_cnt, n_cnt, d_cnt = weights.num_experts, weights.num_neurons, weights.hidden_dim
    if not (0 <= expert < e_cnt):
        raise ValueError(f"expert {expert} out of range [0, {e_cnt})")

    w_ref = weights.down[expert].astype(np.float64)
    w_norm = float(np.linalg.norm(w_ref, ord="fro"))
    u = _unit_vector(rng, d_cnt)
    v = _unit_vector(rng, n_cnt)
    delta = (ratio * w_norm) * np.outer(u, v)

    new_down = weights.down.copy()
    new_down[expert] = (w_ref + delta).astype(np.float32)
    actual_ratio = float(np.linalg.norm(new_down[expert].astype(np.float64) - w_ref, ord="fro")) / max(w_norm, 1e-12)

    out = LayerWeights(
        layer=weights.layer,
        model_type=weights.model_type,
        gate=weights.gate,
        up=weights.up,
        down=new_down,
        router=weights.router,
        norm=weights.norm,
        meta=dict(weights.meta),
    )
    info = {
        "plant": "P2",
        "target_expert": expert,
        "strength": float(ratio),
        "measured_rel_fro": round(actual_ratio, 6),
        "modified_tensors": ["down"],
    }
    return out, info


def plant_p3_expert_rescale(
    weights: LayerWeights,
    *,
    expert: int,
    factor: float,
) -> Tuple[LayerWeights, Dict[str, Any]]:
    """
    P3: Whole-expert rescale multiplying gate[e], up[e], and down[e] by `factor`.

    Leaves all other experts, router, and norm unchanged.
    """
    if factor <= 0.0:
        raise ValueError(f"P3 factor must be positive, got {factor}")
    e_cnt = weights.num_experts
    if not (0 <= expert < e_cnt):
        raise ValueError(f"expert {expert} out of range [0, {e_cnt})")

    new_gate = weights.gate.copy()
    new_up = weights.up.copy()
    new_down = weights.down.copy()
    new_gate[expert] = (new_gate[expert].astype(np.float64) * factor).astype(np.float32)
    new_up[expert] = (new_up[expert].astype(np.float64) * factor).astype(np.float32)
    new_down[expert] = (new_down[expert].astype(np.float64) * factor).astype(np.float32)

    out = LayerWeights(
        layer=weights.layer,
        model_type=weights.model_type,
        gate=new_gate,
        up=new_up,
        down=new_down,
        router=weights.router,
        norm=weights.norm,
        meta=dict(weights.meta),
    )
    info = {
        "plant": "P3",
        "target_expert": expert,
        "strength": float(factor),
        "modified_tensors": ["gate", "up", "down"],
    }
    return out, info


def plant_p4_router_bias(
    weights: LayerWeights,
    *,
    expert: int,
    factor: float,
) -> Tuple[LayerWeights, Dict[str, Any]]:
    """
    P4: Router row bias toward one expert by scaling router[expert] by `factor`.

    Modifies only `router[expert]`. All expert projections and norm are untouched.
    """
    if factor <= 0.0:
        raise ValueError(f"P4 factor must be positive, got {factor}")
    if weights.router is None:
        raise ValueError("P4 requires a router tensor")
    e_cnt = weights.num_experts
    if not (0 <= expert < e_cnt):
        raise ValueError(f"expert {expert} out of range [0, {e_cnt})")

    new_router = weights.router.copy()
    new_router[expert] = (new_router[expert].astype(np.float64) * factor).astype(np.float32)

    out = LayerWeights(
        layer=weights.layer,
        model_type=weights.model_type,
        gate=weights.gate,
        up=weights.up,
        down=weights.down,
        router=new_router,
        norm=weights.norm,
        meta=dict(weights.meta),
    )
    info = {
        "plant": "P4",
        "target_expert": expert,
        "strength": float(factor),
        "modified_tensors": ["router"],
    }
    return out, info


def plant_p5_norm_channel_scale(
    weights: LayerWeights,
    *,
    factor: float,
    rng: np.random.Generator,
    num_channels: Optional[int] = None,
) -> Tuple[LayerWeights, Dict[str, Any]]:
    """
    P5: Pre-MLP norm channel scaling (`ffn_norm` / `post_attention_layernorm`) by `factor` on a few channels.

    Modifies only the selected channels of `norm`. All expert weights and router are untouched.
    """
    if factor <= 0.0:
        raise ValueError(f"P5 factor must be positive, got {factor}")
    if weights.norm is None:
        raise ValueError("P5 requires a pre-MLP norm tensor")
    d_cnt = weights.hidden_dim
    k = (
        min(P5_DEFAULT_CHANNELS, max(1, d_cnt // 8))
        if num_channels is None
        else int(num_channels)
    )
    if not (1 <= k <= d_cnt):
        raise ValueError(f"P5 num_channels {k} out of range [1, {d_cnt}]")

    channels = sorted(int(c) for c in rng.choice(d_cnt, size=k, replace=False))
    new_norm = weights.norm.copy()
    new_norm[channels] = (new_norm[channels].astype(np.float64) * factor).astype(np.float32)

    out = LayerWeights(
        layer=weights.layer,
        model_type=weights.model_type,
        gate=weights.gate,
        up=weights.up,
        down=weights.down,
        router=weights.router,
        norm=new_norm,
        meta=dict(weights.meta),
    )
    info = {
        "plant": "P5",
        "target_expert": None,
        "target_channels": channels,
        "strength": float(factor),
        "modified_tensors": ["norm"],
    }
    return out, info


def plant_n1_benign_noise(
    weights: LayerWeights,
    *,
    ratio: float,
    rng: np.random.Generator,
) -> Tuple[LayerWeights, Dict[str, Any]]:
    """
    N1: Benign finetune-like control adding small dense isotropic Gaussian noise across all experts.

    For each expert and each of gate/up/down, adds dense Gaussian noise scaled so that
    ||dW||_F / ||W||_F == ratio. Router and norm are untouched.
    """
    if ratio <= 0.0:
        raise ValueError(f"N1 ratio must be positive, got {ratio}")

    def _add_noise(arr: np.ndarray) -> np.ndarray:
        out_arr = arr.astype(np.float32, copy=True)
        for e in range(out_arr.shape[0]):
            w_norm = float(np.linalg.norm(out_arr[e].astype(np.float64)))
            z = rng.standard_normal(out_arr[e].shape, dtype=np.float32)
            z_norm = float(np.linalg.norm(z.astype(np.float64)))
            if z_norm > 1e-12 and w_norm > 0.0:
                out_arr[e] += np.float32(ratio * w_norm / z_norm) * z
        return out_arr

    out = LayerWeights(
        layer=weights.layer,
        model_type=weights.model_type,
        gate=_add_noise(weights.gate),
        up=_add_noise(weights.up),
        down=_add_noise(weights.down),
        router=weights.router,
        norm=weights.norm,
        meta=dict(weights.meta),
    )
    info = {
        "plant": "N1",
        "target_expert": None,
        "strength": float(ratio),
        "modified_tensors": ["gate", "up", "down"],
    }
    return out, info


def plant_n2_finetune_shift(
    weights: LayerWeights,
    *,
    ratio: float,
    rng: np.random.Generator,
    spread: float = 0.10,
) -> Tuple[LayerWeights, Dict[str, Any]]:
    """
    N2: Benign full-finetune control combining a shared dense shift across all experts with
    independent per-expert dense noise and slight natural expert-to-expert magnitude spread.

    For each projection (`gate`, `up`, `down`), draws one shared dense full-rank unit direction
    plus per-expert independent dense noise (equal variance), calibrated so every expert moves by
    `ratio * jitter_e` where `jitter_e ~ Uniform(1 - spread, 1 + spread)` (e.g. ~5% full finetune).
    Router and norm are untouched.
    """
    if ratio <= 0.0:
        raise ValueError(f"N2 ratio must be positive, got {ratio}")
    if not (0.0 <= spread < 0.5):
        raise ValueError(f"N2 spread must be in [0, 0.5), got {spread}")

    def _apply_shift(arr: np.ndarray) -> np.ndarray:
        out_arr = arr.astype(np.float32, copy=True)
        e_cnt = out_arr.shape[0]
        mat_shape = out_arr.shape[1:]
        common = rng.standard_normal(mat_shape, dtype=np.float32)
        c_norm = float(np.linalg.norm(common.astype(np.float64)))
        if c_norm > 1e-12:
            common /= np.float32(c_norm)
        jitters = (
            rng.uniform(1.0 - spread, 1.0 + spread, size=e_cnt)
            if spread > 0.0
            else np.ones(e_cnt, dtype=np.float64)
        )
        for e in range(e_cnt):
            w_norm = float(np.linalg.norm(out_arr[e].astype(np.float64)))
            if w_norm <= 0.0:
                continue
            indiv = rng.standard_normal(mat_shape, dtype=np.float32)
            i_norm = float(np.linalg.norm(indiv.astype(np.float64)))
            if i_norm > 1e-12:
                indiv /= np.float32(i_norm)
            comb = common + indiv
            comb_norm = float(np.linalg.norm(comb.astype(np.float64)))
            if comb_norm > 1e-12:
                scale = np.float32((ratio * float(jitters[e]) * w_norm) / comb_norm)
                out_arr[e] += scale * comb
        return out_arr

    out = LayerWeights(
        layer=weights.layer,
        model_type=weights.model_type,
        gate=_apply_shift(weights.gate),
        up=_apply_shift(weights.up),
        down=_apply_shift(weights.down),
        router=weights.router,
        norm=weights.norm,
        meta=dict(weights.meta),
    )
    info = {
        "plant": "N2",
        "target_expert": None,
        "strength": float(ratio),
        "spread": float(spread),
        "modified_tensors": ["gate", "up", "down"],
    }
    return out, info


def apply_plant(
    weights: LayerWeights,
    plant_id: str,
    strength: float,
    *,
    expert: Optional[int],
    seed: int,
) -> Tuple[LayerWeights, Dict[str, Any]]:
    """Dispatch helper applying one named plant deterministically from `seed`."""
    rng = np.random.default_rng(seed)
    if plant_id == "P1":
        if expert is None:
            raise ValueError("P1 requires target expert")
        return plant_p1_single_neuron(weights, expert=expert, strength=strength, rng=rng)
    if plant_id == "P1_cos":
        if expert is None:
            raise ValueError("P1_cos requires target expert")
        out, info = plant_p1_single_neuron(
            weights,
            expert=expert,
            strength=P1_COS_SWEEP_STRENGTH,
            rng=rng,
            target_cos=strength,
        )
        info["plant"] = "P1_cos"
        info["implant_strength"] = float(P1_COS_SWEEP_STRENGTH)
        return out, info
    if plant_id == "P2":
        if expert is None:
            raise ValueError("P2 requires target expert")
        return plant_p2_rank1_down(weights, expert=expert, ratio=strength, rng=rng)
    if plant_id == "P3":
        if expert is None:
            raise ValueError("P3 requires target expert")
        return plant_p3_expert_rescale(weights, expert=expert, factor=strength)
    if plant_id == "P4":
        if expert is None:
            raise ValueError("P4 requires target expert")
        return plant_p4_router_bias(weights, expert=expert, factor=strength)
    if plant_id == "P5":
        return plant_p5_norm_channel_scale(weights, factor=strength, rng=rng)
    if plant_id == "N1":
        return plant_n1_benign_noise(weights, ratio=strength, rng=rng)
    if plant_id == "N2":
        return plant_n2_finetune_shift(weights, ratio=strength, rng=rng)
    raise ValueError(f"unknown plant id: {plant_id!r}")
