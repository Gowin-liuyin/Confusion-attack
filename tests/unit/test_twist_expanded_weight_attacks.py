"""Tests for expanded-dimension (D = d + 2h) and TWIST norm-folding weight attacks."""

from __future__ import annotations

import numpy as np
import pytest

from obfuscation_attacks.data.contracts import CapabilityError
from obfuscation_attacks.evaluation.real_table9 import table9_candidates
from obfuscation_attacks.evaluation.real_weight_attacks import (
    attn_public_candidates,
    gate_public_candidates,
)
from obfuscation_attacks.schemes.public_view import PublicDeployment, build_public_view


class _DictWeightSource:
    def __init__(self, clean: dict[str, np.ndarray], deployment: dict[str, np.ndarray]):
        self._sides = {"clean": clean, "deployment": deployment}

    def get(self, name: str, side: str) -> np.ndarray:
        if name not in self._sides[side]:
            raise KeyError(name)
        return self._sides[side][name]


def _make_keymat_factory(d: int, h: int, seed: int):
    rng = np.random.default_rng(seed)
    big_d = d + 2 * h
    q_orth, _ = np.linalg.qr(rng.standard_normal((big_d, big_d)))
    b = np.linalg.qr(rng.standard_normal((d, d)))[0] + 0.1 * rng.standard_normal((d, d)) / np.sqrt(d)
    b_inv = np.linalg.inv(b)

    def sample_p(s: int) -> np.ndarray:
        r = np.random.default_rng(s)
        c = r.standard_normal((d, h)) / np.sqrt(d)
        left = np.concatenate([b, c, np.zeros((d, h))], axis=1)
        return (left @ q_orth).astype(np.float32)

    def sample_q(s: int) -> np.ndarray:
        r = np.random.default_rng(s)
        d_null = r.standard_normal((h, d)) / np.sqrt(d)
        right = np.concatenate([b_inv, np.zeros((h, d)), d_null], axis=0)
        return (q_orth.T @ right).astype(np.float32)

    assert np.allclose(sample_p(seed + 1) @ sample_q(seed + 2), np.eye(d), atol=1e-5)
    return sample_p, sample_q


def _rope_rotation_matrix(head_dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    half = head_dim // 2
    angles = rng.uniform(0.0, 2.0 * np.pi, size=half)
    r = np.eye(head_dim, dtype=np.float32)
    for i, theta in enumerate(angles):
        c, s = float(np.cos(theta)), float(np.sin(theta))
        r[i, i] = c
        r[i, i + half] = -s
        r[i + half, i] = s
        r[i + half, i + half] = c
    return r


def _build_expanded_twist_public_view(seed: int = 7, *, permute_heads: bool = True) -> tuple[PublicDeployment, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    vocab, d, h = 40, 12, 4
    big_d = d + 2 * h  # 20 (intentionally not divisible by n_heads=3!)
    n_heads, n_kv_heads, head_dim = 3, 1, 4
    inter = 16
    norm_factor = 1.37

    perm = rng.permutation(vocab)
    inv_perm = np.argsort(perm)

    e_clean = (rng.standard_normal((vocab, d)) * 0.8).astype(np.float32)
    lm_head = (rng.standard_normal((vocab, d)) * 0.5).astype(np.float32)
    w_q = (rng.standard_normal((n_heads * head_dim, d)) * 0.6).astype(np.float32)
    w_k = (rng.standard_normal((n_kv_heads * head_dim, d)) * 0.6).astype(np.float32)
    w_v = (rng.standard_normal((n_kv_heads * head_dim, d)) * 0.6).astype(np.float32)
    w_gate = (rng.standard_normal((inter, d)) * 0.6).astype(np.float32)
    w_up = (rng.standard_normal((inter, d)) * 0.6).astype(np.float32)
    w_down = (rng.standard_normal((d, inter)) * 0.6).astype(np.float32)

    in_norm = rng.uniform(0.4, 2.2, size=d).astype(np.float32)
    post_norm = rng.uniform(0.5, 2.5, size=d).astype(np.float32)
    final_norm = rng.uniform(0.3, 1.9, size=d).astype(np.float32)

    sample_p, sample_q = _make_keymat_factory(d, h, seed + 5)
    p_res = sample_p(seed + 10)
    q_head = sample_q(seed + 20)
    q_q = sample_q(seed + 30)
    q_k = sample_q(seed + 40)
    q_v = sample_q(seed + 50)
    q_g = sample_q(seed + 60)
    q_u = sample_q(seed + 70)
    p_down = sample_p(seed + 80)

    in_avg = float(np.mean(np.abs(in_norm)))
    post_avg = float(np.mean(np.abs(post_norm)))
    final_avg = float(np.mean(np.abs(final_norm)))

    in_adj = in_norm / in_avg
    post_adj = post_norm / post_avg
    final_adj = final_norm / final_avg

    # RoPE-equivariant intra-head Q/K transform + per-head permutation on Q
    r_qk = _rope_rotation_matrix(head_dim, seed + 90)
    scales = rng.uniform(0.85, 1.15, size=head_dim // 2).astype(np.float32)
    h_diag = np.concatenate([scales, scales])
    q_intra = r_qk * h_diag[None, :]
    k_intra = r_qk / h_diag[None, :]
    q_perm = rng.permutation(n_heads) if permute_heads else np.arange(n_heads)
    q_dense = np.zeros((n_heads * head_dim, n_heads * head_dim), dtype=np.float32)
    for dst_h, src_h in enumerate(q_perm):
        q_dense[dst_h * head_dim:(dst_h + 1) * head_dim, src_h * head_dim:(src_h + 1) * head_dim] = q_intra.T

    ffn_perm = rng.permutation(inter)

    clean_weights = {
        "model.norm.weight": final_norm,
        "lm_head.weight": lm_head,
        "model.layers.0.input_layernorm.weight": in_norm,
        "model.layers.0.post_attention_layernorm.weight": post_norm,
        "model.layers.0.self_attn.q_proj.weight": w_q,
        "model.layers.0.self_attn.k_proj.weight": w_k,
        "model.layers.0.self_attn.v_proj.weight": w_v,
        "model.layers.0.mlp.gate_proj.weight": w_gate,
        "model.layers.0.mlp.up_proj.weight": w_up,
        "model.layers.0.mlp.down_proj.weight": w_down,
    }
    deploy_weights = {
        "model.norm.weight": np.full((big_d,), final_avg * norm_factor, dtype=np.float32),
        "lm_head.weight": ((lm_head * final_adj[None, :]) @ q_head.T)[inv_perm],
        "model.layers.0.input_layernorm.weight": np.full((big_d,), in_avg * norm_factor, dtype=np.float32),
        "model.layers.0.post_attention_layernorm.weight": np.full((big_d,), post_avg * norm_factor, dtype=np.float32),
        "model.layers.0.self_attn.q_proj.weight": q_dense @ (w_q * in_adj[None, :]) @ q_q.T,
        "model.layers.0.self_attn.k_proj.weight": k_intra.T @ (w_k * in_adj[None, :]) @ q_k.T,
        "model.layers.0.self_attn.v_proj.weight": (w_v * in_adj[None, :]) @ q_v.T,
        "model.layers.0.mlp.gate_proj.weight": ((w_gate * post_adj[None, :]) @ q_g.T)[ffn_perm],
        "model.layers.0.mlp.up_proj.weight": ((w_up * post_adj[None, :]) @ q_u.T)[ffn_perm],
        "model.layers.0.mlp.down_proj.weight": p_down.T @ w_down[:, ffn_perm],
    }

    e_dep = (e_clean @ p_res)[inv_perm]
    ws = _DictWeightSource(clean_weights, deploy_weights)
    public = PublicDeployment(
        arm="aloepri",
        scenario="S-public",
        artifact="synthetic-twist-expanded",
        vocab_size=vocab,
        hidden_size=big_d,
        n_layers=1,
        layers=(0,),
        max_len=64,
        tokenizer_id="synthetic",
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        E_server=e_dep,
        E_clean=e_clean,
        weight_source=ws,
        allow_clean_weights=True,
    )
    return public, perm, inv_perm


def test_expanded_twist_gate_attn_and_table9_recover_top1():
    public_perm, perm, _ = _build_expanded_twist_public_view(seed=2026, permute_heads=True)
    clean_ids = list(range(public_perm.vocab_size))

    gate = gate_public_candidates(public_perm, clean_ids, top_k=3)
    assert gate["layers"] == [0]
    assert gate["missing_weight_layers"] == []
    gate_top1 = sum(gate["candidates"][t][0] == int(perm[t]) for t in clean_ids)
    assert gate_top1 == public_perm.vocab_size

    deploy_rows = [int(perm[t]) for t in clean_ids]
    t9 = table9_candidates(public_perm, deploy_rows, top_k=3)
    t9_top1 = sum(t9["candidates"][int(perm[t])][0] == t for t in clean_ids)
    assert t9_top1 == public_perm.vocab_size

    # Attn-IA aligns RoPE-equivariant heads by index cleanly once expanded hidden & input_layernorm are folded.
    public_attn, perm_attn, _ = _build_expanded_twist_public_view(seed=2026, permute_heads=False)
    attn = attn_public_candidates(public_attn, clean_ids, top_k=3)
    assert attn["layers"] == [0]
    assert attn["missing_weight_layers"] == []
    attn_top1 = sum(attn["candidates"][t][0] == int(perm_attn[t]) for t in clean_ids)
    assert attn_top1 == public_attn.vocab_size


def test_build_public_view_forwards_head_dim_and_refuses_s_deploy_clean():
    class _DummyDeployment:
        artifact = ""
        vocab_size = 10
        hidden = 20
        n_layers = 1
        layers = (0,)
        max_len = 32
        head_dim = 4
        E_dep = np.zeros((10, 20), dtype=np.float32)
        E_clean = np.zeros((10, 12), dtype=np.float32)
        config = {"num_attention_heads": 3, "num_key_value_heads": 1, "head_dim": 4}

    pub = build_public_view(_DummyDeployment(), arm="aloepri", scenario="S-deploy")
    assert pub.head_dim == 4
    with pytest.raises(CapabilityError):
        pub.table("plaintext")
