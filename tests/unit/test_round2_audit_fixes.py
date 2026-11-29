from __future__ import annotations

import json
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from obfuscation_attacks.evaluation.real_sda import make_substitution_pairs, train_sda_transformer
from obfuscation_attacks.evaluation.real_vma import _score_positions, vma_h_recovered
from obfuscation_attacks.schemes.ab_deployment import ABDeployment, WirePublic
from obfuscation_attacks.schemes.public_view import PublicDeployment

pytestmark = pytest.mark.unit


def test_real_vma_indexes_wire_by_wire_layers_order_and_subset():
    V, D = 8, 4
    rng = np.random.default_rng(7)
    E = rng.normal(size=(V, D)).astype(np.float32)
    W1 = rng.normal(size=(D, D)).astype(np.float32) + 2.0 * np.eye(D, dtype=np.float32)
    W2 = rng.normal(size=(D, D)).astype(np.float32) + 2.0 * np.eye(D, dtype=np.float32)
    W3 = rng.normal(size=(D, D)).astype(np.float32) + 2.0 * np.eye(D, dtype=np.float32)

    def forward(inputs_embeds):
        x = np.asarray(inputs_embeds, dtype=np.float32)
        if x.ndim == 2:
            x = x[None]
        h1 = x @ W1
        h2 = h1 @ W2
        h3 = h2 @ W3
        return SimpleNamespace(hidden_states=[x, h1, h2, h3])

    public = PublicDeployment(
        arm="ab", scenario="S-public", artifact="fixture",
        vocab_size=V, hidden_size=D, n_layers=3, layers=(1, 2, 3), max_len=None,
        tokenizer_id="fixture", E_server=E, E_clean=E, forward_fn=forward,
        allow_clean_weights=True,
    )
    ids = np.array([2, 5, 1], dtype=np.int64)
    states = forward(E[ids]).hidden_states
    # wire carries layers (3, 1) — reordered subset relative to public.layers=(1, 2, 3)
    wire = WirePublic(
        arm="ab", request_id=0, seq_len=len(ids), wire_vectors=E[ids],
        hidden_states=np.stack([states[3][0], states[1][0]], axis=0),
        layers=(3, 1),
    )

    out = vma_h_recovered(public, [wire], layers=(3, 1), full_vocab=True, max_positions=3, verbose=False)
    assert out["layers"]["layer3"]["recovered"][0] == ids.tolist()
    assert out["layers"]["layer1"]["recovered"][0] == ids.tolist()

    with pytest.raises(ValueError, match="wire does not carry layer 2"):
        _score_positions(
            public, wire, layer=2, arm="ab", max_positions=3,
            full_vocab=True, n_propose=8, top_k=1, chunk=8, prefix_mode="recovered",
        )


def test_ab_deployment_text_config_and_encoder_architecture_guard(tmp_path, monkeypatch):
    artifact = tmp_path / "artifact"
    (artifact / "model_server").mkdir(parents=True)
    (artifact / "client").mkdir()
    (artifact / "osnip").mkdir()
    clean_dir = tmp_path / "clean"
    clean_dir.mkdir()

    perm = torch.arange(8, dtype=torch.long)
    torch.save({"perm_vocab": perm, "inv_perm_vocab": perm.clone(), "metadata": {}}, artifact / "client" / "client_secret.pt")
    (artifact / "model_server" / "config.json").write_text(
        json.dumps({
            "model_type": "qwen3_5",
            "text_config": {"vocab_size": 8, "hidden_size": 16, "num_hidden_layers": 2, "num_attention_heads": 4, "head_dim": 4},
        }),
        encoding="utf-8",
    )
    (clean_dir / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}), encoding="utf-8")

    # Unsupported encryptor_architecture fails loudly
    (artifact / "osnip" / "config.json").write_text(
        json.dumps({"width": 16, "key_dim": 4, "hidden_dim": 8, "encryptor_architecture": "contextual_residual_v1"}),
        encoding="utf-8",
    )
    import transformers
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(
        "obfuscation_attacks.schemes.ab_deployment.ABDeployment.weight_tensor",
        lambda self, name, side="deployment": np.zeros((8, 16), dtype=np.float32),
    )

    with pytest.raises(ValueError, match="mlp_residual_v1"):
        ABDeployment(artifact=artifact, clean_model=clean_dir, load_models=False, expected_variant="any")

    # Valid mlp_residual_v1 + text_config populates dimensions accurately
    (artifact / "osnip" / "config.json").write_text(
        json.dumps({"width": 16, "key_dim": 4, "hidden_dim": 8, "encryptor_architecture": "mlp_residual_v1"}),
        encoding="utf-8",
    )
    class _DummyEnc(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.input_projection = torch.nn.Linear(16, 8)
            self.key_projection = torch.nn.Linear(4, 8, bias=False)
            self.output_projection = torch.nn.Linear(8, 16)
    torch.save(_DummyEnc().state_dict(), artifact / "osnip" / "encryptor.pt")

    dep = ABDeployment(artifact=artifact, clean_model=clean_dir, load_models=False, expected_variant="any")
    assert dep.vocab_size == 8
    assert dep.hidden == 16
    assert dep.n_layers == 2
    assert dep.head_dim == 4


def test_real_sda_emits_no_nested_tensor_warning():
    seqs = [[(i + j) % 6 + 1 for j in range(5)] for i in range(12)]
    data = make_substitution_pairs(seqs, vocab_size=8, seed=0, n_classes=6, held_out=4)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = train_sda_transformer(
            data, d_model=16, n_layers=1, n_heads=2, epochs=1, batch=4, held_out=4, verbose=False
        )
    nested_warnings = [w for w in caught if "enable_nested_tensor" in str(w.message)]
    assert nested_warnings == []
    assert res["n_train"] == 8 and res["n_test"] == 4
