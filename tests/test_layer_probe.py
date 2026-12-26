import copy

import numpy as np
import pytest
import torch
from transformers import Wav2Vec2Config, Wav2Vec2Model

from backend.inference.layer_probe import LayerProbeClassifier, LayerStats, normalise
from training.layer_probe import WINDOW, degrade, fit


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    cfg = Wav2Vec2Config(hidden_size=32, num_hidden_layers=4, num_attention_heads=2,
                         intermediate_size=64, conv_dim=(16, 16), conv_stride=(5, 4),
                         conv_kernel=(10, 8), num_feat_extract_layers=2,
                         num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=2,
                         feat_extract_norm="layer", do_stable_layer_norm=True)
    return Wav2Vec2Model(cfg).eval()


def test_layer_stats_match_the_full_model(model):
    """Stopping the encoder early must not change the layers that are read."""
    x = normalise(torch.randn(2, 4000))
    with torch.no_grad():
        hidden = model(x, output_hidden_states=True).hidden_states
    got = LayerStats(copy.deepcopy(model), [1, 3])(x)
    for i, n in enumerate((1, 3)):
        assert torch.allclose(got[:, i], torch.cat([hidden[n].mean(1), hidden[n].std(1)], -1), atol=1e-5)


def test_fit_separates_classes_and_centres_probability_on_the_cutoff():
    g = np.random.default_rng(0)
    y = np.arange(600) % 2
    X = g.standard_normal((600, 2, 8)).astype("float32")
    X[y == 1, :, 0] += 5
    meta = np.array([[f"f{i}", "spoof" if c else "bonafide", "mlaad" if c else "real",
                      f"tool{i % 30}"] for i, c in enumerate(y)])
    ckpt = fit(X, meta, layers=[1, 2], holdout_tools=3)
    clf = LayerProbeClassifier(ckpt)
    feats = torch.from_numpy(X)
    p = clf.fake_prob(feats)
    assert p[torch.from_numpy(y == 1)].mean() > 0.8 > 0.2 > p[torch.from_numpy(y == 0)].mean()
    assert torch.equal(p > 0.5, clf.score(feats) > ckpt["cutoff"])


def test_degrade_keeps_length_and_is_finite():
    w = np.random.default_rng(0).standard_normal(WINDOW)
    for seed in range(12):
        out = degrade(w, np.random.default_rng(seed))
        assert out.shape == (WINDOW,) and np.isfinite(out).all()
