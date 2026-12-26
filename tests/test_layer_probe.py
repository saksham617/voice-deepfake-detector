import copy
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch
from transformers import Wav2Vec2Config, Wav2Vec2Model

from backend.inference import DetectionPipeline, NoSpeechError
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


def test_layer_stats_are_safe_to_share_between_threads(model):
    """A live call and an upload can score at the same moment with the same model."""
    stats = LayerStats(copy.deepcopy(model), [1, 3])
    xs = [normalise(torch.randn(1, 4000)) for _ in range(40)]
    expected = [stats(x) for x in xs]
    with ThreadPoolExecutor(8) as ex:
        for got, want in zip(ex.map(stats, xs), expected):
            assert torch.allclose(got, want, atol=1e-5)


class _Recorder:
    def __init__(self):
        self.windows = []

    def extract(self, wav):
        self.windows.append(wav)
        return wav[None]


class _MeanLevel:
    def fake_prob(self, features):
        return features.mean((-1, -2))


def _pipeline():
    return DetectionPipeline(_Recorder(), _MeanLevel(), min_samples=100)


@pytest.mark.parametrize("length, count", [(30, 1), (100, 1), (150, 3), (300, 3), (550, 6), (9000, 10)])
def test_clip_windows_cover_the_recording(length, count):
    pipe = _pipeline()
    wav = torch.arange(1.0, length + 1)
    pipe.infer_clip(wav)
    got = pipe.extractor.windows
    assert len(got) == count and all(len(w) == 100 for w in got)
    assert got[0][0] == wav[0]
    if length >= 100:
        assert got[-1][-1] == wav[-1]
    else:  # short clips repeat instead of being padded with silence
        assert torch.equal(got[0][length:2 * length], wav)


def test_clip_scores_only_the_windows_with_speech():
    class Vad:
        def is_speech(self, w):
            return bool(w.max() > 0)

    wav = torch.cat([torch.zeros(200), torch.full((100,), 0.8)])
    assert _pipeline().infer_clip(wav, vad=Vad()) == pytest.approx(0.8)
    for silent in (torch.zeros(300), torch.zeros(0)):
        with pytest.raises(NoSpeechError):
            _pipeline().infer_clip(silent, vad=Vad())
