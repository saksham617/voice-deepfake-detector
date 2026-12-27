"""Layer-probe detector: linear classifiers on several middle layers of a frozen SSL model.

For one window, each chosen transformer layer is summarised by its mean and standard deviation
over time and scored by its own logistic regression; the standardised scores are averaged. The
middle layers separate real from synthetic speech far better than the last one the AASIST head
uses, and the encoder can stop at the highest layer needed.

Checkpoints are plain dicts with ``kind == "layer_probe"`` (see ``training/layer_probe.py``).
"""

from __future__ import annotations

import threading

import torch

from .feature_extractor import BaseFeatureExtractor, _as_mono_1d

KIND = "layer_probe"


def normalise(wav: torch.Tensor) -> torch.Tensor:
    """(..., T) -> zero mean, unit variance per clip. Shared by training and serving."""
    return (wav - wav.mean(-1, keepdim=True)) / (wav.std(-1, keepdim=True, unbiased=False) + 1e-7)


class LayerStats:
    """Runs an SSL encoder up to its highest needed layer and returns per-layer mean+std.

    Reads each layer through a hook, not ``hidden_states``, whose contents differ between
    ``transformers`` versions. Layer ``n`` is the output of the n-th block (1-based).
    """

    def __init__(self, model, layers: list[int]) -> None:
        self.model, self.layers = model.eval(), list(layers)
        del model.encoder.layers[max(layers):]
        self._out: dict[int, torch.Tensor] = {}
        self._lock = threading.Lock()  # hooks write to _out; calls and uploads share one model
        for n in self.layers:
            model.encoder.layers[n - 1].register_forward_hook(self._hook(n))

    def _hook(self, n: int):
        def hook(_module, _args, out):
            h = (out[0] if isinstance(out, tuple) else out).float()
            self._out[n] = torch.cat([h.mean(1), h.std(1)], dim=-1)
        return hook

    @torch.inference_mode()
    def __call__(self, wavs: torch.Tensor) -> torch.Tensor:
        """(B, T) normalised audio -> (B, n_layers, 2 * hidden)."""
        with self._lock:
            self._out.clear()
            self.model(wavs)
            return torch.stack([self._out[n] for n in self.layers], dim=1)


class LayerProbeExtractor(BaseFeatureExtractor):
    def __init__(self, model_id: str, layers: list[int], quantize: str = "none") -> None:
        from transformers import AutoModel

        model = AutoModel.from_pretrained(model_id)
        self.feat_dim = 2 * int(model.config.hidden_size)
        self._stats = LayerStats(model, layers)
        if str(quantize).lower() == "int8":
            torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8,
                                                   inplace=True)

    def extract(self, waveform: torch.Tensor) -> torch.Tensor:
        """waveform -> (n_layers, 2 * hidden)."""
        return self._stats(normalise(_as_mono_1d(waveform))[None])[0]


class LayerProbeClassifier(torch.nn.Module):
    """``fake_prob`` is 0.5 exactly at the cutoff calibrated on held-out training sources."""

    def __init__(self, ckpt: dict) -> None:
        super().__init__()
        for name in ("weight", "bias"):  # (n_layers, 2 * hidden), (n_layers,)
            self.register_buffer(name, torch.as_tensor(ckpt[name], dtype=torch.float32))
        self.cutoff, self.slope = float(ckpt["cutoff"]), float(ckpt["slope"])

    def score(self, features: torch.Tensor) -> torch.Tensor:
        """(..., n_layers, 2 * hidden) -> (...); higher = more likely fake."""
        return ((features.float() * self.weight).sum(-1) + self.bias).mean(-1)

    @torch.inference_mode()
    def fake_prob(self, features: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.slope * (self.score(features) - self.cutoff))

    def clip_prob(self, features: torch.Tensor) -> torch.Tensor:
        """(n_windows, n_layers, 2 * hidden) -> one probability from the mean window score
        (the score is linear, so averaging features averages scores)."""
        return self.fake_prob(features.mean(0))
