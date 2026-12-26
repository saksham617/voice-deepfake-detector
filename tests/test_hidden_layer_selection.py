"""The last layer must include the encoder's final LayerNorm, whatever ``transformers`` returns
in ``hidden_states``: heads are trained on those features."""

import pytest
import torch
from transformers import Wav2Vec2Config, Wav2Vec2Model

from backend.inference.feature_extractor import select_hidden_layer, uses_final_norm


@pytest.fixture(scope="module")
def output():
    torch.manual_seed(0)
    cfg = Wav2Vec2Config(hidden_size=32, num_hidden_layers=3, num_attention_heads=2,
                         intermediate_size=64, conv_dim=(16, 16), conv_stride=(5, 4),
                         conv_kernel=(10, 8), num_feat_extract_layers=2,
                         num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=2,
                         feat_extract_norm="layer", do_stable_layer_norm=True)  # as XLS-R
    with torch.no_grad():
        return Wav2Vec2Model(cfg).eval()(torch.randn(1, 4000), output_hidden_states=True)


@pytest.mark.parametrize("layer", [-1, 3])
def test_last_layer_is_normalised(output, layer):
    feats = select_hidden_layer(output, layer)
    assert torch.equal(feats, output.last_hidden_state)
    assert torch.allclose(feats.mean(-1), torch.zeros(feats.shape[:2]), atol=1e-4)


def test_intermediate_layer_is_untouched(output):
    assert torch.equal(select_hidden_layer(output, 1), output.hidden_states[1])


def test_checkpoint_feature_format():
    assert uses_final_norm({"frontend": None})
    assert not uses_final_norm({"frontend": {"w": 1}})
    assert uses_final_norm({"frontend": {"w": 1}, "final_norm": True})
