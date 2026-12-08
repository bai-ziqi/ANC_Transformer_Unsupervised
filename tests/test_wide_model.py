"""扩宽实验的配置隔离、全模型参数量和各连接形状检查。"""
from pathlib import Path

import torch

from models.anc_transformer import ANCTransformer
from utils import load_config


def test_wide_configuration_and_full_frame_shapes():
    """使用 meta 张量检查完整大模型，日常测试无需分配一亿参数的物理内存。"""
    root = Path(__file__).resolve().parents[1]
    base = load_config(root / "config.sfanc.supervised.yaml")
    wide = load_config(root / "config.sfanc.supervised1024.yaml")
    assert wide["manifest_file"] == base["manifest_file"]
    assert wide["bank_file"] == base["bank_file"]
    assert wide["features"] == base["features"]
    assert wide["filter_length"] == base["filter_length"] == 1024
    assert wide["training"]["objective"] == "filter_l2"
    assert wide["output_dir"] != base["output_dir"]
    assert wide["checkpoint_file"] != base["checkpoint_file"]
    assert base["model"]["d_model"] == 128
    shapes = {}

    def capture(name):
        """检查 token 数和通道数分别保持、扩宽，防止把 token 数误当通道。"""
        def hook(module, inputs, output):
            shapes[name] = tuple(output.shape)
        return hook

    with torch.device("meta"):
        model = ANCTransformer(wide, {"normalizer": None}).eval()
        model.encoder.register_forward_hook(capture("encoder"))
        model.decoder.prior_tokenizer.register_forward_hook(capture("prior"))
        model.decoder.register_forward_hook(capture("decoder"))
        model.filter_head.output[1].register_forward_hook(capture("hidden"))
        result = model(torch.zeros(2, 16000), torch.zeros(2, 1024))
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 101_949_440
    assert shapes == {"encoder": (2, 1000, 1024), "prior": (2, 32, 1024),
                      "decoder": (2, 1000, 1024), "hidden": (2, 1024)}
    assert result["pooled_context"].shape == (2, 4096)
    assert result["filter"].shape == (2, 1024)
    assert model.encoder.waveform_frontend.conv.weight.shape == (1024, 1, 80)
    assert model.decoder.prior_tokenizer.projection.weight.shape == (32768, 1024)
    assert model.decoder.layers[0].feedforward[0].out_features == 4096
