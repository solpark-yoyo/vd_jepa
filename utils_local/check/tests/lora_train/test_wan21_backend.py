"""Wan2.1-1.3B backend·변환 시험. CPU, 가중치 없음."""
import json
import os

import pytest
import torch

from utils_local.check import convert_wan21_diffusers as C
from utils_local.lora_train import backbone as BB


class A:
    shift = None; ckpt = "x"; lora_alpha = None; lr = 1e-4


def batch():
    return {"sig": torch.tensor([.25, .5]), "x0": torch.ones(2, 16, 5, 8, 8), "eps": torch.zeros(2, 16, 5, 8, 8)}


def test_get_and_constants():
    bk = BB.get("wan21")(A())
    assert bk.name == "wan21" and bk.token_px == 16 and bk.conf() == {"backbone": "wan21"}
    assert BB.get("wan")(A()).conf() == {} and BB.get("wan")(A()).token_px == 32


def test_timestep_is_one_per_video_and_flow_targets_match_wan():
    dev = torch.device("cpu"); w21, w22 = BB.get("wan21")(A()).prepare(batch(), dev), BB.get("wan")(A()).prepare(batch(), dev)
    assert w21["ts"].tolist() == [250.0, 500.0] and w22["ts"].ndim == 2
    assert torch.equal(w21["xt"], w22["xt"]) and torch.equal(w21["target"], w22["target"]) and torch.equal(w21["sd"], w22["sd"])


@pytest.mark.parametrize("man", [{}, {"backbone": "wan"}, {"backbone": "cogvideox"}])
def test_rejects_data_from_other_backbone(man):
    with pytest.raises(SystemExit, match="wan21"):
        BB.get("wan21")(A()).check("base", man)
    BB.get("wan21")(A()).check("base", {"backbone": "wan21"})


def test_wan22_rejects_wan21_data():
    with pytest.raises(SystemExit):
        BB.get("wan")(A()).check("base", {"backbone": "wan21"})


def test_t5_keys_are_compared_one_by_one():
    src = {"token_embedding.weight": torch.ones(2), "norm.weight": torch.zeros(2), "blocks.0.attn.q.weight": torch.arange(2.), "blocks.0.attn.k.weight": torch.arange(2.) + 1}
    dst = {C.t5_key(k): v.clone() for k, v in src.items()}
    assert dst.keys() >= {"shared.weight", "encoder.final_layer_norm.weight", "encoder.block.0.layer.0.SelfAttention.q.weight"} and C.same_t5(src, dst) == []
    q, k = "encoder.block.0.layer.0.SelfAttention.q.weight", "encoder.block.0.layer.0.SelfAttention.k.weight"
    swapped = dict(dst, **{q: dst[k], k: dst[q]}); assert set(C.same_t5(src, swapped)) == {q, k}       # 값을 맞바꾸면 잡음
    del dst[q]; assert C.same_t5(src, dst) == [q]


def fake_make(calls, stop=None):
    def part(name):
        def f(a, tmp):
            calls.append(name)
            os.makedirs(tmp); open(os.path.join(tmp, "x"), "w").close()
            if name == stop:
                raise KeyboardInterrupt
        return f
    return {n: part(n) for n in C.PARTS}


def test_convert_resumes_and_leaves_no_partial_part(tmp_path):
    a = type("Args", (), {"src": "s", "te_src": "t", "out": str(tmp_path / "out")})
    calls = []
    ids = lambda a, n: {"files": {n: "1"}, "conf": {}}
    with pytest.raises(KeyboardInterrupt):
        C.convert(a, fake_make(calls, stop="vae"), ids)
    assert os.path.isdir(tmp_path / "out" / "transformer") and not os.path.exists(tmp_path / "out" / "vae") and not os.path.exists(tmp_path / "out" / "model_index.json")
    calls2 = []; assert C.convert(a, fake_make(calls2), ids) == 0
    assert calls2 == ["vae", "text_encoder", "tokenizer", "scheduler"] and not os.path.exists(tmp_path / "out" / ".tmp_vae")
    m = json.load(open(tmp_path / "out" / "model_index.json")); assert m["expand_timesteps"] is False and m["_class_name"] == "WanPipeline"
    calls3 = []; assert C.convert(a, fake_make(calls3), ids) == 0 and calls3 == []
    with pytest.raises(SystemExit, match="지문"):                                                     # 입력이 바뀌면 옛 부품을 쓰지 않음
        C.convert(a, fake_make([]), lambda a, n: {"files": {n: "2"}, "conf": {}})


def test_transformer_config_matches_original_1p3b():
    c = C.TRANSFORMER
    assert (c["num_attention_heads"] * c["attention_head_dim"], c["ffn_dim"], c["num_layers"], c["in_channels"]) == (1536, 8960, 30, 16) and C.FLOW_SHIFT == 8.0
