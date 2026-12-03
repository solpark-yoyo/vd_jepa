"""폐쇄망 지적 수정 시험 (CPU): LoRA bf16 계산, SDPA 전역 값 보존, VAE·V-JEPA offload 순서, 실행 환경 보정."""
import os
import subprocess
from types import SimpleNamespace

import torch
import torch.nn as nn

from utils_local.jepa_reward import wan
from utils_local.lora_train.losses import vjs_infonce as C

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))


def lora():
    return wan.LoRALinear(nn.Linear(8, 8, dtype=torch.bfloat16), rank=4)


def test_lora_runs_in_bf16_and_trains_fp32_weights():
    m = lora()
    nn.init.normal_(m.up.weight)
    seen = []
    m.down.register_forward_hook(lambda _m, _i, o: seen.append(o.dtype))
    out = m(torch.ones(2, 8, dtype=torch.bfloat16))
    out.sum().backward()
    assert seen == [torch.bfloat16] and out.dtype == torch.bfloat16
    assert m.up.weight.dtype == torch.float32 and m.up.weight.grad is not None and m.up.weight.grad.abs().sum() > 0


def test_lora_grad_survives_no_grad_forward_first():
    m = lora()
    nn.init.normal_(m.up.weight)
    x = torch.ones(2, 8, dtype=torch.bfloat16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with torch.no_grad():
            m(x)
        m(x).sum().backward()
    assert m.down.weight.grad is not None and m.down.weight.grad.abs().sum() > 0


def test_lora_fp32_input_still_works():
    m = wan.LoRALinear(nn.Linear(8, 8), rank=4)
    assert m(torch.ones(2, 8)).dtype == torch.float32


class Rec:
    def __init__(self, name, log):
        self.name, self.log = name, log

    def to(self, d):
        self.log.append((self.name, str(d)))
        return self


def test_clean_feats_brings_parked_models_back_then_parks_again():
    log = []
    L = C.VjsInfoNCELoss(SimpleNamespace(jepa_T=4, jepa_stride=2, offload_transformer=1, n_pos=1, batch_clips=2, n_neg_batch=1))
    L.vae, L.vj, L.idx, L._parked = Rec("vae", log), Rec("vj", log), [0], True
    L.decode = lambda z: (log.append(("decode", "")), torch.zeros(1, 3, 1, 4, 4))[1]
    L.features = lambda fr: torch.zeros(1, 2)
    L.clean_feats(torch.zeros(1, 4, 2, 2, 2), torch.device("cpu"))
    assert log == [("vae", "cpu"), ("vj", "cpu"), ("decode", ""), ("vae", "cpu"), ("vj", "cpu")] and L._parked is True


def sh(code, **env):
    e = {"PATH": "/usr/local/bin:/usr/bin:/bin", **env}
    return subprocess.run(["bash", "-c", code], env=e, cwd=ROOT, capture_output=True, text=True, timeout=30)


def test_runtime_env_repairs_home_cache_and_tmpdir(tmp_path):
    t = tmp_path / "a" / "b"
    r = sh('source shells/others/_runtime_env.sh; echo "$HOME|$TMPDIR"; test -d "$TMPDIR" && test -w "$HOME"', HOME="/", TMPDIR=str(t))
    assert r.returncode == 0, r.stderr
    home, tmp = r.stdout.strip().split("|")
    assert home != "/" and tmp == str(t)


def test_runtime_env_makes_relative_tmpdir_absolute(tmp_path):
    r = sh(f'cd "{tmp_path}"; source "{ROOT}/shells/others/_runtime_env.sh"; echo "$TMPDIR"', HOME=str(tmp_path), TMPDIR="rel/tmp")
    assert r.stdout.strip() == f"{tmp_path}/rel/tmp" and (tmp_path / "rel" / "tmp").is_dir()


def test_pick_python_prefers_active_venv_over_conda(tmp_path):
    v = tmp_path / "venv" / "bin"; v.mkdir(parents=True); p = v / "python"; p.write_text("#!/bin/sh\n"); p.chmod(0o755)
    c = tmp_path / "conda" / "envs" / "vd" / "bin"; c.mkdir(parents=True); q = c / "python"; q.write_text("#!/bin/sh\n"); q.chmod(0o755)
    r = sh('source shells/others/_common.sh; pick_python', HOME=str(tmp_path), VIRTUAL_ENV=str(tmp_path / "venv"), CONDA_ROOT=str(tmp_path / "conda"))
    assert r.stdout.strip().endswith("venv/bin/python") or r.stdout.strip().startswith("/ddiff-base") or r.stdout.strip().startswith("/workspace")


def test_pick_env_python_falls_back_without_conda_env(tmp_path):
    r = sh('source shells/others/_common.sh; B_PYTHON=/bin/sh pick_env_python "" physvid; pick_env_python /x/y physvid', HOME=str(tmp_path), CONDA_ROOT=str(tmp_path))
    assert r.stdout.split() == ["/bin/sh", "/x/y"]


def _dry(entry, **env):
    e = dict(os.environ, DRY_RUN="1", CUDA_VISIBLE_DEVICES="", **env)
    return subprocess.run(["bash", f"shells/offline/exp_main/_all/{entry}"], env=e, cwd=ROOT, capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)


def test_rw_measure_runs_before_the_pool_and_only_when_needed():
    r = _dry("all_methods_wan21.sh", TRAIN_SCALE="fixed", ONLY="vjs_rw_temporal")
    assert r.returncode == 0, r.stderr[-800:]
    assert 0 <= r.stdout.index("학습 clip VJS 측정") < r.stdout.index("===== vjs_rw_temporal")
    r = _dry("all_methods_wan21.sh", TRAIN_SCALE="fixed", ONLY="base")
    assert r.returncode == 0 and "학습 clip VJS 측정" not in r.stdout


def test_rw_weight_files_differ_by_setting():
    a = _dry("all_methods_wan21.sh", TRAIN_SCALE="fixed", ONLY="vjs_rw_temporal", BETA="1.0").stdout
    b = _dry("all_methods_wan21.sh", TRAIN_SCALE="fixed", ONLY="vjs_rw_temporal", BETA="2.0").stdout
    assert "weights_contrastive_b1.0_s1_gall.csv" in a and "weights_contrastive_b2.0_s1_gall.csv" in b


def _physvid_attention():
    import importlib.util
    from utils_local.common.baselines import baseline_dir
    p = baseline_dir("PhysVid", "physvid/models/wan/wan_base/modules/attention.py")
    spec = importlib.util.spec_from_file_location("physvid_attention_test", p)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    m.FLASH_ATTN_2_AVAILABLE = m.FLASH_ATTN_3_AVAILABLE = False
    return m


def test_physvid_sdpa_fallback_ignores_padded_keys():
    A = _physvid_attention()
    torch.manual_seed(0)
    q, k, v = torch.randn(2, 5, 2, 8), torch.randn(2, 7, 2, 8), torch.randn(2, 7, 2, 8)
    lens = torch.tensor([3, 7])
    out = A.flash_attention(q, k, v, k_lens=lens, dtype=torch.bfloat16)
    assert out.shape == q.shape and out.dtype == q.dtype
    for i, n in enumerate(lens.tolist()):
        ref = torch.nn.functional.scaled_dot_product_attention(q[i:i + 1].transpose(1, 2), k[i:i + 1, :n].transpose(1, 2), v[i:i + 1, :n].transpose(1, 2)).transpose(1, 2)
        assert torch.allclose(out[i:i + 1], ref, atol=0.02)                # 대체 경로는 bf16 으로 계산
    k2, v2 = k.clone(), v.clone(); k2[0, 3:] = 9.0; v2[0, 3:] = 9.0
    assert torch.allclose(A.flash_attention(q, k2, v2, k_lens=lens)[0], out[0], atol=1e-6)


def test_physvid_sdpa_fallback_rejects_what_it_cannot_do():
    import pytest
    A = _physvid_attention()
    x = torch.randn(1, 4, 2, 8)
    with pytest.raises(NotImplementedError):
        A.flash_attention(x, x, x, window_size=(2, 2))
    with pytest.raises(NotImplementedError):
        A.flash_attention(x, x, x, q_lens=torch.tensor([2]))


def test_bench_prompt_counts_follow_eval_set():
    r = sh('source shells/others/_paths.sh; for s in vp344 vp10 vpfirst10 vpfirst200 vpfirst700 vp10first1; do wd_bench_n $s; done', HOME="/tmp")
    assert r.stdout.split("\n")[:6] == ["590 160", "10 10", "10 10", "200 160", "590 160", "1 1"]


def test_remaining_methods_run_with_ten_prompts_and_bench():
    e = dict(os.environ, DRY_RUN="1", CUDA_VISIBLE_DEVICES="", EVAL_SET="vpfirst10", TRAIN_SCALE="fixed")
    r = subprocess.run(["bash", "shells/offline/exp_main/_all/main_table_rest_wan21.sh"], env=e, cwd=ROOT, capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
    assert r.returncode == 0, (r.stdout + r.stderr)[-1200:]
    for m in ("vjs_infonce", "vjs_infonce_temporal", "vjs_rw_temporal"):
        assert f"===== {m}\n" in r.stdout
    assert "--limit_prompts 10" in r.stdout and "vp2_10_seed42" in r.stdout and "pgb10_seed42" in r.stdout
    assert "videophy2/online10.csv" in r.stdout and "phygenbench/online10.csv" in r.stdout and "full.csv" not in r.stdout


def test_vjepa_load_keeps_global_sdpa(monkeypatch):
    from utils_local.jepa_reward import jepa_grad as JG
    b = torch.backends.cuda
    before = b.flash_sdp_enabled(), b.mem_efficient_sdp_enabled(), b.math_sdp_enabled()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(JG.V, "load_model", lambda k: nn.Linear(1, 1))
    JG.load_vjepa2_keep_sdp("x", "cpu")
    assert (b.flash_sdp_enabled(), b.mem_efficient_sdp_enabled(), b.math_sdp_enabled()) == before


def test_workdir_exp_name_cannot_leave_workdir():
    import pytest
    from utils_local.common import wd_layout as W
    r = sh('source shells/others/_paths.sh', HOME="/tmp", WD_EXP="../../outside")
    assert r.returncode != 0 and "exp_main|exp_smoke" in r.stderr
    old = os.environ.get("WD_EXP"); os.environ["WD_EXP"] = "../../outside"
    try:
        with pytest.raises(ValueError):
            W.wd("/r")
    finally:
        os.environ.pop("WD_EXP") if old is None else os.environ.__setitem__("WD_EXP", old)


def test_physvid_row_shares_only_common_generation_values(tmp_path):
    import json
    from utils_local.physical_aware import b14_report as R
    common = {"H": 480, "W": 832, "T": 81, "nfe": 50, "guidance": 6.0, "fps": 16}
    a, b = tmp_path / "a", tmp_path / "b"
    for d, extra in ((a, {"ckpt_fp": "wan", "negative_sha": "n", "max_sequence_length": 512}), (b, {"official_method": "physvid", "ckpt_fp": "pv"})):
        (d / "gen").mkdir(parents=True); (d / "gen" / "gen_conf.json").write_text(json.dumps({**common, **extra}))
    assert R.gen_common(str(a)) == R.gen_common(str(b)) == common
    assert R.gen_model(str(b)) == {} and R.gen_model(str(a))["ckpt_fp"] == "wan"
