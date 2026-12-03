"""vjs_guidance 시험. CPU, 가중치 없음 (난수로 초기화한 아주 작은 Wan transformer·VAE 와 가짜 V-JEPA)."""
import csv
import json
import os
import re
import subprocess

import numpy as np
import pytest
import torch

from utils_local.common import wd_layout as WL
from utils_local.jepa_reward import wan
from utils_local.physical_aware import vjs_guidance_gen as V

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
FRONT = "shells/{}/exp_main/_rows/ours/vjs_guidance_wan22.sh"
H, W, T = 32, 32, 5


def tiny_pipe():
    """난수 초기화한 작은 WanPipeline: encode_prompt 만 고정 embedding 으로 바꿈 (tokenizer·T5 없음)."""
    import diffusers
    torch.manual_seed(0)
    tr = diffusers.WanTransformer3DModel(patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=4, in_channels=4, out_channels=4, text_dim=8, freq_dim=8, ffn_dim=8,
                                         num_layers=1, cross_attn_norm=True, qk_norm="rms_norm_across_heads", rope_max_seq_len=32).eval()
    vae = diffusers.AutoencoderKLWan(base_dim=4, decoder_base_dim=4, z_dim=4, dim_mult=[1, 1, 1, 1], num_res_blocks=1, attn_scales=[], temperal_downsample=[False, True, True], in_channels=12, out_channels=12,
                                     is_residual=True, patch_size=2, scale_factor_spatial=16, scale_factor_temporal=4, latents_mean=[0.1, -0.1, 0.2, 0.0], latents_std=[1.0, 0.5, 2.0, 1.0]).eval()
    sch = diffusers.UniPCMultistepScheduler(prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=5.0, num_train_timesteps=1000, solver_order=2, final_sigmas_type="zero",
                                            time_shift_type="exponential", predict_x0=True, solver_type="bh2", lower_order_final=True, timestep_spacing="linspace")

    class Pipe(diffusers.WanPipeline):
        def encode_prompt(self, prompt, negative_prompt=None, do_classifier_free_guidance=True, num_videos_per_prompt=1, prompt_embeds=None, negative_prompt_embeds=None, max_sequence_length=512, device=None, dtype=None):
            B = len(prompt) if isinstance(prompt, list) else 1
            return embeds(1.0).repeat(B, 1, 1), embeds(-1.0).repeat(B, 1, 1)
    return Pipe(tokenizer=None, text_encoder=None, vae=vae, scheduler=sch, transformer=tr, expand_timesteps=True)


def embeds(x):
    return torch.full((1, 6, 8), x, dtype=torch.float32)


@pytest.fixture(scope="module")
def pipe():
    return tiny_pipe()


class FakeJepa(torch.nn.Module):
    """미분 가능한 작은 V-JEPA 대역: get_vision_features → [B, 토큰, K]."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(1)
        self.a = torch.nn.Linear(3 * 8 * 8, 6)

    def get_vision_features(self, x):
        B, N = x.shape[0], x.shape[1]
        p = torch.nn.functional.adaptive_avg_pool2d(x.reshape(B * N, 3, x.shape[3], x.shape[4]), 8).reshape(B, N, -1)
        return torch.tanh(self.a(p)) + 0.1 * self.a(p) ** 2


def args(tmp_path, *extra, out="gen", prompts=("a red ball falls", "a cup tips")):
    f = tmp_path / "prompts.txt"; f.write_text("\n".join(prompts) + "\n")
    (tmp_path / "wan").mkdir(exist_ok=True); (tmp_path / "vj").mkdir(exist_ok=True)
    return ["--ckpt", str(tmp_path / "wan"), "--vjepa", str(tmp_path / "vj"), "--prompts", str(f), "--out", str(tmp_path / out), "--H", str(H), "--W", str(W), "--T", str(T), "--nfe", "4",
            "--seed0", "42", "--n_seeds", "1", "--guide_scale", "0.1", "--guide_start", "0", "--guide_end", "1", "--jepa_T", "2", "--jepa_stride", "1", "--k", "1", "--p", "1", "--offload_transformer", "0", "--workdir_root", str(tmp_path), *extra]


@pytest.fixture
def fake_mp4(monkeypatch):
    def write(path, frames, fps):
        with open(path + ".tmp", "wb") as f:
            np.save(f, frames)
        os.replace(path + ".tmp", path)
    monkeypatch.setattr(wan, "write_mp4", write)


class Spy:
    """scheduler 대역: step 에 들어온 v·z 를 기록하고 진짜 scheduler 로 넘김."""

    def __init__(self, sch):
        self.sch, self.v, self.z = sch, [], []

    def __getattr__(self, k):
        return getattr(self.sch, k)

    def step(self, v, t, z, return_dict=False):
        self.v.append(v.float().clone()); self.z.append(z.clone())
        return self.sch.step(v, t, z, return_dict=return_dict)


def sample(pipe, s, active, grad_fn, nfe=4, seed=7, cfg=5.0, B=1, sched=None):
    z = pipe.prepare_latents(B, 4, H, W, T, torch.float32, torch.device("cpu"), [torch.Generator("cpu").manual_seed(seed + k) for k in range(B)])
    return V.denoise(pipe.transformer, sched or pipe.scheduler, z, embeds(1.0).repeat(B, 1, 1), embeds(-1.0).repeat(B, 1, 1), nfe, cfg, s, active, grad_fn)


def no_grad_fn(*_):
    raise AssertionError("guide_scale 0 인데 gradient 를 계산함")


def test_guide_scale_zero_matches_wan_pipeline_exactly(pipe):
    ref = pipe(prompt_embeds=embeds(1.0), negative_prompt_embeds=embeds(-1.0), height=H, width=W, num_frames=T, num_inference_steps=4, guidance_scale=5.0,
               generator=[torch.Generator("cpu").manual_seed(7)], output_type="latent", return_dict=False)[0]
    z, rows = sample(pipe, 0.0, set(), no_grad_fn)
    assert torch.equal(z, ref) and [r[4] for r in rows[0]] == [0, 0, 0, 0]
    ref_v = pipe(prompt_embeds=embeds(1.0), negative_prompt_embeds=embeds(-1.0), height=H, width=W, num_frames=T, num_inference_steps=4, guidance_scale=5.0,
                 generator=[torch.Generator("cpu").manual_seed(7)], output_type="np", return_dict=False)[0][0]
    assert np.array_equal(V.decode_video(pipe, z), ref_v)


def test_main_guide_scale_zero_never_loads_vjepa(pipe, tmp_path, fake_mp4):
    def boom(*_):
        raise AssertionError("guide_scale 0 인데 V-JEPA 를 불러옴")
    a = args(tmp_path); a[a.index("--guide_scale") + 1] = "0"
    assert V.main(a, load=lambda *_: pipe, load_vj=boom) == 0
    assert json.load(open(tmp_path / "gen" / "gen_conf.json"))["vjepa_fp"] is None


def test_update_formula_and_per_video_norm():
    v = torch.tensor([[3.0, 4.0], [6.0, 8.0]]); g = torch.tensor([[0.0, 2.0], [1.0, 0.0]])
    vg, vn, gn, coef = V.apply_guidance(v, g, 0.5)
    assert vn.tolist() == [5.0, 10.0] and gn.tolist() == [2.0, 1.0] and coef.tolist() == [1.25, 5.0]
    assert torch.allclose(vg, torch.tensor([[3.0, 1.5], [1.0, 8.0]]))


def test_zero_gradient_leaves_v_and_nan_gradient_stops():
    v = torch.ones(2, 3); g = torch.zeros(2, 3)
    assert torch.equal(V.apply_guidance(v, g, 0.5)[0], v)
    with pytest.raises(V.NonFinite):
        V.apply_guidance(v, g * float("nan"), 0.5)


def test_guide_steps_window_and_every():
    assert V.guide_steps(10, 0.2, 0.8, 1) == {2, 3, 4, 5, 6, 7} and V.guide_steps(10, 0.2, 0.8, 2) == {2, 4, 6}
    assert V.guide_steps(4, 0.0, 1.0, 1) == {0, 1, 2, 3} and V.guide_steps(2, 0.2, 0.8, 1) == {1} and V.guide_steps(10, 0.5, 0.5, 1) == set()


def test_steps_outside_window_use_v_unchanged(pipe):
    """마지막 step 만 guidance: 그 앞 step 의 v·z 는 guidance 없는 실행과 완전히 같고, 그 step 의 v 만 달라진다."""
    calls = []

    def grad_fn(x0, k, i):
        calls.append(i)
        return torch.tensor([0.5]), torch.ones_like(x0)
    a, b = Spy(pipe.scheduler), Spy(pipe.scheduler)
    sample(pipe, 0.0, set(), no_grad_fn, nfe=3, sched=a)
    _, rows = sample(pipe, 0.1, {2}, grad_fn, nfe=3, sched=b)
    assert calls == [2] and [r[4] for r in rows[0]] == [0, 0, 1] and rows[0][2][5] == "0.500000" and rows[0][0][5] == ""
    assert torch.equal(a.v[0], b.v[0]) and torch.equal(a.v[1], b.v[1]) and torch.equal(a.z[2], b.z[2]) and not torch.equal(a.v[2], b.v[2])


def test_sigma_matches_scheduler_x0_convention(pipe):
    """x̂0 = x_t − σ·v 의 σ = scheduler.sigmas[i] 가 UniPC 내부의 x0 변환과 같다."""
    sch = pipe.scheduler; sch.set_timesteps(4)
    z = torch.randn(1, 4, 2, 2, 2, generator=torch.Generator().manual_seed(1)); v = torch.randn(z.shape, generator=torch.Generator().manual_seed(2))
    for i in range(4):
        sch._step_index = i
        assert torch.allclose(sch.convert_model_output(v, sample=z), z - float(sch.sigmas[i]) * v, atol=1e-5)
    sch.set_timesteps(4)


def test_update_raises_differentiable_score(pipe):
    """가짜 미분 가능 score: denoise 안에서 실제로 scheduler 에 넘어간 v_g 가 x̂0 의 score 를 v 보다 높인다."""
    target = torch.randn(1, 4, 2, 2, 2, generator=torch.Generator().manual_seed(3))

    def score(x):
        return -((x - target) ** 2).sum()

    def grad_fn(x0, k, i):
        x = x0.clone().requires_grad_(True)
        with torch.enable_grad():
            S = score(x)
            return S.detach().reshape(1), torch.autograd.grad(S, x)[0]
    a, b = Spy(pipe.scheduler), Spy(pipe.scheduler)
    sample(pipe, 0.0, set(), no_grad_fn, sched=a)
    sample(pipe, 0.05, {1}, grad_fn, sched=b)
    sigma = float(pipe.scheduler.sigmas[1])
    assert torch.equal(a.z[1], b.z[1])
    assert score(b.z[1] - sigma * b.v[1]) > score(a.z[1] - sigma * a.v[1])


def test_offload_moves_transformer_and_restores_on_error():
    class Tr:
        def __init__(self):
            self.moves = []

        def to(self, d):
            self.moves.append(str(d))
    tr = Tr()
    with pytest.raises(ValueError):
        with V.offloaded(tr, "cuda:0", True):
            assert tr.moves == ["cpu"]
            raise ValueError()
    assert tr.moves == ["cpu", "cuda:0"]
    tr = Tr()
    with V.offloaded(tr, "cuda:0", False):
        pass
    assert tr.moves == []


def test_vjs_grad_real_vae_vjp_raises_s_k(pipe):
    """실제 (작은) Wan VAE + 가짜 V-JEPA 로 g 방향으로 x̂0 를 옮기면 S_k 가 커진다."""
    vae, vj = pipe.vae, FakeJepa().eval()
    mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1); std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
    x0 = torch.randn(1, 4, 2, 2, 2, generator=torch.Generator().manual_seed(11)) * 0.3
    gen = lambda: torch.Generator().manual_seed(5)
    S0, g = V.vjs_grad(vae, vj, x0, [0, 4], mean, std, 1, 1, 1, gen())
    assert g.shape == x0.shape and float(g.norm()) > 0 and torch.isfinite(g).all()
    S1, _ = V.vjs_grad(vae, vj, x0 + 1e-2 * g / g.norm(), [0, 4], mean, std, 1, 1, 1, gen())
    assert float(S1) > float(S0)


def fake_vj(monkeypatch, value=None):
    """main 의 gradient 계산을 가짜로: 결과는 x̂0 에만 의존."""
    def fn(vae, vj, x0, idx, mean, std, k, p, q, gen):
        return torch.tensor([1.0 if value is None else value]), torch.ones_like(x0) * (x0.mean() + 1)
    monkeypatch.setattr(V, "vjs_grad", fn)


def test_main_outputs_conf_log_and_batch_invariance(pipe, tmp_path, fake_mp4, monkeypatch):
    fake_vj(monkeypatch)
    assert V.main(args(tmp_path), load=lambda *_: pipe, load_vj=lambda *_: object()) == 0
    assert V.main(args(tmp_path, "--batch_size", "2", out="gen2"), load=lambda *_: pipe, load_vj=lambda *_: object()) == 0
    g = tmp_path / "gen"
    assert sorted(os.listdir(g / "videos")) == ["p00_s42.mp4", "p01_s42.mp4"]
    c = json.load(open(g / "gen_conf.json"))
    for k in ("ckpt_fp", "lora_sha", "rank", "H", "W", "T", "nfe", "guidance", "fps", "negative_sha", "max_sequence_length", "guide_scale", "guide_start", "guide_end", "guide_every"):
        assert k in c
    assert c["lora_sha"] is None and c["rank"] is None and c["max_sequence_length"] == 512
    rows = list(csv.DictReader(open(g / "guide_log.csv")))
    assert len(rows) == 8 and {r["guided"] for r in rows} == {"1"} and rows[0]["S_k"] == "1.000000"
    assert [r["video"] for r in csv.DictReader(open(g / "list.csv"))] == ["videos/p00_s42.mp4", "videos/p01_s42.mp4"]
    for n in ("p00_s42.mp4", "p01_s42.mp4"):
        a, b = np.load(g / "videos" / n), np.load(tmp_path / "gen2" / "videos" / n)
        assert np.allclose(a, b, atol=1e-3)


def test_resume_skips_finished_videos_after_interrupt(pipe, tmp_path, fake_mp4, monkeypatch):
    """일부러 끊고 (exit 130) 같은 명령으로 다시 돌리면 끝난 video 는 다시 만들지 않는다."""
    fake_vj(monkeypatch)
    real, n = V.decode_video, []

    def stop_second(p, z):
        n.append(1)
        if len(n) == 2:
            raise KeyboardInterrupt()
        return real(p, z)
    monkeypatch.setattr(V, "decode_video", stop_second)
    a = args(tmp_path)
    assert V.cli(a, load=lambda *_: pipe, load_vj=lambda *_: object()) == 130
    g = tmp_path / "gen"
    assert os.listdir(g / "videos") == ["p00_s42.mp4"]
    before = os.path.getmtime(g / "videos" / "p00_s42.mp4")
    made = []
    monkeypatch.setattr(V, "decode_video", lambda p, z: (made.append(1), real(p, z))[1])
    assert V.cli(a, load=lambda *_: pipe, load_vj=lambda *_: object()) == 0
    assert len(made) == 1 and os.path.getmtime(g / "videos" / "p00_s42.mp4") == before
    rows = list(csv.DictReader(open(g / "guide_log.csv")))
    assert sorted({r["video"] for r in rows}) == ["p00_s42", "p01_s42"] and len(rows) == 8
    def boom(*_):
        raise AssertionError("끝난 폴더에서 model 을 불러옴")
    assert V.main(a, load=boom, load_vj=boom) == 0


def test_videos_dir_writes_hash_names_only_there_and_resumes(pipe, tmp_path, fake_mp4, monkeypatch):
    from utils_local.common import video_out as VO
    fake_vj(monkeypatch)
    vd = tmp_path / "results" / "videophy"; vd.mkdir(parents=True); (vd / "other_s42.mp4").write_bytes(b"keep")
    a = args(tmp_path, "--videos_dir", str(vd))
    assert V.main(a, load=lambda *_: pipe, load_vj=lambda *_: object()) == 0
    want = sorted([VO.video_id("a red ball falls", 42) + ".mp4", VO.video_id("a cup tips", 42) + ".mp4", "other_s42.mp4"])
    assert sorted(os.listdir(vd)) == want and (vd / "other_s42.mp4").read_bytes() == b"keep"
    g = tmp_path / "gen"
    assert not (g / "videos").exists() and not [f for _, _, fs in os.walk(g) for f in fs if f.endswith(".mp4")]
    assert sorted({r["video"] for r in csv.DictReader(open(g / "guide_log.csv"))}) == sorted(x[:-4] for x in want if x != "other_s42.mp4")
    def boom(*_):
        raise AssertionError("끝난 폴더에서 model 을 불러옴")
    assert V.main(a, load=boom, load_vj=boom) == 0


def test_clean_log_drops_unfinished_and_partial_rows(tmp_path):
    p = tmp_path / "guide_log.csv"
    p.write_text(",".join(V.LOG_COLS) + "\n" + "a,0,999,1,0,1,1,1,1,1\n" + "b,0,999,1,0,1,1,1,1,1\n" + "a,1,99")
    V.clean_log(str(p), {"a"})
    assert p.read_text().splitlines()[1:] == ["a,0,999,1,0,1,1,1,1,1"]


@pytest.mark.parametrize("flag,val", [("--guide_scale", "0.2"), ("--guide_every", "2"), ("--nfe", "3"), ("--jepa_T", "3")])
def test_changed_condition_stops(pipe, tmp_path, fake_mp4, monkeypatch, flag, val):
    fake_vj(monkeypatch)
    a = args(tmp_path)
    assert V.main(a, load=lambda *_: pipe, load_vj=lambda *_: object()) == 0
    b = list(a)
    if flag in b:
        b[b.index(flag) + 1] = val
    else:
        b += [flag, val]
    with pytest.raises(SystemExit, match="생성 조건이 다름"):
        V.main(b, load=lambda *_: pipe, load_vj=lambda *_: object())


def test_unknown_old_folder_stops(pipe, tmp_path, fake_mp4):
    (tmp_path / "gen").mkdir(); (tmp_path / "gen" / "list.csv").write_text("video,prompt_id,seed,prompt\n")
    with pytest.raises(SystemExit, match="gen_conf.json 없이"):
        V.main(args(tmp_path), load=lambda *_: pipe, load_vj=lambda *_: object())


def test_nan_gradient_saves_nothing_and_exits_1(pipe, tmp_path, fake_mp4, monkeypatch):
    fake_vj(monkeypatch, value=float("nan"))
    assert V.main(args(tmp_path), load=lambda *_: pipe, load_vj=lambda *_: object()) == 1
    assert os.listdir(tmp_path / "gen" / "videos") == []


def test_nan_frame_saves_nothing_and_exits_1(pipe, tmp_path, fake_mp4, monkeypatch):
    fake_vj(monkeypatch)
    monkeypatch.setattr(V, "decode_video", lambda p, z: np.full((5, 32, 32, 3), np.nan))
    assert V.main(args(tmp_path), load=lambda *_: pipe, load_vj=lambda *_: object()) == 1
    assert os.listdir(tmp_path / "gen" / "videos") == []


def dry(mode, **env):
    e = dict(os.environ, DRY_RUN="1", PATH="/usr/local/bin:/usr/bin:/bin:" + os.environ.get("PATH", ""), **env)
    r = subprocess.run(["bash", FRONT.format(mode)], cwd=ROOT, env=e, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def gens(out):
    return [l for l in out.splitlines() if "vjs_guidance_gen" in l]


@pytest.mark.parametrize("mode,env,res,nfe,sets,jt", [
    ("online", {}, "256x448x17", "20", ("vp10", "vp2_10", "pgb10"), "8"),
    ("offline", {}, "704x1280x121", "50", ("vp344", "vp2_590", "pgb160"), "16"),
    ("online", {"SMOKE": "1"}, "256x448x17", "2", ("vp10first1", "vp2_1", "pgb1"), "8"),
    ("offline", {"SMOKE": "1"}, "256x448x17", "2", ("vp10first1", "vp2_1", "pgb1"), "8"),
])
def test_shell_dry_run_each_bench_uses_own_prompts(mode, env, res, nfe, sets, jt):
    out = dry(mode, **env)
    g = gens(out)
    assert len(g) == 3
    h, w, t = res.split("x")
    for line, s, b in zip(g, sets, ("videophy", "videophy2", "phygenbench")):
        sub = f"{WL.prompt_name(s)}/{WL.prompt_n(s)}"
        assert f"/record/{sub}/gen --videos_dir " in line and f"/results/{WL.prompt_name(s)} --H {h}" in line and f"--H {h} --W {w} --T {t} --nfe {nfe} " in line and f"--jepa_T {jt} " in line
        assert f"--target_dir" in out and re.search(rf"physical_aware_eval .*--setting {s}_seed42_{res} --benches {b} ", out)
    prompts = [re.search(r"--prompts (\S+)", l).group(1) for l in g]
    assert len(set(prompts)) == 3
    txt = {"vp10": "examples/assets/physical_aware/prompts_vp10.txt", "vp10first1": "examples/assets/physical_aware/prompts_smoke1.txt",
           "vp344": "/VideoREPA/evaluation/videophy/videophy.txt"}[sets[0]]   # repo 자리 (baseline_dir) 와 무관한 꼬리
    assert prompts[0].endswith(txt) and prompts[1].endswith(f"/record/videophy2/{sets[1].split('_')[1]}/prompts.csv") and prompts[2].endswith(f"/record/phygenbench/{sets[2][3:]}/prompts.csv")
    n2, ng = sets[1].split("_")[1], sets[2][3:]
    a2, ag = ("full", "full") if mode == "offline" and not env else ("online10", "online10")
    assert re.search(rf"bench_plan prompts --asset \S+/videophy2/{a2}\.csv --n {n2} ", out) and re.search(rf"bench_plan prompts --asset \S+/phygenbench/{ag}\.csv --n {ng} ", out)
    fin = [l for l in out.splitlines() if "physvid_gen finish" in l]
    assert all("--videos_dir " in l and "--results" not in l for l in fin)
    assert len(fin) == 3 and "--eval_captions" not in fin[0] and "--eval_captions" in fin[1] and "--eval_captions" in fin[2]
    assert [l.rsplit("--caption_period ", 1)[1] for l in fin] == ["0", "1", "0"]


def test_videophy_prompt_files_have_expected_counts():
    from utils_local.common.baselines import baseline_dir
    from utils_local.jepa_reward import gen as G
    for f, n in (("examples/assets/physical_aware/prompts_smoke1.txt", 1), ("examples/assets/physical_aware/prompts_vp10.txt", 10), (baseline_dir("VideoREPA", "evaluation/videophy/videophy.txt"), 344)):
        assert len(G.read_prompts(os.path.join(ROOT, f))) == n


def test_shell_folder_and_overrides():
    out = dry("online", GUIDE="0.3", GSTART="0.1", GEND="0.9", GEVERY="2", TOPK="4", JT="6", JS="3")
    assert "/workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/vjs_guidance/topk=4/jT=6/js=3/guide=0.3/gstart=0.1/gend=0.9/gevery=2/record/" in out
    assert "--guide_scale 0.3 --guide_start 0.1 --guide_end 0.9 --guide_every 2 --k 4 --jepa_T 6 --jepa_stride 3" in out


def test_large_finite_gradient_still_guides():
    v = torch.full((1, 2), 1e20); g = torch.full((1, 2), 1e20)
    vg, vn, gn, coef = V.apply_guidance(v, g, 0.5)
    assert torch.isfinite(vn).all() and torch.isfinite(gn).all() and coef.item() == pytest.approx(0.5)
    with pytest.raises(V.NonFinite):
        V.apply_guidance(torch.full((1, 2), 3e38), torch.full((1, 2), 1.0), 1e30)


def test_limit_prompts_resume_keeps_finished_log_rows(pipe, tmp_path, fake_mp4, monkeypatch):
    fake_vj(monkeypatch)
    assert V.main(args(tmp_path), load=lambda *_: pipe, load_vj=lambda *_: object()) == 0
    assert V.main(args(tmp_path, "--limit_prompts", "1"), load=lambda *_: pipe, load_vj=lambda *_: object()) == 0
    rows = list(csv.DictReader(open(tmp_path / "gen" / "guide_log.csv")))
    assert {r["video"] for r in rows} == {"p00_s42", "p01_s42"}


def test_model_index_change_stops(pipe, tmp_path, fake_mp4, monkeypatch):
    fake_vj(monkeypatch)
    a = args(tmp_path)
    (tmp_path / "wan" / "model_index.json").write_text('{"scheduler": ["diffusers", "A"]}')
    assert V.main(a, load=lambda *_: pipe, load_vj=lambda *_: object()) == 0
    (tmp_path / "wan" / "model_index.json").write_text('{"scheduler": ["diffusers", "B"]}')
    with pytest.raises(SystemExit, match="생성 조건이 다름"):
        V.main(a, load=lambda *_: pipe, load_vj=lambda *_: object())


def test_out_outside_workdir_or_via_symlink_stops(pipe, tmp_path, fake_mp4):
    wd = tmp_path / "wd"; wd.mkdir(); outside = tmp_path / "outside"; outside.mkdir()
    a = args(tmp_path)
    b = list(a); b[b.index("--workdir_root") + 1] = str(wd)
    with pytest.raises(SystemExit, match="밖임"):
        V.main(b, load=lambda *_: pipe, load_vj=lambda *_: object())
    os.symlink(outside, wd / "link")
    b[b.index("--out") + 1] = str(wd / "link" / "gen")
    with pytest.raises(SystemExit, match="밖임"):
        V.main(b, load=lambda *_: pipe, load_vj=lambda *_: object())
    assert os.listdir(outside) == []


@pytest.mark.parametrize("extra", [("--guide_scale", "nan"), ("--guidance", "inf"), ("--H", "48")])
def test_bad_args_stop(tmp_path, extra):
    with pytest.raises(SystemExit):
        V.main(args(tmp_path, *extra), load=None, load_vj=None)
