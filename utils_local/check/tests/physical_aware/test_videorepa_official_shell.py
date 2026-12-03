"""VideoREPA 공식 설정 offline shell 시험 (DRY_RUN, GPU·가중치 없음)."""
import os
import re
import subprocess

from utils_local.common.baselines import baseline_dir

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
SH = os.path.join(ROOT, "shells", "offline", "exp_main", "_rows", "baselines", "videorepa_official_cogvideox.sh")


def dry(**kw):
    env = {k: v for k, v in os.environ.items() if not k.startswith("B15_")}
    env.update(DRY_RUN="1", PATH="/usr/local/bin:/usr/bin:/bin:" + os.environ.get("PATH", ""), **kw)
    return subprocess.run(["bash", SH], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)


def test_official_command():
    r = dry(); out = r.stdout + r.stderr
    assert r.returncode == 0, out[-1500:]
    gen = next(x for x in out.splitlines() if "physbench.vrepa_gen gen" in x)
    assert "ours/CogVideoX-5b" in gen and "baselines/videorepa/released/VideoREPA_5B" in gen and "/VideoREPA/inference/videophy.txt" in gen
    assert not re.search(r"--(height|width|num_frames|steps|guidance|upsampled|lora_alpha|lora_rank) ", gen)     # 아래 공식 기본값을 그대로 씀
    assert "vp344_seed42_480x720x49" in out and "--bench videophy " in out and "--bench videophy2" not in out


def test_generator_defaults_are_official():
    s = open(os.path.join(ROOT, "utils_local", "physbench", "vrepa_gen.py"), encoding="utf-8").read()
    for pat in (r'"--height", type=int, default=480', r'"--width", type=int, default=720', r'"--num_frames", type=int, default=49', r'"--steps", type=int, default=50',
                r'"--guidance", type=float, default=6\.0', r'"--seed", type=int, default=42', r'"--fps", type=int, default=8', r'"--upsampled", type=int, default=1',
                r'"--lora_alpha", type=int, default=64', r'"--lora_rank", type=int, default=128'):
        assert re.search(pat, s), pat
    assert sum(1 for x in open(baseline_dir("VideoREPA", "inference", "videophy.txt"), encoding="utf-8") if x.strip()) == 344


def test_settings_cannot_be_changed():
    for kw in ({"H": "256"}, {"B15_STEPS": "20"}, {"EVAL_SET": "vp10"}, {"EVAL_SEED": "1"}, {"SMOKE": "1"}):
        r = dry(**kw); assert r.returncode == 2 and "videorepa_official" in r.stderr, kw
