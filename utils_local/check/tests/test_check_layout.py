"""경로 규칙 점검기 시험."""
import pytest

from utils_local.check import check_layout as C

R = "workdir/online/exp_main/Wan2.1-T2V-1.3B-Diffusers"
OK = [f"{R}/baseline/results/videophy", f"{R}/baseline/results/videophy2/v0123456789ab_s42.mp4",
      f"{R}/base/res=256x448x17/clips=8/lr=1e-4/seed=0/eval/physical_aware/videophy/10",
      f"{R}/base/res=256x448x17/clips=8/lr=1e-4/seed=0/eval/physical_aware/videophy2/first10/videophy2.json",
      f"{R}/base/res=256x448x17/clips=8/lr=1e-4/seed=0/eval/train", f"{R}/base/res=256x448x17/clips=8/lr=1e-4/seed=0/record/train/conf.json",
      f"{R}/baseline/record/phygenbench/160/gen", f"{R}/baseline/record/videophy/generation.txt",
      "workdir/offline/exp_smoke/M/baseline/record/videophy2/590/prompts.csv",
      f"{R}/_tables/physical_aware/videophy/vp344_seed42_480x832x81/main", f"{R}/_runs/physical_aware/pool", f"{R}/_data/physical_aware/latents/x",
      "workdir/_analysis/physical_aware/B1/eval", "workdir/run.pid",
      "ckpt/lora_ckpt/ours/Wan2.1-T2V-1.3B-Diffusers/base/B9/r16_t1/seed=0/lora.safetensors",
      "ckpt/lora_ckpt/baselines/pgml/Wan2.1-T2V-1.3B-Diffusers/B14/r16_t1/seed=0",
      "ckpt/lora_ckpt/ours/Wan2.2-TI2V-5B-Diffusers/pgml_loss/B14/r16_t1/seed=0",
      "ckpt/original_ckpt/baselines/physvid/released/VideoLLaMA3-7B", "ckpt/original_ckpt/ours/Wan2.1-T2V-1.3B-Diffusers"]
BAD = ["workdir/online/physical_aware/B19/results", "workdir/main_results/x/y", "workdir/Wan2.1-T2V-1.3B-Diffusers/baseline/results/videophy",
       f"{R}/base/res=1/lr=2/eval", f"{R}/base/res=1/seed=0/logs",
       f"{R}/baseline/results/vp344_seed42_480x832x81", f"{R}/baseline/eval/physical_aware/videophy/vp344_seed42_480x832x81",
       f"{R}/baseline/record/vp344_seed42_480x832x81/gen", f"{R}/baseline/record/videophy/vp344_seed42_480x832x81",
       f"{R}/baseline/record/videophy/344/gen/videos", f"{R}/baseline/record/videophy/344/gen/a.mp4", f"{R}/baseline/results/other",
       f"{R}/baseline/eval/videophy/344", f"{R}/_other/x", f"{R}/_tables/other/x",
       "ckpt/lora_ckpt/ours/Wan2.1-T2V-1.3B-Diffusers/pgml_loss/B14/r16_t1/seed=0",
       "ckpt/lora_ckpt/baselines/PGML_x/M/B14/h/seed=0", "ckpt/lora_ckpt/other/M", "ckpt/original_ckpt/baselines/physvid/vlm/x"]


@pytest.mark.parametrize("p", OK)
def test_allowed(p):
    assert C.check_path(p) is None


@pytest.mark.parametrize("p", BAD)
def test_rejected(p):
    assert C.check_path(p)


def test_paths_are_found_inside_commands():
    t = '+ env X=1 python -m a --out /r/workdir/online/exp_main/M/base/seed=0/eval --lora "/r/ckpt/lora_ckpt/ours/M/base/B9/h/seed=0/lora.safetensors"'
    assert C.paths_in(t) == ["ckpt/lora_ckpt/ours/M/base/B9/h/seed=0/lora.safetensors", "workdir/online/exp_main/M/base/seed=0/eval"]


def test_offline_shell_log_must_stay_in_offline_root(tmp_path):
    """offline shell 의 DRY_RUN log 가 workdir/online 을 가리키면 위반 (WD_MODE 가 잘못 정해진 경우)."""
    p = "workdir/online/exp_main/M/baseline/results/videophy"
    assert C.check_log_mode("shells_offline_main_results_x.sh.log", p) and C.check_log_mode("shells_online_main_results_x.sh.log", p) is None
    log = tmp_path / "shells_offline_main_results_x.sh.log"; log.write_text(f"+ python -m a --out /r/{p}\n")
    assert C.main(["--root", str(tmp_path), "--logs", str(log)]) == 1
    log.write_text(f"+ python -m a --out /r/{p.replace('online', 'offline')}\n")
    assert C.main(["--root", str(tmp_path), "--logs", str(log)]) == 0


def test_shell_places():
    assert C.check_shell("shells/online/exp_main/_rows/ours/vjs_rw_wan21.sh") is None
    assert C.check_shell("shells/offline/exp_main/_all/make_full_table_wan21.sh") is None
    assert C.check_shell("shells/online/physical_aware/run_B99.sh") and C.check_shell("shells/run_x.sh")
