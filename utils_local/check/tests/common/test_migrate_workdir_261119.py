"""migrate_workdir_261119: 가짜 ROOT (tmp_path) 에서 DRY_RUN·실제·재실행·충돌·rw 캐시·끊김 확인. 진짜 workdir 는 건드리지 않음."""
import csv
import hashlib
import json
import os
import re
import subprocess
import sys

import pytest

from utils_local.check import migrate_workdir_261119 as M
from utils_local.common import video_out as VO
from utils_local.common import wd_layout as L

HERE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
CK = "Wan2.1-T2V-1.3B-Diffusers"
S = "vp10_seed42_256x448x17"
KV = "res=256x448x17/clips=8/steps=40/lr=1e-4/rank=16/batch=1/seed=0"


def w(p, s=""):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        f.write(s)


def r(p):
    with open(p) as f:
        return f.read()


def old(root, *p):
    return os.path.join(str(root), "workdir", CK, *p)


def new(root, *p, mode="offline"):
    return os.path.join(str(root), "workdir", mode, "exp_main", CK, *p)


def snapshot(root):
    out = {}
    for dp, dns, fs in os.walk(str(root)):
        for n in dns + fs:
            p = os.path.join(dp, n); st = os.lstat(p)
            out[p] = (st.st_mode, st.st_size, st.st_mtime_ns, None if os.path.isdir(p) else r(p))
    return out


PROMPTS = {"p00": "a cat jumps", "p01": "a dog runs"}


def vid(prompt, seed=42):
    return VO.video_id(prompt, seed) + ".mp4"


def seed_of(setting):
    return int(re.search(r"_seed(\d+)", setting)[1])


def fake(root, method="base", kv=KV, setting=S, prompts=PROMPTS, salt=""):
    """p00 은 results 에, 나머지는 record/gen/videos 에만. 영상 내용 = prompt 글 (같은 글이면 같은 내용)."""
    m = old(root, method, *kv.split("/")) if kv else old(root, method)
    sd, rec = seed_of(setting), os.path.join(m, "record", setting)
    res = os.path.join(m, "results", setting)
    names = {p: f"{p}_s{sd}.mp4" for p in prompts}
    for p, c in prompts.items():
        w(os.path.join(res if p == "p00" else os.path.join(rec, "gen", "videos"), names[p]), c + salt)
    w(os.path.join(rec, "gen", "list.csv"), "video,prompt_id,seed,prompt\n" + "".join(f"videos/{names[p]},{p},{sd},{c}\n" for p, c in prompts.items()))
    w(os.path.join(rec, "captions.csv"), "video,caption\n" + "".join(f"{names[p]},{c}.\n" for p, c in prompts.items()))
    w(os.path.join(rec, "gen_cond.txt"), f"videos={res}\ngen={rec}/gen/videos/{names['p01']}\n" if "p01" in names else f"videos={res}\n")
    w(os.path.join(rec, "videophy", "videophy_fingerprint.json"),
      json.dumps({"videos": {f"{res}/{names['p00']}": {"sha256": hashlib.sha256((prompts['p00'] + salt).encode()).hexdigest()}}, "rel": os.path.relpath(rec, str(root))}))
    w(os.path.join(rec, "videophy", "videophy_sa.csv"), f"{res}/{names['p00']},q,0.5\n")
    w(os.path.join(m, "eval", "physical_aware", "videophy", setting, "videophy.json"), "{}")
    w(os.path.join(m, "eval", "physical_aware", "videophy", setting, "videophy_per_video.csv"), f"video,caption,sa,pc\n{names['p00']},c,0.5,0.5\n")
    w(os.path.join(m, "eval", "train", "loss_curve.json"), "{}")
    w(os.path.join(m, "record", "train", "train_settings.txt"), f"lora_dir=/x/ckpt/lora_ckpt/a/seed=0\nout={m}/record/train\n")
    return m


def run(root, *extra, mode="offline"):
    return M.main(["--root", str(root), "--mode", mode, "--ignore_running", *extra])


def moves(root):
    p = os.path.join(str(root), "workdir", M.MIG, "moves.tsv")
    return list(csv.DictReader(open(p), delimiter="\t")) if os.path.exists(p) else []


def mdir_new(root, method="base", kv=KV):
    return new(root, method, *kv.split("/")) if kv else new(root, method)


def test_mode_required(tmp_path):
    fake(tmp_path)
    with pytest.raises(SystemExit) as e:
        M.main(["--root", str(tmp_path)])
    assert e.value.code == 2


def test_dry_run_writes_nothing(tmp_path, capsys):
    fake(tmp_path)
    before = snapshot(tmp_path)
    assert run(tmp_path) == 0
    assert snapshot(tmp_path) == before
    out = capsys.readouterr().out
    assert "[plan]" in out and "DRY_RUN" in out
    assert not os.path.exists(os.path.join(str(tmp_path), "workdir", M.MIG))


def test_apply_maps_layout(tmp_path):
    m = fake(tmp_path)
    w(old(tmp_path, "_tables", "physical_aware", "videophy", S, "B9", "t.csv"), "x\n")
    w(old(tmp_path, "_runs", "physical_aware", "B9", "eval", "B9.json"), "{}")
    w(old(tmp_path, "_data", "physical_aware", "latents", "a", "m.json"), "{}")
    assert run(tmp_path, "--apply") == 0
    n = mdir_new(tmp_path)
    assert r(os.path.join(L.results_dir(n, S), vid("a cat jumps"))) == "a cat jumps"
    assert r(os.path.join(L.results_dir(n, S), vid("a dog runs"))) == "a dog runs"              # record/gen/videos → results
    assert os.path.isfile(os.path.join(L.eval_dir(n, "videophy", S), "videophy.json"))
    assert os.path.isfile(os.path.join(L.record_dir(n, S), "gen", "list.csv"))
    assert not os.path.exists(os.path.join(L.record_dir(n, S), "gen", "videos"))                # record 에 영상 없음
    assert os.path.isfile(os.path.join(L.train_record_dir(n), "train_settings.txt"))
    assert os.path.isfile(os.path.join(L.train_eval_dir(n), "loss_curve.json"))
    assert os.path.isfile(new(tmp_path, "_tables", "physical_aware", "videophy", S, "B9", "t.csv"))
    assert os.path.isfile(new(tmp_path, "_runs", "physical_aware", "B9", "eval", "B9.json"))
    assert os.path.isfile(new(tmp_path, "_data", "physical_aware", "latents", "a", "m.json"))
    assert r(os.path.join(n, "record", "videophy", "generation.txt")) == "42_256x448x17\n"
    assert not os.path.exists(old(tmp_path))                                                    # 옮겨서 빈 옛 폴더는 사라짐
    assert m not in r(os.path.join(L.train_record_dir(n), "train_settings.txt"))


def test_layout_matches_paths_sh(tmp_path):
    """목적지·generation.txt 가 shells/others/_paths.sh 의 함수와 같고, 옮긴 뒤 wd_guard_generation 이 통과."""
    fake(tmp_path)
    assert run(tmp_path, "--apply") == 0
    n = mdir_new(tmp_path)
    sh = (f'export ROOT={tmp_path} WD_MODE=offline; source {HERE_ROOT}/shells/others/_paths.sh; wd_guard_generation "$1" "$2" || exit 9; '
          'wd_results "$1" "$2"; wd_eval "$1" videophy "$2"; wd_record "$1" "$2"')
    out = subprocess.run(["bash", "-c", sh, "x", n, S], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == [L.results_dir(n, S), L.eval_dir(n, "videophy", S), L.record_dir(n, S)]
    bad = subprocess.run(["bash", "-c", sh, "x", n, "vp10_seed7_256x448x17"], capture_output=True, text=True)
    assert bad.returncode == 9                                                                  # 다른 generation 은 _paths.sh 가 멈춤


def test_rewrites_text_paths(tmp_path):
    m = fake(tmp_path)
    assert run(tmp_path, "--apply") == 0
    n = mdir_new(tmp_path)
    cond = r(os.path.join(L.record_dir(n, S), "gen_cond.txt"))
    assert f"videos={L.results_dir(n, S)}\n" in cond
    assert f"gen={L.results_dir(n, S)}/{vid('a dog runs')}\n" in cond                           # gen/videos 는 results 의 새 이름으로
    fp = json.load(open(os.path.join(L.record_dir(n, S), "videophy", "videophy_fingerprint.json")))
    assert list(fp["videos"]) == [os.path.join(L.results_dir(n, S), vid("a cat jumps"))]
    assert fp["rel"] == os.path.relpath(L.record_dir(n, S), str(tmp_path))                      # ROOT 상대 경로도
    ts = r(os.path.join(L.train_record_dir(n), "train_settings.txt"))
    assert "lora_dir=/x/ckpt/lora_ckpt/a/seed=0\n" in ts and f"out={L.train_record_dir(n)}\n" in ts
    assert m not in cond


def test_second_apply_is_noop(tmp_path):
    fake(tmp_path)
    assert run(tmp_path, "--apply") == 0
    n1 = len(moves(tmp_path))
    before = {k: v for k, v in snapshot(tmp_path).items() if M.MIG not in k}
    assert run(tmp_path, "--apply") == 0
    assert len(moves(tmp_path)) == n1
    assert {k: v for k, v in snapshot(tmp_path).items() if M.MIG not in k} == before


def test_generation_conflict_skips_all(tmp_path, capsys):
    m = fake(tmp_path); add_scores(m)
    fake(tmp_path, setting="vp344_seed7_256x448x17")
    assert run(tmp_path, "--apply") == 1
    assert "[re_measure]" not in capsys.readouterr().out                                        # 건너뛴 setting 의 점수는 그대로
    assert os.path.isfile(os.path.join(m, "record", S, "vjs", "scores.jsonl"))
    assert os.path.isfile(os.path.join(m, "results", S, "p00_s42.mp4"))                         # 어느 쪽도 고르지 않음
    assert os.path.isfile(os.path.join(m, "results", "vp344_seed7_256x448x17", "p00_s7.mp4"))
    assert not os.path.exists(os.path.join(mdir_new(tmp_path), "results", "videophy"))
    assert os.path.isfile(os.path.join(L.train_record_dir(mdir_new(tmp_path)), "train_settings.txt"))   # 상관없는 항목은 옮김


def test_existing_generation_selects_matching_setting(tmp_path):
    m = fake(tmp_path)
    fake(tmp_path, setting="vp344_seed7_256x448x17")
    w(os.path.join(mdir_new(tmp_path), "record", "videophy", "generation.txt"), "42_256x448x17\n")
    assert run(tmp_path, "--apply") == 1
    assert os.path.isfile(os.path.join(mdir_new(tmp_path), "results", "videophy", vid("a cat jumps")))
    assert os.path.isfile(os.path.join(m, "results", "vp344_seed7_256x448x17", "p00_s7.mp4"))


def test_same_prompt_in_two_lists_merges(tmp_path):
    """vp10 의 p00 과 vp344 의 p00 이 같은 글·같은 내용이면 영상 하나로 합치고 나머지는 지우지 않음."""
    m = fake(tmp_path)
    v344 = "vp344_seed42_256x448x17"
    fake(tmp_path, setting=v344, prompts={"p00": "a cat jumps", "p01": "a bird sings"})
    assert run(tmp_path, "--apply") == 0
    d = os.path.join(mdir_new(tmp_path), "results", "videophy")
    assert sorted(os.listdir(d)) == sorted([vid("a cat jumps"), vid("a dog runs"), vid("a bird sings")])
    left = [x for x in (os.path.join(m, "results", S, "p00_s42.mp4"), os.path.join(m, "results", v344, "p00_s42.mp4")) if os.path.exists(x)]
    assert len(left) == 1


def test_vp10_vp344_same_old_name_different_prompts_both_kept(tmp_path):
    """옛 이름 p01_s42.mp4 가 목록마다 다른 prompt: 새 이름이 달라 둘 다 옮겨지고 각 목록이 자기 영상을 가리킴."""
    fake(tmp_path)
    v344 = "vp344_seed42_256x448x17"
    fake(tmp_path, setting=v344, prompts={"p00": "a cat jumps", "p01": "a fish swims"})
    assert run(tmp_path, "--apply") == 0
    n = mdir_new(tmp_path)
    d = L.results_dir(n, S)
    assert r(os.path.join(d, vid("a dog runs"))) == "a dog runs" and r(os.path.join(d, vid("a fish swims"))) == "a fish swims"
    for s_, want in ((S, "a dog runs"), (v344, "a fish swims")):
        rows = list(csv.DictReader(open(os.path.join(L.record_dir(n, s_), "gen", "list.csv"))))
        got = [x for x in rows if x["prompt_id"] == "p01"][0]["video"]
        assert os.path.basename(got) == vid(want)


def test_same_new_name_different_bytes_keeps_first(tmp_path):
    m = fake(tmp_path)
    v344 = "vp344_seed42_256x448x17"
    fake(tmp_path, setting=v344, prompts={"p00": "a cat jumps"}, salt="-other")
    assert run(tmp_path, "--apply") == 1
    d = L.results_dir(mdir_new(tmp_path), S)
    kept = r(os.path.join(d, vid("a cat jumps")))
    left = [p for p in (os.path.join(m, "results", S, "p00_s42.mp4"), os.path.join(m, "results", v344, "p00_s42.mp4")) if os.path.exists(p)]
    assert len(left) == 1 and r(left[0]) != kept                                                # 첫 영상만 옮기고 다른 내용은 옛 자리에
    rep = [f for f in os.listdir(os.path.join(str(tmp_path), "workdir", M.MIG)) if f.startswith("report_")]
    assert "내용이 다른 영상" in r(os.path.join(str(tmp_path), "workdir", M.MIG, rep[0]))


def test_unknown_prompt_not_moved(tmp_path, capsys):
    m = fake(tmp_path)
    orphan = os.path.join(m, "results", S, "p09_s42.mp4")
    w(orphan, "x")
    assert run(tmp_path, "--apply") == 0
    assert os.path.isfile(orphan) and "생성 prompt 를 알 수 없음" in capsys.readouterr().out


def test_authors_videos_without_record_not_moved(tmp_path, capsys):
    p = old(tmp_path, "baseline_authors_videos", "results", S, "A_blender.mp4")
    w(p, "x")
    w(old(tmp_path, "baseline_authors_videos", "record", S, "captions.csv"), "video,caption\nA_blender.mp4,A blender\n")
    assert run(tmp_path, "--apply") == 0
    assert os.path.isfile(p) and "생성 prompt 를 알 수 없음" in capsys.readouterr().out


def cog(root, setting=S, upsampled=1, used=True):
    m = old(root, "baseline")
    w(os.path.join(m, "results", setting, "A_cat_s42.mp4"), "cog")
    rec = os.path.join(m, "record", setting)
    w(os.path.join(rec, "gen_conf.json"), json.dumps({"seed": 42, "upsampled": upsampled}))
    w(os.path.join(rec, "captions.csv"), "video,caption\nA_cat_s42.mp4,A cat\n")
    if used:
        w(os.path.join(rec, "prompts_used.csv"), "stem,caption,prompt\nA_cat,A cat,A long detailed cat\n")
    return m


def test_cogvideox_uses_long_generation_prompt(tmp_path):
    cog(tmp_path)
    assert run(tmp_path, "--apply") == 0
    n = new(tmp_path, "baseline")
    assert os.path.isfile(os.path.join(L.results_dir(n, S), vid("A long detailed cat")))        # 평가 caption 이 아니라 생성 글
    assert list(csv.DictReader(open(os.path.join(L.record_dir(n, S), "captions.csv"))))[0]["video"] == vid("A long detailed cat")


def test_cogvideox_upsampled_without_prompts_used_not_moved(tmp_path):
    m = cog(tmp_path, used=False)
    assert run(tmp_path, "--apply") == 0
    assert os.path.isfile(os.path.join(m, "results", S, "A_cat_s42.mp4"))


def test_cogvideox_caption_is_prompt_when_not_upsampled(tmp_path):
    cog(tmp_path, upsampled=0, used=False)
    assert run(tmp_path, "--apply") == 0
    assert os.path.isfile(os.path.join(L.results_dir(new(tmp_path, "baseline"), S), vid("A cat")))


def test_cogvideox_not_upsampled_hashes_caption_from_prompts_used(tmp_path):
    m = cog(tmp_path, upsampled=0, used=False)
    w(os.path.join(m, "record", S, "prompts_used.csv"), "stem,caption,prompt\nA_cat,A cat,A cat\n")
    assert run(tmp_path, "--apply") == 0
    assert os.path.isfile(os.path.join(L.results_dir(new(tmp_path, "baseline"), S), vid("A cat")))


def test_cogvideox_contradictory_upsampled_flag_not_moved(tmp_path, capsys):
    m = cog(tmp_path, upsampled=0)                                                              # upsampled=0 인데 prompt 가 긴 글
    assert run(tmp_path, "--apply") == 0
    assert os.path.isfile(os.path.join(m, "results", S, "A_cat_s42.mp4"))
    assert "upsampled=0" in capsys.readouterr().out


def cog_wrapper(root, sha):
    m = cog(root)
    conf = {"seed": 42, "upsampled": 1, "steps": 50, "wrapper_sha": sha}
    w(os.path.join(m, "record", S, "gen_conf.json"), json.dumps(conf))
    w(os.path.join(str(root), M.VREPA_GEN), "# current code\n")
    return json.dumps(conf)


def test_wrapper_mismatch_backed_up_and_reported_not_faked(tmp_path, capsys):
    body = cog_wrapper(tmp_path, "dd4f9e5771b5a8fe")
    assert run(tmp_path, "--apply") == 0
    out = capsys.readouterr().out
    rec = L.record_dir(new(tmp_path, "baseline"), S)
    assert r(os.path.join(rec, "gen_conf.json")) == body                                        # 값을 지어내지 않음: check_conf 는 계속 멈춤
    backup = os.path.join(rec, "gen_conf.old_wrapper_dd4f9e5771b5a8fe_261119.json")
    assert r(backup) == body
    assert "[needs_confirmation]" in out
    d = os.path.join(str(tmp_path), "workdir", M.MIG)
    rep = [f for f in os.listdir(d) if f.startswith("report_")]
    assert any("needs_confirmation" in r(os.path.join(d, f)) for f in rep)
    assert sum(x["status"] == "needs_confirmation" for x in moves(tmp_path)) == 1
    assert run(tmp_path, "--apply") == 0                                                        # 다시 돌려도 사본은 그대로, 보고는 계속
    assert r(backup) == body and "[needs_confirmation]" in capsys.readouterr().out
    assert sum(x["status"] == "needs_confirmation" for x in moves(tmp_path)) == 1


def test_wrapper_mismatch_dry_run_writes_no_backup(tmp_path, capsys):
    cog_wrapper(tmp_path, "dd4f9e5771b5a8fe")
    assert run(tmp_path) == 0
    assert "[needs_confirmation]" in capsys.readouterr().out
    assert not os.path.exists(new(tmp_path))


def test_wrapper_match_needs_no_confirmation(tmp_path, capsys):
    w(os.path.join(str(tmp_path), M.VREPA_GEN), "# current code\n")
    cog_wrapper(tmp_path, M.current_wrapper(str(tmp_path)))
    assert run(tmp_path, "--apply") == 0
    rec = L.record_dir(new(tmp_path, "baseline"), S)
    assert "[needs_confirmation]" not in capsys.readouterr().out
    assert [f for f in os.listdir(rec) if f.startswith("gen_conf")] == ["gen_conf.json"]


def test_list_and_captions_point_to_new_files(tmp_path):
    fake(tmp_path)
    assert run(tmp_path, "--apply") == 0
    n = mdir_new(tmp_path)
    out = os.path.join(L.record_dir(n, S), "gen")
    rows = list(csv.DictReader(open(os.path.join(out, "list.csv"))))
    assert [x["video"] for x in rows] == [VO.list_entry(out, L.results_dir(n, S), vid(c)[:-4]) for c in PROMPTS.values()]
    assert all(os.path.isfile(os.path.join(out, x["video"])) for x in rows)                     # b5_metrics 처럼 join(out, 열) 로 읽음
    caps = list(csv.DictReader(open(os.path.join(L.record_dir(n, S), "captions.csv"))))
    assert [x["video"] for x in caps] == [vid(c) for c in PROMPTS.values()]


def add_scores(m, setting=S):
    rec = os.path.join(m, "record", setting, "vjs")
    w(os.path.join(rec, "scores.jsonl"), '{"id": "videos/p00_s42.mp4", "score": 1.0}\n')
    w(os.path.join(rec, "sv", "videos__p00_s42.npy"), "x")
    w(os.path.join(m, "record", setting, "videophy", "videophy_tmp_sa", "part.csv"), "x\n")
    w(os.path.join(rec, "source.json"), json.dumps({"data_root": os.path.join(m, "record", setting, "gen"), "model_key": "k"}))
    w(os.path.join(m, "eval", "physical_aware", "pgml_metrics", setting, "metrics.jsonl"), '{"id": "videos/p00_s42.mp4"}\n')


def test_vjs_and_b5_scores_set_aside(tmp_path, capsys):
    m = fake(tmp_path); add_scores(m)
    assert run(tmp_path, "--apply") == 0
    n = mdir_new(tmp_path); rec = L.record_dir(n, S)
    assert os.path.isfile(os.path.join(rec, M.STALE, "vjs", "scores.jsonl"))
    assert os.path.isfile(os.path.join(rec, M.STALE, "vjs", "sv", "videos__p00_s42.npy"))
    assert os.path.isfile(os.path.join(rec, M.STALE, "eval_pgml_metrics", "metrics.jsonl"))
    assert not os.path.exists(os.path.join(rec, "vjs", "scores.jsonl"))                         # 옛 id 로 이어 재지 않음
    assert not os.path.exists(L.eval_dir(n, "pgml_metrics", S))
    src = json.load(open(os.path.join(rec, "vjs", "source.json")))
    assert src == {"data_root": os.path.relpath(L.results_dir(n, S), str(tmp_path)), "model_key": "k"}
    assert "[re_measure]" in capsys.readouterr().out


def test_videophy_ids_rewritten_when_exact(tmp_path):
    fake(tmp_path)
    assert run(tmp_path, "--apply") == 0
    n = mdir_new(tmp_path); rec = L.record_dir(n, S)
    new_id = os.path.join(L.results_dir(n, S), vid("a cat jumps"))
    assert r(os.path.join(rec, "videophy", "videophy_sa.csv")) == f"{new_id},q,0.5\n"
    assert list(json.load(open(os.path.join(rec, "videophy", "videophy_fingerprint.json")))["videos"]) == [new_id]
    pv = list(csv.DictReader(open(os.path.join(L.eval_dir(n, "videophy", S), "videophy_per_video.csv"))))
    assert pv[0]["video"] == vid("a cat jumps")
    assert not os.path.exists(os.path.join(rec, M.STALE))


def test_videophy_set_aside_when_hash_differs(tmp_path, capsys):
    m = fake(tmp_path)
    w(os.path.join(m, "results", S, "p00_s42.mp4"), "changed after scoring")
    assert run(tmp_path, "--apply") == 0
    n = mdir_new(tmp_path); rec = L.record_dir(n, S)
    assert os.path.isfile(os.path.join(rec, M.STALE, "videophy", "videophy_sa.csv"))
    assert os.path.isfile(os.path.join(rec, M.STALE, "eval_videophy", "videophy_per_video.csv"))
    assert not os.path.exists(os.path.join(rec, "videophy", "videophy_sa.csv"))
    assert not os.path.exists(os.path.join(L.eval_dir(n, "videophy", S), "videophy.json"))
    assert "다시 평가" in capsys.readouterr().out


def test_videophy_set_aside_when_score_row_outside_fingerprint(tmp_path):
    m = fake(tmp_path)
    with open(os.path.join(m, "record", S, "videophy", "videophy_sa.csv"), "a") as f:
        f.write("/elsewhere/p07_s42.mp4,q,0.9\n")
    assert run(tmp_path, "--apply") == 0
    assert os.path.isfile(os.path.join(L.record_dir(mdir_new(tmp_path), S), M.STALE, "videophy", "videophy_sa.csv"))


def test_gen_video_duplicate_kept(tmp_path):
    m = fake(tmp_path)
    same = os.path.join(m, "record", S, "gen", "videos", "p00_s42.mp4")
    w(same, "a cat jumps")                                                                      # results 에 같은 영상
    assert run(tmp_path, "--apply") == 0
    assert r(same) == "a cat jumps"                                                             # 지우지 않음
    assert not os.path.exists(os.path.join(m, "results", S, "p00_s42.mp4"))                     # results 쪽이 옮겨짐
    assert r(os.path.join(L.results_dir(mdir_new(tmp_path), S), vid("a cat jumps"))) == "a cat jumps"


def test_gen_video_different_from_results_holds_setting(tmp_path):
    m = fake(tmp_path)
    w(os.path.join(m, "record", S, "gen", "videos", "p00_s42.mp4"), "changed")
    assert run(tmp_path, "--apply") == 1
    assert r(os.path.join(m, "record", S, "gen", "videos", "p00_s42.mp4")) == "changed"
    assert r(os.path.join(m, "results", S, "p00_s42.mp4")) == "a cat jumps"
    assert os.path.isfile(os.path.join(m, "record", S, "gen", "list.csv"))                      # 목록도 영상과 함께 옛 자리
    assert not os.path.exists(L.results_dir(mdir_new(tmp_path), S))


def test_destination_different_content_not_overwritten(tmp_path):
    m = fake(tmp_path)
    dst = os.path.join(L.results_dir(mdir_new(tmp_path), S), vid("a cat jumps"))
    w(dst, "other")
    assert run(tmp_path, "--apply") == 1
    assert r(dst) == "other" and r(os.path.join(m, "results", S, "p00_s42.mp4")) == "a cat jumps"
    rows = list(csv.DictReader(open(os.path.join(m, "record", S, "gen", "list.csv"))))          # setting 을 함께 두어 상대 경로가 그대로 맞음
    assert rows[1]["video"] == "videos/p01_s42.mp4" and os.path.isfile(os.path.join(m, "record", S, "gen", rows[1]["video"]))
    assert os.path.isfile(os.path.join(m, "record", S, "videophy", "videophy_sa.csv"))
    assert not os.path.exists(L.record_dir(mdir_new(tmp_path), S))
    rep = [f for f in os.listdir(os.path.join(str(tmp_path), "workdir", M.MIG)) if f.startswith("report_")]
    assert rep and "내용이 다른" in r(os.path.join(str(tmp_path), "workdir", M.MIG, rep[0]))


def test_referenced_unknown_video_holds_setting(tmp_path, capsys):
    m = fake(tmp_path)
    lst = os.path.join(m, "record", S, "gen", "list.csv")
    w(lst, r(lst).replace("p01,42,", "p01,43,"))                                                # 기록의 seed 가 파일 이름과 다름
    assert run(tmp_path, "--apply") == 0
    assert os.path.isfile(lst) and os.path.isfile(os.path.join(m, "results", S, "p00_s42.mp4"))
    assert not os.path.exists(L.results_dir(mdir_new(tmp_path), S))
    assert "[held]" in capsys.readouterr().out
    assert os.path.isfile(os.path.join(L.train_record_dir(mdir_new(tmp_path)), "train_settings.txt"))   # setting 과 상관없는 것은 옮김


def test_held_setting_releases_first_video_for_other_setting(tmp_path):
    """vp10 이 다른 충돌로 남으면, vp10 영상과 같은 내용의 vp344 영상이 대신 옮겨짐 (둘 다 남지 않음)."""
    m = fake(tmp_path)
    v344 = "vp344_seed42_256x448x17"
    fake(tmp_path, setting=v344, prompts={"p00": "a cat jumps"})
    w(os.path.join(m, "record", S, "gen", "videos", "p00_s42.mp4"), "changed")                  # vp10 안에서 충돌
    assert run(tmp_path, "--apply") == 1
    assert r(os.path.join(L.results_dir(mdir_new(tmp_path), S), vid("a cat jumps"))) == "a cat jumps"
    assert not os.path.exists(os.path.join(m, "results", v344, "p00_s42.mp4"))
    assert os.path.isfile(os.path.join(m, "results", S, "p00_s42.mp4"))


def test_destination_symlink_outside_workdir_not_written(tmp_path, capsys):
    root, out = tmp_path / "root", tmp_path / "outside"
    out.mkdir(); (root / "workdir").mkdir(parents=True)
    m = fake(root)
    os.symlink(str(out), str(root / "workdir" / "offline"))
    assert run(root, "--apply") == 1
    assert os.listdir(str(out)) == []                                                           # 밖에는 아무것도 쓰지 않음
    assert os.path.isfile(os.path.join(m, "results", S, "p00_s42.mp4"))
    assert "workdir 밖" in capsys.readouterr().out


def test_destination_parent_symlink_outside_workdir_skipped(tmp_path):
    root, out = tmp_path / "root", tmp_path / "outside"
    out.mkdir(); (root / "workdir").mkdir(parents=True)
    m = fake(root)
    n = mdir_new(root)
    os.makedirs(n)
    os.symlink(str(out), os.path.join(n, "results"))
    assert run(root, "--apply") == 1
    assert os.listdir(str(out)) == []
    assert os.path.isfile(os.path.join(m, "results", S, "p00_s42.mp4"))
    assert os.path.isfile(os.path.join(m, "record", S, "gen", "list.csv"))                      # 영상이 남아 목록도 함께


def test_latents_and_gen_log_follow_video_ids(tmp_path, capsys):
    m = fake(tmp_path)
    gen = os.path.join(m, "record", S, "gen")
    w(os.path.join(gen, "latents", "p00_s42.pt"), "z0")
    w(os.path.join(gen, "latents", "p01_s42.pt"), "z1")
    w(os.path.join(gen, "latents", "p77_s42.pt"), "orphan")
    w(os.path.join(gen, "emb", "p00.pt"), "e0")
    w(os.path.join(gen, "gen_log.csv"), "id,sec\np00_s42,1.0\np01_s42,2.0\n")
    w(os.path.join(m, "record", S, "pairs.json"), json.dumps({"latent": os.path.join(gen, "latents", "p01_s42.pt")}))
    assert run(tmp_path, "--apply") == 0
    n = os.path.join(L.record_dir(mdir_new(tmp_path), S), "gen")
    new_id = vid("a dog runs")[:-4]
    assert r(os.path.join(n, "latents", vid("a cat jumps")[:-4] + ".pt")) == "z0" and r(os.path.join(n, "latents", new_id + ".pt")) == "z1"
    assert os.path.isfile(os.path.join(n, "emb", "p00.pt"))                                     # emb 는 prompt id 라 그대로
    rows = list(csv.DictReader(open(os.path.join(n, "gen_log.csv"))))
    assert [x["id"] for x in rows] == [vid("a cat jumps")[:-4], new_id]
    assert json.load(open(os.path.join(os.path.dirname(n), "pairs.json")))["latent"] == os.path.join(n, "latents", new_id + ".pt")
    assert os.path.isfile(os.path.join(gen, "latents", "p77_s42.pt")) and "latent 의 영상" in capsys.readouterr().out
    # 읽는 쪽과 같은 규칙: list.csv 의 영상 이름으로 latent 를 찾음 (jepa_reward/train.py, b12_pairs)
    for x in csv.DictReader(open(os.path.join(n, "list.csv"))):
        assert os.path.isfile(os.path.join(n, "latents", os.path.splitext(os.path.basename(x["video"]))[0] + ".pt"))


def test_videophy2_header_and_index_column_kept_exact(tmp_path):
    m = fake(tmp_path)
    res = os.path.join(m, "results", S, "p00_s42.mp4")
    fp = json.load(open(os.path.join(m, "record", S, "videophy", "videophy_fingerprint.json")))
    w(os.path.join(m, "record", S, "videophy", "videophy2_fingerprint.json"), json.dumps(fp))
    w(os.path.join(m, "record", S, "videophy", "videophy2_sa.csv"), f",videopath,caption,score\n0,{res},cap,4.0\n")
    assert run(tmp_path, "--apply") == 0
    rec = L.record_dir(mdir_new(tmp_path), S)
    new_id = os.path.join(L.results_dir(mdir_new(tmp_path), S), vid("a cat jumps"))
    assert r(os.path.join(rec, "videophy", "videophy2_sa.csv")) == f",videopath,caption,score\n0,{new_id},cap,4.0\n"
    assert not os.path.exists(os.path.join(rec, M.STALE))


def test_videophy2_row_outside_fingerprint_set_aside(tmp_path):
    m = fake(tmp_path)
    res = os.path.join(m, "results", S, "p00_s42.mp4")
    fp = json.load(open(os.path.join(m, "record", S, "videophy", "videophy_fingerprint.json")))
    w(os.path.join(m, "record", S, "videophy", "videophy2_fingerprint.json"), json.dumps(fp))
    w(os.path.join(m, "record", S, "videophy", "videophy2_sa.csv"), f",videopath,caption,score\n0,{res},cap,4.0\n1,/elsewhere/x.mp4,cap,3.0\n")
    assert run(tmp_path, "--apply") == 0
    rec = L.record_dir(mdir_new(tmp_path), S)
    assert os.path.isfile(os.path.join(rec, M.STALE, "videophy", "videophy2_sa.csv"))
    assert os.path.isfile(os.path.join(rec, "videophy", "videophy_sa.csv"))                     # VideoPhy 는 따로 판정


def test_wrapper_without_apply_creates_nothing(tmp_path):
    """shell 을 --apply 없이 돌리면 HOME·cache·TMPDIR 폴더도 만들지 않음 (_runtime_env.sh 의 DRY_RUN)."""
    root = tmp_path / "root"; (root / "workdir").mkdir(parents=True)
    os.symlink(os.path.join(HERE_ROOT, "utils_local"), str(root / "utils_local"))
    os.symlink(os.path.join(HERE_ROOT, "shells"), str(root / "shells"))
    home, tmpd = tmp_path / "newhome", tmp_path / "newtmp"
    env = {"PATH": os.environ["PATH"], "HOME": str(home), "TMPDIR": str(tmpd), "ROOT": str(root), "B_PYTHON": sys.executable}
    before = sorted(os.listdir(str(tmp_path)))
    out = subprocess.run(["bash", os.path.join(HERE_ROOT, "shells/others/check/migrate_workdir_261119.sh"), "--mode", "online"], capture_output=True, text=True, env=env)
    assert out.returncode == 0, out.stderr
    assert sorted(os.listdir(str(tmp_path))) == before and os.listdir(str(root / "workdir")) == []


def test_fix_never_edits_preexisting_destination_after_refused_move(tmp_path):
    """이동이 거부된 목적지 파일 (옛 이름이 적혀 있어도) 은 고치지 않음."""
    m = fake(tmp_path); add_scores(m)
    rec, ev = L.record_dir(mdir_new(tmp_path), S), L.eval_dir(mdir_new(tmp_path), "videophy", S)
    kept = {os.path.join(rec, "captions.csv"): "video,caption\np00_s42.mp4,someone else\n",
            os.path.join(rec, "gen", "list.csv"): "video,prompt_id,seed,prompt\nvideos/p00_s42.mp4,p00,42,someone else\n",
            os.path.join(rec, "vjs", "source.json"): json.dumps({"data_root": "somewhere/else"}),
            os.path.join(ev, "videophy_per_video.csv"): "video,caption,sa,pc\np00_s42.mp4,other,0.1,0.1\n"}
    for f, body in kept.items():
        w(f, body)
    assert run(tmp_path, "--apply") == 1
    assert {f: r(f) for f in kept} == kept
    assert os.path.isfile(os.path.join(m, "record", S, "captions.csv"))                         # 원본도 옛 자리에 그대로
    assert run(tmp_path, "--apply") == 1                                                        # 다시 돌려도 그대로
    assert {f: r(f) for f in kept} == kept


def test_moved_dsts_uses_moves_log(tmp_path):
    root = str(tmp_path); os.makedirs(os.path.join(root, "workdir", M.MIG))
    log = M.MoveLog(root)
    p = lambda n: os.path.join(root, "workdir", n)
    w(p("done_dst"), "x"); log.write("begin", "file", p("done_src"), p("done_dst")); log.write("done", "file", p("done_src"), p("done_dst"))
    w(p("killed_dst"), "x"); log.write("begin", "file", p("killed_src"), p("killed_dst"))        # rename 뒤 done 전에 끊김
    w(p("failed_src"), "x"); w(p("failed_dst"), "x"); log.write("begin", "file", p("failed_src"), p("failed_dst")); log.write("failed", "file", p("failed_src"), p("failed_dst"))
    assert M.moved_dsts(root, log) == {p("done_dst"), p("killed_dst")}


def test_latent_conflict_holds_setting(tmp_path, capsys):
    m = fake(tmp_path)
    src = os.path.join(m, "record", S, "gen", "latents", "p00_s42.pt")
    w(src, "z0")
    dst = os.path.join(L.record_dir(mdir_new(tmp_path), S), "gen", "latents", vid("a cat jumps")[:-4] + ".pt")
    w(dst, "other latent")
    assert run(tmp_path, "--apply") == 1
    assert r(dst) == "other latent" and r(src) == "z0"
    assert os.path.isfile(os.path.join(m, "results", S, "p00_s42.mp4"))                         # results·record·eval 모두 옛 자리
    assert os.path.isfile(os.path.join(m, "record", S, "gen", "list.csv"))
    assert os.path.isfile(os.path.join(m, "eval", "physical_aware", "videophy", S, "videophy.json"))
    assert not os.path.exists(L.results_dir(mdir_new(tmp_path), S))
    assert "[held]" in capsys.readouterr().out


def test_listed_symlink_video_in_results_holds_setting(tmp_path, capsys):
    m = fake(tmp_path)
    q = os.path.join(m, "results", S, "p00_s42.mp4")
    real = os.path.join(m, "real_p00.mp4"); os.replace(q, real); os.symlink(real, q)
    assert run(tmp_path, "--apply") == 0
    assert os.path.islink(q) and os.path.isfile(os.path.join(m, "record", S, "gen", "list.csv"))
    assert os.path.isfile(os.path.join(m, "record", S, "gen", "videos", "p01_s42.mp4"))
    assert not os.path.exists(L.results_dir(mdir_new(tmp_path), S))
    assert "[held]" in capsys.readouterr().out


def test_listed_symlink_video_in_gen_videos_holds_setting(tmp_path, capsys):
    m = fake(tmp_path)
    q = os.path.join(m, "record", S, "gen", "videos", "p01_s42.mp4")
    real = os.path.join(m, "real_p01.mp4"); os.replace(q, real); os.symlink(real, q)
    assert run(tmp_path, "--apply") == 0
    assert os.path.islink(q) and os.path.isfile(os.path.join(m, "results", S, "p00_s42.mp4"))
    assert not os.path.exists(L.record_dir(mdir_new(tmp_path), S))
    assert "[held]" in capsys.readouterr().out


def test_dry_run_reports_conflict_exit_code(tmp_path):
    fake(tmp_path)
    w(os.path.join(L.results_dir(mdir_new(tmp_path), S), vid("a cat jumps")), "other")
    assert run(tmp_path) == 1


def test_twice_keeps_renamed_files_and_columns(tmp_path):
    m = fake(tmp_path); add_scores(m)
    assert run(tmp_path, "--apply") == 0
    n = mdir_new(tmp_path); rec = L.record_dir(n, S)
    before = {f: r(os.path.join(rec, f)) for f in ("gen/list.csv", "captions.csv", "vjs/source.json", "videophy/videophy_fingerprint.json")}
    assert run(tmp_path, "--apply") == 0
    assert {f: r(os.path.join(rec, f)) for f in before} == before
    assert sorted(os.listdir(L.results_dir(n, S))) == sorted(vid(c) for c in PROMPTS.values())


def test_eval_folder_shared_by_two_prompt_sets_conflicts(tmp_path):
    m = fake(tmp_path)
    w(os.path.join(m, "eval", "physical_aware", "misc", S, "a.json"), "{}")
    w(os.path.join(m, "eval", "physical_aware", "misc", "vp2_10_seed42_256x448x17", "b.json"), "{}")
    assert run(tmp_path, "--apply") == 1
    assert os.path.isfile(os.path.join(m, "eval", "physical_aware", "misc", S, "a.json"))
    assert not os.path.exists(os.path.join(mdir_new(tmp_path), "eval", "physical_aware", "misc"))


def rw_cache(base, name, clips):
    d = os.path.join(base, "_data", "physical_aware", "rw", name)
    w(os.path.join(d, "list.csv"), "video,stem,prompt_id\n" + "".join(f"{c},s,all\n" for c in clips))
    w(os.path.join(d, "vjs", "scores.jsonl"), "{}\n")
    w(os.path.join(d, "vjs", "args.json"), json.dumps({"list": os.path.join(d, "list.csv")}))
    return d


def train_csv(root, clips):
    p = os.path.join(str(root), "lists", "train.csv")
    w(p, "path,caption\n" + "".join(f"{c},cap\n" for c in clips))
    with open(p, "rb") as f:
        return p, hashlib.sha256(f.read()).hexdigest()[:8]


RW = "res=256x448x17_clips=2_jT=8_js=2"
CL = ["datasets/openvid/a.mp4", "datasets/openvid/b.mp4"]


def test_rw_cache_renamed_when_list_matches(tmp_path):
    rw_cache(old(tmp_path), RW, CL)
    p, h = train_csv(tmp_path, reversed(CL))                                                    # 순서는 달라도 같은 clip 묶음
    assert run(tmp_path, "--train_list", p, "--apply") == 0
    d = new(tmp_path, "_data", "physical_aware", "rw", f"{RW}_list={h}")
    assert os.path.isfile(os.path.join(d, "vjs", "scores.jsonl"))
    assert json.load(open(os.path.join(d, "vjs", "args.json")))["list"] == os.path.join(d, "list.csv")
    assert not os.path.exists(new(tmp_path, "_data", "physical_aware", "rw", RW))


def test_rw_cache_keeps_name_when_list_differs(tmp_path, capsys):
    rw_cache(old(tmp_path), RW, CL)
    p, _ = train_csv(tmp_path, CL + ["datasets/openvid/c.mp4"])
    assert run(tmp_path, "--train_list", p, "--apply") == 0
    assert os.path.isfile(new(tmp_path, "_data", "physical_aware", "rw", RW, "list.csv"))
    assert "rw 이름 그대로" in capsys.readouterr().out


def test_rw_cache_no_train_list_keeps_name(tmp_path):
    rw_cache(old(tmp_path), RW, CL)
    assert run(tmp_path, "--apply") == 0
    assert os.path.isfile(new(tmp_path, "_data", "physical_aware", "rw", RW, "list.csv"))


def test_rw_cache_renamed_on_later_run(tmp_path):
    """먼저 --train_list 없이 옮긴 캐시도 다음 실행에서 이름을 바꿀 수 있고, 그다음은 아무 일도 없음."""
    rw_cache(old(tmp_path), RW, CL)
    assert run(tmp_path, "--apply") == 0
    p, h = train_csv(tmp_path, CL)
    assert run(tmp_path, "--train_list", p, "--apply") == 0
    d = new(tmp_path, "_data", "physical_aware", "rw", f"{RW}_list={h}")
    assert os.path.isfile(os.path.join(d, "list.csv"))
    assert json.load(open(os.path.join(d, "vjs", "args.json")))["list"] == os.path.join(d, "list.csv")
    assert run(tmp_path, "--train_list", p, "--apply") == 0


def test_rw_rename_target_exists_conflicts(tmp_path):
    rw_cache(new(tmp_path), RW, CL)
    p, h = train_csv(tmp_path, CL)
    w(new(tmp_path, "_data", "physical_aware", "rw", f"{RW}_list={h}", "list.csv"), "other\n")
    assert run(tmp_path, "--train_list", p, "--apply") == 1
    assert os.path.isfile(new(tmp_path, "_data", "physical_aware", "rw", RW, "list.csv"))


def test_train_list_moved_by_first_run_still_found(tmp_path):
    rw_cache(old(tmp_path), RW, CL)
    p = old(tmp_path, "_data", "physical_aware", "clips", "openvid_T17_n2.csv")
    w(p, "path,caption\n" + "".join(f"{c},cap\n" for c in CL))
    assert run(tmp_path, "--train_list", p, "--apply") == 0
    assert not os.path.exists(p)
    assert run(tmp_path, "--train_list", p, "--apply") == 0                                     # 같은 명령을 다시 돌려도 됨


def test_missing_train_list_is_error(tmp_path):
    fake(tmp_path)
    assert run(tmp_path, "--train_list", str(tmp_path / "none.csv")) == 2


def test_other_layouts_reported_not_moved(tmp_path, capsys):
    m = fake(tmp_path)
    keep = [os.path.join(str(tmp_path), "workdir", *p) for p in (("main_results", CK, "physical_aware", "videophy", S, "a.txt"),
                                                                 ("online", "physical_aware", "B9", "a.txt"), ("exp_add", "physical_aware", "a.txt"),
                                                                 ("jepa_score", "a.txt"), ("mystery", "a.txt"))]
    for p in keep:
        w(p, "x")
    w(os.path.join(m, "record", "foo_setting", "a.txt"), "x")                                   # 읽을 수 없는 setting
    w(os.path.join(m, "results", "superseded", "old", "a.mp4"), "x")
    w(old(tmp_path, "base", "unknown=1", "a.txt"), "x")                                         # 모르는 설정 key
    assert run(tmp_path, "--apply") == 0
    out = capsys.readouterr().out
    assert all(os.path.isfile(p) for p in keep) and out.count("[not_migrated]") >= 8
    assert os.path.isfile(os.path.join(m, "record", "foo_setting", "a.txt"))
    assert os.path.isfile(os.path.join(m, "results", "superseded", "old", "a.mp4"))


def test_symlink_not_moved(tmp_path, capsys):
    m = fake(tmp_path)
    link = os.path.join(m, "results", S, "p09_s42.mp4")
    os.symlink(os.path.join(m, "results", S, "p00_s42.mp4"), link)
    assert run(tmp_path, "--apply") == 0
    assert os.path.islink(link) and "symlink" in capsys.readouterr().out


def test_interrupt_then_resume(tmp_path, monkeypatch):
    m = fake(tmp_path)
    real, calls = os.rename, [0]

    def flaky(a, b):
        calls[0] += 1
        if calls[0] == 3:
            raise KeyboardInterrupt
        return real(a, b)
    monkeypatch.setattr(M.os, "rename", flaky)
    assert run(tmp_path, "--apply") == 130
    monkeypatch.setattr(M.os, "rename", real)
    assert any(x["status"] == "interrupted" for x in moves(tmp_path))
    assert run(tmp_path, "--apply") == 0
    n = mdir_new(tmp_path)
    assert sorted(os.listdir(L.results_dir(n, S))) == sorted(vid(c) for c in PROMPTS.values())
    rows = list(csv.DictReader(open(os.path.join(L.record_dir(n, S), "gen", "list.csv"))))
    assert all(os.path.isfile(os.path.join(L.record_dir(n, S), "gen", x["video"])) for x in rows)   # list.csv 가 먼저 옮겨졌어도 이름 표로 이어짐
    assert m not in r(os.path.join(L.record_dir(n, S), "gen_cond.txt"))                         # 끊기기 전에 옮긴 파일도 다시 씀
    assert m not in r(os.path.join(L.train_record_dir(n), "train_settings.txt"))
    assert not os.path.exists(old(tmp_path))


def test_mode_change_after_partial_run_refused(tmp_path):
    fake(tmp_path)
    assert run(tmp_path, "--apply") == 0
    fake(tmp_path, method="videorepa")
    assert run(tmp_path, "--apply", mode="online") == 2
    assert os.path.isdir(old(tmp_path, "videorepa"))


def test_apply_refused_while_experiment_runs(tmp_path, monkeypatch):
    m = fake(tmp_path)
    monkeypatch.setattr(M, "running_experiments", lambda: ["bash shells/run_B9.sh"])
    assert M.main(["--root", str(tmp_path), "--mode", "offline", "--apply"]) == 3
    assert os.path.isfile(os.path.join(m, "results", S, "p00_s42.mp4"))


def test_warns_lora_json_refers_to_data(tmp_path, capsys):
    w(old(tmp_path, "_data", "physical_aware", "latents", "a", "m.json"), "{}")
    ref = os.path.join(str(tmp_path), "ckpt", "lora_ckpt", "ours", "x.json")
    body = json.dumps({"data": {"path": old(tmp_path, "_data", "physical_aware", "latents", "a")}})
    w(ref, body)
    assert run(tmp_path, "--apply") == 0
    assert "ckpt/lora_ckpt" in capsys.readouterr().out and r(ref) == body                       # ckpt 는 고치지 않음
