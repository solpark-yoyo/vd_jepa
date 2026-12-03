"""벤치마크 protocol 점검기 시험: 맞는 log 는 통과, 다른 벤치마크 prompt·영상으로 채점하는 log·prompt 수가 틀린 log 는 잡음."""
from utils_local.check import check_bench_protocol as C
from utils_local.common import wd_layout as L

W = "workdir/online/exp_main/M/baseline"
OFF, ON = "shells/offline/exp_main/_all/all_methods_wan21.sh", "shells/online/exp_main/_all/all_methods_wan21.sh"
PY = "+ env X=1 python -m utils_local."


def rec(s):
    return f"{W}/record/{L.prompt_name(s)}/{L.prompt_n(s)}"


def res(s):
    return f"{W}/results/{L.prompt_name(s)}"


def gen(s, prompts, mod="jepa_reward.gen"):
    return f"{PY}{mod} --ckpt c --prompts {prompts} --out {rec(s)}/gen --H 1"


def plan(s, bench, n):
    return f"{PY}physical_aware.bench_plan prompts --asset examples/assets/physical_aware/{bench}/full.csv --n {n} --out {rec(s)} --gen_col caption"


def ev_vp(s, bench="videophy"):
    return f"{PY}physbench.videophy_eval --bench {bench} --videos {res(s)} --captions {rec(s)}/captions.csv"


def ev_pa(s, bench):
    return f"{PY}physbench.physical_aware_eval --videos {res(s)} --captions {rec(s)}/captions.csv --target_dir {W} --setting {s} --benches {bench}"


def run(tmp_path, label, lines, **k):
    p = tmp_path / "x.log"
    p.write_text("\n".join(lines) + "\n")
    return C.check_log(label, str(p), str(tmp_path), **k)


def test_classify():
    assert C.classify("vp2_590_seed42_x")[0] == "videophy2" and C.classify("pgb160_seed42_x") == ("phygenbench", 160)
    assert all(C.classify(s)[0] == "videophy" for s in ("vp10_s", "vp344_s", "vp10first1_s", "vpfirst5_s"))
    assert C.classify("base")[0] is None


def test_ok_offline(tmp_path):
    s2, sg, s1 = "vp2_590_seed42_480x832x81", "pgb160_seed42_480x832x81", "vp344_seed42_480x832x81"
    L = [plan(s2, "videophy2", 590), gen(s2, f"{rec(s2)}/prompts.csv"), ev_pa(s2, "videophy2"),
         plan(sg, "phygenbench", 160), gen(sg, f"{rec(sg)}/prompts.csv"), ev_pa(sg, "phygenbench"),
         gen(s1, "utils_local/third_party/VideoREPA/evaluation/videophy/videophy.txt"), ev_vp(s1)]
    assert run(tmp_path, OFF, L) == []


def test_ok_online(tmp_path):
    s = "vp10_seed42_256x448x17"
    assert run(tmp_path, ON, [gen(s, "examples/assets/physical_aware/prompts_vp10.txt"), ev_vp(s)]) == []


def test_videophy_video_scored_by_videophy2(tmp_path):
    s = "vp344_seed42_480x832x81"
    bad = run(tmp_path, OFF, [gen(s, "utils_local/third_party/VideoREPA/evaluation/videophy/videophy.txt"), ev_vp(s, "videophy2")])
    assert any("videophy2 평가기로" in w for _, w in bad)
    bad = run(tmp_path, OFF, [gen(s, "x/videophy.txt"), ev_pa(s, "videophy2")])
    assert bad


def test_wrong_gen_prompts(tmp_path):
    s = "vp2_590_seed42_480x832x81"
    L = [plan(s, "videophy2", 590), gen(s, "examples/assets/physical_aware/prompts_vp10.txt"), ev_pa(s, "videophy2")]
    assert any("prompts.csv 가 아님" in w for _, w in run(tmp_path, OFF, L))
    s = "vp10_seed42_256x448x17"
    L = [gen(s, f"{W}/record/videophy2/590/prompts.csv"), ev_vp(s)]
    assert any("다른 벤치마크 prompt" in w for _, w in run(tmp_path, ON, L))


def test_wrong_asset_and_count(tmp_path):
    s = "pgb160_seed42_480x832x81"
    L = [plan(s, "videophy2", 160), gen(s, f"{rec(s)}/prompts.csv"), ev_pa(s, "phygenbench")]
    assert any("--asset" in w for _, w in run(tmp_path, OFF, L))
    L = [plan(s, "phygenbench", 100), gen(s, f"{rec(s)}/prompts.csv")]
    bad = run(tmp_path, OFF, L)
    assert any("기대 160" in w for _, w in bad) and any("N=160" in w for _, w in bad)
    assert not any("기대" in w for _, w in run(tmp_path, ON, [plan("pgb10_seed42_a", "phygenbench", 10)]))


def test_offline_videophy_not_344(tmp_path):
    s = "vp10_seed42_256x448x17"
    bad = run(tmp_path, OFF, [gen(s, "examples/assets/physical_aware/prompts_vp10.txt"), ev_vp(s)])
    assert any("vp344_" in w for _, w in bad)


def test_cli_exit_code(tmp_path):
    p = tmp_path / "b.log"
    p.write_text(ev_vp("vp344_seed42_a", "videophy2") + "\n")
    assert C.main(["--root", str(tmp_path), "--logs", f"{OFF}={p}"]) == 1
    p.write_text(ev_vp("vp344_seed42_a") + "\n")
    assert C.main(["--root", str(tmp_path), "--logs", f"{OFF}={p}"]) == 0


def test_key_of_reads_new_layout():
    assert C.key_of(f"/r/{W}/results/videophy2") == ("videophy2", None) and C.key_of(f"{W}/record/phygenbench/160/gen") == ("phygenbench", "160")
    assert C.key_of(f"{W}/eval/physical_aware/videophy/first10") == ("videophy", "first10")
    assert C.key_of(f"{W}/record/train") is None and C.key_of(f"{W}/results/vp344_seed42_a") is None


def test_old_layout_paths_do_not_pass_silently(tmp_path):
    """옛 구조 경로는 벤치마크를 못 정하므로 위반 (건너뛰어 통과하지 않음)."""
    s = "vp344_seed42_480x832x81"
    L_ = [f"{PY}jepa_reward.gen --prompts x/videophy.txt --out {W}/record/{s}/gen",
          f"{PY}physbench.videophy_eval --bench videophy --videos {W}/results/{s} --captions {W}/record/{s}/captions.csv"]
    bad = run(tmp_path, OFF, L_)
    assert any("생성 명령의 벤치마크" in w for _, w in bad) and any("평가 명령의 setting" in w for _, w in bad)


def test_prompts_of_other_prompt_count_rejected(tmp_path):
    s = "vp2_590_seed42_480x832x81"
    bad = run(tmp_path, OFF, [plan(s, "videophy2", 590), gen(s, f"{W}/record/videophy2/10/prompts.csv"), ev_pa(s, "videophy2")])
    assert any("prompts.csv 가 아님" in w for _, w in bad)


def test_gen_without_eval_still_checked(tmp_path):
    s = "pgb160_seed42_480x832x81"
    assert any("prompts.csv 가 아님" in w for _, w in run(tmp_path, OFF, [plan(s, "phygenbench", 160), gen(s, "x/videophy.txt")]))


def test_videos_of_other_benchmark_rejected(tmp_path):
    """--setting 은 videophy2 인데 영상 자리는 phygenbench."""
    s = "vp2_590_seed42_480x832x81"
    line = f"{PY}physbench.physical_aware_eval --videos {W}/results/phygenbench --captions {rec(s)}/captions.csv --target_dir {W} --setting {s} --benches videophy2"
    assert any("하나로 못 정함" in w for _, w in run(tmp_path, OFF, [line]))


def test_log_without_commands_fails(tmp_path):
    p = tmp_path / "e.log"; p.write_text("nothing\n")
    assert C.main(["--root", str(tmp_path), "--logs", f"{OFF}={p}"]) == 1


def test_every_plan_of_same_folder_is_checked(tmp_path):
    """method 마다 같은 record/<p>/<N> 자리의 plan 이 여러 줄이어도 앞줄의 잘못을 놓치지 않음."""
    s = "pgb160_seed42_480x832x81"
    bad = run(tmp_path, OFF, [plan(s, "videophy2", 100), plan(s, "phygenbench", 160)])
    assert any("--asset" in w for _, w in bad) and any("--n 100" in w for _, w in bad)
