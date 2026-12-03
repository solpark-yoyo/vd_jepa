"""공식 repo 자리 resolver (python utils_local/common/baselines.py · shell _paths.sh baseline_dir/baseline_canon) 4 경우 — tmp 폴더만 씀 (실제 repo 는 건드리지 않음)."""
import os
import subprocess

import pytest

from utils_local.common import baselines as B

REAL_ROOT = B.ROOT
PATHS_SH = os.path.join(REAL_ROOT, "shells", "others", "_paths.sh")


def _tree(tmp_path, where):
    """tmp/vdj/ori/{utils_local,shells} 에 where ⊂ {env, root, parent, legacy} 자리마다 VideoREPA 를 만든다."""
    top = tmp_path / "vdj"; root = top / "ori"
    (root / "utils_local").mkdir(parents=True); (root / "shells").mkdir()
    dirs = {"env": tmp_path / "envbl" / "VideoREPA", "root": root / "baselines" / "VideoREPA",
            "parent": top / "baselines" / "VideoREPA", "legacy": root / "utils_local" / "third_party" / "VideoREPA"}
    for w in where:
        dirs[w].mkdir(parents=True)
    return str(root), {k: str(v) for k, v in dirs.items()}


def _sh(root, env_root, *cmd):
    env = {k: v for k, v in os.environ.items() if k != "BASELINES_ROOT"}
    env.update(ROOT=root, WD_MODE="online")
    if env_root:
        env["BASELINES_ROOT"] = env_root
    s = f'source "{PATHS_SH}" && ' + " ".join(cmd)
    return subprocess.run(["bash", "-c", s], env=env, capture_output=True, text=True, check=True).stdout.strip()


CASES = [  # (만든 자리, env 씀, 기대)
    (("env", "root", "parent", "legacy"), True, "env"),
    (("root", "parent", "legacy"), False, "root"),
    (("parent", "legacy"), False, "parent"),
    (("legacy",), False, "legacy"),
    ((), False, "legacy"),           # 아무 데도 없음 → 옛 경로 (오류에 보이게)
]


@pytest.mark.parametrize("where,use_env,want", CASES)
def test_python_resolver(tmp_path, where, use_env, want):
    root, d = _tree(tmp_path, where)
    env = {"BASELINES_ROOT": os.path.dirname(d["env"])} if use_env else {}
    assert B.baseline_dir("VideoREPA", root=root, env=env) == d[want]
    assert B.baseline_dir("VideoREPA", "evaluation", "x.txt", root=root, env=env) == os.path.join(d[want], "evaluation", "x.txt")


@pytest.mark.parametrize("where,use_env,want", CASES)
def test_shell_resolver_matches_python(tmp_path, where, use_env, want):
    root, d = _tree(tmp_path, where)
    er = os.path.dirname(d["env"]) if use_env else ""
    assert _sh(root, er, "baseline_dir VideoREPA") == d[want]
    assert _sh(root, er, "baseline_dir VideoREPA evaluation/x.txt") == d[want] + "/evaluation/x.txt"


def test_env_is_used_even_if_missing(tmp_path):
    root, d = _tree(tmp_path, ("root",))
    assert B.baseline_dir("VideoREPA", root=root, env={"BASELINES_ROOT": str(tmp_path / "nope")}) == str(tmp_path / "nope" / "VideoREPA")
    assert _sh(root, str(tmp_path / "nope"), "baseline_dir VideoREPA") == str(tmp_path / "nope" / "VideoREPA")


def test_bad_repo_name(tmp_path):
    with pytest.raises(ValueError):
        B.baseline_dir("../x")
    root, _ = _tree(tmp_path, ())
    r = subprocess.run(["bash", "-c", f'source "{PATHS_SH}" && baseline_dir ../x'], env={**os.environ, "ROOT": root, "WD_MODE": "online"}, capture_output=True, text=True)
    assert r.returncode != 0


@pytest.mark.parametrize("where", [("root",), ("parent",), ("legacy",)])
def test_canon_is_location_free(tmp_path, where):
    """지문 글 (B19 code_fp · B15vp2 cond) 은 repo 자리와 무관하게 옛 꼴."""
    root, d = _tree(tmp_path, where)
    w = where[0]
    out = _sh(root, "", f"printf '%s\\n' 'h  {d[w]}/evaluation/a.py' '{d[w]}' | baseline_canon")
    assert out.splitlines() == ["h  utils_local/third_party/VideoREPA/evaluation/a.py", "utils_local/third_party/VideoREPA"]


def test_wrapper_compat_only_for_verified_pair(tmp_path):
    """resolver 도입 전 바로 전 판 → 이번 판 짝만 같은 code 로 인정 (나머지가 다르거나 짝이 아니면 거부; 같은 영상 폴더의 다른 실행 기록도)."""
    import hashlib, json
    from utils_local.physbench import phygenbench_eval as PG
    from utils_local.physbench import vrepa_gen as VG
    for name, mod in (("vrepa_gen.py", VG), ("phygenbench_eval.py", PG)):   # 짝의 이번 판 = 지금 파일
        assert hashlib.sha256(open(mod.__file__, "rb").read()).hexdigest()[:16] == B.WRAPPER_COMPAT[name][1], name
    po, pn = B.WRAPPER_COMPAT["phygenbench_eval.py"]
    key = {"version": 1, "wrapper": pn, "official": "t"}
    assert PG.same_eval(key, key) and PG.same_eval({**key, "wrapper": po}, key)
    assert not PG.same_eval({**key, "wrapper": "other"}, key) and not PG.same_eval({**key, "wrapper": po, "official": "x"}, key)
    assert not PG.same_eval({**key, "wrapper": po}, {**key, "wrapper": "later"})
    vo, vn = B.WRAPPER_COMPAT["vrepa_gen.py"]
    rec = tmp_path / "record" / "videophy"; a = rec / "run_a"; b = rec / "run_b"; a.mkdir(parents=True); b.mkdir()
    conf = {"x": 1, "wrapper_sha": vn}
    for d, c in ((a, {"x": 1, "wrapper_sha": vo}), (b, {"x": 1, "wrapper_sha": vo})):
        (d / "gen_conf.json").write_text(json.dumps(c)); (d / "captions.csv").write_text("video,caption\n")
    VG.migrate_wrapper_sha(str(a), conf)
    assert json.loads((a / "gen_conf.json").read_text()) == conf and json.loads((b / "gen_conf.json").read_text()) == conf
    for c in ({"x": 2, "wrapper_sha": vo}, {"x": 1, "wrapper_sha": "zzz"}):
        (a / "gen_conf.json").write_text(json.dumps(c)); VG.migrate_wrapper_sha(str(a), conf)
        assert json.loads((a / "gen_conf.json").read_text()) == c          # 그대로 → check_conf 가 멈춤
        with pytest.raises(SystemExit):
            VG.check_conf(str(a / "gen_conf.json"), conf)


def test_canon_literal_and_neighbour(tmp_path):
    """정규식 글자가 든 경로도 글자 그대로, 이웃 폴더 (VideoREPA_x) 는 바꾸지 않음."""
    br = tmp_path / "bl[1].x*"; (br / "VideoREPA").mkdir(parents=True)
    root, _ = _tree(tmp_path, ())
    d = str(br / "VideoREPA")
    out = _sh(root, str(br), f"printf '%s\\n' 'a {d}/e.py' '{d}_x/e.py' '{d}' | baseline_canon")
    assert out.splitlines() == ["a utils_local/third_party/VideoREPA/e.py", f"{d}_x/e.py", "utils_local/third_party/VideoREPA"]


def test_relative_env_is_root_based(tmp_path):
    root, _ = _tree(tmp_path, ())
    want = os.path.join(os.path.dirname(root), "bl", "VideoREPA")
    assert B.baseline_dir("VideoREPA", root=root, env={"BASELINES_ROOT": "../bl/"}) == want
    assert _sh(root, "../bl/", "cd / && baseline_dir VideoREPA") == want
