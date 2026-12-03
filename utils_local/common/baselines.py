"""공식 third-party repo (VideoREPA · PhysVid · PhyGenBench · WMReward) 자리 — python 쪽 한 곳 (2026-11-27). shell 쪽 = shells/others/_paths.sh 의 baseline_dir.

baseline_dir(repo, *parts) 순서 (repo 마다 따로):
  1. env BASELINES_ROOT 가 있으면 BASELINES_ROOT/<repo> (있든 없든 그대로; 일부러 고른 자리. 상대 경로는 ROOT 기준 — shell 과 같음)
  2. ROOT/baselines/<repo>            (있으면)
  3. ROOT/../baselines/<repo>         (있으면; ROOT 옆 vd_jepa/baselines)
  4. ROOT/utils_local/third_party/<repo>  (옛 자리; 아무 데도 없으면 이 경로를 돌려줘 오류에 옛 경로가 보임)
ROOT 폴더 이름은 적지 않는다 (이 파일 자리에서 두 칸 위).
"""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LEGACY = os.path.join("utils_local", "third_party")
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


# 지문 호환 (2026-11-27): resolver 도입으로 wrapper 파일 내용만 바뀐 판. (바로 전 판 sha16, 이번 판 sha16) 짝이 둘 다 맞을 때만 같은 code 로 봄
#   (이번 판 sha 는 wrapper 파일 자신 안에 적을 수 없어 여기 둠; wrapper 가 또 바뀌면 짝이 안 맞아 엄격히 멈춤)
WRAPPER_COMPAT = {"vrepa_gen.py": ("864321d858132270", "3cfcf0efeed32ef9"),
                  "phygenbench_eval.py": ("0e6ae59b0377c22f", "08416b611513ef35")}


def wrapper_compat(name, old, new):
    pair = WRAPPER_COMPAT.get(name)
    return pair is not None and (old, new) == pair


def env_dir(*parts, root=None, env=None):
    """실행 환경 폴더 (Dockerfile·ddiff tar·IMAGE.json; 2026-11-27 ROOT 옆 vd_jepa/env 로 옮김). shell 쪽 = _paths.sh env_dir (같은 순서):
    ENV_ROOT (있으면 그대로; 상대는 ROOT 기준) > ROOT/env > ROOT/../env (아무 데도 없으면 ROOT/../env)."""
    env = os.environ if env is None else env
    root = os.path.abspath(root or ROOT)
    if env.get("ENV_ROOT"):
        return os.path.join(os.path.normpath(os.path.join(root, env["ENV_ROOT"])), *parts)
    cands = [os.path.join(root, "env"), os.path.join(os.path.dirname(root), "env")]
    return os.path.join(next((c for c in cands if os.path.isdir(c)), cands[-1]), *parts)


def baselines_candidates(repo, root=None):
    """repo 를 찾을 폴더 후보 (위 2–4 순서)."""
    root = os.path.abspath(root or ROOT)
    return [os.path.join(root, "baselines", repo), os.path.join(os.path.dirname(root), "baselines", repo), os.path.join(root, LEGACY, repo)]


def baseline_dir(repo, *parts, root=None, env=None):
    if not _NAME.match(repo) or ".." in repo:
        raise ValueError(f"[baselines] repo 이름은 폴더 하나: {repo!r}")
    env = os.environ if env is None else env
    br = env.get("BASELINES_ROOT", "")
    if br:
        d = os.path.join(os.path.normpath(os.path.join(os.path.abspath(root or ROOT), br)), repo)   # br 가 절대면 그대로
    else:
        cands = baselines_candidates(repo, root)
        d = next((c for c in cands if os.path.isdir(c)), cands[-1])
    return os.path.join(d, *parts)
