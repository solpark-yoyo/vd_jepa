"""motive 출력 경로 제한 (Codex r3·r4, 2026-11-29): lists·select·db_compare·finetune 의 결과 출력은 realpath 가 ROOT/workdir 아래여야 함
(symlink 로 밖을 가리켜도 realpath 로 잡음). finetune --out (FT 가중치) 만 ROOT/ckpt/lora_ckpt 아래도 허용 (allow_ckpt=True; 지금 body 는
workdir/…/results/ckpt 에 씀). 시험 전용: env MOTIVE_ALLOW_OUT="<폴더>[:<폴더>…]" 는 pytest 안 (env PYTEST_CURRENT_TEST 가 있을 때) 에서만 허용
(tests/motive/conftest.py 가 pytest tmp 를 넣음; 실험 shell 에서 이 env 가 새어도 무시)."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def allowed_roots(allow_ckpt=False):
    roots = [os.path.join(ROOT, "workdir")]
    if allow_ckpt:
        roots.append(os.path.join(ROOT, "ckpt", "lora_ckpt"))
    if os.environ.get("PYTEST_CURRENT_TEST"):
        roots += [p for p in os.environ.get("MOTIVE_ALLOW_OUT", "").split(os.pathsep) if p]
    return [os.path.realpath(r) for r in roots]


def check_out(path, tag="motive", allow_ckpt=False):
    """path (만들 폴더·파일) 의 realpath 가 허용 root 아래인지. 아니면 멈춤. 반환 = path 그대로."""
    rp = os.path.realpath(path)
    roots = allowed_roots(allow_ckpt)
    for r in roots:
        if rp == r or rp.startswith(r.rstrip(os.sep) + os.sep):
            return path
    raise SystemExit(f"[{tag}] 출력 경로 {path} (realpath {rp}) 가 허용 root 밖 → 멈춤 (허용: {roots})")


def check_no_links(top, tag="motive"):
    """top 아래 (있으면) 에 symlink 가 하나라도 있으면 멈춤 (하위 폴더·파일을 symlink 로 밖에 쓰지 않게, Codex r4)."""
    if os.path.islink(top):
        raise SystemExit(f"[{tag}] {top} 이 symlink → 멈춤")
    if not os.path.isdir(top):
        return
    for dp, dn, fn in os.walk(top, followlinks=False):
        for x in dn + fn:
            q = os.path.join(dp, x)
            if os.path.islink(q):
                raise SystemExit(f"[{tag}] 출력 폴더 안에 symlink {q} → 멈춤 (하위 symlink 금지)")
