"""motive 시험 공통: common.content_sha 의 sha cache json 을 시험 tmp 폴더로 (ROOT/workdir/_cache 를 건드리지 않게; worker subprocess 도 env 로 받음)."""
import pytest


@pytest.fixture(autouse=True)
def _motive_sha_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("MOTIVE_SHA_CACHE", str(tmp_path / "_sha_cache.json"))
    monkeypatch.setenv("MOTIVE_ALLOW_OUTSIDE", "1")                        # 시험만: workdir 밖 cache 허용


@pytest.fixture(autouse=True)
def _motive_allow_out(tmp_path_factory, monkeypatch):
    """motive.outpath.check_out: 시험의 pytest tmp 폴더를 출력 허용 root 에 더함 (실험 출력은 ROOT/workdir (finetune --out 은 + ROOT/ckpt/lora_ckpt) 만; pytest 안에서만 유효; part C, Codex r3·r4)."""
    monkeypatch.setenv("MOTIVE_ALLOW_OUT", str(tmp_path_factory.getbasetemp()))
