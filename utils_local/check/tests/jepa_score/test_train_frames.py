"""CogVideoX VJS 측정 frame 이 학습 frame 안에 있는지 시험 (CPU)."""
import os

import pytest

from utils_local.jepa_score import videos as V
from utils_local.lora_train import cogvideox as CG


@pytest.mark.parametrize("n,T", [(245, 49), (49, 49), (30, 49), (120, 25), (241, 25), (1000, 49)])
def test_same_rule_as_training(n, T):
    assert V.cogvideox_train_frames(n, T) == CG.frame_indices(n, T)


@pytest.mark.parametrize("n,tT,T,s,w", [(245, 49, 16, 3, "start"), (245, 49, 16, 3, "center"), (120, 25, 8, 2, "start"), (120, 25, 16, 1, "center"), (30, 49, 16, 3, "start")])
def test_measured_frames_are_training_frames(n, tT, T, s, w):
    idx = V.train_clip_indices(n, tT, T, s, w).tolist()
    train = CG.frame_indices(n, tT)
    assert len(idx) == T and set(idx) <= set(train)


def test_positions_follow_stride_and_window():
    train = CG.frame_indices(245, 49)
    assert V.train_clip_indices(245, 49, 16, 3, "start").tolist() == [train[i * 3] for i in range(16)]
    assert V.train_clip_indices(245, 49, 3, 2, "center").tolist() == [train[22], train[24], train[26]]


def test_window_must_fit_training_frames():
    with pytest.raises(ValueError):
        V.train_clip_indices(245, 25, 16, 2, "start")


def test_default_condition_is_unchanged():
    from types import SimpleNamespace as N
    from utils_local.jepa_score import measure as M
    a = dict(model_key="m", T=8, fps=4.0, stride=2, window="start", transform="none", transform_seed=0, eps=1e-6)
    assert "train_T" not in M.condition_of(N(**a, train_T=0)) and M.condition_of(N(**a, train_T=25))["train_T"] == 25


def test_condition_change_of_train_frames_stops(tmp_path):
    from types import SimpleNamespace as N
    from utils_local.jepa_score import measure as M
    a = dict(model_key="m", T=8, fps=4.0, stride=2, window="start", transform="none", transform_seed=0, eps=1e-6, out=str(tmp_path))
    assert M.check_condition(N(**a, train_T=25)) == {} and M.check_condition(N(**a, train_T=25)) == {}
    assert "train_T" in M.check_condition(N(**a, train_T=0)) and "train_T" in M.check_condition(N(**a, train_T=49))


def test_run_lock_refuses_second_holder(tmp_path):
    from utils_local.jepa_score.measure import run_lock
    p = str(tmp_path / ".measure.lock")
    fd = run_lock(p)
    assert fd is not None
    assert run_lock(p) is None
    os.close(fd)
    again = run_lock(p)
    assert again is not None
    os.close(again)
