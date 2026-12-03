"""motive.wmreward_pool 시험용 가짜 scorer (CPU): env MOTIVE_WM_FACTORY="utils_local.check.tests.motive.wm_fakes:make"."""


def make(device):
    def score(vt):
        return float(vt.float().mean()) + 2.0                       # [-1,1] 영상 평균 → 결정적
    return score
