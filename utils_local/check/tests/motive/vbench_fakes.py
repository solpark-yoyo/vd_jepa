"""motive.vbench_eval 시험용 가짜 VBench 차원 (CPU): env MOTIVE_VBENCH_FACTORY="utils_local.check.tests.motive.vbench_fakes:make".
f(영상 경로 목록) → [(score, native)]. 영상 점수 = (파일 첫 byte, 차원 이름) 의 결정적 함수 (batch 와 무관).
부를 때마다 env VBENCH_FAKE_CALLS 파일에 '<dim> <영상>' 한 줄 (worker subprocess 도). env VBENCH_FAKE_NAN = 쉼표 영상 이름 → 그 영상이 든 호출은 NotFinite."""
import hashlib
import os


def make(dim, paths, device, kwargs):
    from utils_local.motive.vbench_eval import NotFinite
    assert "root" in paths
    nan = set(x for x in os.environ.get("VBENCH_FAKE_NAN", "").split(",") if x)

    def one(p):
        b = open(p, "rb").read()[0]
        log = os.environ.get("VBENCH_FAKE_CALLS")
        if log:
            with open(log, "a") as fh:
                fh.write(f"{dim} {os.path.basename(p)}\n")
        h = int(hashlib.sha256(f"{dim}|{b}|{kwargs.get('imaging_quality_preprocessing_mode') if dim == 'imaging_quality' else ''}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        if dim == "dynamic_degree":
            return float(b % 2), {"video_results": bool(b % 2), "n_frames": 81}
        if dim == "imaging_quality":
            return h, {"video_results": 100.0 * h, "n_frames": 81}
        return h, {"video_results": h, "n_frames": 81}

    def f(ps):
        if any(os.path.basename(p) in nan for p in ps):
            raise NotFinite("fake NaN")
        return [one(p) for p in ps]
    return f
