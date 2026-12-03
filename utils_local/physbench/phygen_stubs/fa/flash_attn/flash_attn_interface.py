# t2v_metrics import 통과 전용 stub. clip-flant5-xxl 경로는 이 모듈을 쓰지 않음.
def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    def _stub(*a, **k):
        raise RuntimeError(f"stub: {__name__}.{name}")
    return _stub
