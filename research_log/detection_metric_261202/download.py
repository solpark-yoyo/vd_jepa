"""detection metric 다운로드 (사용자 승인 2026-12-02 04:52Z). 익명 (HF token 안 씀), 이어받기·크기/md5 확인. DINOv3 는 사용자 승인 (05:47Z) 뒤 저장된 HF token 으로 따로 받음 (이 script 아님).
쓰기: python research_log/detection_metric_261202/download.py {physicsiq|hf|vitg|cnn}"""
import base64, hashlib, json, os, sys, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EV = os.path.join(ROOT, "ckpt/original_ckpt/evaluator")


def fetch(url, dst, size=None, md5=None):
    if os.path.exists(dst) and (size is None or os.path.getsize(dst) == size):
        return "skip"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".part"; have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
    if size is not None and have > size:
        os.remove(tmp); have = 0
    if size is None or have < size:
        rq = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        with urllib.request.urlopen(rq, timeout=120) as r:
            if have and r.status != 206:
                have = 0
            with open(tmp, "ab" if have else "wb") as f:
                while True:
                    b = r.read(1 << 22)
                    if not b:
                        break
                    f.write(b)
    if size is not None and os.path.getsize(tmp) != size:
        raise RuntimeError(f"size {os.path.getsize(tmp)} != {size}: {dst}")
    if md5 and hashlib.md5(open(tmp, "rb").read()).digest() != base64.b64decode(md5):
        os.remove(tmp); raise RuntimeError(f"md5: {dst}")
    os.replace(tmp, dst)
    return "ok"


def physicsiq():
    items, t = [], None
    while True:
        u = "https://storage.googleapis.com/storage/v1/b/physics-iq-benchmark/o?fields=nextPageToken,items(name,size,md5Hash,mediaLink)&maxResults=1000" + ("&pageToken=" + urllib.parse.quote(t) if t else "")
        d = json.load(urllib.request.urlopen(u, timeout=60)); items += d.get("items", []); t = d.get("nextPageToken")
        if not t:
            break
    items = [i for i in items if not i["name"].endswith("/") and ".." not in i["name"].split("/")]
    base = os.path.join(ROOT, "datasets/PhysicsIQ"); bad, n = [], 0
    def one(i):
        for k in range(4):
            try:
                return fetch("https://storage.googleapis.com/physics-iq-benchmark/" + urllib.parse.quote(i["name"]), os.path.join(base, i["name"]), int(i["size"]), i.get("md5Hash"))
            except Exception as e:
                err = e
        bad.append((i["name"], repr(err)))
    with ThreadPoolExecutor(8) as ex:
        for _ in ex.map(one, items):
            n += 1
            if n % 200 == 0:
                print(n, len(items), flush=True)
    print("DONE physicsiq", len(items), "bad", bad[:10], len(bad), flush=True); return 1 if bad else 0


def hf():
    from huggingface_hub import snapshot_download
    for repo, typ, dst, pat in (("JianhaoDYDY/LikePhys-Benchmark", "dataset", "datasets/LikePhys", None),
                                ("facebook/dinov2-large", "model", EV + "/geophys/dinov2-large", ["*.json", "model.safetensors", "README.md"]),
                                ("MCG-NJU/videomae-large", "model", EV + "/videomae/videomae-large", ["*.json", "model.safetensors", "README.md"])):
        print(repo, snapshot_download(repo, repo_type=typ, local_dir=os.path.join(ROOT, dst), allow_patterns=pat, token=False, max_workers=2), flush=True)
    return 0


def vitg():
    print(fetch("https://dl.fbaipublicfiles.com/vjepa2/vitg.pt", EV + "/wmreward/vitg.pt", 16464208210)); return 0


def cnn():
    for url, name in (("https://s3.amazonaws.com/cornet-models/cornet_s-1d3f7974.pth", "cornet_s-1d3f7974.pth"),
                      ("https://download.pytorch.org/models/resnet50-0676ba61.pth", "resnet50-0676ba61.pth")):   # VOneNet: 공식 fallback = ImageNet ResNet-50 V1
        print(name, fetch(url, EV + "/geophys/" + name), os.path.getsize(EV + "/geophys/" + name), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit({"physicsiq": physicsiq, "hf": hf, "vitg": vitg, "cnn": cnn}[sys.argv[1]]())
