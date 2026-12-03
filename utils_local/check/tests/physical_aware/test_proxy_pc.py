"""b21_corr proxy (GT [보조] 기존 metric 과의 상관): proxy 마다 prompt 안 상위·하위 → VideoPhy PC 표."""
import csv
import json

from utils_local.physical_aware import b21_corr as B


def _write(tmp, n_prompt=2, n_seed=10, k=1):
    ranks = tmp / "b20_ranks.csv"
    rows = []
    for p in range(n_prompt):
        vals = [(s, float(s)) for s in range(n_seed)]                        # VJS = seed (클수록 위)
        order = sorted(vals, key=lambda q: (-q[1], q[0]))
        for i, (s, v) in enumerate(order):
            g = "top" if i < k else ("bottom" if i >= n_seed - k else "middle")
            rows.append({"prompt_id": f"p{p:02d}", "seed": s, "video": f"v{p}_s{s}.mp4", "vjs": v, "group": g, "rank": i + 1})
    with open(ranks, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    vp = tmp / "videophy_per_video.csv"
    with open(vp, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video", "caption", "sa", "pc"])
        for r in rows:
            w.writerow([r["video"], "c", 0.5, r["seed"] / 10])                 # PC = seed/10 → VJS 와 같은 순서
    wm = tmp / "scores.jsonl"
    with open(wm, "w") as f:
        for r in rows:
            f.write(json.dumps({"cand_video": r["video"], "surprise": r["seed"] / 10}) + "\n")   # reward = −surprise → PC 와 반대 순서
    return ranks, vp, wm


def test_proxy_table(tmp_path):
    ranks, vp, wm = _write(tmp_path)
    out = tmp_path / "proxy"
    assert B.main(["proxy", "--ranks", str(ranks), "--videophy", str(vp), "--wmreward", str(wm), "--out_dir", str(out), "--n_perm", "50"]) == 0
    r = json.load(open(out / "proxy_pc.json"))["proxies"]
    assert r["full_vjs"]["top_bottom"]["diff"] > 0 and r["wmreward"]["top_bottom"]["diff"] < 0
    assert r["full_vjs"]["rho_within_mean"] > 0.99 and r["wmreward"]["rho_within_mean"] < -0.99
    rows = list(csv.DictReader(open(out / "proxy_pc.csv")))
    assert [x["proxy"] for x in rows] == ["full_vjs", "wmreward"]
    # 다시 돌려도 같은 설정이면 0, 설정이 다르면 덮지 않고 2
    assert B.main(["proxy", "--ranks", str(ranks), "--videophy", str(vp), "--wmreward", str(wm), "--out_dir", str(out), "--n_perm", "50"]) == 0
    assert B.main(["proxy", "--ranks", str(ranks), "--videophy", str(vp), "--wmreward", str(wm), "--out_dir", str(out), "--n_perm", "60"]) == 2


def test_proxy_missing_values_stop(tmp_path):
    ranks, vp, wm = _write(tmp_path)
    lines = open(wm).read().splitlines()[:-1]
    open(wm, "w").write("\n".join(lines) + "\n")
    assert B.main(["proxy", "--ranks", str(ranks), "--videophy", str(vp), "--wmreward", str(wm), "--out_dir", str(tmp_path / "o"), "--n_perm", "10"]) == 3


def test_proxy_ranks_same_k():
    ranks = [{"prompt_id": "a", "seed": s, "video": f"v{s}", "vjs": float(s), "group": "top" if s >= 8 else ("bottom" if s < 2 else "middle")} for s in range(10)]
    pr = B.proxy_ranks(ranks, {f"v{s}": -float(s) for s in range(10)})
    top = sorted(r["seed"] for r in pr if r["group"] == "top"); bot = sorted(r["seed"] for r in pr if r["group"] == "bottom")
    assert top == [0, 1] and bot == [8, 9]


def test_perm_p_dropped_when_values_missing():
    # 평가기 값이 빠지면 보고한 상위−하위 차와 순열 관측값의 선별이 달라질 수 있으므로 순열 p 를 쓰지 않음 (Codex r1)
    ranks = [{"prompt_id": "a", "seed": s, "video": f"v{s}", "vjs": float(s), "group": "top" if s >= 8 else ("bottom" if s < 2 else "middle")} for s in range(10)]
    score = {f"v{s}": s / 10 for s in range(10) if s != 9}
    tb = B.analyse(ranks, score, 20, 0)["top_bottom"]
    assert tb["perm_p"] is None and "perm_note" in tb
    tb2 = B.analyse(ranks, {f"v{s}": s / 10 for s in range(10)}, 20, 0)["top_bottom"]
    assert tb2["perm_p"] is not None


def test_proxy_n_perm_positive(tmp_path):
    import pytest
    ranks, vp, wm = _write(tmp_path)
    with pytest.raises(SystemExit):
        B.main(["proxy", "--ranks", str(ranks), "--videophy", str(vp), "--wmreward", str(wm), "--out_dir", str(tmp_path / "o"), "--n_perm", "0"])


def test_proxy_common_population_and_rate(tmp_path):
    # --require_all 0: 두 proxy 를 같은 영상 집단에서 비교하고 빠진 수를 원래 목록 기준으로 남김; PC ≥ 0.5 비율도 냄 (Codex r2)
    ranks, vp, wm = _write(tmp_path)
    lines = open(wm).read().splitlines()[:-1]
    open(wm, "w").write("\n".join(lines) + "\n")
    out = tmp_path / "o"
    assert B.main(["proxy", "--ranks", str(ranks), "--videophy", str(vp), "--wmreward", str(wm), "--out_dir", str(out), "--n_perm", "10", "--require_all", "0"]) == 0
    r = json.load(open(out / "proxy_pc.json"))["proxies"]
    assert r["full_vjs"]["n_missing"] == 1 and r["wmreward"]["n_missing"] == 1
    assert r["full_vjs"]["n_videos"] == r["wmreward"]["n_videos"] == 19
    assert r["full_vjs"]["top_bottom"]["top_pc_rate"] == 1.0 and r["full_vjs"]["top_bottom"]["bottom_pc_rate"] == 0.0


def test_proxy_keeps_original_k_when_top_missing(tmp_path):
    # 원래 상위 영상의 값이 빠져도 prompt 별 k 는 원래 목록 기준; 남은 영상이 2k 보다 적은 prompt 는 상위·하위를 고르지 않음 (Codex r3)
    ranks = [{"prompt_id": "a", "seed": s, "video": f"v{s}", "vjs": float(s), "group": "top" if s >= 8 else ("bottom" if s < 2 else "middle")} for s in range(10)]
    k_of = B.prompt_k(ranks)
    pr = B.proxy_ranks([r for r in ranks if r["seed"] != 9], {f"v{s}": float(s) for s in range(9)}, k_of)
    assert sorted(r["seed"] for r in pr if r["group"] == "top") == [7, 8]
    short = [r for r in ranks if r["seed"] < 3]
    assert all(r["group"] == "middle" for r in B.proxy_ranks(short, {r["video"]: r["vjs"] for r in short}, k_of))
