"""[phyco] S0 judge CPU 시험: 전처리 = HF, aug, batch 결정성, judge_data, 지표."""
import csv
import json
import os

import numpy as np
import pytest
import torch

from utils_local.phyco import judge_data as JD
from utils_local.phyco import judge_eval as JE
from utils_local.phyco import judge_train as JT
from utils_local.phyco import qwen_judge as QJ

CK = "ckpt/original_ckpt/ours/Qwen2.5-VL-3B-Instruct"


@pytest.fixture(autouse=True)
def _allow_tmp_out(tmp_path, monkeypatch):
    monkeypatch.setenv("PHYCO_EXTRA_OUT", str(tmp_path))


def test_check_out_rejects_outside(tmp_path, monkeypatch):
    monkeypatch.setenv("PHYCO_EXTRA_OUT", "")
    with pytest.raises(SystemExit):
        QJ.check_out(str(tmp_path / "x"))
    QJ.check_out("workdir/_analysis/x")


@pytest.mark.skipif(not os.path.isfile(os.path.join(CK, "preprocessor_config.json")), reason="Qwen ckpt 없음")
def test_patches_match_hf():
    from transformers import AutoProcessor
    pr = AutoProcessor.from_pretrained(CK, local_files_only=True)
    torch.manual_seed(0)
    u8 = (torch.rand(2, 7, 3, 56, 84) * 255).round()            # 홀수 T → 마지막 frame 반복
    pix, grid = QJ.to_patches(u8 / 255.0, 56, 84)
    out = pr(text=[QJ.chat_text(pr, "q")] * 2, videos=[u8[0], u8[1]], videos_kwargs=dict(do_resize=False), return_tensors="pt", padding=True)
    assert torch.equal(out["video_grid_thw"], grid)
    assert (out["pixel_values_videos"] - pix).abs().max() < 1e-5


def test_patches_grad():
    fr = torch.rand(1, 4, 3, 30, 40, requires_grad=True)
    pix, _ = QJ.to_patches(fr, 28, 56)
    pix.sum().backward()
    assert fr.grad is not None and torch.isfinite(fr.grad).all()


def test_aug():
    fr = torch.arange(16).float().view(16, 1, 1, 1).expand(16, 3, 2, 2)
    assert torch.equal(JT.apply_aug(fr, "reverse", "a")[:, 0, 0, 0], torch.arange(15, -1, -1).float())
    fz = JT.apply_aug(fr, "freeze", "a")[:, 0, 0, 0]
    assert fz.shape[0] == 16 and (fz[5:] == 5).all() and torch.equal(fz[:6], torch.arange(6).float())
    s1 = JT.apply_aug(fr, "shuffle", "a")[:, 0, 0, 0]; s2 = JT.apply_aug(fr, "shuffle", "a")[:, 0, 0, 0]
    assert torch.equal(s1, s2) and not torch.equal(s1, torch.arange(16).float()) and sorted(s1.tolist()) == list(range(16))


def test_global_batch_deterministic_and_balanced():
    items = [dict(id=str(i), label=i % 3 == 0) for i in range(30)]
    for x in items:
        x["label"] = int(x["label"])
    b1 = JT.global_batch(items, 5, 8, 0, 1); b2 = JT.global_batch(items, 5, 8, 0, 1)
    assert [x["id"] for x in b1] == [x["id"] for x in b2]
    assert sum(x["label"] for x in b1) == 4
    # rank 분할의 합집합 = global batch (N 무관)
    for ws in (1, 2, 4):
        got = sorted(x["id"] for rk in range(ws) for j, x in enumerate(b1) if j % ws == rk)
        assert got == sorted(x["id"] for x in b1)


def test_judge_data_vp2(tmp_path):
    root = tmp_path / "phyco"; vd = root / "videophy2_train" / "videos" / "x"; vd.mkdir(parents=True)
    rows = []
    for i, pc in enumerate([5, 3, 1, 4]):
        (vd / f"v{i}.mp4").write_bytes(b"x")
        rows.append(dict(caption=f"cap{i}", video_url=f"https://s3/x/v{i}.mp4", sa=3, pc=pc, joint=0,
                         physics_rules_followed="['r ok']", physics_rules_unfollowed="['r bad']", physics_rules_cannot_be_determined="[]",
                         human_violated_rules="[]", action="a", is_hard=0, category="c", metadata_rules="{}", upsampled_caption="u"))
    with open(root / "videophy2_train" / "videophy2_training.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    out = tmp_path / "out"
    with pytest.raises(SystemExit):                                    # 요청한 source 가 비면 멈춤
        JD.main(["--data_root", str(root), "--out", str(tmp_path / "o2"), "--sources", "vp2,phyco", "--eval_frac", "0.5"])
    assert JD.main(["--data_root", str(root), "--out", str(out), "--sources", "vp2", "--eval_frac", "0.5"]) == 0
    items = [json.loads(l) for l in open(out / "items.jsonl")]
    pcs = [x for x in items if x["kind"] == "pc"]
    assert {(x["pc"], x["label"]) for x in pcs} <= {(5, 1), (1, 0), (4, 1)}
    assert sum(x["kind"] == "rule" for x in items) == 8
    grp = {}
    for x in items:
        grp.setdefault(x["group"], set()).add(x["split"])
    assert all(len(v) == 1 for v in grp.values())
    assert JD.main(["--data_root", str(root), "--out", str(out), "--sources", "vp2", "--eval_frac", "0.5"]) == 0   # 같은 conf → 그대로


def test_metrics():
    rows = [dict(source="s", kind="pc", label=i % 2, r=(1.0 if i % 2 else -1.0) + 0.01 * i, group=str(i), pc=None) for i in range(20)]
    m = JE.metrics(rows, 50, 0)["s/pc"]
    assert m["acc"] == 1.0 and m["auc"] == 1.0 and m["n"] == 20


def _mp4(path, moving, T=24):
    from utils_local.jepa_reward.wan import write_mp4
    fr = np.zeros((T, 64, 112, 3), np.float32)
    for t in range(T):
        x = (4 * t) % 100 if moving else 10
        fr[t, 20:40, x:x + 12] = 1.0
    write_mp4(str(path), fr, 24)


def test_aug_ok_and_phyco_props(tmp_path):
    assert JD.aug_ok("reverse", [0.0] * 15, 0.004) is False
    assert JD.aug_ok("freeze", [0.05] * 5 + [0.0] * 10, 0.004) is False          # 원래 멈춘 장면 → freeze 음성 아님
    assert JD.aug_ok("shuffle", [0.05] * 15, 0.004) is True
    root = tmp_path / "phyco"; sdir = root / "phyco_kubric" / "ball_drop_v2"; (sdir / "extracted" / "d").mkdir(parents=True)
    (sdir / "props_of_interest.json").write_text('["bounciness"]')
    for i in range(30):
        d = sdir / "extracted" / "d" / f"s{i:02d}"; d.mkdir()
        _mp4(d / "rgba.mp4", moving=i % 5 != 0)
        (d / "metadata.json").write_text(json.dumps({"ball_restitution": [0.1, 0.5, 0.9][i % 3], "object_data": {}}))
    out = tmp_path / "out"
    assert JD.main(["--data_root", str(root), "--out", str(out), "--sources", "phyco", "--eval_frac", "0.3"]) == 0
    items = [json.loads(l) for l in open(out / "items.jsonl")]
    neg = [x for x in items if x["kind"] == "pc" and x["label"] == 0]
    assert neg and all(not x["video"].split("/")[-2].endswith(("00", "05", "10", "15", "20", "25")) for x in neg)   # 정지 영상은 aug 음성 없음
    props = [x for x in items if x["kind"] == "prop"]
    # 값 0.5 (가운데) 는 질문 없음, 0.1 → low 질문 Yes, 0.9 → high 질문 Yes (train·eval 같은 경계)
    vals = set()
    for x in props:
        i = int(x["video"].split("/")[-2][1:]); v = [0.1, 0.5, 0.9][i % 3]; vals.add(v)
        assert v != 0.5
        assert x["label"] == int((v > 0.5) == x["id"].endswith("_h"))
    assert vals == {0.1, 0.9}                                              # 낮은·높은 쪽 둘 다 있음
    assert {x["split"] for x in props} == {"train", "eval"}
    assert os.path.isfile(out / "motion.jsonl")


def test_truncate_partial(tmp_path):
    p = tmp_path / "s.jsonl"; p.write_bytes(b'{"a":1}\n{"b":')
    JD._truncate_partial(str(p))
    assert p.read_bytes() == b'{"a":1}\n'


def test_prep_phyco_name_and_sft_clips(tmp_path):
    import tarfile
    from utils_local.phyco import prep_data as PD
    from utils_local.phyco import sft_clips as SC
    assert PD.phyco_name("ball_drop_v2", "2025-09-04/ab12/rgba.mp4") == "2025-09-04/ab12/ball_drop_v2__2025-09-04__ab12.mp4"
    assert PD.phyco_name("x", "d/i/metadata.json") == "d/i/metadata.json"
    root = tmp_path / "phyco"; sdir = root / "phyco_kubric" / "ball_drop_v2"; src = tmp_path / "src" / "2025-09-04"
    sdir.mkdir(parents=True)
    (sdir / "props_of_interest.json").write_text('["bounciness"]'); (sdir / "common_caption_cosmos.txt").write_text("A ball falls.")
    for i in range(30):
        d = src / f"s{i:02d}"; d.mkdir(parents=True)
        _mp4(d / "rgba.mp4", moving=True); (d / "depth.mp4").write_bytes(b"x")
        (d / "metadata.json").write_text(json.dumps({"ball_restitution": [0.1, 0.5, 0.9][i % 3], "object_data": {}}))
    with tarfile.open(sdir / "2025-09-04.tar.gz", "w:gz") as tf:
        tf.add(src, arcname="2025-09-04")
    assert PD.main(["--root", str(root), "--what", "phyco"]) == 0
    assert not list(sdir.glob("extracted/*/*/depth.mp4")) and len(list(sdir.glob("extracted/*/*/*.mp4"))) == 30
    assert PD.main(["--root", str(root), "--what", "phyco"]) == 0                     # 두 번째 = 건너뜀
    out = tmp_path / "clips.csv"
    with pytest.raises(SystemExit):                                                 # wisa 없음 → 멈춤
        SC.main(["--root", str(root), "--out", str(out), "--sources", "phyco,wisa"])
    assert SC.main(["--root", str(root), "--out", str(out), "--sources", "phyco", "--eval_frac", "0.3"]) == 0
    rows = list(csv.DictReader(open(out)))
    assert rows and all("eval" != JD.split_of(r["group"], 0.3) for r in rows)
    assert any("very bouncy" in r["caption"] for r in rows) and any("barely elastic" in r["caption"] for r in rows)
    assert not any(("bouncy" in r["caption"] or "barely" in r["caption"]) and int(r["path"].split("__")[-1][1:3]) % 3 == 1 for r in rows)


def test_arm_eval_table(tmp_path, monkeypatch):
    from utils_local.phyco import arm_eval as AE
    vids = [f"v{i}_s0.mp4" for i in range(6)]
    def w(p, rows):
        with open(p, "w", newline="") as f:
            ww = csv.writer(f); ww.writerow(["video", "caption", "sa", "pc"]); ww.writerows(rows)
    w(tmp_path / "b1.csv", [[v, "c", 0.6, 0.4] for v in vids]); w(tmp_path / "b2.csv", [[v, "c", 4, 3] for v in vids])
    w(tmp_path / "s1.csv", [[v, "c", 0.6, 0.6] for v in vids]); w(tmp_path / "s2.csv", [[v, "c", 4, 4] for v in vids])
    (tmp_path / "cap.csv").write_text("video,caption\n" + "".join(f"{v},c\n" for v in vids))
    out = tmp_path / "t"
    assert AE.main(["table", "--arm", f"base={tmp_path}/b1.csv,{tmp_path}/b2.csv", "--arm", f"sft={tmp_path}/s1.csv,{tmp_path}/s2.csv",
                    "--expect", str(tmp_path / "cap.csv"), "--out_dir", str(out), "--n_boot", "100"]) == 0
    r = json.load(open(out / "table.json"))["arms"]["sft"]
    assert r["vp_pc_diff"] == 1.0 and r["vp2_pc_diff"] == 1.0 and r["vp2_pc_p"] < 0.05
    w(tmp_path / "s2.csv", [[v, "c", 4, 4] for v in vids[:-1]])                   # 영상 하나 빠짐 → 멈춤
    with pytest.raises(SystemExit):
        AE.main(["table", "--arm", f"base={tmp_path}/b1.csv,{tmp_path}/b2.csv", "--arm", f"sft={tmp_path}/s1.csv,{tmp_path}/s2.csv",
                 "--expect", str(tmp_path / "cap.csv"), "--out_dir", str(out)])
