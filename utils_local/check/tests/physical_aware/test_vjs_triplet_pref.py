"""VJS triplet 선호 학습 CPU 시험: prompt 고르기 (물리 사건·평가 겹침), triplet DB (chosen = VJS 최고·무작위 판·PC 일치), 표, Flow-GRPO 식·비용, 경로 규칙."""
import csv
import json
import math
import os
import subprocess

import pytest
import torch

from utils_local.common import wd_layout as WL
from utils_local.physical_aware import vjs_grpo as GR
from utils_local.physical_aware import vjs_triplet_pref as TP

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))


def test_pick_sentence_event_vs_noun():
    assert TP.pick_sentence("The video shows a man. The chef is pouring the soup into a white bowl slowly.")[1] == "pour"
    assert TP.pick_sentence("The bread rolls are golden brown and have a shiny crispy crust on top.") is None
    assert TP.pick_sentence("The falls are nestled amidst lush green trees in the valley below.") is None
    assert TP.pick_sentence("The style of the video is a cooking tutorial where someone is stirring soup.") is None   # BAN


def test_select_prompts_excludes_eval_and_fills():
    rows = [(f"v{i}", f"The person is pouring liquid number{i} from a jar into the bowl.", "static") for i in range(10)]
    rows += [(f"c{i}", f"The person is cutting the apple{i} into small thin slices with a knife.", "static") for i in range(10)]
    ex = TP.Excluder(["The person is pouring liquid number0 from a jar into the bowl."], 0.99)
    sel = TP.select_prompts(iter(rows), 8, ex, camera="static")
    assert len(sel) == 8 and len({s["prompt"] for s in sel}) == 8
    assert all("number0 " not in s["prompt"] for s in sel)
    assert [s["id"] for s in sel] == [f"t{i:03d}" for i in range(8)]
    assert sel == TP.select_prompts(iter(rows), 8, ex, camera="static")   # 결정적


def _pool(tmp, vjs, pc):
    """prompt 2 × seed 3 가짜 pool (gen list·latents·emb·VJS·u_mag·VideoPhy)."""
    g = tmp / "gen"; (g / "latents").mkdir(parents=True); (g / "emb").mkdir()
    rows = []
    for p in range(2):
        torch.save(torch.zeros(3, 4), g / "emb" / f"t{p:03d}.pt")
        for s in range(3):
            st = f"v{p}_s{s}"; rows.append({"video": f"{st}.mp4", "prompt_id": f"t{p:03d}", "seed": s, "prompt": f"prompt {p}"})
            torch.save(torch.full((2, 2), float(s)), g / "latents" / f"{st}.pt")
    with open(g / "list.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["video", "prompt_id", "seed", "prompt"]); w.writeheader(); w.writerows(rows)
    v = tmp / "vjs"; v.mkdir()
    with open(v / "scores.jsonl", "w") as f:
        for k, x in vjs.items():
            f.write(json.dumps({"id": f"{k}.mp4", "score": x}) + "\n")
    with open(tmp / "m.jsonl", "w") as f:
        for k in vjs:
            f.write(json.dumps({"id": k, "u_mag": 1.0, "valid_frac": 1.0}) + "\n")
    with open(tmp / "vp.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video", "caption", "sa", "pc"])
        for k, x in pc.items():
            w.writerow([f"{k}.mp4", "c", 0.5, x])
    return g, v


def test_db_chosen_is_max_vjs_and_pc_agree(tmp_path):
    vjs = {"v0_s0": 1.0, "v0_s1": 3.0, "v0_s2": 2.0, "v1_s0": 5.0, "v1_s1": 4.0, "v1_s2": 4.9}
    pc = {"v0_s0": 0.2, "v0_s1": 0.9, "v0_s2": 0.5, "v1_s0": 0.1, "v1_s1": 0.8, "v1_s2": 0.3}
    g, v = _pool(tmp_path, vjs, pc)
    rc = TP.main(["db", "--gen_dir", str(g), "--vjs_dir", str(v), "--metrics", str(tmp_path / "m.jsonl"), "--videophy", str(tmp_path / "vp.csv"),
                  "--results_dir", str(tmp_path / "res"), "--eval_dir", str(tmp_path / "ev"), "--n_perm", "50"])
    assert rc == 0
    tri = [json.loads(l) for l in open(tmp_path / "res" / "triplets.jsonl")]
    assert {(t["chosen"], t["rejected"]) for t in tri} == {("v0_s1", "v0_s0"), ("v1_s0", "v1_s1")}
    s = json.load(open(tmp_path / "ev" / "db_summary.json"))
    assert s["pc_agree_all"]["agree"] == 1 and s["pc_agree_all"]["disagree"] == 1 and s["n_pairs"] == 2 and s["pc_agree_all"]["rate_all"] == 0.5
    rnd = list(csv.DictReader(open(tmp_path / "res" / "triplets_random.csv")))
    for r in rnd:                                       # 무작위 판: 같은 두 영상, 뒤집혔으면 w·l 이 바뀜
        base = next(t for t in tri if t["prompt_id"] == r["prompt_id"])
        assert {r["w_stem"], r["l_stem"]} == {base["chosen"], base["rejected"]}
        assert (r["w_stem"] == base["rejected"]) == (r["flipped"] == "1")


def test_db_needs_pc(tmp_path):
    vjs = {f"v{p}_s{s}": float(s) for p in range(2) for s in range(3)}
    g, v = _pool(tmp_path, vjs, {"v0_s0": 0.1})
    with pytest.raises(SystemExit):
        TP.main(["db", "--gen_dir", str(g), "--vjs_dir", str(v), "--metrics", str(tmp_path / "m.jsonl"), "--videophy", str(tmp_path / "vp.csv"),
                 "--results_dir", str(tmp_path / "res"), "--eval_dir", str(tmp_path / "ev")])


def test_table_paired(tmp_path):
    def vp(name, pcs):
        p = tmp_path / f"{name}.csv"
        with open(p, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["video", "caption", "sa", "pc"])
            for i, x in enumerate(pcs):
                w.writerow([f"x{i}.mp4", "c", 0.6, x])
        return str(p)
    rc = TP.main(["table", "--arm", f"base={vp('b', [0.4, 0.5, 0.6])},,", "--arm", f"dpo_vjs={vp('d', [0.5, 0.6, 0.7])},,", "--ref", "base",
                  "--out_dir", str(tmp_path / "t")])
    assert rc == 0
    r = json.load(open(tmp_path / "t" / "table.json"))
    assert abs(r["vs_ref"]["dpo_vjs"]["videophy_PC_raw"]["mean_diff"] - 0.1) < 1e-9 and r["vs_ref"]["dpo_vjs"]["videophy_PC_raw"]["up"] == 3
    assert abs(r["arms"]["base"]["PC"] - 2 / 3) < 1e-9


def test_grpo_sde_logp_and_loss():
    torch.manual_seed(0)
    x = torch.randn(2, 3, 4); v = torch.randn(2, 3, 4)
    m, sd, st = GR.sde_mean_std(x, v, 0.8, 0.6, 0.95, 0.7)
    dt = -0.2; std_t = 0.7 * math.sqrt(0.8 / 0.2)
    assert torch.allclose(m, x * (1 + std_t ** 2 / 1.6 * dt) + v * (1 + std_t ** 2 * 0.2 / 1.6) * dt)
    assert abs(sd - std_t * math.sqrt(0.2)) < 1e-9 and abs(st - std_t) < 1e-9
    _, _, st1 = GR.sde_mean_std(x, v, 1.0, 0.9, 0.95, 0.7); assert abs(st1 - 0.7 * math.sqrt(1.0 / 0.05)) < 1e-9   # σ=1: 분모만 σ_max
    xn = m + sd * torch.randn_like(m)
    lp = GR.gauss_logp(xn, m, sd)
    ref = torch.distributions.Normal(m, sd).log_prob(xn).mean(dim=(1, 2))
    assert torch.allclose(lp, ref, atol=1e-5)
    adv = GR.advantages([1.0, 2.0, 3.0, 4.0]); assert abs(float(adv.mean())) < 1e-6
    lo, pol, kl, rat = GR.grpo_loss(lp, lp.detach(), adv[:2], m, m, st, 1e-4, 0.004)
    assert abs(rat - 1.0) < 1e-6 and abs(kl) < 1e-12
    s = GR.sigma_schedule(10, 5.0); assert float(s[0]) == 1.0 and float(s[-1]) == 0.0 and bool((s[1:] < s[:-1]).all())
    c = GR.cost(100, 4, 1, 18, 60, 10, 20, 0.6); assert c["iters"] == 100 and abs(c["vjs_s"] - 240) < 1e-9


def test_paths_new_methods():
    d = WL.method_dir("/R", "Wan2.2-TI2V-5B-Diffusers", "vjs_triplet_dpo", {"res": "256x448x17", "steps": "200", "lr": "5e-5", "rank": "16", "batch": "2",
                      "beta": "5000", "db": "openvid100x4_256x448x17_nfe20_jT8s2", "seed": "0"})
    sh = subprocess.run(["bash", "-c", 'source shells/others/_paths.sh; wd_method_dir Wan2.2-TI2V-5B-Diffusers vjs_triplet_dpo seed=0 db=X1 beta=5000 batch=2 '
                         'rank=16 lr=5e-5 steps=200 res=256x448x17'], cwd=ROOT, capture_output=True, text=True, env={**os.environ, "WD_MODE": "online"})
    assert sh.returncode == 0, sh.stderr
    assert sh.stdout.strip().endswith("vjs_triplet_dpo/res=256x448x17/steps=200/lr=5e-5/rank=16/batch=2/beta=5000/db=X1/seed=0")
    if d is not None:
        assert d.endswith("db=openvid100x4_256x448x17_nfe20_jT8s2/seed=0")


# ---------------------------------------------------------------- 실영상 (SSv2)
from utils_local.physical_aware import vjs_triplet_real as RE


def test_real_choose_and_caption():
    assert RE.n_phys("Pretending to put something on a surface") == 0 and RE.n_phys("Pushing something so that it falls off the table") >= 2
    assert RE.caption_of("Pouring [something] into [something]") == "Pouring something into something"
    templates = ["Pushing something so that it falls off the table", "Dropping something onto something", "Holding something", "Showing something to the camera"]
    vids = [{"id": str(i), "label": "x", "template": templates[i % 4].replace("something", "[something]")} for i in range(40)]
    sel = RE.choose(templates, vids, {str(i) for i in range(40)}, 2, 4)
    assert [t for _, t, _ in sel] == templates[:2] and all(len(vs) == 4 for _, _, vs in sel)
    with pytest.raises(SystemExit):
        RE.choose(templates, vids, {str(i) for i in range(40)}, 3, 4)


def test_real_db(tmp_path):
    pool = tmp_path / "pool"; pool.mkdir()
    rows = [{"video": f"../v/{i}.mp4", "prompt_id": f"s{i // 3:03d}", "seed": i % 3, "prompt": f"lab{i}", "template": "T", "caption": "c", "ssv2_id": str(i)} for i in range(6)]
    with open(pool / "list.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (tmp_path / "vjs").mkdir()
    with open(tmp_path / "vjs" / "scores.jsonl", "w") as f:
        for i, x in enumerate([1, 3, 2, 5, 4, 6]):
            f.write(json.dumps({"id": f"{i}.mp4", "score": x}) + "\n")
    with open(tmp_path / "vp.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video", "caption", "sa", "pc"])
        for i, x in enumerate([0.1, 0.9, 0.5, 0.2, 0.3, 0.8]):
            w.writerow([f"{i}.mp4", "c", 0.5, x])
    (tmp_path / "m.jsonl").write_text("")
    assert RE.main(["db", "--pool", str(pool), "--vjs_dir", str(tmp_path / "vjs"), "--metrics", str(tmp_path / "m.jsonl"), "--videophy", str(tmp_path / "vp.csv"),
                    "--results_dir", str(tmp_path / "r"), "--eval_dir", str(tmp_path / "e"), "--expect_pairs", "2", "--n_perm", "20"]) == 0
    tri = [json.loads(l) for l in open(tmp_path / "r" / "triplets.jsonl")]
    assert [(t["pos"], t["neg"]) for t in tri] == [("1", "0"), ("5", "4")]
    s = json.load(open(tmp_path / "e" / "db_summary.json")); assert s["pc_agree_all"]["agree"] == 2 and s["pc_agree_all"]["rate_all"] == 1.0


# ---------------------------------------------------------------- offline 그룹 학습 식
from utils_local.physical_aware import vjs_group_train as GT
import torch.nn.functional as _F


def test_group_loss_reduces_to_dpo_and_bounded():
    err = torch.tensor([0.30, 0.40]); ref = torch.tensor([0.31, 0.39])
    lo, st = GT.group_loss(err, ref, [2.0, 1.0], 5000.0, "adv")
    r = -2500.0 * (err - ref); want = -_F.logsigmoid((r[0] - r[1]) / 2)          # K=2: −logσ((r_w − r_l)/2)
    assert abs(float(lo) - float(want)) < 1e-4
    lp, _ = GT.group_loss(err, ref, [2.0, 1.0], 5000.0, "pl")
    assert abs(float(lp) - float(-_F.logsigmoid(r[0] - r[1]))) < 1e-4          # K=2 PL = Diffusion-DPO
    z = torch.zeros(4); l0, _ = GT.group_loss(z, z, [1, 2, 3, 4], 5000.0, "adv"); assert abs(float(l0) - math.log(2)) < 1e-6
    e = torch.tensor([0.1, 0.5, 0.2, 0.9], requires_grad=True)
    l1, _ = GT.group_loss(e, torch.zeros(4), [4, 3, 2, 1], 5000.0, "adv"); l1.backward()
    assert torch.isfinite(e.grad).all() and float(e.grad.abs().max()) <= 2500.0 * 2 * 5.0 / 4 + 1e-3   # |∂L/∂r_i| ≤ (|A_i| + mean|A|)/K
    l2, _ = GT.group_loss(torch.tensor([1e3, -1e3, 0., 0.]), torch.zeros(4), [1, 2, 3, 4], 5000.0, "pl"); assert torch.isfinite(l2)


# ---------------------------------------------------------------- 2026-11-27 batch·tqdm·resume
from utils_local.physical_aware import vjs_triplet_progress as PG
from utils_local.physical_aware import vjs_triplet_dpo_train as DT
from utils_local.physical_aware import b12_train as B12


def test_trim_log_keeps_saved_steps(tmp_path):
    cols = ["step", "x"]; p = tmp_path / "log.csv"
    p.write_text("step,x\n1,a\n2,b\n3,c\n4,d\n5,partial")          # 5 = 잘린 줄, 4 = resume.pt (step 3) 뒤 행
    rows = PG.trim_log(str(p), cols, 3)
    assert rows == [["1", "a"], ["2", "b"], ["3", "c"]] and p.read_text().splitlines()[0] == "step,x"
    rows = PG.trim_log(str(p), cols, 4, last_row=[4, "d2"])        # resume.pt 의 행을 되살림
    assert rows[-1] == ["4", "d2"]
    assert PG.eta(0, 0, 0, 10) == "ETA ?"


def test_dpo_trainer_conf_same_as_b12():
    args = ["--ckpt", "/x", "--data", "/d", "--out", "/o", "--steps", "7", "--batch_size", "2", "--lr", "5e-5", "--rank", "16", "--seed", "0", "--dpo_beta", "5000"]
    a1 = B12.parser().parse_args(args); a2 = DT.parser().parse_args(args + ["--save_every", "3"])
    from utils_local.lora_train import losses as L
    man = {"pairs": []}
    import unittest.mock as um
    with um.patch.object(B12, "pair_files_sha", lambda d, p: []):
        c1 = B12.make_conf(a1, L.get("vjs_dpo")(a1), man, 5.0, {"fp": "f"}); c2 = B12.make_conf(a2, L.get("vjs_dpo")(a2), man, 5.0, {"fp": "f"})
    assert c1 == c2 and "save_every" not in json.dumps(c2)                 # save_every 는 conf 밖 → resume.pt·LoRA 호환


def test_group_micro_batch_same_loss():
    from utils_local.physical_aware import vjs_group_train as G2
    a = G2.parser().parse_args(["--ckpt", "x", "--data", "d", "--out", "o", "--micro_batch", "4", "--save_every", "2"])
    assert a.micro_batch == 4 and a.save_every == 2
    err = torch.tensor([0.30, 0.40, 0.35, 0.33]); ref = torch.tensor([0.31, 0.39, 0.36, 0.30])
    l1, _ = G2.group_loss(err, ref, [1, 2, 3, 4], 5000.0); l2, _ = G2.group_loss(torch.cat([err[:2], err[2:]]), ref, [1, 2, 3, 4], 5000.0)
    assert float(l1) == float(l2)
