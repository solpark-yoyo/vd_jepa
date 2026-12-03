"""workdir 옛 구조 → 새 구조 (owner 2026-11-18) 옮기기. 규칙은 utils_local/common/wd_layout.py · shells/others/_paths.sh 머리말.

  python -m utils_local.check.migrate_workdir_261118 [--run]      (shell: shells/others/check/migrate_workdir_261118.sh, 기본 DRY_RUN=1)
  - 기본 (dry): 옮길 목록 (src → dst, 파일 수·크기, 상태) 을 research_log/physical_aware/migrate_workdir_261118_plan.tsv 에 쓰고 요약을 출력.
    경로 다시 쓰기 (지문·condition·cond 파일 안의 옛 절대·상대 경로) 가 될 파일 수도 plan 에 'rewrite' 줄로.
  - --run: 같은 filesystem 안 rename 만 (복사·삭제 없음; 예외 = 'copy' 줄은 tmp → rename 복사). dst 에 같은 이름 파일이 있으면 덮지 않고
    건너뜀 (conflict 로 기록). 옮긴 것마다 research_log/physical_aware/migrate_workdir_261118_done.tsv 에 한 줄. 끝나면 옮긴 dst 안의 text 파일
    (.json .jsonl .csv .txt .tsv .md) 의 옛 경로를 새 경로로 바꿈 (tmp → rename, 바꾼 파일·개수 기록). 여러 번 돌려도 안전: 이미 옮긴 src 는 없고
    dst 가 있으면 'already' (아무것도 안 함), 바꿀 옛 경로가 없으면 다시 쓰지 않음.
  - run_B<N>.sh 가 돌고 있으면 --run 을 거부 (돌고 있는 실험이 옛 자리에 쓰는 중).
  - HOLD: CogVideoX 학습 data 캐시 (latents·repa_teacher·rw) 는 ckpt/lora_ckpt 의 LoRA .json·resume.pt 가 옛 절대 경로를 입력 식별자로
    적어 둬서 (train.py idents data.path), 옮기면 같은 LoRA 를 이어 쓰지 못함 → 기본은 옮기지 않음 (plan 상태 hold). MOVE_CKPT_REF=1 이면 옮기고
    ckpt 의 그 .json (text) 도 같은 방식으로 다시 씀 (resume.pt 는 못 고침 → 끝나지 않은 학습은 처음부터).
"""
import argparse
import csv
import datetime
import filecmp
import json
import os
import re
import shutil
import subprocess
import sys

from utils_local.common import wd_layout as L

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TXT_EXT = (".json", ".jsonl", ".csv", ".txt", ".tsv", ".md")
WAN, COG = "Wan2.2-TI2V-5B-Diffusers", "CogVideoX-5b"
B9C8 = "gen256x448x17_nfe20_eval8x2_train256x448x17_clips8_steps40_seed0_h2fa6ab7c"


class Plan:
    def __init__(self, root):
        self.root = root; self.w = os.path.join(root, "workdir"); self.ops = []; self.notes = []

    def rel(self, p):
        return os.path.relpath(p, self.root)

    def add(self, group, kind, src, dst, note="", hold=False):
        """kind: dir (폴더 통째 rename, dst 가 있으면 파일 단위로 합침) · file · copy (src 는 그대로, dst 에 복사) · lineedit (dst 파일의 줄 바꿈: src = 'old\\tnew')"""
        self.ops.append({"group": group, "kind": kind, "src": src, "dst": dst, "note": note, "hold": hold})


def W(plan, *p):
    return os.path.join(plan.w, *p)


def ls(d):
    return sorted(os.listdir(d)) if os.path.isdir(d) else []


def kv_from_lora_dir(lora_dir):
    """…/<hp>/seed=S → (kv, code hash)."""
    seed = os.path.basename(lora_dir.rstrip("/")).split("=", 1)[1]
    kv, h = L.parse_lora_hp(os.path.basename(os.path.dirname(lora_dir.rstrip("/"))))
    kv["seed"] = seed
    return kv, h


def read_settings(p):
    d = {}
    if os.path.isfile(p):
        for ln in open(p):
            if "=" in ln:
                k, v = ln.rstrip("\n").split("=", 1); d.setdefault(k, v)
    return d


# ---- arm 폴더 나누기 (eval/<arm>, record/<arm>, results/<arm>) ----
def split_eval(plan, group, src, mdir, s):
    for f in ls(src):
        p = os.path.join(src, f)
        if f.startswith("videophy2"):
            dst = os.path.join(L.eval_dir(mdir, "videophy2", s), f)
        elif f.startswith("videophy"):
            dst = os.path.join(L.eval_dir(mdir, "videophy", s), f)
        elif f.startswith("loss_curve") or f == "loss_check.json":
            dst = os.path.join(L.train_eval_dir(mdir), f)
        elif f.startswith("pgml_") or f in ("metrics.jsonl", "condition.json"):
            dst = os.path.join(L.eval_dir(mdir, "pgml_metrics", s), f)
        elif f.startswith("seed") and os.path.isdir(p):           # B16: eval/<arm>/<hp>/seed0/loss_curve_*
            split_eval(plan, group, p, mdir, s); continue
        else:
            dst = os.path.join(L.eval_dir(mdir, "misc", s), f)
        plan.add(group, "dir" if os.path.isdir(p) else "file", p, dst)


TRAIN_FILES = ("train_log.csv", "conf.json", "train_settings.txt", "loss_curve.json", "loss_curve.png", "resume_note.txt")


def split_record(plan, group, src, mdir, s, flat_gen=False, train_sub=None):
    tr = train_sub or L.train_record_dir(mdir)
    for f in ls(src):
        p = os.path.join(src, f)
        if f in TRAIN_FILES:
            plan.add(group, "file", p, os.path.join(tr, f))
        elif f == "train" and os.path.isdir(p):                    # B16: seed0/train/* → record/train/
            for g in ls(p):
                plan.add(group, "dir" if os.path.isdir(os.path.join(p, g)) else "file", os.path.join(p, g), os.path.join(tr, g))
        elif f == "gen" and flat_gen and os.path.isdir(p):         # CogVideoX (vrepa_gen): gen/* → record/<S>/
            for g in ls(p):
                plan.add(group, "dir" if os.path.isdir(os.path.join(p, g)) else "file", os.path.join(p, g), os.path.join(L.record_dir(mdir, s), g))
        elif f.startswith("seed") and os.path.isdir(p):            # B16: record/<arm>/<hp>/seed0/
            split_record(plan, group, p, mdir, s, flat_gen, train_sub)
        else:
            plan.add(group, "dir" if os.path.isdir(p) else "file", p, os.path.join(L.record_dir(mdir, s), f))


def move_results(plan, group, src, mdir, s):
    if not os.path.isdir(src):
        return
    subs = [f for f in ls(src) if os.path.isdir(os.path.join(src, f))]
    if subs and all(f.startswith("seed") for f in subs):            # B16: results/<arm>/<hp>/seed0/*.mp4
        for f in subs:
            move_results(plan, group, os.path.join(src, f), mdir, s)
        return
    plan.add(group, "dir", src, L.results_dir(mdir, s))


def arm(plan, group, base, arm_name, mdir, s, flat_gen=False, train_sub=None, eval_sub=None):
    """옛 <base>/{results,eval,record}/<arm_name> → mdir 의 자리."""
    move_results(plan, group, os.path.join(base, "results", arm_name), mdir, s)
    e = os.path.join(base, "eval", arm_name)
    if os.path.isdir(e):
        split_eval(plan, group, e, mdir, s)
    r = os.path.join(base, "record", arm_name)
    if os.path.isdir(r):
        split_record(plan, group, r, mdir, s, flat_gen, train_sub)


def table_files(plan, group, srcdir, names_pred, tdir):
    for f in ls(srcdir):
        if names_pred(f):
            p = os.path.join(srcdir, f)
            plan.add(group, "dir" if os.path.isdir(p) else "file", p, os.path.join(tdir, f))


# ---- 실험별 규칙 ----
B2C_LORA = {   # shells/online/exp_main/phy_aware/vjs/baselines/lora_arms_on_videophy_vp10.sh 의 LO 표 (record 에 train_settings 가 없어 여기 적음)
    "base": "ours/Wan2.2-TI2V-5B-Diffusers/base/B9/r16_lr1e-4_bs1_steps40_clips8_256x448x17_tb4265a5c/seed=0",
    "videorepa": "baselines/videorepa/Wan2.2-TI2V-5B-Diffusers/B9/r16_lr1e-4_bs1_steps40_clips8_256x448x17_VideoMAEv2_L13_ds1_c0.5_m0.1_tb241f4e9/seed=0",
    "aprx_vjs_loss": "ours/Wan2.2-TI2V-5B-Diffusers/aprx_vjs_loss/B9/r16_lr1e-4_bs1_steps40_clips8_256x448x17_lamgradnorm0.1_k3_jT8s2_t55719562/seed=0",
    "vjs_rw": "ours/Wan2.2-TI2V-5B-Diffusers/vjs_rw/B9/r16_lr1e-4_bs1_steps40_clips8_256x448x17_b1.0_s1_gall_jT8s2_t2700dce1/seed=0",
    "vjs_rw_contrastive": "ours/Wan2.2-TI2V-5B-Diffusers/vjs_rw_contrastive/B9/r16_lr1e-4_bs1_steps40_clips8_256x448x17_b1.0_s1_gall_jT8s2_taf6874bb/seed=0",
}
B9_OLD_R1 = {  # eval2x1 (첫 B9, 지문 없는 판): research_log/physical_aware/B9_lora_moved_old_r1.txt 로 seed=0_old_r1 에 옮겨 둔 LoRA
    "base": "ours/Wan2.2-TI2V-5B-Diffusers/base/B9/r16_lr1e-4_bs1_steps3_clips2_256x448x17/seed=0_old_r1",
    "videorepa": "baselines/videorepa/Wan2.2-TI2V-5B-Diffusers/B9/r16_lr1e-4_bs1_steps3_clips2_256x448x17_VideoMAEv2_L13_ds1_c0.5_m0.1/seed=0_old_r1",
    "aprx_vjs_loss": "ours/Wan2.2-TI2V-5B-Diffusers/aprx_vjs_loss/B9/r16_lr1e-4_bs1_steps3_clips2_256x448x17_lamgradnorm0.1_k3_jT8s2/seed=0_old_r1",
}


def wan_mdir(plan, code, lora_rel=None):
    m = L.method_of(code)
    if m in L.NO_TRAIN:
        return L.method_dir(plan.root, WAN, m, {})
    kv, _ = kv_from_lora_dir(lora_rel)
    return L.method_dir(plan.root, WAN, m, kv)


def plan_b9(plan):
    b9 = W(plan, "online", "physical_aware", "B9")
    g = "B9"
    # (cond, setting, tag, lora 표 | None = record/<arm>/train_settings.txt)
    conds = [("gen256x448x17_nfe20_eval2x1_train256x448x17_clips2_steps3_seed0", "vpfirst2_seed1000_256x448x17", "clips2_steps3_seed0_old_r1", B9_OLD_R1),
             ("gen256x448x17_nfe20_eval8x1_train256x448x17_clips2_steps3_seed0_h09ccf84a", "vpfirst8_seed1000_256x448x17", "clips2_steps3_seed0", None),
             (B9C8, "vpfirst8_seed1000x2_256x448x17", "clips8_steps40_seed0", None),
             ("gen256x448x17_nfe20_evalallx1_train256x448x17_clips20_steps400_seed0_h5634b56d", "vp344_seed42_256x448x17", "clips20_steps400_seed0", None),
             ("gen256x448x17_nfe20_evalallx1_train256x448x17_clips32_steps400_seed0_hdda26883", "vp344_seed42_256x448x17", "clips32_steps400_seed0", None)]
    rw_clips = {"h09ccf84a": "2", "h2fa6ab7c": "8", "h5634b56d": "20", "hdda26883": "32"}
    for cond, s, tag, table in conds:
        c = os.path.join(b9, cond)
        if not os.path.isdir(c):
            continue
        td = L.table_dir(plan.root, WAN, "videophy", s, "B9", tag)
        table_files(plan, g, os.path.join(c, "eval"), lambda f: f.startswith("B9_"), td)
        table_files(plan, g, os.path.join(c, "record"), lambda f: f in ("cond.txt", "stage_times.csv"), os.path.join(td, "record"))
        if os.path.isdir(os.path.join(c, "eval_vs_videorepa")):
            plan.add("B13", "dir", os.path.join(c, "eval_vs_videorepa"), L.table_dir(plan.root, WAN, "videophy", s, "B13", tag))
        rw = os.path.join(c, "record", "rw")
        if os.path.isdir(rw):
            n = rw_clips[cond.rsplit("_", 1)[1]]
            plan.add(g, "dir", rw, L.data_dir(plan.root, WAN, "rw", f"res=256x448x17_clips={n}_jT=8_js=2"),
                     note="B9 rw (학습 clip 정확 VJS, window start T8 s2)")
        arms = sorted(set(ls(os.path.join(c, "eval")) + ls(os.path.join(c, "record")) + ls(os.path.join(c, "results"))) - {"rw", "cond.txt", "stage_times.csv"})
        for a in arms:
            if a.startswith("B9_") or not (os.path.isdir(os.path.join(c, "eval", a)) or os.path.isdir(os.path.join(c, "record", a))
                                            or os.path.isdir(os.path.join(c, "results", a))):
                continue
            if a == "wmreward_bon":
                md = L.method_dir(plan.root, WAN, "wmreward", {"ncand": read_settings(os.path.join(c, "record", a, "b13_cond.txt")).get("n_cand", "4")})
                arm(plan, "B13", c, a, md, s)
                plan.add("B13", "lineedit", f"cond={cond}\tsetting={s}", os.path.join(L.record_dir(md, s), "b13_cond.txt"),
                         note="B13 cond 줄: 옛 B9 cond 이름 → 새 setting")
                continue
            if a == "baseline":
                lr = None
            elif table is not None:
                lr = table[a]
            else:
                st = read_settings(os.path.join(c, "record", a, "train_settings.txt")).get("lora_dir")
                if not st:
                    plan.notes.append(f"B9 {cond}/{a}: train_settings.txt 의 lora_dir 없음 → 옮기지 않음"); continue
                lr = st.split("/lora_ckpt/", 1)[1]
            arm(plan, g, c, a, wan_mdir(plan, a, lr), s)
    rd = L.run_dir(plan.root, WAN, "B9")
    for f in ls(os.path.join(b9, "eval")):
        plan.add(g, "file", os.path.join(b9, "eval", f), os.path.join(rd, "eval", f))
    if os.path.isdir(os.path.join(b9, "record", "log")):
        plan.add(g, "dir", os.path.join(b9, "record", "log"), os.path.join(rd, "record", "log"))


def plan_b2c(plan):
    c = W(plan, "online", "physical_aware", "B2c_vp10"); g = "B2c"; s = "vp10_seed42_256x448x17"
    if not os.path.isdir(c):
        return
    td = L.table_dir(plan.root, WAN, "videophy", s, "B2c")
    table_files(plan, g, os.path.join(c, "eval"), lambda f: os.path.isfile(os.path.join(c, "eval", f)), td)
    table_files(plan, g, os.path.join(c, "record"), lambda f: os.path.isfile(os.path.join(c, "record", f)), os.path.join(td, "record"))
    for a in ls(os.path.join(c, "record")):
        if os.path.isdir(os.path.join(c, "record", a)):
            arm(plan, g, c, a, wan_mdir(plan, a, B2C_LORA.get(a)), s)


def plan_b14(plan):
    c = W(plan, "online", "physical_aware", "B14"); g = "B14"; s = "vp10_seed42_256x448x17"
    if not os.path.isdir(c):
        return
    td = L.table_dir(plan.root, WAN, "videophy", s, "B14", "main"); rd = L.run_dir(plan.root, WAN, "B14")
    table_files(plan, g, os.path.join(c, "eval"), lambda f: f.startswith("B14_"), td)
    table_files(plan, g, os.path.join(c, "eval"), lambda f: f == "B14.json", os.path.join(rd, "eval"))
    table_files(plan, g, os.path.join(c, "record"), lambda f: f in ("cond.txt", "stage_times.csv"), os.path.join(td, "record"))
    if os.path.isdir(os.path.join(c, "record", "log")):
        plan.add(g, "dir", os.path.join(c, "record", "log"), os.path.join(rd, "record", "log"))
    # arm 폴더 <code>_t<hash>: 같은 설정 (key 경로) 의 code 판이 여럿 → 결과가 있는 판 (없으면 가장 최근) 이 본 자리, 나머지는 record/superseded/<옛 이름>/
    groups = {}
    for ad in ls(os.path.join(c, "record")):
        p = os.path.join(c, "record", ad)
        if not os.path.isdir(p) or ad == "log":
            continue
        ts = os.path.join(p, "train_settings.txt")
        lr = read_settings(ts).get("lora_dir")
        if not lr:
            if not any(os.scandir(p)):
                plan.notes.append(f"B14 record/{ad}: 빈 폴더 → 그대로 둠"); continue
            plan.notes.append(f"B14 record/{ad}: lora_dir 없음 → 옮기지 않음"); continue
        code = re.sub(r"_t[0-9a-f]{8}$", "", ad)
        md = wan_mdir(plan, code, lr.split("/lora_ckpt/", 1)[1])
        groups.setdefault(md, []).append(ad)
    for md, ads in groups.items():
        def key(ad):
            return (os.path.isdir(os.path.join(c, "results", ad)), os.path.getmtime(os.path.join(c, "record", ad, "train_settings.txt")))
        ads.sort(key=key, reverse=True)
        arm(plan, g, c, ads[0], md, s)
        for old in ads[1:]:
            sup_r = os.path.join(md, "record", "superseded", old); sup_e = os.path.join(md, "eval", "train", "superseded", old)
            if os.path.isdir(os.path.join(c, "results", old)) or os.path.isdir(os.path.join(c, "record", old, "gen")):
                plan.notes.append(f"B14 {old}: 결과가 있는 옛 code 판 → superseded 로 (확인 필요)")
            plan.add(g, "dir", os.path.join(c, "record", old), sup_r, note=f"옛 code 판 (본 자리 = {ads[0]})")
            if os.path.isdir(os.path.join(c, "eval", old)):
                plan.add(g, "dir", os.path.join(c, "eval", old), sup_e, note=f"옛 code 판 (본 자리 = {ads[0]})")
            if os.path.isdir(os.path.join(c, "results", old)):
                plan.add(g, "dir", os.path.join(c, "results", old), os.path.join(md, "results", "superseded", old))


def plan_b13(plan):
    c = W(plan, "online", "physical_aware", "B13"); rd = L.run_dir(plan.root, WAN, "B13")
    for sub in ("eval", "record"):
        for f in ls(os.path.join(c, sub)):
            p = os.path.join(c, sub, f)
            plan.add("B13", "dir" if os.path.isdir(p) else "file", p, os.path.join(rd, sub, f))


def plan_b18(plan):
    base = W(plan, "main_results", WAN, "physical_aware", "videophy"); g = "B18"; rd = L.run_dir(plan.root, WAN, "B18")
    for s in ls(base):
        c = os.path.join(base, s)
        for f in ls(os.path.join(c, "eval")):
            p = os.path.join(c, "eval", f)
            if f.startswith("B18_") and os.path.isdir(p):
                plan.add(g, "dir", p, L.table_dir(plan.root, WAN, "videophy", s, "B18", f[len("B18_"):]))
            elif f == "B18.json":
                plan.add(g, "file", p, os.path.join(rd, "eval", f))
        rec = os.path.join(c, "record")
        for tag in ls(os.path.join(rec, "probe")):
            plan.add(g, "dir", os.path.join(rec, "probe", tag), os.path.join(L.table_dir(plan.root, WAN, "b17_probe", s, "B18", tag), "record"))
        if os.path.isdir(os.path.join(rec, "split")):
            plan.add(g, "dir", os.path.join(rec, "split"), os.path.join(rd, "record", "split_legacy"), note="새 shell 은 arm 폴더 record/split 에 다시 만듦")
        for f in ("B18_cond.txt", "B18_stage_times.csv"):
            if os.path.isfile(os.path.join(rec, f)):
                plan.add(g, "file", os.path.join(rec, f), os.path.join(rd, "record", f))
        if os.path.isdir(os.path.join(rec, "log")):
            plan.add(g, "dir", os.path.join(rec, "log"), os.path.join(rd, "record", "log"))
        for code in ls(rec):
            if code in ("probe", "split", "log") or not os.path.isdir(os.path.join(rec, code)):
                continue
            for hp in ls(os.path.join(rec, code)):
                kv, _ = L.parse_lora_hp(hp)
                kv["seed"] = read_settings(os.path.join(rec, code, hp, "train_settings.txt")).get("seed", "0")
                md = L.method_dir(plan.root, WAN, code, kv)
                arm(plan, g, c, os.path.join(code, hp), md, s)
                if os.path.isfile(os.path.join(rec, "B18_cond.txt")):
                    plan.add(g, "copy", os.path.join(rec, "B18_cond.txt"), os.path.join(L.record_dir(md, s), "gen_cond.txt"),
                             note="B18 평가 조건 = arm 별 gen_cond.txt")
                sp = [d for d in ls(os.path.join(rec, "split")) if d.endswith(f"_q{kv['neg']}ceil")]
                name = "split_temporal.csv" if code == "vjs_infonce_temporal" else "split_vjs.csv"
                if len(sp) == 1 and os.path.isfile(os.path.join(rec, "split", sp[0], name)):
                    plan.add(g, "copy", os.path.join(rec, "split", sp[0], name), os.path.join(md, "record", "split", name),
                             note="새 shell 의 LoRA 지문 (split sha) 이 옮긴 직후에도 맞게")
                else:
                    plan.notes.append(f"B18 {code}/{hp}: q{kv['neg']} split 폴더 {len(sp)} 개 → 복사 안 함 (새 shell 이 다시 만듦)")


def b16_kv(ts):
    d = read_settings(ts)
    kv = {k: d[k] for k in ("res", "clips", "steps", "lr", "rank", "alpha", "batch", "seed") if k in d}
    m = re.search(r"warmup (\d+)", d.get("optim", ""))
    if m:
        kv["warmup"] = m[1]
    if "repa" in d:          # repa=VideoMAEv2 <sha> L18 ds3 c0.5 m0.1
        t = d["repa"].split()
        kv.update(teacher=t[0], layer=t[2][1:], ds=t[3][2:], coef=t[4][1:], margin=t[5][1:])
    if "rw" in d:            # rw=<sha> b1.0 s1 gall T16 fps4 center …
        t = d["rw"].split()
        kv.update(beta=t[1][1:], sign=t[2][1:], group=t[3][1:], jT=t[4][1:])
    if "vjs" in d:           # vjs=<mode> <λ0> k8 p2 q1 s1 jT12 js2 off1 vjepa=…
        t = d["vjs"].split()
        kv.update(lam_mode=t[0], lam=t[1], topk=t[2][1:], jT=t[6][2:], js=t[7][2:])
    return d.get("loss"), kv


COG_ARMS = {"CogVideoX-5B", "VideoREPA-5B_released", "CogVideoX-5B_authors_videos", "VideoREPA-5B_released_authors_videos"}


def plan_cog(plan, move_ckpt_ref):
    root = W(plan, "main_results", COG, "physical_aware")
    for bench in ls(root):
        for old_s in ls(os.path.join(root, bench)):
            c = os.path.join(root, bench, old_s)
            has_mp4 = any(f.endswith(".mp4") for _, _, fs in os.walk(os.path.join(c, "results")) for f in fs)
            if bench == "videophy" and old_s in ("vp10_seed42_480x720x25", "vp10_seed42_480x720x49") and not has_mp4:
                plan.add("B15", "dir", c, os.path.join(L.run_dir(plan.root, COG, "B15"), "record", "attempts", old_s),
                         note="결과 없이 판정·cond·log 만 남은 시도")
                continue
            s = "vp10_seed42_480x720x49" if old_s == "vp10_seed42" else old_s      # cond 에 H·W·T 가 없음 = 공식 480×720×49
            tid = "B15vp2" if bench == "videophy2" else "B15"
            t15 = L.table_dir(plan.root, COG, bench, s, tid); t16 = L.table_dir(plan.root, COG, bench, s, "B16")
            ev, rec = os.path.join(c, "eval"), os.path.join(c, "record")
            table_files(plan, tid, ev, lambda f: f.startswith(("B15_", "B15vp2_", "B15.json")), t15)
            table_files(plan, "B16", ev, lambda f: f.startswith("B16"), t16)
            table_files(plan, tid, rec, lambda f: f in ("cond.txt", "stage_times.csv") or f.startswith("vp2_"), os.path.join(t15, "record"))
            table_files(plan, "B16", rec, lambda f: f.startswith("B16_"), os.path.join(t16, "record"))
            for f in ls(os.path.join(rec, "log")):
                tgt = t16 if f.startswith("B16") else t15
                plan.add("B16" if f.startswith("B16") else tid, "file", os.path.join(rec, "log", f), os.path.join(tgt, "record", "log", f))
            for kind in ("latents", "repa_teacher", "rw"):
                for n in ls(os.path.join(rec, kind)):
                    plan.add("B16", "dir", os.path.join(rec, kind, n), L.data_dir(plan.root, COG, kind, n),
                             note="LoRA ident 가 옛 경로를 적음 (ckpt .json·resume.pt)", hold=not move_ckpt_ref)
            for a in sorted(set(ls(ev) + ls(rec) + ls(os.path.join(c, "results")))):
                if a in COG_ARMS:
                    arm(plan, tid, c, a, L.method_dir(plan.root, COG, a, {}), s, flat_gen=True)
                elif a in ("base", "videorepa", "aprx_vjs_loss", "vjs_rw"):
                    for hp in sorted(set(ls(os.path.join(rec, a)) + ls(os.path.join(ev, a)) + ls(os.path.join(c, "results", a)))):
                        seeds = sorted(set(ls(os.path.join(rec, a, hp)) + ls(os.path.join(ev, a, hp)) + ls(os.path.join(c, "results", a, hp))))
                        for sd in seeds:                       # seed 폴더마다 자기 train_settings 로 (Codex r1)
                            ts = os.path.join(rec, a, hp, sd, "train_settings.txt")
                            if not os.path.isfile(ts):
                                plan.notes.append(f"B16 {old_s}/{a}/{hp}/{sd}: train_settings.txt 없음 (끝나지 않은 학습) → _runs/B16/record/incomplete/")
                                for sub in ("record", "eval", "results"):
                                    if os.path.isdir(os.path.join(c, sub, a, hp, sd)):
                                        plan.add("B16", "dir", os.path.join(c, sub, a, hp, sd),
                                                 os.path.join(L.run_dir(plan.root, COG, "B16"), "record", "incomplete", s, sub, a, hp, sd))
                                continue
                            loss, kv = b16_kv(ts)
                            arm(plan, "B16", c, os.path.join(a, hp, sd), L.method_dir(plan.root, COG, a, kv), s, flat_gen=True)


ANALYSIS = ["B1", "B2", "B3", "B3b", "B3c", "B4", "B5", "B6", "B6_jsgd", "B6_main", "B7", "B8_ref", "B10", "B11", "B12", "compare"]


def plan_analysis(plan):
    on = W(plan, "online", "physical_aware")
    for i in ANALYSIS:
        if os.path.isdir(os.path.join(on, i)):
            plan.add("analysis", "dir", os.path.join(on, i), L.analysis_dir(plan.root, i))
    ea = W(plan, "exp_add", "physical_aware")
    if os.path.isdir(os.path.join(ea, "B16_smoke")):
        plan.add("analysis", "dir", os.path.join(ea, "B16_smoke"), L.analysis_dir(plan.root, "B16_smoke"),
                 note="B16_smoke LoRA ident 도 옛 latent 경로 (smoke 라 다시 학습해도 됨)")
    if os.path.isdir(os.path.join(ea, "B17_probe")):
        plan.add("analysis", "dir", os.path.join(ea, "B17_probe"), L.analysis_dir(plan.root, "B17"))
    for src, name in ((os.path.join(on, "runs.pid"), "runs.pid"), (os.path.join(ea, "runs.pid"), "runs_exp_add.pid")):
        if os.path.isfile(src):
            plan.add("analysis", "file", src, os.path.join(os.path.dirname(L.analysis_dir(plan.root, "x")), name), note="옛 DETACH pid 목록")
    em = W(plan, "exp_main", "physical_aware")
    for src, i in (("online_n10/B1", "B1_n10"), ("online/B1", "B1_debug"), ("B1", "B1_T16")):
        if os.path.isdir(os.path.join(em, src)):
            plan.add("analysis", "dir", os.path.join(em, src), L.analysis_dir(plan.root, i))


def build(root, move_ckpt_ref=False):
    plan = Plan(root)
    plan_analysis(plan); plan_b9(plan); plan_b2c(plan); plan_b13(plan); plan_b14(plan); plan_b18(plan); plan_cog(plan, move_ckpt_ref)
    return plan


# ---- 크기·충돌 ----
def files_of(p):
    if os.path.isfile(p):
        return [("", os.path.getsize(p))]
    out = []
    for dp, _, fs in os.walk(p):
        for f in fs:
            q = os.path.join(dp, f); out.append((os.path.relpath(q, p), os.path.getsize(q)))
    return out


def assess(plan):
    claimed = {}
    for op in plan.ops:
        if op["kind"] == "lineedit":
            op.update(n=0, bytes=0, status="ok"); continue
        src, dst = op["src"], op["dst"]
        if not os.path.exists(src):
            op.update(n=0, bytes=0, status="already" if os.path.exists(dst) else "missing"); continue
        fs = files_of(src)
        op.update(n=len(fs), bytes=sum(b for _, b in fs))
        if op["hold"]:
            op["status"] = "hold"; continue
        conf, cfiles = [], []
        for r, _ in fs:
            d = os.path.join(dst, r) if r else dst
            if d in claimed:
                conf.append(f"plan 안 겹침 ({plan.rel(claimed[d])})"); cfiles.append(r); op.setdefault("overlap_with", []).append(claimed[d])
            elif os.path.exists(d):
                conf.append("dst 에 이미 있음" + (" (같은 내용)" if filecmp.cmp(os.path.join(src, r) if r else src, d, shallow=False) else "")); cfiles.append(r)
            claimed[d] = src
        op["conflict_files"] = cfiles
        op["status"] = "conflict" if conf else ("copy" if op["kind"] == "copy" else "ok")
        op["conflicts"] = conf
    # 빠진 파일: 옛 뿌리 아래 파일 중 어떤 op 에도 들지 않은 것
    covered = [op["src"] for op in plan.ops if op["kind"] in ("dir", "file")]
    roots = [W(plan, "online", "physical_aware"), W(plan, "main_results"), W(plan, "exp_add", "physical_aware")]
    cov = sorted(covered, key=len, reverse=True)
    unm = []
    for r in roots:
        for dp, _, fs in os.walk(r):
            for f in fs:
                q = os.path.join(dp, f)
                if not any(q == c or q.startswith(c + "/") for c in cov):
                    unm.append(q)
    return unm


# ---- 경로 다시 쓰기 ----
def move_pairs(plan):
    """(옛 절대 경로, 새 절대 경로) 와 건너뛰는 dst 파일. 충돌한 폴더는 실제로 옮겨지는 파일만 짝으로 (Codex r1)."""
    pairs, skip = [], []
    for op in plan.ops:
        if op["kind"] == "copy" and op.get("status") == "conflict":
            skip.append(op["dst"])                 # 이미 있던 파일: 복사도 후처리도 하지 않음
        if op["kind"] not in ("dir", "file"):
            continue
        if op.get("status") in ("ok", "already"):
            pairs.append([op["src"], op["dst"]])
        elif op.get("status") == "conflict":
            bad = set(op.get("conflict_files", []))
            skip += [os.path.join(op["dst"], r) if r else op["dst"] for r in bad]
            pairs += [[os.path.join(op["src"], r), os.path.join(op["dst"], r)] for r, _ in files_of(op["src"]) if r and r not in bad]
    return pairs, skip


def path_map(plan, abs_pairs):
    pairs = [(a, b) for a, b in abs_pairs] + [(plan.rel(a), plan.rel(b)) for a, b in abs_pairs]
    pairs.sort(key=lambda x: len(x[0]), reverse=True)
    if not pairs:
        return None, {}
    rx = re.compile(r"(?<![\w./-])(" + "|".join(re.escape(a) for a, _ in pairs) + r")(?=$|[/\"',\s\]\)}:;|@])", re.M)
    return rx, dict(pairs)


def rewrite_text(path, rx, mp):
    try:
        if os.path.getsize(path) > 50 << 20:
            return 0, None
        s = open(path, encoding="utf-8").read()
    except (UnicodeDecodeError, OSError):
        return 0, None
    n = [0]

    def sub(m):
        n[0] += 1; return mp[m.group(1)]
    t = rx.sub(sub, s)
    return n[0], (t if n[0] else None)


def text_files_under(p):
    if os.path.isfile(p):
        return [p] if p.endswith(TXT_EXT) else []
    return [os.path.join(dp, f) for dp, _, fs in os.walk(p) for f in fs if f.endswith(TXT_EXT)]


def ckpt_ref_files(plan):
    out = []
    for dp, _, fs in os.walk(os.path.join(plan.root, "ckpt", "lora_ckpt")):
        for f in fs:
            if f.endswith(".json"):
                q = os.path.join(dp, f)
                try:
                    if "workdir/" in open(q).read():
                        out.append(q)
                except OSError:
                    pass
    return out


# ---- workdir key 경로 ↔ lora_ckpt hp 폴더 대응표 (lora_ckpt 자리는 그대로) ----
def lora_map(plan):
    rows = []
    sup = {os.path.basename(op["dst"]) for op in plan.ops if "/record/superseded/" in op["dst"]}
    top = os.path.join(plan.root, "ckpt", "lora_ckpt")
    for dp, dns, _ in os.walk(top):
        for sd in sorted(d for d in dns if d.startswith("seed=")):
            rel = os.path.relpath(os.path.join(dp, sd), top); pt = rel.split(os.sep)
            base, code, todo, hp = (pt[2], "videorepa", pt[3], pt[4]) if pt[0] == "baselines" else (pt[1], pt[2], pt[3], pt[4])
            note, kv = "", None
            ts = [os.path.join(q, hp, "seed" + sd.split("=", 1)[1], "train_settings.txt") for q in
                  (W(plan, "main_results", base, "physical_aware", "videophy", s_, "record", code) for s_ in ls(W(plan, "main_results", base, "physical_aware", "videophy")))]
            ts = [t for t in ts if os.path.isfile(t)]
            try:
                if ts:
                    _, kv = b16_kv(ts[0])
                else:
                    kv, _ = L.parse_lora_hp(hp); kv["seed"] = sd.split("=", 1)[1]
                    if todo.startswith("B16"):
                        note = "B16: method key 는 train_settings.txt 에만 있어 hp 이름의 key 만 적음 (workdir 결과 없음)"
                md = plan.rel(L.method_dir(plan.root, base, code, kv))
            except ValueError as e:
                md, note = "", f"대응 못 함: {e}"
            if f"{code}_{hp.rsplit('_', 1)[-1]}" in sup:
                note = (note + " 옛 code 판: workdir 본 자리가 아니라 record/superseded/ 에 있음").strip()
            rows.append([os.path.join("ckpt/lora_ckpt", rel), md, todo, note])
    return rows


# ---- 기록 ----
def human(b):
    for u in ("B", "KB", "MB", "GB"):
        if b < 1024:
            return f"{b:.0f}{u}"
        b /= 1024
    return f"{b:.1f}TB"


def write_tsv(path, rows, header):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t"); w.writerow(header); w.writerows(rows)
    os.replace(path + ".tmp", path)


def append_tsv(path, row, header):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        if new:
            w.writerow(header)
        w.writerow(row); f.flush(); os.fsync(f.fileno())


def running_experiments():
    try:
        out = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
    except OSError:
        return []
    return [ln for ln in out.splitlines() if re.match(r"^\S*bash\s.*run_B\d+\w*\.sh", ln)
            or re.match(r"^\S*bash\s.*shells/(online|offline)/\S+\.sh", ln)]     # bash·/bin/bash, 상대·절대 경로 (Codex r1); 2026-11-20 새 이름 shell 도


def move_one(op, log, rel):
    """rename (같은 filesystem). dst 가 있으면 파일 단위로 합침 (같은 이름은 건너뜀). → (옮긴 파일 수, 건너뛴 목록)"""
    src, dst = op["src"], op["dst"]
    now = datetime.datetime.now().isoformat(timespec="seconds")
    if op["kind"] == "copy":
        if os.path.exists(dst):
            return 0, [dst]
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst + ".tmp"); os.replace(dst + ".tmp", dst)
        log([now, op["group"], "copy", rel(src), rel(dst), 1]); return 1, []
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        n = len(files_of(src))
        os.rename(src, dst)
        log([now, op["group"], op["kind"], rel(src), rel(dst), n]); return n, []
    if os.path.isfile(src):
        return 0, [dst]
    moved, skip = 0, []
    for dp, dns, fs in os.walk(src, topdown=False):
        for f in fs:
            s = os.path.join(dp, f); d = os.path.join(dst, os.path.relpath(s, src))
            if os.path.exists(d):
                skip.append(d); continue
            os.makedirs(os.path.dirname(d), exist_ok=True); os.rename(s, d); moved += 1
            log([now, op["group"], "file(merge)", rel(s), rel(d), 1])
    return moved, skip


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--run", action="store_true", help="실제로 옮김 (없으면 plan 만)")
    ap.add_argument("--move_ckpt_ref", type=int, default=int(os.environ.get("MOVE_CKPT_REF", "0")))
    ap.add_argument("--log_dir", default=None)
    ap.add_argument("--ignore_running", action="store_true", help="시험용 (가짜 ROOT): 돌고 있는 run_B*.sh 검사를 건너뜀")
    ap.add_argument("--hold_overlap", action="store_true", help="plan 안에서 목적지가 겹치는 줄과 그 짝 (먼저 자리를 잡은 src) 을 모두 옮기지 않고 (hold) 나머지만 옮김; 목록은 log_dir 의 migrate_workdir_261118_held_overlap.tsv")
    a = ap.parse_args(argv)
    root = os.path.abspath(a.root)
    logd = a.log_dir or os.path.join(root, "research_log", "physical_aware")
    plan_tsv = os.path.join(logd, "migrate_workdir_261118_plan.tsv"); done_tsv = os.path.join(logd, "migrate_workdir_261118_done.tsv")
    state_json = os.path.join(logd, "migrate_workdir_261118_state.json")
    plan = build(root, bool(a.move_ckpt_ref))
    state = json.load(open(state_json)) if os.path.isfile(state_json) else None
    if state and (state.get("root") != root or bool(state.get("move_ckpt_ref")) != bool(a.move_ckpt_ref)):
        print(f"[migrate] 끊긴 실행의 ROOT·MOVE_CKPT_REF 가 지금과 다름 ({state.get('root')}, {state.get('move_ckpt_ref')}) → 같은 값으로 이어서", file=sys.stderr); return 2
    if state:                                   # 중간에 끊긴 뒤: 옛 폴더로 다시 만들지 않고 처음 계획을 그대로 씀 (Codex r1). 끝나면 state 는 .done 으로 바뀜
        plan.ops = state["ops"]; plan.notes = []
    unm = assess(plan)
    held = []
    if a.hold_overlap:   # 겹치는 줄 + 그 짝 src (파일이면 그 파일을 품은 dir op) 를 hold — 옮길 짝·경로 다시 쓰기 계산 전에
        ov = [op for op in plan.ops if any(c.startswith("plan 안 겹침") for c in op.get("conflicts", []))]
        partner = {p for op in ov for p in op.get("overlap_with", [])}
        held = [op for op in plan.ops if op in ov or op["src"] in partner
                or (op["kind"] == "dir" and any(p.startswith(op["src"] + os.sep) for p in partner))]
        for op in held:
            op["status"] = "hold"
    pairs, skip = move_pairs(plan)
    if state:
        pairs, skip = state["pairs"], state["skip"]
    rx, mp = path_map(plan, pairs)
    # 다시 쓰기 대상 (dry: src 쪽 파일로 셈)
    rw_rows = []
    if rx is not None:
        for op in plan.ops:
            if op["kind"] in ("dir", "file") and op["status"] in ("ok", "conflict"):
                for f in text_files_under(op["src"]):
                    n, _ = rewrite_text(f, rx, mp)
                    if n:
                        rw_rows.append(["rewrite", "text", plan.rel(f), "(옮긴 뒤 같은 파일)", 1, n, "ok", "옛 경로 → 새 경로"])
        if a.move_ckpt_ref:
            for f in ckpt_ref_files(plan):
                n, _ = rewrite_text(f, rx, mp)
                if n:
                    rw_rows.append(["rewrite", "ckpt_json", plan.rel(f), plan.rel(f), 1, n, "ok", "LoRA ident data.path"])
    rows = []
    for op in plan.ops:
        rows.append([op["group"], op["kind"], plan.rel(op["src"]) if op["kind"] != "lineedit" else op["src"], plan.rel(op["dst"]),
                     op.get("n", 0), human(op.get("bytes", 0)), op["status"], "; ".join([op["note"]] + op.get("conflicts", [])).strip("; ")])
    rows += [["unmapped", "file", plan.rel(f), "", 1, human(os.path.getsize(f)), "unmapped", "어떤 규칙에도 안 듦"] for f in unm]
    rows += rw_rows
    hdr = ["group", "kind", "src", "dst", "files", "size", "status", "note"]
    # 요약
    summ = {}
    for op in plan.ops:
        k = (op["group"], op["status"]); s = summ.setdefault(k, [0, 0, 0]); s[0] += 1; s[1] += op.get("n", 0); s[2] += op.get("bytes", 0)
    print(f"[migrate] ROOT {root}  ops {len(plan.ops)}  unmapped {len(unm)}  rewrite 파일 {len(rw_rows)}")
    for (g, st), (k, n, b) in sorted(summ.items()):
        print(f"  {g:9s} {st:9s} op {k:4d}  파일 {n:6d}  {human(b)}")
    for n_ in plan.notes:
        print("  note:", n_)
    if not a.run:
        write_tsv(plan_tsv, rows, hdr)
        write_tsv(os.path.join(logd, "workdir_lora_map_261118.tsv"), lora_map(plan), ["lora_ckpt 폴더", "workdir 설정 폴더", "ID", "note"])
        print(f"[migrate] DRY_RUN: plan → {plan.rel(plan_tsv)} (옮기지 않음)")
        return 0
    # ---- 실제 ----
    run = [] if a.ignore_running else running_experiments()
    if run:
        print(f"[migrate] 실험 shell 이 돌고 있음 → 옮기지 않음: {run}", file=sys.stderr); return 3
    if any(op["status"] == "missing" for op in plan.ops):
        print("[migrate] 경고: src 도 dst 도 없는 줄이 있음 (plan 확인)", file=sys.stderr)
    overlap = [op for op in plan.ops if op["status"] != "hold" and any(c.startswith("plan 안 겹침") for c in op.get("conflicts", []))]
    if held:
        os.makedirs(logd, exist_ok=True)
        write_tsv(os.path.join(logd, "migrate_workdir_261118_held_overlap.tsv"),
                  [[op["group"], op["kind"], plan.rel(op["src"]), plan.rel(op["dst"]), op.get("n", 0), human(op.get("bytes", 0)), "; ".join(op.get("conflicts", []))] for op in held],
                  ["group", "kind", "src", "dst", "files", "size", "why"])
        print(f"[migrate] 겹치는 줄과 그 짝 → hold {len(held)} 줄 (옛 자리에 둠, 목록 migrate_workdir_261118_held_overlap.tsv)")
    if overlap:
        print(f"[migrate] plan 안에서 목적지가 겹침 {len(overlap)} 줄 → 옮기지 않음 (plan tsv 의 conflict 줄 확인; 겹치는 것만 두고 옮기려면 --hold_overlap)", file=sys.stderr); return 2
    os.makedirs(logd, exist_ok=True)
    if not state:                               # 옮기기 전에 계획을 먼저 남김
        with open(state_json + ".tmp", "w") as f_:
            json.dump({"root": root, "move_ckpt_ref": bool(a.move_ckpt_ref), "ops": [{k: op[k] for k in ("group", "kind", "src", "dst", "note", "hold")} for op in plan.ops],
                       "pairs": pairs, "skip": skip}, f_)
        os.replace(state_json + ".tmp", state_json)
    hdr_d = ["time", "group", "kind", "src", "dst", "files"]
    log = lambda r: append_tsv(done_tsv, r, hdr_d)
    tot, skipped = 0, []
    for op in sorted(plan.ops, key=lambda o: o["kind"] != "copy"):      # 복사가 먼저 (원본이 옮겨지기 전에; Codex r1)
        if op["kind"] == "lineedit" or op["status"] in ("hold", "already", "missing"):
            continue
        n, sk = move_one(op, log, plan.rel); tot += n; skipped += sk
    for d in skipped:
        log([datetime.datetime.now().isoformat(timespec="seconds"), "conflict", "skip", "", plan.rel(d), 0])
    # 경로 다시 쓰기 (옮긴 dst 안 text 파일)
    nfile = 0
    targets = []
    for _, d in pairs:                          # 실제로 옮긴 파일만 (충돌로 건너뛴 dst 의 기존 파일은 건드리지 않음; Codex r1)
        if os.path.exists(d):
            targets += text_files_under(d)
    targets += [op["dst"] for op in plan.ops if op["kind"] == "copy" and os.path.isfile(op["dst"]) and op["dst"].endswith(TXT_EXT)]
    targets = set(targets) - set(skip)
    if a.move_ckpt_ref:
        for f in ckpt_ref_files(plan):          # ckpt 의 .json 은 고치기 전에 사본을 남김
            b_ = os.path.join(logd, "ckpt_json_backup_261118", plan.rel(f))
            if not os.path.exists(b_):
                os.makedirs(os.path.dirname(b_), exist_ok=True); shutil.copy2(f, b_)
            targets.add(f)
    for f in sorted(targets):
        if rx is None:
            break
        n, t = rewrite_text(f, rx, mp)
        if n:
            with open(f + ".tmp", "w", encoding="utf-8") as g_:
                g_.write(t)
            shutil.copystat(f, f + ".tmp"); os.replace(f + ".tmp", f); nfile += 1
            log([datetime.datetime.now().isoformat(timespec="seconds"), "rewrite", "text", plan.rel(f), plan.rel(f), n])
    for op in plan.ops:
        if op["kind"] == "lineedit" and os.path.isfile(op["dst"]) and op["dst"] not in skip:
            old, new = op["src"].split("\t")
            s = open(op["dst"]).read()
            if old + "\n" in s or s.endswith(old):
                t = s.replace(old, new)
                with open(op["dst"] + ".tmp", "w") as g_:
                    g_.write(t)
                os.replace(op["dst"] + ".tmp", op["dst"])
                log([datetime.datetime.now().isoformat(timespec="seconds"), op["group"], "lineedit", op["src"].replace("\t", " → "), plan.rel(op["dst"]), 1])
    os.replace(state_json, state_json + f".done_{datetime.datetime.now():%y%m%d_%H%M%S}")     # 끝남: 다음 실행은 새 계획 (Codex r2)
    print(f"[migrate] 옮긴 파일 {tot}, 건너뛴 (dst 에 있음) {len(skipped)}, 경로 다시 쓴 파일 {nfile} → {plan.rel(done_tsv)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
