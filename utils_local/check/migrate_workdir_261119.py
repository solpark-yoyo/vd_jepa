"""workdir 2026-11-18 구조 → 2026-11-19 구조 옮기기. 규칙: research_log/physical_aware/WORKDIR_LAYOUT_261119.md · shells/others/_paths.sh · utils_local/common/wd_layout.py.

  python -m utils_local.check.migrate_workdir_261119 --mode online|offline [--train_list <csv>] [--apply]
  (shell: shells/others/check/migrate_workdir_261119.sh)

  옛 자리                                                     새 자리 (<new> = workdir/<mode>/exp_main/<ckpt>)
    workdir/<ckpt>/<method>/<k=v>/…/results/<setting>/*.mp4     <new>/<method>/<k=v>/…/results/<prompt_name>/v<sha256(생성 prompt) 앞 12>_s<seed>.mp4 (common/video_out.py)
    …/record/<setting>/{gen/videos,videos}/*.mp4                …/results/<prompt_name>/ 같은 이름 (results 에 같은 영상이 있으면 옛 자리에 그대로 둠)
    …/record/<setting>/**                                       …/record/<prompt_name>/<N>/**
    …/eval/physical_aware/<bench>/<setting>/**                  …/eval/physical_aware/<bench>/<N>/**
    …/record/train/** · …/eval/train/**                         같은 자리
    workdir/<ckpt>/{_tables,_runs,_data}/**                     <new>/{_tables,_runs,_data}/** (안쪽 구조 그대로)
    (새로 씀)                                                   …/record/<prompt_name>/generation.txt (setting 의 '_seed' 뒤 글, _paths.sh wd_guard_generation 과 같음)

  - 영상 이름: 생성 prompt 는 record/<setting> 의 list.csv (gen/ 또는 바로 아래) → prompts_used.csv (CogVideoX 긴 prompt) → captions.csv (gen_conf.json upsampled=0 일 때만) 순으로 읽음.
    prompt·seed 를 알 수 없는 영상은 옮기지 않고 이유를 보고. 같은 새 이름에 내용이 다른 영상이 오면 첫 영상만 옮기고 나머지는 충돌 (종료 코드 1).
    list.csv·captions.csv 가 가리키는 영상이 옛 자리에 남으면 그 setting 의 results·record·eval 을 함께 옛 자리에 둠 (상대 경로가 깨지지 않게).
  - latent: gen/latents/<옛 id>.pt 는 영상과 같은 표로 <새 id>.pt 로 바꿈 (gen.py·train.py·b12_pairs 는 list.csv 의 영상 이름으로 latent 를 찾음). gen_log.csv 의 id 도 같이. 영상을 모르는 latent 는 옮기지 않고 보고.
  - 목적지의 실제 경로 (부모 폴더 symlink 를 푼 곳) 가 workdir 밖이면 쓰지도 옮기지도 않고 충돌로 보고.
  - 옮긴 list.csv·captions.csv 의 video 열은 새 이름·자리로 고침 (list.csv = --out 기준 상대 경로, video_out.list_entry).
  - 옛 video id 로 적힌 점수: vjs·vjs_*·b5 (pgml_metrics)·eval vjs 는 record/<prompt_name>/<N>/stale_old_video_ids_261119/ 로 치우고 다시 재야 한다고 보고 (vjs/source.json 은 남기고 data_root 를 새 results 로).
    VideoPhy·VideoPhy-2 는 지문의 모든 영상이 sha256 까지 맞고 id ↔ 파일 대응이 1:1 일 때만 id 를 고치고, 아니면 같은 곳으로 치우고 재평가 필요로 보고.
  - CogVideoX gen_conf.json 의 wrapper_sha 가 지금 utils_local/physbench/vrepa_gen.py 와 다르면: 값을 고치지 않고 (옛 코드가 없어 차이가 wrapper_sha 뿐임을 증명할 수 없음) 같은 폴더에
    gen_conf.old_wrapper_<옛 sha>_261119.json 사본을 남기고 "확인 필요" 로 보고. gen_conf.json 은 그대로라 check_conf·reuse_check 는 owner 가 확인할 때까지 멈춤.
  - 기본은 DRY_RUN: 계획만 출력하고 아무것도 쓰지 않음. 실제로 옮기려면 --apply.
  - 옮기기는 같은 filesystem 안 os.rename 만. 덮어쓰기·삭제 없음 (옮겨서 빈 옛 폴더만 rmdir).
  - 충돌 (generation 값이 다른 두 setting 이 같은 results/<prompt_name> 으로 옴, 같은 평가 폴더를 두 setting 이 나눔, 목적지에 내용이 다른 파일) 은
    그 항목을 건너뛰고 기록하며 종료 코드 1. 어느 쪽이 맞는지 고르지 않음.
  - 규칙에 없는 구조는 추측하지 않고 "옮기지 않음" 으로 이유와 함께 보고.
  - 기록 = workdir/_migrate_261119/: moves.tsv (rename 앞뒤로 begin·done), state.json (mode, 옛 경로 → 새 경로, 영상 이름 표), report_<시각>.tsv (건너뛴 항목).
  - 끊겨도 같은 명령으로 이어짐: 옮긴 파일은 src 가 없어 다시 계획에 들지 않고, 경로 다시 쓰기는 state.json·moves.tsv 를 읽어 매번 끝까지 함. 끊김은 'interrupted' 로 기록 (종료 코드 130).
  - --train_list: _data/physical_aware/rw/<name> 의 list.csv 와 clip 경로가 같으면 <name>_list=<csv sha256 앞 8 자리> 로 이름을 바꿈 (shells/others/physical_aware/_lora_loss_arms_dirs.sh B9_RW_NAME).
  종료 코드: 0 정상 · 1 충돌·실패 항목 있음 · 2 인자·state 오류 · 3 실험이 돌고 있음 · 130 끊김.
"""
import argparse
import csv
import datetime
import filecmp
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys

from utils_local.common import video_out as VO
from utils_local.common import wd_layout as L

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MIG = "_migrate_261119"
EXP = "exp_main"
TXT_EXT = (".json", ".jsonl", ".csv", ".txt", ".tsv", ".md")
MAX_TEXT = 50 << 20
SHARED = ("_tables", "_runs", "_data")
# 새 구조가 읽을 수 있는 setting 만 옮김 (그 밖의 이름은 prompt_name·N 을 추측하지 않음)
SETTING_RX = re.compile(r"^(?:vp\d+|vpfirst\d+|vp10first1|vp2_\d+|pgb\d+)_seed\d+(?:x\d+)?(?:_\d+x\d+x\d+)?$")
RW_NAME_RX = re.compile(r"^res=\d+x\d+x\d+_clips=(\w+?)_jT=\d+_js=\d+$")   # _lora_loss_arms_dirs.sh B9_RW_NAME (지문 붙기 전)
TMP_RX = re.compile(r"\.tmp(\.|$)")
VID_SEED_RX = re.compile(r"^(.+)_s(\d+)\.mp4$")
STALE = "stale_old_video_ids_261119"     # 옛 video id 로 적힌 점수를 치워 두는 폴더 (record/<prompt_name>/<N>/ 아래)
STALE_BENCH = ("pgml_metrics", "vjs")    # id 가 파일 이름에 묶여 다시 재야 하는 평가
SCORE_BENCH = ("videophy", "videophy2")  # 지문으로 id ↔ 파일 대응을 확인할 수 있는 평가
VREPA_GEN = os.path.join("utils_local", "physbench", "vrepa_gen.py")
LOG_HDR = ["time", "status", "kind", "src", "dst", "note"]

R_UNSAFE = "목적지의 실제 경로가 workdir 밖 (symlink): 쓰지 않음"
SCORE_COLS = {"videophy": (2, 0), "videophy2": (3, 1)}   # (점수 열, 영상 경로 열): videophy_eval.summarize·read_scored 와 같음 (VideoPhy-2 = header + index 열)
R_OLD = "2026-11-18 이전 구조 (이 도구의 대상이 아님)"
R_TOPIC = "physical_aware 가 아닌 주제 (새 구조 규칙이 없음)"
R_UNKNOWN = "알 수 없는 구조 (규칙에 없어 옮기지 않음)"


def ls(d):
    return sorted(os.listdir(d)) if os.path.isdir(d) else []


def now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def count_files(p):
    if os.path.islink(p) or not os.path.isdir(p):
        return 1
    return sum(len(fs) for _, _, fs in os.walk(p))


def generation_of(setting):
    """shells/others/_paths.sh wd_guard_generation 의 ${setting#*_seed}."""
    return setting.split("_seed", 1)[1]


def is_inside(w_real, p):
    """p 의 실제 경로 (있는 부모까지 symlink 를 풂) 가 실제 workdir 안인가."""
    r = os.path.realpath(p)
    return r == w_real or r.startswith(w_real + os.sep)


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def current_wrapper(root):
    """지금 vrepa_gen.py 의 wrapper_sha (vrepa_gen.gen_conf 와 같은 계산). 파일이 없으면 None."""
    p = os.path.join(root, VREPA_GEN)
    if not os.path.isfile(p):
        return None
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def first_file(*paths):
    return next((p for p in paths if os.path.isfile(p)), None)


def load_prompts(rec):
    """record/<setting> → ({옛 영상 이름: 새 이름}, {옛 이름: 못 읽은 이유}, 기록이 아예 없을 때의 이유). 생성에 실제로 넣은 글만 씀 (평가 caption 으로 대신하지 않음)."""
    known, bad = {}, {}

    def put(name, prompt, seed):
        m = VID_SEED_RX.match(name)
        if not prompt or seed in (None, "") or not m or m[2] != str(seed):
            bad[name] = "기록의 prompt·seed 가 파일 이름과 맞지 않음"; return
        new = VO.video_id(prompt, seed) + ".mp4"
        if known.get(name, new) != new:
            bad[name] = "같은 영상 이름에 prompt 가 둘"
        known[name] = new
    why = "생성 prompt 기록이 없음 (list.csv·prompts_used.csv)"
    try:
        cf = first_file(os.path.join(rec, "gen_conf.json"), os.path.join(rec, "gen", "gen_conf.json"))
        conf = json.load(open(cf, encoding="utf-8")) if cf else {}
        lst = first_file(os.path.join(rec, "gen", "list.csv"), os.path.join(rec, "list.csv"))
        used = os.path.join(rec, "prompts_used.csv")
        caps = os.path.join(rec, "captions.csv")
        if lst:
            for r in read_rows(lst):
                put(os.path.basename(r["video"]), r.get("prompt"), r.get("seed"))
        elif os.path.isfile(used):
            for r in read_rows(used):                       # 옛 vrepa_gen: stem·caption·prompt, 새 판은 video 열도 있음
                name = r.get("video") or f"{r['stem']}_s{conf.get('seed')}.mp4"
                m = VID_SEED_RX.match(name)
                if conf.get("upsampled") == 0 and r.get("prompt") != r.get("caption"):   # --upsampled 0 이면 생성 글 = caption
                    bad[name] = "gen_conf 의 upsampled=0 과 prompts_used.csv 의 prompt 가 맞지 않음"; continue
                put(name, r.get("prompt"), m[2] if m and str(conf.get("seed", m[2])) == m[2] else None)
        elif os.path.isfile(caps) and conf.get("upsampled") == 0:
            for r in read_rows(caps):                       # 긴 prompt 를 쓰지 않은 실행만: caption = 생성 글
                m = VID_SEED_RX.match(r["video"])
                put(r["video"], r.get("caption"), m[2] if m else None)
    except (OSError, KeyError, TypeError, ValueError, csv.Error) as e:
        known, why = {}, f"생성 prompt 기록을 읽지 못함 ({type(e).__name__})"
    return {k: v for k, v in known.items() if k not in bad}, bad, why, referenced(rec)


def referenced(rec):
    """list.csv·captions.csv 가 가리키는 영상 이름: 이 영상이 옛 자리에 남으면 옮긴 목록이 깨짐."""
    out = set()
    for p in (os.path.join(rec, "gen", "list.csv"), os.path.join(rec, "list.csv"), os.path.join(rec, "captions.csv")):
        try:
            out |= {os.path.basename(r["video"]) for r in read_rows(p)} if os.path.isfile(p) else set()
        except (OSError, KeyError, TypeError, ValueError, csv.Error):
            pass
    return out


class Plan:
    def __init__(self, root, mode, state=None):
        self.root, self.mode = root, mode
        self.prior = (state or {}).get("records", {})
        self.records = {}       # 옛 record/<setting> → 영상 이름 표·새 자리
        self.vmap = {}          # 옛 영상 폴더 → {옛 이름: 새 절대 경로}
        self.remeasure = []     # (새 record 폴더, 무엇을, 어떻게)
        self.wrappers = []      # wrapper_sha 가 다른 gen_conf.json (옮길 때 사본을 남기고 확인 필요로 보고)
        self.confirm = []       # 앞선 실행까지 합친 확인 필요 목록 (main 이 채움)
        self.holds = {}         # setting → 함께 옛 자리에 두는 이유
        self.causes = {}        # 그 원인인 영상 → 충돌 이유
        self.unsafe = []        # workdir 밖을 가리켜 쓰지 않은 generation.txt 등
        self.w_real = os.path.realpath(os.path.join(root, "workdir"))
        self.w = os.path.join(root, "workdir")
        self.dev = os.stat(self.w).st_dev
        self.items, self.nm, self.notes = [], [], []
        self.settings = {}      # (옛 mdir, setting) → {new_mdir, prompt, g, skip}
        self.claims = {}        # 평가 목적지 폴더 → {(옛 mdir, setting)}
        self.keep = set()       # 옮기지 않아 경로를 바꾸면 안 되는 옛 경로
        self.mdirs = {}         # 옛 mdir → 새 mdir
        self.ckpts = set()
        self.gen_files = {}     # generation.txt 경로 → 값
        self.pairs = {}         # 옛 경로 → 새 경로

    def rel(self, p):
        return os.path.relpath(p, self.root)

    def inside(self, p):
        return is_inside(self.w_real, p)

    def skip(self, path, reason, keep=True):
        self.nm.append({"path": path, "reason": reason, "files": count_files(path)})
        if keep:
            self.keep.add(path)

    def names(self, old, new, s):
        """setting 의 영상 이름 표. 앞선 실행이 list.csv 를 이미 옮겼어도 state.json 의 표로 이어짐."""
        rec = os.path.join(old, "record", s)
        if rec not in self.records:
            known, bad, why, refs = load_prompts(rec)
            pr = self.prior.get(rec, {})
            self.records[rec] = {"record": L.record_dir(new, s), "results": L.results_dir(new, s), "old_results": os.path.join(old, "results", s),
                                 "names": {**known, **pr.get("names", {})}, "live": dict(pr.get("live", {})), "exact": dict(pr.get("exact", {})),
                                 "eval": dict(pr.get("eval", {})), "confirm": dict(pr.get("confirm", {})), "bad": bad, "why": why, "refs": refs}
        return self.records[rec]

    def video(self, q, dst_dir, cat, group, key, e):
        """영상 하나: 새 이름을 알면 계획에, 모르면 옮기지 않음."""
        f = os.path.basename(q)
        nn = e["names"].get(f)
        if nn is None:
            why = f"생성 prompt 를 알 수 없음: {e['bad'].get(f, e['why'])}"
            if f in e["refs"] or f in e["bad"]:                 # 목록이 가리키는 영상: 목록과 함께 옛 자리에 둠
                self.holds.setdefault(key, f"목록이 가리키는 영상 {f} 을 옮길 수 없어 setting 을 함께 둠 ({why})")
            return self.skip(q, why)
        self.add(q, os.path.join(dst_dir, nn), cat, group, key, vname=f, rec=e)

    def hold_link(self, q, key, e):
        """목록이 가리키는 영상이 symlink 면 옮길 수 없으므로 setting 을 함께 둠."""
        f = os.path.basename(q)
        if f in e["refs"] or f in e["names"]:
            self.holds.setdefault(key, f"목록이 가리키는 영상 {f} 이 symlink 라 옮길 수 없어 setting 을 함께 둠")

    def check_wrapper(self, src, dst, e):
        """옛 CogVideoX gen_conf.json 이 지금 코드와 다른 판에서 나왔으면 기록해 둠."""
        try:
            with open(src, encoding="utf-8") as f:
                old = json.load(f).get("wrapper_sha")
        except (OSError, ValueError, AttributeError):
            return
        cur = current_wrapper(self.root)
        if old and old != cur:
            self.wrappers.append({"src": src, "conf": dst, "backup": os.path.join(os.path.dirname(dst), f"gen_conf.old_wrapper_{old}_261119.json"),
                                  "old": old, "new": cur, "rec": e})

    def stale(self, e, what):
        item = (e["record"], what)
        if item not in self.remeasure:
            self.remeasure.append(item)

    def add(self, src, dst, cat, group, setting=None, claim=None, kind="file", vname=None, pre=None, rec=None, lname=None):
        if TMP_RX.search(os.path.basename(src)):
            return self.skip(src, "쓰다 끊긴 임시 파일")
        if os.lstat(src).st_dev != self.dev:
            return self.skip(src, "workdir 와 다른 filesystem (os.rename 불가)")
        self.items.append({"src": src, "dst": dst, "cat": cat, "group": group, "setting": setting, "claim": claim,
                           "kind": kind, "status": "move", "reason": "", "vname": vname, "pre": pre, "rec": rec, "lname": lname})

    def walk(self, top):
        """top 아래 파일. symlink 는 따라가지도 옮기지도 않음 (가리키는 곳이 깨질 수 있어 보고만)."""
        for dp, dns, fs in os.walk(top):
            for n in sorted(dns):
                if os.path.islink(os.path.join(dp, n)):
                    self.skip(os.path.join(dp, n), "symlink (옮기면 깨질 수 있음)")
            dns[:] = sorted(n for n in dns if not os.path.islink(os.path.join(dp, n)))
            for f in sorted(fs):
                p = os.path.join(dp, f)
                if os.path.islink(p):
                    self.skip(p, "symlink (옮기면 깨질 수 있음)")
                else:
                    yield p

    def tree(self, src, dst, cat, setting=None, claim=None, pre=None, rec=None):
        for p in self.walk(src):
            self.add(p, os.path.join(dst, os.path.relpath(p, src)), cat, (src, dst), setting, claim, pre=pre, rec=rec)

    def setting(self, old_mdir, new_mdir, s):
        key = (old_mdir, s)
        if key not in self.settings:
            self.settings[key] = {"new_mdir": new_mdir, "prompt": L.prompt_name(s), "n": L.prompt_n(s), "g": generation_of(s), "skip": ""}
        return key


# ---- 2026-11-18 구조 읽기 ----
def scan_results(plan, old, new):
    d = os.path.join(old, "results")
    for s in ls(d):
        p = os.path.join(d, s)
        if os.path.islink(p) or not os.path.isdir(p) or not SETTING_RX.match(s):
            plan.skip(p, "results 아래가 <setting> 폴더가 아님"); continue
        key = plan.setting(old, new, s)
        dst = L.results_dir(new, s)
        e = plan.names(old, new, s)
        for f in ls(p):
            q = os.path.join(p, f)
            if os.path.islink(q):
                plan.hold_link(q, key, e)
                plan.skip(q, "symlink (옮기면 깨질 수 있음)")
            elif os.path.isfile(q) and f.endswith(".mp4"):
                plan.video(q, dst, "results", (p, dst), key, e)
            else:
                plan.skip(q, "results/<setting> 안의 mp4 가 아닌 항목")


def scan_record(plan, old, new):
    d = os.path.join(old, "record")
    for s in ls(d):
        p = os.path.join(d, s)
        if s == "train" and os.path.isdir(p) and not os.path.islink(p):
            plan.tree(p, L.train_record_dir(new), "train"); continue
        if os.path.islink(p) or not os.path.isdir(p) or not SETTING_RX.match(s):
            plan.skip(p, "record 아래가 train·<setting> 이 아님"); continue
        key = plan.setting(old, new, s)
        dst, res = L.record_dir(new, s), L.results_dir(new, s)
        vids = (os.path.join(p, "gen", "videos"), os.path.join(p, "videos"))   # videos = 261118 도구가 gen/ 을 펼친 CogVideoX
        lats = (os.path.join(p, "gen", "latents"), os.path.join(p, "latents"))
        e = plan.names(old, new, s)
        for v in vids:
            for f in ls(v):                                 # plan.walk 는 symlink 를 건너뛰므로 여기서 먼저 봄
                if f.endswith(".mp4") and os.path.islink(os.path.join(v, f)):
                    plan.hold_link(os.path.join(v, f), key, e)
        for q in plan.walk(p):
            rel = os.path.relpath(q, p); parts = rel.split(os.sep); top = parts[0]
            if os.path.dirname(q) in vids and q.endswith(".mp4"):
                plan.video(q, res, "gen_video", (os.path.dirname(q), res), key, e)
            elif e["names"] and os.path.dirname(q) in lats and q.endswith(".pt"):
                nn = e["names"].get(parts[-1][:-3] + ".mp4")                       # latent 이름 = 영상 이름 (gen.py latents/<vid>.pt)
                ld = os.path.join(dst, os.path.dirname(rel))
                if nn:
                    plan.add(q, os.path.join(ld, nn[:-4] + ".pt"), "latent", (os.path.dirname(q), ld), key, lname=parts[-1], rec=e)
                else:
                    plan.skip(q, "latent 의 영상을 list.csv 에서 찾을 수 없어 새 이름을 정할 수 없음")
            elif e["names"] and (top == "vjs" or top.startswith("vjs_")) and len(parts) > 1 and parts[-1] != "source.json":
                plan.stale(e, f"{top}: 옛 id 의 점수를 치움, 다시 재야 함")
                plan.add(q, os.path.join(dst, STALE, rel), "aside", (p, dst), key, rec=e)
            elif top == "videophy" and len(parts) > 1 and parts[1].startswith("videophy"):   # videophy_tmp_sa/… 안의 파일도 그 bench 의 것
                plan.add(q, os.path.join(dst, rel), "record", (p, dst), key, pre="videophy2" if parts[1].startswith("videophy2") else "videophy", rec=e)
            else:
                if rel in ("gen_conf.json", os.path.join("gen", "gen_conf.json")):
                    plan.check_wrapper(q, os.path.join(dst, rel), e)
                plan.add(q, os.path.join(dst, rel), "record", (p, dst), key)


def scan_eval(plan, old, new):
    d = os.path.join(old, "eval")
    for name in ls(d):
        p = os.path.join(d, name)
        if name == "train" and os.path.isdir(p) and not os.path.islink(p):
            plan.tree(p, L.train_eval_dir(new), "train")
        elif name == L.TOPIC and os.path.isdir(p) and not os.path.islink(p):
            for bench in ls(p):
                b = os.path.join(p, bench)
                if os.path.islink(b) or not os.path.isdir(b):
                    plan.skip(b, "eval/physical_aware 아래가 <bench> 폴더가 아님"); continue
                for s in ls(b):
                    q = os.path.join(b, s)
                    if os.path.islink(q) or not os.path.isdir(q) or not SETTING_RX.match(s):
                        plan.skip(q, "eval/physical_aware/<bench> 아래가 <setting> 폴더가 아님"); continue
                    key = plan.setting(old, new, s)
                    dst = L.eval_dir(new, bench, s)
                    e = plan.names(old, new, s)
                    if e["names"] and bench in STALE_BENCH:
                        plan.stale(e, f"eval {bench}: 옛 id 의 점수를 치움, 다시 재야 함")
                        plan.tree(q, os.path.join(e["record"], STALE, f"eval_{bench}"), "aside", key, rec=e)
                        continue
                    if e["names"] and bench not in SCORE_BENCH:
                        plan.notes.append(f"평가 폴더 {plan.rel(q)}: 옛 video id 가 있는지 확인하지 않음 (규칙에 없는 bench)")
                    plan.claims.setdefault(dst, set()).add(key)
                    if bench in SCORE_BENCH:
                        e["eval"][bench] = dst
                    plan.tree(q, dst, "eval", key, dst, pre=bench if bench in SCORE_BENCH else None, rec=e)
        else:
            plan.skip(p, "eval 아래가 train·physical_aware 가 아님")


def is_level(name):
    if "=" not in name:
        return False
    k, v = name.split("=", 1)
    return bool(v) and (k == "seed" or k in L.KEY_ORDER)


def scan_method(plan, old, new):
    """method 폴더 아래를 k=v 단계로 내려가며 results·eval·record 가 있는 곳을 찾음."""
    names = ls(old)
    if any(n in ("results", "eval", "record") for n in names):
        plan.mdirs[old] = new
    for n in names:
        p = os.path.join(old, n)
        if n in ("results", "eval", "record") and os.path.isdir(p) and not os.path.islink(p):
            {"results": scan_results, "eval": scan_eval, "record": scan_record}[n](plan, old, new)
        elif is_level(n) and os.path.isdir(p) and not os.path.islink(p):
            scan_method(plan, p, os.path.join(new, n))
        else:
            plan.skip(p, "설정 폴더 규칙 (k=v, wd_layout.KEY_ORDER) 밖의 항목")


# ---- rw 캐시 이름 (--train_list) ----
def norm_clip(root, p):
    return os.path.normpath(os.path.relpath(p, root) if os.path.isabs(p) else p)


def read_clips(root, path, cols):
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        col = next((c for c in cols if c in (r.fieldnames or [])), None)
        if col is None:
            return None
        return [norm_clip(root, row[col]) for row in r if row.get(col)]


def load_train_list(root, path, pairs):
    """목록 지문·clip 경로. 앞선 실행에서 목록 파일이 옮겨졌으면 새 자리에서 읽음 (같은 명령을 다시 돌릴 수 있게)."""
    p = os.path.abspath(path)
    if not os.path.isfile(p):
        for old, new in sorted(pairs.items(), key=lambda x: -len(x[0])):
            if p == old or p.startswith(old + "/"):
                p = new + p[len(old):]; break
    if not os.path.isfile(p):
        raise SystemExit(f"[migrate_261119] --train_list 파일이 없음: {path}")
    clips = read_clips(root, p, ("path", "video"))
    if not clips:
        raise SystemExit(f"[migrate_261119] --train_list 에 path·video 열이나 clip 이 없음: {path}")
    with open(p, "rb") as f:
        h = hashlib.sha256(f.read()).hexdigest()[:8]
    return {"hash": h, "clips": set(clips), "n": len(clips)}


def rw_new_name(plan, rw_dir, name, train):
    """이름을 바꿀 캐시면 새 이름, 아니면 None (이유는 notes 에)."""
    if train is None or "_list=" in name:
        return None
    m = RW_NAME_RX.match(name)
    lst = os.path.join(rw_dir, "list.csv")
    why = None
    if not m:
        why = "B9_RW_NAME 꼴이 아님"
    elif not os.path.isfile(lst):
        why = "list.csv 없음"
    else:
        clips = read_clips(plan.root, lst, ("video", "path"))
        if not clips or len(clips) != len(set(clips)) or set(clips) != train["clips"]:
            why = "list.csv 의 clip 경로가 --train_list 와 다름"
        elif m[1].isdigit() and int(m[1]) != len(clips):
            why = f"이름의 clips={m[1]} 과 list.csv 의 {len(clips)} 줄이 다름"
    if why:
        plan.notes.append(f"rw 이름 그대로: {plan.rel(rw_dir)} ({why})")
        return None
    return f"{name}_list={train['hash']}"


def scan_data(plan, src, dst, train):
    rw_root = os.path.join(src, L.TOPIC, "rw")
    renames = {}
    for name in ls(rw_root):
        p = os.path.join(rw_root, name)
        if os.path.isdir(p) and not os.path.islink(p):
            nn = rw_new_name(plan, p, name, train)
            if nn:
                renames[p] = os.path.join(dst, L.TOPIC, "rw", nn)
    for p in plan.walk(src):
        hit = next((r for r in renames if p.startswith(r + "/")), None)
        if hit:
            plan.add(p, os.path.join(renames[hit], os.path.relpath(p, hit)), "data", (hit, renames[hit]))
        else:
            plan.add(p, os.path.join(dst, os.path.relpath(p, src)), "data", (src, dst))


def scan_new_rw(plan, train):
    """앞선 실행에서 이미 새 자리로 옮긴 rw 캐시의 이름만 바꿈."""
    base = os.path.join(plan.w, plan.mode, EXP)
    for ck in ls(base):
        rw_root = os.path.join(base, ck, "_data", L.TOPIC, "rw")
        for name in ls(rw_root):
            p = os.path.join(rw_root, name)
            if os.path.isdir(p) and not os.path.islink(p):
                nn = rw_new_name(plan, p, name, train)
                if nn:
                    plan.add(p, os.path.join(rw_root, nn), "rw_rename", (p, os.path.join(rw_root, nn)), kind="dir")


def is_ckpt_dir(path):
    return any(n in SHARED or n in L.METHODS for n in ls(path))


def scan_workdir(plan, train):
    for name in ls(plan.w):
        p = os.path.join(plan.w, name)
        if name in (MIG, "_analysis", ".gitkeep"):
            continue
        if name in ("online", "offline"):
            for c in ls(p):
                if c not in ("exp_main", "exp_smoke"):
                    plan.skip(os.path.join(p, c), R_OLD if c == L.TOPIC else R_UNKNOWN, keep=False)
        elif name in ("main_results", "exp_add", "exp_main"):
            for c in ls(p):
                plan.skip(os.path.join(p, c), R_TOPIC if c == "jepa_openvid" else R_OLD, keep=False)
        elif name == "jepa_score":
            plan.skip(p, R_TOPIC, keep=False)
        elif os.path.islink(p) or not os.path.isdir(p) or not is_ckpt_dir(p):
            plan.skip(p, R_UNKNOWN, keep=False)
        else:
            plan.ckpts.add(name)
            new_ck = os.path.join(plan.w, plan.mode, EXP, name)
            for c in ls(p):
                q = os.path.join(p, c)
                if os.path.islink(q) or not os.path.isdir(q):
                    plan.skip(q, "<ckpt> 아래가 method·_tables·_runs·_data 폴더가 아님")
                elif c == "_data":
                    scan_data(plan, q, os.path.join(new_ck, c), train)
                elif c in SHARED:
                    plan.tree(q, os.path.join(new_ck, c), "shared")
                elif c in L.METHODS:
                    scan_method(plan, q, os.path.join(new_ck, c))
                else:
                    plan.skip(q, "모르는 method 폴더 (wd_layout.METHODS 에 없음)")
    if train is not None:
        scan_new_rw(plan, train)


# ---- 충돌 판정 ----
def gen_path(new_mdir, prompt):
    return os.path.join(new_mdir, "record", prompt, "generation.txt")


def read_gen(path):
    with open(path, encoding="utf-8") as f:
        return f.read().strip()


def same_file(a, b):
    return os.path.isfile(a) and os.path.isfile(b) and not os.path.islink(b) and filecmp.cmp(a, b, shallow=False)


def conflict(item, reason):
    item.update(status="conflict", reason=reason)


def resolve_generation(plan):
    """같은 results/<prompt_name> 으로 오는 setting 의 generation 값이 다르면 섞지 않음. 이미 있는 generation.txt 와 같은 것만 통과."""
    by = {}
    for key, st in plan.settings.items():
        by.setdefault(gen_path(st["new_mdir"], st["prompt"]), []).append(key)
    for path, keys in by.items():
        have = read_gen(path) if os.path.isfile(path) else None
        vals = {plan.settings[k]["g"] for k in keys}
        for k in keys:
            st = plan.settings[k]
            if have is not None and st["g"] != have:
                st["skip"] = f"generation 값이 다름: {st['g']} (이미 있는 generation.txt = {have})"
            elif have is None and len(vals) > 1:
                st["skip"] = f"같은 results/{st['prompt']} 에 generation 값이 다른 setting 이 옴: {sorted(vals)}"
    for it in plan.items:
        if it["setting"] and plan.settings[it["setting"]]["skip"]:
            conflict(it, plan.settings[it["setting"]]["skip"])


def resolve_claims(plan):
    """prompt 묶음이 달라도 N 이 같으면 (vp10 · vp2_10) 같은 평가 폴더가 되므로 섞지 않음."""
    for it in plan.items:
        if it["status"] == "move" and it["claim"] and len(plan.claims[it["claim"]]) > 1:
            names = sorted(s for _, s in plan.claims[it["claim"]])
            conflict(it, f"같은 평가 폴더로 오는 setting 이 여럿: {names}")


def resolve_files(plan):
    by = {}
    for it in plan.items:
        if it["status"] == "move" and not plan.inside(it["dst"]):
            conflict(it, R_UNSAFE)
        if it["status"] == "move":
            by.setdefault(it["dst"], []).append(it)
    for dst, its in by.items():
        its.sort(key=lambda i: i["cat"] == "gen_video")     # results 의 영상이 먼저: record/gen/videos 는 results 에 없을 때만 옮김
        if os.path.lexists(dst):
            for it in its:
                if it["kind"] == "dir":
                    conflict(it, "목적지 폴더가 이미 있음")
                elif same_file(it["src"], dst):
                    it.update(status="duplicate", reason="목적지에 같은 내용이 있어 옛 자리에 그대로 둠")
                else:
                    conflict(it, "목적지에 내용이 다른 파일이 있음")
        elif len(its) > 1 and its[0]["vname"]:              # 같은 새 이름의 영상: 첫 영상을 옮기고, 내용이 다른 나머지는 충돌로 옛 자리에 둠
            for o in its[1:]:
                if same_file(its[0]["src"], o["src"]):
                    o.update(status="duplicate", reason=f"같은 내용을 {plan.rel(its[0]['src'])} 에서 옮기므로 옛 자리에 그대로 둠")
                else:
                    conflict(o, f"같은 새 이름에 내용이 다른 영상: 첫 영상 {plan.rel(its[0]['src'])} 만 옮김")
        elif len(its) > 1:
            if all(same_file(its[0]["src"], o["src"]) for o in its[1:]):
                for o in its[1:]:
                    o.update(status="duplicate", reason=f"같은 내용을 {plan.rel(its[0]['src'])} 에서 옮기므로 옛 자리에 그대로 둠")
            else:
                for it in its:
                    conflict(it, "같은 목적지로 오는 파일의 내용이 서로 다름")


def resolve_holds(plan):
    """옛 자리에 남는 영상이 있는 setting 은 results·record·eval 을 함께 둠. 둔 setting 의 영상이 다른 setting 의 '첫 영상' 이었을 수 있어 안정될 때까지 다시 판정."""
    base = [(it, it["status"], it["reason"]) for it in plan.items]
    while True:
        for it, st, why in base:
            it.update(status=st, reason=why)
            if st == "move" and it["src"] in plan.causes:
                conflict(it, plan.causes[it["src"]])
            elif st == "move" and it["setting"] in plan.holds:
                it.update(status="held", reason=plan.holds[it["setting"]])
        resolve_files(plan)
        new = [it for it in plan.items if (it["vname"] or it["lname"]) and it["status"] == "conflict" and it["setting"] not in plan.holds and not plan.settings[it["setting"]]["skip"]]
        if not new:
            return
        for it in new:
            plan.causes[it["src"]] = it["reason"]
            plan.holds[it["setting"]] = f"{'영상 ' + it['vname'] if it['vname'] else 'latent ' + it['lname']} 충돌로 setting 을 함께 둠 ({it['reason']})"


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def score_ids_exact(plan, rec, e, pre):
    """VideoPhy 점수의 id 를 고쳐도 되는지: 지문의 모든 영상이 옛 results 에 있고, sha256 이 같고, 새 이름으로 1:1 이며, 점수 csv 의 id 가 모두 지문 안에 있을 때만."""
    try:
        with open(os.path.join(rec, "videophy", f"{pre}_fingerprint.json"), encoding="utf-8") as f:
            vids = json.load(f)["videos"]
        new = []
        for vp, fp in vids.items():
            p = os.path.normpath(vp if os.path.isabs(vp) else os.path.join(plan.root, vp))
            n = os.path.basename(p)
            if os.path.dirname(p) != e["old_results"] or n not in e["live"] or not os.path.isfile(p) or fp.get("sha256") != file_sha(p):
                return False
            new.append(e["live"][n])
        if not new or len(set(new)) != len(new):
            return False
        col, pcol = SCORE_COLS[pre]
        keys = {os.path.abspath(os.path.join(plan.root, k)) for k in vids}
        for t in ("sa", "pc"):
            q = os.path.join(rec, "videophy", f"{pre}_{t}.csv")
            if os.path.isfile(q):
                with open(q, newline="", encoding="utf-8") as f:
                    if any(len(r) > col and r[pcol] != "videopath" and os.path.abspath(os.path.join(plan.root, r[pcol])) not in keys for r in csv.reader(f)):
                        return False
    except (OSError, KeyError, ValueError, AttributeError, csv.Error):
        return False
    return True


def resolve_scores(plan):
    """영상 판정이 끝난 뒤: 옮겨지는 영상 표를 만들고, VideoPhy 점수를 id 만 고칠지 치울지 정함."""
    for it in plan.items:
        if it["vname"] and it["status"] in ("move", "duplicate"):
            it["rec"]["live"][it["vname"]] = os.path.basename(it["dst"])
            plan.vmap.setdefault(os.path.dirname(it["src"]), {})[it["vname"]] = it["dst"]
        elif it["lname"] and it["status"] in ("move", "duplicate"):
            plan.vmap.setdefault(os.path.dirname(it["src"]), {})[it["lname"]] = it["dst"]
    moving = {it["src"] for it in plan.items if it["status"] == "move"}
    for c in plan.wrappers:
        if c["src"] in moving:
            c["rec"]["confirm"][c["conf"]] = {k: c[k] for k in ("src", "conf", "backup", "old", "new")}
    active = {id(it["rec"]) for it in plan.items if it["rec"] is not None and it["status"] == "move"}
    plan.remeasure = [x for x in plan.remeasure if any(id(e) in active and e["record"] == x[0] for e in plan.records.values())]   # 건너뛴 setting 은 점수를 건드리지 않음
    for rec, e in plan.records.items():
        pres = {it["pre"] for it in plan.items if it["pre"] and it["rec"] is e} if id(e) in active else set()
        for pre in sorted(pres):
            if pre not in e["exact"]:                       # 끊긴 뒤에는 처음 판정을 그대로 씀 (지문·영상이 이미 옮겨졌을 수 있음)
                e["exact"][pre] = bool(e["names"]) and score_ids_exact(plan, rec, e, pre)
            if e["exact"][pre] or not e["names"]:
                continue
            plan.stale(e, f"{pre}: id ↔ 파일 대응을 확인할 수 없어 점수를 치움, 다시 평가해야 함")
            for it in plan.items:
                if it["pre"] == pre and it["rec"] is e and it["status"] == "move":
                    base, sub = (e["eval"][pre], f"eval_{pre}") if it["cat"] == "eval" else (os.path.join(e["record"], "videophy"), "videophy")
                    it["dst"] = os.path.join(e["record"], STALE, sub, os.path.relpath(it["dst"], base))
                    it["claim"] = None
                    if not plan.inside(it["dst"]):
                        conflict(it, R_UNSAFE)
                    elif os.path.lexists(it["dst"]):
                        conflict(it, "치울 자리에 이미 파일이 있음")


def build_pairs(plan):
    """다시 쓰기 표. 하나도 못 옮긴 묶음·건너뛴 파일은 옛 경로 그대로 (old → old) 로 적어 긴 경로가 먼저 잡히게 함."""
    groups, moved_mdirs = {}, set()
    for it in plan.items:
        live = it["status"] in ("move", "duplicate")
        groups[it["group"]] = groups.get(it["group"], False) or live
        if not live:
            plan.keep.add(it["src"])
        elif it["status"] == "move":
            for old in plan.mdirs:
                if it["src"].startswith(old + "/"):
                    moved_mdirs.add(old)
    for (old, new), live in groups.items():
        plan.pairs[old] = new if live else old
    for old in moved_mdirs:
        plan.pairs[old] = plan.mdirs[old]
    for p in plan.keep:
        plan.pairs[p] = p
    for key, st in plan.settings.items():
        if not st["skip"] and any(i["setting"] == key and i["status"] == "move" for i in plan.items):
            path = gen_path(st["new_mdir"], st["prompt"])
            if plan.inside(path):
                plan.gen_files[path] = st["g"]
            else:
                plan.unsafe.append(path)


def build(root, mode, train, state=None):
    plan = Plan(root, mode, state)
    scan_workdir(plan, train)
    resolve_generation(plan); resolve_claims(plan); resolve_holds(plan); resolve_scores(plan); build_pairs(plan)
    return plan


# ---- 경로 다시 쓰기 (261118 도구와 같은 방식: 절대·ROOT 상대 경로, 경로 조각 경계에서만) ----
def path_regex(root, pairs):
    mp = {}
    for old, new in pairs.items():
        mp[old] = new
        mp[os.path.relpath(old, root)] = os.path.relpath(new, root)
    if not mp:
        return None, {}
    keys = sorted(mp, key=len, reverse=True)
    return re.compile(r"(?<![\w./-])(" + "|".join(re.escape(k) for k in keys) + r")(?=$|[/\"',\s\]\)}:;|@])", re.M), mp


def video_lookup(root, vmap):
    """옛 영상 폴더 (절대·ROOT 상대) → {옛 이름: 새 경로 (같은 꼴)}."""
    vm = {}
    for d, names in vmap.items():
        vm[d] = names
        vm[os.path.relpath(d, root)] = {n: os.path.relpath(p, root) for n, p in names.items()}
    return vm


def rewrite_text(path, rx, mp, vm=None):
    """→ (바꾼 개수, 새 글). 읽을 수 없거나 너무 크면 (0, None). 영상 폴더 뒤의 파일 이름은 새 이름으로 (이름에 쉼표가 있을 수 있어 .mp4 까지 읽음)."""
    try:
        if os.path.getsize(path) > MAX_TEXT:
            return 0, None
        with open(path, encoding="utf-8", newline="") as f:
            s = f.read()
    except (UnicodeDecodeError, OSError):
        return 0, None
    out, pos, n = [], 0, 0
    for m in rx.finditer(s):
        if m.start() < pos:
            continue
        old, new, end = m.group(1), mp[m.group(1)], m.end()
        names = (vm or {}).get(old)
        if names and s[end:end + 1] == "/":
            for ext in (".mp4", ".pt"):
                i = s.find(ext, end, end + 400)
                hit = names.get(s[end + 1:i + len(ext)]) if i > 0 else None
                if hit:
                    new, end = hit, i + len(ext)
                    break
        n += s[m.start():end] != new
        out += [s[pos:m.start()], new]
        pos = end
    if not n:
        return 0, None
    out.append(s[pos:])
    return n, "".join(out)


def text_files(p):
    if os.path.isfile(p):
        return [p] if p.endswith(TXT_EXT) else []
    return [os.path.join(dp, f) for dp, _, fs in os.walk(p) for f in fs if f.endswith(TXT_EXT)]


def ckpt_refs(plan):
    """LoRA .json 이 옮길 _data 경로를 입력 식별자로 적어 둔 곳 (train.py idents data.path). ckpt 는 고치지 않고 보고만."""
    olds = sorted({os.path.join(plan.w, c, "_data") for c in plan.ckpts if any(i["cat"] == "data" and i["status"] == "move" and i["src"].startswith(os.path.join(plan.w, c, "_data") + "/") for i in plan.items)})
    if not olds:
        return []
    needles = olds + [plan.rel(o) for o in olds]
    out = []
    for dp, _, fs in os.walk(os.path.join(plan.root, "ckpt", "lora_ckpt")):
        for f in fs:
            if f.endswith(".json"):
                q = os.path.join(dp, f)
                try:
                    with open(q, encoding="utf-8") as g:
                        s = g.read()
                except (UnicodeDecodeError, OSError):
                    continue
                if any(n in s for n in needles):
                    out.append(q)
    return out


# ---- 기록 ----
def mig_dir(root):
    return os.path.join(root, "workdir", MIG)


def load_state(root):
    p = os.path.join(mig_dir(root), "state.json")
    if not os.path.isfile(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def save_state(root, mode, pairs, videos, records):
    d = mig_dir(root); os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "state.json")
    with open(p + ".tmp", "w", encoding="utf-8") as f:
        json.dump({"root": root, "mode": mode, "pairs": pairs, "videos": videos, "records": records}, f, ensure_ascii=False, indent=0, sort_keys=True)
        f.flush(); os.fsync(f.fileno())
    os.replace(p + ".tmp", p)


def merge_videos(old, new):
    out = {d: dict(v) for d, v in old.items()}
    for d, v in new.items():
        out.setdefault(d, {}).update(v)
    return out


def merge_records(old, plan):
    keys = ("record", "results", "old_results", "names", "live", "exact", "eval", "confirm")
    return {**old, **{r: {k: e[k] for k in keys} for r, e in plan.records.items() if e["names"] or e["confirm"]}}


def merge_pairs(old, new):
    """앞선 실행에서 옮긴 경로의 대응은 이번에 옮길 것이 없어도 (old → old) 유지."""
    out = dict(old)
    for k, v in new.items():
        if k == v and out.get(k, k) != k:
            continue
        out[k] = v
    return out


class MoveLog:
    def __init__(self, root):
        self.root = root
        self.path = os.path.join(mig_dir(root), "moves.tsv")

    def write(self, status, kind, src, dst, note=""):
        new = not os.path.exists(self.path)
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f, delimiter="\t", lineterminator="\n")
            if new:
                w.writerow(LOG_HDR)
            w.writerow([now(), status, kind, os.path.relpath(src, self.root) if src else "", os.path.relpath(dst, self.root) if dst else "", note])
            f.flush(); os.fsync(f.fileno())

    def rows(self):
        if not os.path.isfile(self.path):
            return []
        with open(self.path, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f, delimiter="\t"))


def confirm_text(c):
    return f"wrapper_sha {c['old']} ≠ 지금 vrepa_gen.py {c['new']}: 값을 고치지 않음, 옛 코드와 비교해 owner 가 확인해야 함 (그때까지 check_conf·reuse_check 는 멈춤)"


def write_report(plan):
    p = os.path.join(mig_dir(plan.root), f"report_{datetime.datetime.now():%y%m%d_%H%M%S}.tsv")
    rows = [[i["status"], plan.rel(i["src"]), plan.rel(i["dst"]), i["reason"]] for i in plan.items if i["status"] not in ("move", "done")]
    rows += [["not_migrated", plan.rel(n["path"]), "", f"{n['reason']} (파일 {n['files']})"] for n in plan.nm]
    rows += [["re_measure", plan.rel(d), "", what] for d, what in plan.remeasure]
    rows += [["needs_confirmation", plan.rel(c["conf"]), plan.rel(c["backup"]), confirm_text(c)] for c in plan.confirm]
    with open(p + ".tmp", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n"); w.writerow(["status", "src", "dst", "reason"]); w.writerows(rows)
    os.replace(p + ".tmp", p)
    return p


def running_experiments():
    try:
        out = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
    except OSError:
        return []
    return [ln for ln in out.splitlines() if re.match(r"^\S*bash\s.*\brun_\w+\.sh", ln)]


# ---- 실제 옮기기 ----
def write_generation(path, value):
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        f.write(value + "\n")
    os.replace(path + ".tmp", path)


def move_items(plan, log):
    n = failed = 0
    for it in plan.items:
        if it["status"] != "move":
            continue
        src, dst = it["src"], it["dst"]
        if not plan.inside(dst):                       # 계획 뒤에 symlink 가 생겼을 때도 쓰지 않음
            conflict(it, R_UNSAFE); log.write("conflict", it["kind"], src, dst, it["reason"]); continue
        if os.path.lexists(dst):                       # 계획 뒤에 생긴 파일: os.rename 은 덮어쓰므로 바로 앞에서 다시 봄
            conflict(it, "옮기는 사이 목적지에 파일이 생김"); log.write("conflict", it["kind"], src, dst, it["reason"]); continue
        log.write("begin", it["kind"], src, dst)
        try:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.rename(src, dst)
        except OSError as e:
            it.update(status="failed", reason=str(e)); failed += 1
            log.write("failed", it["kind"], src, dst, str(e)); continue
        it["status"] = "done"; n += 1
        log.write("done", it["kind"], src, dst)
    return n, failed


def backup_confs(plan, records, log):
    """옮기기 전에 옛 gen_conf.json 을 새 record 폴더에 그대로 복사 (이미 있으면 두지 않음). 원본의 값은 고치지 않음."""
    for e in records.values():
        for c in e.get("confirm", {}).values():
            if os.path.lexists(c["backup"]) or not os.path.isfile(c["src"]):
                continue
            if not plan.inside(c["backup"]):
                plan.unsafe.append(c["backup"]); log.write("conflict", "gen_conf", c["src"], c["backup"], R_UNSAFE); continue
            os.makedirs(os.path.dirname(c["backup"]), exist_ok=True)
            shutil.copy2(c["src"], c["backup"] + ".tmp"); os.replace(c["backup"] + ".tmp", c["backup"])
            log.write("needs_confirmation", "gen_conf", c["src"], c["backup"], confirm_text(c))


def write_atomic(path, write):
    tmp = path + ".migrate261119.tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        write(f)
    shutil.copystat(path, tmp); os.replace(tmp, path)


def moved_dsts(root, log):
    """moves.tsv 기준으로 이 도구가 실제로 옮긴 목적지 (앞선 실행 포함). done 이 있거나, begin 뒤 끊겼어도 src 가 없고 dst 가 있으면 옮긴 것. 이동을 거부한 목적지는 들지 않음."""
    rows = log.rows()
    out = {r["dst"] for r in rows if r["status"] == "done"}
    out |= {r["dst"] for r in rows if r["status"] == "begin" and not os.path.lexists(os.path.join(root, r["src"])) and os.path.lexists(os.path.join(root, r["dst"]))}
    return {os.path.normpath(os.path.join(root, d)) for d in out}


def fix_video_col(path, live, results, entry, log, moved, col="video", key=os.path.basename):
    """옮긴 csv 의 영상 열을 새 이름으로. 영상이 실제로 새 자리에 있는 줄만 고치고, 이미 고친 줄은 그대로."""
    if path not in moved or not os.path.isfile(path):
        return
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if not rows or col not in rows[0]:
        return
    i, n = rows[0].index(col), 0
    for r in rows[1:]:
        new = live.get(key(r[i])) if len(r) > i else None
        if new and os.path.isfile(os.path.join(results, new)):
            r[i] = entry(new); n += 1
    if n:
        write_atomic(path, lambda f: csv.writer(f).writerows(rows))
        log.write("fix", "video_col", path, path, f"{n} 줄")


def fix_records(plan, records, log):
    """list.csv·captions.csv·gen_log.csv·per_video·vjs/source.json 을 새 영상 자리에 맞춤. 여러 번 돌려도 같은 결과."""
    root = plan.root
    moved = moved_dsts(root, log)                      # 이동이 거부되어 원래 있던 목적지 파일은 고치지 않음
    for e in records.values():
        rec, res, live = e["record"], e["results"], e["live"]
        if not plan.inside(rec):
            continue
        for out in (os.path.join(rec, "gen"), rec):
            fix_video_col(os.path.join(out, "list.csv"), live, res, lambda n, o=out: VO.list_entry(o, res, n[:-4]), log, moved)
            fix_video_col(os.path.join(out, "gen_log.csv"), live, res, lambda n: n[:-4], log, moved, col="id", key=lambda v: v + ".mp4")
        fix_video_col(os.path.join(rec, "captions.csv"), live, res, lambda n: n, log, moved)
        for pre, ok in e["exact"].items():
            if ok and pre in e["eval"]:
                fix_video_col(os.path.join(e["eval"][pre], f"{pre}_per_video.csv"), live, res, lambda n: n, log, moved)
        for d in ls(rec):
            p = os.path.join(rec, d, "source.json")
            if (d == "vjs" or d.startswith("vjs_")) and p in moved and os.path.isfile(p):
                with open(p, encoding="utf-8") as f:
                    src = json.load(f)
                want = os.path.relpath(res, root)
                if src.get("data_root") != want:
                    src["data_root"] = want
                    write_atomic(p, lambda f: json.dump(src, f, ensure_ascii=False, indent=1))
                    log.write("fix", "source_json", p, p, f"data_root = {want}")


def rewrite_moved(plan, log, pairs, videos):
    """moves.tsv 의 모든 목적지 (앞선 실행 포함) 를 다시 씀: 끊긴 뒤 같은 명령으로 이어도 빠지는 파일이 없음. 바꿀 것이 없으면 쓰지 않음."""
    rx, mp = path_regex(plan.root, pairs)
    if rx is None:
        return 0, 0
    vm = video_lookup(plan.root, videos)
    targets = set()
    for p in moved_dsts(plan.root, log):
        if os.path.exists(p) and plan.inside(p):
            targets.update(text_files(p))
    nfile = big = 0
    for f in sorted(targets):
        if os.path.getsize(f) > MAX_TEXT:
            big += 1; continue
        n, t = rewrite_text(f, rx, mp, vm)
        if n:
            write_atomic(f, lambda g: g.write(t)); nfile += 1
            log.write("rewrite", "text", f, f, f"{n} 곳")
    return nfile, big


def prune_empty(plan, log):
    """옮겨서 빈 옛 폴더만 지움 (rmdir: 안에 무엇이라도 남아 있으면 실패하고 그대로 둠)."""
    for r in log.rows():
        if r["status"] != "begin" or r["kind"] != "file":
            continue
        d = os.path.dirname(os.path.join(plan.root, r["src"]))
        while d.startswith(plan.w + "/"):
            try:
                os.rmdir(d)
            except OSError:
                break
            d = os.path.dirname(d)


def stale_refs(plan, log):
    """다시 쓰기 뒤에도 옛 <ckpt> 경로가 남은 글 파일 수 (다른 ROOT 에서 적힌 절대 경로 등)."""
    cks = sorted(plan.ckpts)
    if not cks:
        return 0
    rx = re.compile(r"(?<![\w.-])workdir/(?:" + "|".join(re.escape(c) for c in cks) + r")/")
    n = 0
    for r in log.rows():
        if r["status"] == "done" and r["kind"] == "file" and r["dst"].endswith(TXT_EXT):
            p = os.path.join(plan.root, r["dst"])
            try:
                if os.path.getsize(p) <= MAX_TEXT:
                    with open(p, encoding="utf-8") as f:
                        n += bool(rx.search(f.read()))
            except (OSError, UnicodeDecodeError):
                pass
    return n


# ---- 출력 ----
def print_plan(plan):
    for it in plan.items:
        tag = {"move": "plan", "duplicate": "duplicate", "conflict": "conflict", "held": "held"}[it["status"]]
        tail = f"  ({it['reason']})" if it["reason"] else ""
        print(f"[{tag}] {plan.rel(it['src'])} -> {plan.rel(it['dst'])}{tail}")
    for p, v in sorted(plan.gen_files.items()):
        if not os.path.exists(p):
            print(f"[generation] {plan.rel(p)} = {v}")
    for n in plan.nm:
        print(f"[not_migrated] {plan.rel(n['path'])} (파일 {n['files']}): {n['reason']}")
    for d, what in plan.remeasure:
        print(f"[re_measure] {plan.rel(d)}: {what}")
    for c in plan.confirm:
        print(f"[needs_confirmation] {plan.rel(c['conf'])}: {confirm_text(c)} · 사본 {plan.rel(c['backup'])}")
    for p in plan.unsafe:
        print(f"[conflict] {plan.rel(p)}: {R_UNSAFE}")
    for s in plan.notes:
        print(f"[note] {s}")


def summarize(plan):
    c = {}
    for it in plan.items:
        c[it["status"]] = c.get(it["status"], 0) + 1
    print(f"[migrate_261119] 요약: 옮길 파일 {c.get('move', 0)} · 같은 내용이라 둠 {c.get('duplicate', 0)} · 충돌 {c.get('conflict', 0)} · 함께 둠 {c.get('held', 0)} · "
          f"옮기지 않음 {len(plan.nm)} 항목 (파일 {sum(n['files'] for n in plan.nm)}) · 다시 재야 할 점수 {len(plan.remeasure)} 묶음 · 확인 필요 gen_conf {len(plan.confirm)}")
    by = {}
    for n in plan.nm:
        b = by.setdefault(n["reason"], [0, 0]); b[0] += 1; b[1] += n["files"]
    for r, (k, f) in sorted(by.items(), key=lambda x: -x[1][1]):
        print(f"  옮기지 않음: {k} 항목, 파일 {f} — {r}")
    return c.get("conflict", 0) + len(plan.unsafe)


def main(argv=None):
    ap = argparse.ArgumentParser(description="workdir 2026-11-18 구조 → 2026-11-19 구조 (기본 DRY_RUN)")
    ap.add_argument("--mode", required=True, choices=["online", "offline"], help="옛 폴더에는 어디서 만들었는지 적혀 있지 않아 직접 지정")
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--train_list", default="", help="학습 목록 csv: rw 캐시 이름에 _list=<8 hex> 를 붙임")
    ap.add_argument("--apply", action="store_true", help="실제로 옮김 (없으면 계획만 출력)")
    ap.add_argument("--ignore_running", action="store_true", help="시험용 (가짜 ROOT): 돌고 있는 run_*.sh 검사를 건너뜀")
    a = ap.parse_args(argv)
    root = os.path.abspath(a.root)
    if not os.path.isdir(os.path.join(root, "workdir")):
        print(f"[migrate_261119] workdir 없음: {root}", file=sys.stderr); return 2
    state = load_state(root)
    if state and (state.get("mode") != a.mode or state.get("root") != root):
        print(f"[migrate_261119] 앞선 실행과 mode·ROOT 가 다름 ({state.get('mode')}, {state.get('root')}) → 같은 값으로 이어서", file=sys.stderr); return 2
    old_pairs = (state or {}).get("pairs", {})
    try:
        train = load_train_list(root, a.train_list, old_pairs) if a.train_list else None
    except SystemExit as e:
        print(e, file=sys.stderr); return 2
    plan = build(root, a.mode, train, state)
    pairs = merge_pairs(old_pairs, plan.pairs)
    videos = merge_videos((state or {}).get("videos", {}), plan.vmap)
    records = merge_records((state or {}).get("records", {}), plan)
    plan.confirm = [c for e in records.values() for c in e.get("confirm", {}).values()]
    print(f"[migrate_261119] ROOT {root} · mode {a.mode} · {'APPLY' if a.apply else 'DRY_RUN (아무것도 쓰지 않음)'}")
    print_plan(plan)
    nconf = summarize(plan)
    refs = ckpt_refs(plan)
    if refs:
        print(f"[migrate_261119] 경고: ckpt/lora_ckpt 의 .json {len(refs)} 개가 옮길 _data 경로를 학습 입력 식별자로 적어 둠 (이 도구는 ckpt 를 고치지 않음). 예: {plan.rel(refs[0])}")
    if not a.apply:
        rx, mp = path_regex(root, pairs)
        vm = video_lookup(root, videos)
        n = sum(bool(rewrite_text(i["src"], rx, mp, vm)[0]) for i in plan.items if i["status"] == "move" and i["kind"] == "file" and i["src"].endswith(TXT_EXT)) if rx else 0
        print(f"[migrate_261119] DRY_RUN: 경로를 다시 쓸 글 파일 {n} 개. 실제로 옮기려면 --apply")
        return 1 if nconf else 0
    run = [] if a.ignore_running else running_experiments()
    if run:
        print(f"[migrate_261119] 실험 shell 이 돌고 있음 → 옮기지 않음: {run}", file=sys.stderr); return 3

    def on_term(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_term)
    if not plan.inside(mig_dir(root)):
        print(f"[migrate_261119] 기록 폴더의 실제 경로가 workdir 밖: {mig_dir(root)}", file=sys.stderr); return 2
    os.makedirs(mig_dir(root), exist_ok=True)
    save_state(root, a.mode, pairs, videos, records)   # 옮기기 전에 대응표·영상 이름 표를 먼저 남김 (끊겨도 다음 실행이 다시 씀)
    log = MoveLog(root)
    moved = failed = 0
    try:
        for p, v in sorted(plan.gen_files.items()):    # 영상보다 먼저: 끊겨도 영상이 generation.txt 없이 남지 않음
            write_generation(p, v)
        backup_confs(plan, records, log)               # gen_conf.json 이 옮겨지기 전에
        moved, failed = move_items(plan, log)
        nfile, big = rewrite_moved(plan, log, pairs, videos)
        fix_records(plan, records, log)
        prune_empty(plan, log)
    except KeyboardInterrupt:
        log.write("interrupted", "run", "", "", "중단 (같은 명령으로 이어서)")
        write_report(plan)
        print("[migrate_261119] 중단됨: 같은 명령으로 다시 실행하면 이어서 함", file=sys.stderr)
        return 130
    nconf = sum(i["status"] == "conflict" for i in plan.items) + len(plan.unsafe)
    rep = write_report(plan)
    stale = stale_refs(plan, log)
    print(f"[migrate_261119] 옮긴 파일 {moved} · 실패 {failed} · 충돌 {nconf} · 경로를 다시 쓴 글 파일 {nfile} · 너무 커서 건너뛴 글 파일 {big} · 옛 경로가 남은 글 파일 {stale}")
    print(f"[migrate_261119] 기록: {plan.rel(log.path)} · {plan.rel(rep)}")
    return 1 if (nconf or failed) else 0


if __name__ == "__main__":
    raise SystemExit(main())
