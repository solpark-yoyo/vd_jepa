"""workdir 결과 폴더 규칙 (owner 2026-11-18) — python 쪽 한 곳. shell 쪽은 shells/_paths.sh (같은 규칙; pytest 가 두 쪽 출력이 같은지 봄).

  workdir/<online|offline>/<exp_main|exp_smoke>/<ckpt>/<method>/<k=v>/…/<k=v>/seed=<S>/      (2026-11-19 사용자 지정, 환경변수 WD_MODE·WD_EXP)
      results/<prompt_name>/<prompt>_s<seed>.mp4         최종 영상은 여기에만 (prompt_name = videophy · videophy2 · phygenbench)
      eval/physical_aware/<bench>/<N>/                   bench = videophy · videophy2 · phygenbench · pgml_metrics · vjs …  (N = 344 · 10 · first10 · 590 · 160)
      eval/train/                                        학습 loss 곡선 (평가 설정과 무관)
      record/<prompt_name>/<N>/                          생성 기록 (gen log, captions.csv, videophy/ 점수·지문, vjs/ …; 영상 없음)
      record/train/                                      학습 기록 (train_log.csv, conf.json, train_settings.txt = LoRA 폴더·code 판 지문)
  <ckpt>    = ckpt/original_ckpt/ours/ 의 폴더 이름 (Wan2.2-TI2V-5B-Diffusers, CogVideoX-5b)
  <method>  = baseline (학습 없음) · base · videorepa · videorepa_released · pgml · pgml_trans · aprx_vjs · vjs_rw · vjs_rw_temporal · lpmc_trans ·
              vjs_infonce · vjs_infonce_temporal · vjs_draft · wmreward …  (code 이름 → 폴더 이름 = CODE2METHOD)
  설정 폴더 = 한 hyper-parameter 에 한 폴더 k=v. 순서 고정 = KEY_ORDER (공통 res, clips, steps, lr, rank → method 별 key → seed 마지막).
    값은 넘긴 그대로 (1e-4, 0.5). lam_mode 는 그 method 의 기본 (LAM_MODE_DEFAULT) 과 다를 때만. 학습 없는 method (NO_TRAIN) 는 설정 폴더 없이
    바로 eval/results/record (예 workdir/<ckpt>/baseline/results/<setting>/).
    code 판 지문 (옛 _t<hash>·_h<hash>) 은 폴더 이름에 넣지 않고 record/train/train_settings.txt·record/<setting>/*cond* 에 둔다.
  <eval setting> = <prompt 묶음>_seed<S>[x<seed 수>]_<H>x<W>x<T>  (prompt 묶음: vp10 = VideoPhy 344 중 34 개마다 1 (prompts_vp10.txt),
              vp344 = VideoPhy 전체, vpfirst<N> = videophy.txt 앞 N, vp2_<N> = VideoPhy-2 공식 caption N). NFE·sampler 등은 record/<setting>/ 의 cond 파일로 지킴.
  비교 표    = workdir/<ckpt>/_tables/physical_aware/<bench>/<eval setting>/<ID>[/<tag>]/
  실행 단위  = workdir/<ckpt>/_runs/physical_aware/<ID>/{eval/<ID>.json, record/log/<ID>.log, record/stage_times.csv}
  학습 data 캐시 (latent·teacher feature·학습 clip VJS) = workdir/<ckpt>/_data/physical_aware/<kind>/<name>/
  LoRA 가 아닌 분석 실험 (B1–B8, B10–B12, B16_smoke, B17 probe …) = workdir/_analysis/physical_aware/<ID>/{eval,results,record}/
"""
import argparse
import os
import re
import sys

TOPIC = "physical_aware"
COMMON_KEYS = ("res", "clips", "steps", "lr", "rank")
# method 별 key (이 순서). 짧은 이름 → 뜻:
#   alpha LoRA alpha · warmup warmup step · lam_mode λ 방식 (기본과 다를 때만) · lam λ0 · neg negative 비율 q · batch step 당 clip 수 ·
#   nneg batch 안 negative 수 · K anchor 당 positive 수 · tau InfoNCE 온도 · topk rSVD k · jT/js JEPA 창 frame 수·stride ·
#   beta/sign/group reward 가중 β·부호·그룹 · teacher/layer/ds/coef/margin VideoREPA · ncand Best-of-N 후보 수
METHOD_KEYS = ("alpha", "warmup", "lam_mode", "lam", "neg", "batch", "nneg", "K", "tau", "topk", "jT", "js",
               "beta", "sign", "group", "teacher", "layer", "ds", "coef", "margin", "ncand", "guide", "gstart", "gend", "gevery",
               "db", "G", "kl", "clip", "nfe")   # 2026-11-24 vjs_triplet_*: db = triplet DB 이름, G·kl·clip·nfe = GRPO group·KL·ratio clip·rollout step
KEY_ORDER = COMMON_KEYS + METHOD_KEYS
CODE2METHOD = {
    "baseline": "baseline", "base": "base", "repa": "videorepa", "videorepa": "videorepa",
    "aprx_vjs_loss": "aprx_vjs", "vjs_rw": "vjs_rw", "vjs_rw_contrastive": "vjs_rw_temporal", "vjs_draft": "vjs_draft",
    "pgml_loss": "pgml", "pgml_trans_loss": "pgml_trans", "ours_trans_loss": "lpmc_trans",
    "vjs_infonce": "vjs_infonce", "vjs_infonce_temporal": "vjs_infonce_temporal", "wmreward_bon": "wmreward", "physvid": "physvid", "vjs_guidance": "vjs_guidance",
    "vjs_rank": "vjs_rank", "bon_base": "bon_base", "bon_wmreward": "bon_wmreward", "bon_vjs": "bon_vjs", "bon_voe": "bon_voe", "bon_pc_oracle": "bon_pc_oracle",   # 2026-11-19 B20·B21·B24 (bon_voe 2026-11-29)
    "vjs_triplet_dpo": "vjs_triplet_dpo", "vjs_triplet_dpo_random": "vjs_triplet_dpo_random", "vjs_triplet_grpo": "vjs_triplet_grpo",
    "vjs_triplet_grpo_offline": "vjs_triplet_grpo_offline", "vjs_triplet_grpo_offline_random": "vjs_triplet_grpo_offline_random",   # 2026-11-24·25
    "CogVideoX-5B": "baseline", "VideoREPA-5B_released": "videorepa_released",
    "CogVideoX-5B_authors_videos": "baseline_authors_videos", "VideoREPA-5B_released_authors_videos": "videorepa_released_authors_videos",
}
METHODS = tuple(sorted(set(CODE2METHOD.values())))
NO_TRAIN = ("baseline", "videorepa_released", "baseline_authors_videos", "videorepa_released_authors_videos", "wmreward", "physvid", "vjs_guidance",
            "vjs_rank", "bon_base", "bon_wmreward", "bon_vjs", "bon_voe", "bon_pc_oracle")
LAM_MODE_DEFAULT = {"aprx_vjs": "gradnorm", "vjs_infonce": "gradnorm", "vjs_infonce_temporal": "gradnorm",
                    "pgml": "sched", "pgml_trans": "sched", "lpmc_trans": "sched"}
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]*$")


_NAME_EQ = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+=-]*$")   # '=' 는 data 캐시 이름·표 tag 에만


def _check(kind, v):
    rx = _NAME_EQ if kind in ("name", "tag") else _NAME
    if not isinstance(v, str) or not rx.match(v) or ".." in v:
        raise ValueError(f"wd_layout: {kind} '{v}' 는 폴더 이름 하나 (영문·숫자·._+-, '/'·'='·'..' 없음) 여야 함")
    return v


def method_of(code):
    """code 이름 (loss·arm) → method 폴더 이름. 이미 method 이름이면 그대로."""
    if code in CODE2METHOD:
        return CODE2METHOD[code]
    if code in METHODS:
        return code
    raise ValueError(f"wd_layout: 모르는 method/code 이름 '{code}' (CODE2METHOD 에 더할 것)")


def config_levels(method, kv):
    """{key: value} → ['k=v', …] (KEY_ORDER 순, seed 마지막). 모르는 key·빈 값은 오류. lam_mode 는 method 기본과 같으면 뺌."""
    kv = {k: str(v) for k, v in dict(kv).items() if v is not None}
    bad = [k for k in kv if k != "seed" and k not in KEY_ORDER]
    if bad:
        raise ValueError(f"wd_layout: 모르는 설정 key {bad} (KEY_ORDER = {KEY_ORDER} + seed)")
    if kv.get("lam_mode") is not None and kv["lam_mode"] == LAM_MODE_DEFAULT.get(method):
        kv.pop("lam_mode")
    for k, v in kv.items():
        _check(k, v[1:] if v.startswith("-") else v)                 # 값은 음수 부호 허용 (sign=-1)
    out = [f"{k}={kv[k]}" for k in KEY_ORDER if k in kv]
    if method in NO_TRAIN:
        if "seed" in kv:
            out.append(f"seed={_check('seed', kv['seed'])}")
        return out
    if "seed" not in kv:
        raise ValueError(f"wd_layout: 학습 method '{method}' 는 seed 가 있어야 함")
    return out + [f"seed={_check('seed', kv['seed'])}"]


def wd(root):
    mode, exp = os.environ.get("WD_MODE", "online"), os.environ.get("WD_EXP", "exp_main")
    if mode not in ("online", "offline"):
        raise ValueError(f"wd_layout: WD_MODE 는 online|offline: {mode}")
    if exp not in ("exp_main", "exp_smoke"):
        raise ValueError(f"wd_layout: WD_EXP 는 exp_main|exp_smoke: {exp}")
    return os.path.join(root, "workdir", mode, exp)


def prompt_name(s):
    """<eval setting> → results·record 의 prompt 묶음 이름 (shells/_paths.sh wd_prompt_name 과 같음)."""
    p = s.split("_seed")[0]
    if p.startswith("vp2_"):
        return "videophy2"
    if re.match(r"^pgb\d", p):
        return "phygenbench"
    return "videophy" if re.match(r"^(vp\d|vpfirst\d)", p) else p


def prompt_n(s):
    """<eval setting> → prompt 수 폴더 (shells/_paths.sh wd_prompt_n 과 같음): 344 · 10 · first10 · 590 · 160."""
    p = s.split("_seed")[0]
    if p.startswith("vp2_"):
        return p[4:]
    if re.match(r"^pgb\d", p):
        return p[3:]
    if p == "vp10first1":
        return "first1"
    if re.match(r"^vpfirst\d", p):
        return "first" + p[7:]
    return p[2:] if re.match(r"^vp\d", p) else "all"


def method_dir(root, ckpt, method, kv=None):
    m = method_of(method)
    return os.path.join(wd(root), _check("ckpt", ckpt), m, *config_levels(m, kv or {}))


def setting(prompts, seed, n_seeds=1, res=None):
    s = f"{_check('prompts', prompts)}_seed{seed}" + (f"x{n_seeds}" if int(n_seeds) > 1 else "")
    return _check("setting", s + (f"_{res}" if res else ""))


def results_dir(mdir, s):
    return os.path.join(mdir, "results", prompt_name(_check("setting", s)))


def eval_dir(mdir, bench, s):
    return os.path.join(mdir, "eval", TOPIC, _check("bench", bench), prompt_n(_check("setting", s)))


def record_dir(mdir, s):
    return os.path.join(mdir, "record", prompt_name(_check("setting", s)), prompt_n(s))


def train_record_dir(mdir):
    return os.path.join(mdir, "record", "train")


def train_eval_dir(mdir):
    return os.path.join(mdir, "eval", "train")


def table_dir(root, ckpt, bench, s, todo, tag=None):
    p = os.path.join(wd(root), _check("ckpt", ckpt), "_tables", TOPIC, _check("bench", bench), _check("setting", s), _check("ID", todo))
    return os.path.join(p, _check("tag", tag)) if tag else p


def run_dir(root, ckpt, todo):
    return os.path.join(wd(root), _check("ckpt", ckpt), "_runs", TOPIC, _check("ID", todo))


def data_dir(root, ckpt, kind, name):
    return os.path.join(wd(root), _check("ckpt", ckpt), "_data", TOPIC, _check("kind", kind), _check("name", name))


def analysis_dir(root, todo):
    return os.path.join(root, "workdir", "_analysis", TOPIC, _check("ID", todo))


# ---- 옛 LoRA hp 폴더 이름 (ckpt/lora_ckpt/…/<ID>/<hp>/seed=S) → 설정 key. workdir key 경로 ↔ lora_ckpt hp 폴더 대응표에 씀 ----
_TOK = [
    (re.compile(r"^(\d+x\d+x\d+)$"), lambda m: {"res": m[1]}),
    (re.compile(r"^r(\d+)$"), lambda m: {"rank": m[1]}),
    (re.compile(r"^a(\d+)$"), lambda m: {"alpha": m[1]}),
    (re.compile(r"^lr([0-9.e+-]+)$"), lambda m: {"lr": m[1]}),
    (re.compile(r"^bs(\d+)$"), lambda m: {"batch": m[1]}),
    (re.compile(r"^steps(\d+)$"), lambda m: {"steps": m[1]}),
    (re.compile(r"^wu(\d+)$"), lambda m: {"warmup": m[1]}),
    (re.compile(r"^clips(\w+)$"), lambda m: {"clips": m[1]}),
    (re.compile(r"^lam(gradnorm|sched|fixed)([0-9.e+-]+)$"), lambda m: {"lam_mode": m[1], "lam": m[2]}),
    (re.compile(r"^k(\d+)$"), lambda m: {"topk": m[1]}),
    (re.compile(r"^jT(\d+)s(\d+)$"), lambda m: {"jT": m[1], "js": m[2]}),
    (re.compile(r"^b([0-9.]+)$"), lambda m: {"beta": m[1]}),
    (re.compile(r"^s(-?\d+)$"), lambda m: {"sign": m[1]}),
    (re.compile(r"^g(\w+)$"), lambda m: {"group": m[1]}),
    (re.compile(r"^(VideoMAEv2|vjepa2)$"), lambda m: {"teacher": m[1]}),
    (re.compile(r"^L(\d+)$"), lambda m: {"layer": m[1]}),
    (re.compile(r"^ds(\d+)$"), lambda m: {"ds": m[1]}),
    (re.compile(r"^c([0-9.]+)$"), lambda m: {"coef": m[1]}),
    (re.compile(r"^m([0-9.]+)$"), lambda m: {"margin": m[1]}),
    (re.compile(r"^B(\d+)n(\d+)K(\d+)$"), lambda m: {"batch": m[1], "nneg": m[2], "K": m[3]}),
    (re.compile(r"^q([0-9.]+)$"), lambda m: {"neg": m[1]}),
    (re.compile(r"^tau([0-9.]+)$"), lambda m: {"tau": m[1]}),
]
_HASH = re.compile(r"^t([0-9a-f]{8})$")


def parse_lora_hp(name):
    """옛 hp 폴더 이름 → ({key: value}, code 판 hash 또는 None). 모르는 조각은 ValueError (대응표가 틀리지 않게)."""
    kv, h = {}, None
    for tok in name.split("_"):
        m = _HASH.match(tok)
        if m:
            h = m[1]; continue
        for rx, f in _TOK:
            m = rx.match(tok)
            if m:
                d = f(m)
                dup = [k for k in d if k in kv]
                if dup:
                    raise ValueError(f"parse_lora_hp: '{name}' 에 같은 key {dup} 가 두 번")
                kv.update(d); break
        else:
            raise ValueError(f"parse_lora_hp: '{name}' 의 조각 '{tok}' 를 모름")
    return kv, h


def main(argv=None):
    ap = argparse.ArgumentParser(description="workdir 결과 폴더 (shells/_paths.sh 와 같은 규칙)")
    ap.add_argument("what", choices=["method_dir", "setting", "levels", "parse_hp", "table_dir", "run_dir", "data_dir", "analysis_dir"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--root", default=os.environ.get("ROOT", "."))
    a = ap.parse_args(argv)
    try:
        if a.what in ("method_dir", "levels"):
            ckpt, method, *kvs = a.args if a.what == "method_dir" else ["-", *a.args]
            keys = [x.split("=", 1)[0] for x in kvs]
            if len(keys) != len(set(keys)):
                raise ValueError(f"wd_layout: 같은 key 가 두 번: {keys}")
            kv = dict(x.split("=", 1) for x in kvs)
            m = method_of(method)
            print(method_dir(a.root, ckpt, m, kv) if a.what == "method_dir" else "/".join(config_levels(m, kv)))
        elif a.what == "setting":
            print(setting(*a.args))
        elif a.what == "parse_hp":
            kv, h = parse_lora_hp(a.args[0]); print(" ".join(f"{k}={v}" for k, v in kv.items()), f"code_hash={h}")
        elif a.what == "table_dir":
            print(table_dir(a.root, *a.args))
        elif a.what == "run_dir":
            print(run_dir(a.root, *a.args))
        elif a.what == "data_dir":
            print(data_dir(a.root, *a.args))
        else:
            print(analysis_dir(a.root, *a.args))
    except (ValueError, TypeError) as e:
        print(f"[wd_layout] {e}", file=sys.stderr); return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
