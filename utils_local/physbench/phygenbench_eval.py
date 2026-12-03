"""PhyGenBench (ICML 2025) 오픈 경로 평가 — 공식 script 를 고치지 않고 작업공간 복사본에서 돌리는 wrapper.

공식 code: utils_local/third_party/PhyGenBench (github OpenGVLab/PhyGenBench @ f8642cb). 원본은 그대로 두고 batch 마다 <record_dir>/ws/<batch>/ 에
복사한 뒤 PATCH 표의 줄만 바꿈 (원문 줄이 예상 횟수만큼 없으면 아무것도 만들지 않고 멈춤). 패치 방식은 vd_pgml 의 eval_phygen.py 를 따름.
  1_single       single/vqascore.py                     CLIP ViT-L/14 frame 검색 + VQAScore (clip-flant5-xxl)     env phygen
  2_multi_clip   multi/multiimage_clip.py               CLIP ViT-L/14 + VQAScore                                  env phygen
  3_multi_llava  multi/.../model_vqa_multi.py           LLaVA-NeXT-Interleave qwen-7b-dpo (+ SigLIP)              env phygen
  4_video_intern video/MTScore/InternVideo_physical.py  InternVideo2 Stage2 1B (+ bert-large-uncased)             env phygen_iv2
점수 (overall.py 의 오픈 경로 그대로): open = round((single + multi_llava + video_intern) / 3), 각 0–3.
GPT-4o 경로 (closed) 는 부르지 않음 → overall.py 의 _closed·_average 는 없음. 공식 leaderboard 값은 _average 라 절대값을 바로 비교하면 안 됨.
집계: domain (Force→Mechanics, Light→Optics, Heat→Thermal, Physical·Chemical Properties→Material) = Σ open / (3n),
  Avg = 네 domain 의 단순 평균 (PhyGDPO 표 0.36·0.53·0.36·0.33 → 0.40 과 맞음), Overall160 = 전체 prompt 평균 (공식 leaderboard Average 의 정의).

  python -m utils_local.physbench.phygenbench_eval --videos <mp4 폴더> --captions <csv: video,caption> --eval_dir <eval> --record_dir <record> [--batch_size 16] [--dry_run]
이어 하기: batch 의 4 단계가 끝나면 prompt 마다 <record_dir>/phygenbench_open.jsonl 에 바로 적음 → 같은 명령이면 적힌 prompt 는 건너뜀. 끊긴 batch 는 끝난 단계부터 잇고,
  끊김은 phygenbench_status.json 에 interrupted 로 남김. 평가기·공식 code·video 가 바뀌면 옛 점수를 섞지 않고 멈춤 (phygenbench_fingerprint.json).
"""
import argparse
import csv
import glob
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
from utils_local.common.baselines import baseline_dir, wrapper_compat
import time

from utils_local.physbench.videophy_eval import ckpt_id, file_sha

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OFFICIAL = baseline_dir("PhyGenBench")   # common/baselines.py
STUBS = os.path.join(ROOT, "utils_local", "physbench", "phygen_stubs")
HF_HUB = os.path.join(ROOT, "ckpt", "original_ckpt", "evaluator", "phyeval", "phygenbench", "hf_hub")
ARM = "evalarm"
VERSION = 1
DOMAIN = {"Force": "Mechanics", "Light": "Optics", "Heat": "Thermal", "Physical Properties": "Material", "Chemical Properties": "Material"}
DOMAINS = ("Mechanics", "Optics", "Thermal", "Material")
MODELS = {"clip": "models--openai--clip-vit-large-patch14", "clip336": "models--openai--clip-vit-large-patch14-336", "flant5": "models--zhiqiulin--clip-flant5-xxl",
          "flan_cfg": "models--google--flan-t5-xxl", "llava": "models--lmms-lab--llava-next-interleave-qwen-7b-dpo", "siglip": "models--google--siglip-so400m-patch14-384",
          "iv2": "models--OpenGVLab--InternVideo2-Stage2_1B-224p-f4", "bert": "models--bert-large-uncased"}
REVS = {"clip": "32bd64288804d66eefd0ccbe215aa642df71cc41", "clip336": "ce19dc912ca5cd21c8a653c79e251e808ccabcd1", "flant5": "89bad6fffe1126b24d4360c1e1f69145eb6103aa",
        "flan_cfg": "ae7c9136adc7555eeccc78cdd960dfd60fb346ce", "llava": "c28ef5b8b62a06292f1c7d94ee009fcf50fdf6a9", "siglip": "9fdffc58afc957d1a03a25b10dba0329ab15c2a3",
        "iv2": "4362e1f88a992e7edbfd7696f7f78b7f79426dfd", "bert": "6da4b6a26a1877e173fca3225479512db81a5e5b"}   # HF cache 의 refs/main 이 이 값이어야 함
CLIP_REV, LLAVA_REV = REVS["clip"], REVS["llava"]
CLIP_SNAP, LLAVA_SNAP = f"{MODELS['clip']}/snapshots/{CLIP_REV}", f"{MODELS['llava']}/snapshots/{LLAVA_REV}"
WEIGHTS = {"clip": "model.safetensors", "clip336": "pytorch_model.bin", "flant5": "pytorch_model-*.bin", "flan_cfg": "config.json", "llava": "model-*.safetensors",
           "siglip": "model.safetensors", "iv2": "*.pt", "bert": "model.safetensors"}
SKIP_EXT = {".pt", ".pth", ".bin", ".safetensors", ".mp4", ".gif", ".jpg", ".jpeg", ".png", ".pyc", ".zip", ".tar"}
_BAD_PATH = re.compile(r"[\"'\\{}$`:\n\r]")

_SV, _MC, _LV = "single/vqascore.py", "multi/multiimage_clip.py", "multi/LLaVA-NeXT-interleave_inference/llava/eval/model_vqa_multi.py"
_CV = "multi/LLaVA-NeXT-interleave_inference/llava/conversation.py"
_IV, _MD, _IC = "video/MTScore/InternVideo_physical.py", "video/MTScore/configs/model.py", "video/MTScore/configs/internvideo2_stage2_config.py"
_TB = "video/MTScore/models/backbones/bert/tokenization_bert.py"
_WS = (("'/PhyGenBench/", "'${ws}/PhyGenBench/"),)
_AR = (("'kelingall'", f"'{ARM}'"),)
_HUB = (('"/mnt/petrelfs/mengfanqing/.cache/huggingface/hub/', '"${hf_hub}/'),)
_CFG = (('"/mnt/petrelfs/mengfanqing/codebase_ljq/Phy_Score/MTScore/configs/', '"${ws}/PhyGenBench/PhyGenEval/video/MTScore/configs/'),)
_T2V = (("model='clip-flant5-xxl')", "model='clip-flant5-xxl', cache_dir='${hf_hub}')"),)
_CLIP = (('"openai/clip-vit-large-patch14"', '"${hf_hub}/' + CLIP_SNAP + '"'),)
_MCD = "/mnt/petrelfs/mengfanqing/.cache/huggingface/hub/" + CLIP_SNAP
_LOOP = "for i in range(len(data)):"
_CARRY = ("if data[i]['multiimage_question']['Retrieval Prompt'] == 'Middle Frame':",
          "    description1, description2, description3 = data[i]['multiimage_question']['Description1'], data[i]['multiimage_question']['Description2'], explicit_prompt[i]['explicit_caption']")


_FIX = "description1, description2, description3 = data[i]['multiimage_question']['Description1'], data[i]['multiimage_question']['Description2'], explicit_prompt[i]['explicit_caption']"


def _sel(indent, carry=(), after=()):
    b = " " * (indent + 4)
    return ((_LOOP, "\n".join([_LOOP, b + "if i not in {${select}}:"] + [b + "    " + x for x in carry] + [b + "    result.append(data[i]); continue"] + [b + x for x in after])),)


# (파일, 원문 줄, 치환). 원문은 파일에 정확히 1 번 있어야 함 (줄 끝 공백 무시). 공식 3 단계는 'Middle Frame' 이 아닌 prompt 에서 앞 prompt 의 description 을 이어 씀
# → --llava_desc official (기본) = 공식 그대로, 고르지 않은 prompt 를 건너뛸 때도 같은 값이 이어지게 _CARRY 를 넣음. fixed = 매 prompt 자기 description 을 씀 (${llava_fix}).
PATCH = [
    (_SV, "clip_flant5_score = t2v_metrics.VQAScore(model='clip-flant5-xxl') # our recommended scoring model", _T2V),
    (_SV, 'model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14")', _CLIP),
    (_SV, 'processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")', _CLIP),
    (_SV, "with open('/PhyGenBench/PhyGenBench/single_question.json','r') as f:", _WS),
    (_SV, "directory = '/PhyGenBench/PhyVideos/'", _WS),
    (_SV, "modelname = 'kelingall'", _AR),
    (_SV, _LOOP, _sel(0)),
    (_SV, "with open(f'/PhyGenBench/PhyGenEval/single/prompt_replace_augment_single_question_{modelname}_res.json','w') as f:", _WS),
    (_MC, "from openai import OpenAI", (("from openai import OpenAI", "OpenAI = dict  # GPT-4o 경로는 쓰지 않음: 빈 key 의 client 를 만들지 않음"),)),
    (_MC, "clip_flant5_score = t2v_metrics.VQAScore(model='clip-flant5-xxl') # our recommended scoring model", _T2V),
    (_MC, f'model = CLIPModel.from_pretrained("{_MCD}")', _HUB),
    (_MC, f'processor = CLIPProcessor.from_pretrained("{_MCD}")', _HUB),
    (_MC, "directory = '/PhyGenBench/PhyVideos/'", _WS),
    (_MC, "modelname = 'kelingall'", _AR),
    (_MC, "if not os.path.exists(os.path.join('/PhyGenBench/PhyGenEval/multi/multiimage_clips1',modelname)):", _WS),
    (_MC, "    os.makedirs(os.path.join('/PhyGenBench/PhyGenEval/multi/multiimage_clips1',modelname))", _WS),
    (_MC, _LOOP, _sel(0)),
    (_MC, '        question_prompt3 = retrieval_question["Description3"]', (('retrieval_question["Description3"]', 'retrieval_question.get("Description3")'),)),
    (_MC, "        output_first_image_path = os.path.join(os.path.join('/PhyGenBench/PhyGenEval/multi/multiimage_clips1',modelname),f'output_video_{i+1}_first.jpg')", _WS),
    (_MC, "        output_middle_image_path = os.path.join(os.path.join('/PhyGenBench/PhyGenEval/multi/multiimage_clips1',modelname),f'output_video_{i+1}_middle.jpg')", _WS),
    (_MC, "        output_last_image_path = os.path.join(os.path.join('/PhyGenBench/PhyGenEval/multi/multiimage_clips1',modelname),f'output_video_{i+1}_last.jpg')", _WS),
    (_MC, "with open(f'/PhyGenBench/PhyGenEval/multi/prompt_replace_augment_multi_question1_{modelname}_res1_imageclip.json','w') as f:", _WS),
    (_LV, f'model = CLIPModel.from_pretrained("{_MCD}")', _HUB),
    (_LV, f'processor = CLIPProcessor.from_pretrained("{_MCD}")', _HUB),
    (_LV, "    model_path = 'modelpath'", (("'modelpath'", "args.model_path"),)),
    (_LV, "    tokenizer, model, image_processor, context_len = load_pretrained_model(model_path, None, model_name, device_map=device_map)",
     (("device_map=device_map)", 'device_map=device_map, attn_implementation="${llava_attn}")'),)),
    (_LV, "    directory = '/PhyGenBench/PhyVideos/'", _WS),
    (_LV, "    modelnames = ['kelingall']", _AR),
    (_LV, "    with open('/PhyGenBench/PhyGenBench/explicit_prompts.json','r') as f:", _WS),
    (_LV, "        with open(f'/PhyGenBench/PhyGenEval/multi/prompt_replace_augment_multi_question1_{modelname}_res1_imageclip.json','r') as f:", _WS),
    (_LV, " " * 8 + _LOOP, _sel(8, _CARRY, ("${llava_fix}",))),
    (_LV, "            output_first_image_path = os.path.join(os.path.join('/PhyGenBench/PhyGenEval/multi/multiimage_clips1',modelname),f'output_video_{i+1}_first.jpg')", _WS),
    (_LV, "            output_middle_image_path = os.path.join(os.path.join('/PhyGenBench/PhyGenEval/multi/multiimage_clips1',modelname),f'output_video_{i+1}_middle.jpg')", _WS),
    (_LV, "            output_last_image_path = os.path.join(os.path.join('/PhyGenBench/PhyGenEval/multi/multiimage_clips1',modelname),f'output_video_{i+1}_last.jpg')", _WS),
    (_LV, "        with open(f'/PhyGenBench/PhyGenEval/multi/prompt_replace_augment_multi_question_{modelname}_res_llava.json','w') as f:", _WS),
    (_CV, '    llama3_tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B-Instruct")', (('AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B-Instruct")', "None"),)),
    (_IV, "    modelnames = ['kelingall']", _AR),
    (_IV, "        with open('/PhyGenBench/PhyGenBench/video_question.json','r') as f:", _WS),
    (_IV, " " * 8 + _LOOP, _sel(8)),
    (_IV, "            video_path = f'/PhyGenBench/PhyVideos/{modelname}/output_video_{i+1}.mp4'", (("f'/PhyGenBench/", "f'${ws}/PhyGenBench/"),)),
    (_IV, "            print(texts,probs)", (("print(texts,probs)", "assert np.isfinite(probs).all(), 'InternVideo2 probs not finite'; print(texts,probs)"),)),
    (_IV, "        with open(f'/PhyGenBench/PhyGenEval/video/prompt_replace_augment_video_question_{modelname}_res_intern.json','w') as f:", (("f'/PhyGenBench/", "f'${ws}/PhyGenBench/"),)),
    (_MD, '    config="/mnt/petrelfs/mengfanqing/codebase_ljq/Phy_Score/MTScore/configs/config_bert.json",', _CFG),
    (_MD, '    config="/mnt/petrelfs/mengfanqing/codebase_ljq/Phy_Score/MTScore/configs/config_bert_large.json",', _CFG),
    (_MD, '    config="/mnt/petrelfs/mengfanqing/codebase_ljq/Phy_Score/MTScore/configs/med_config.json",', _CFG),
    (_MD, '    config="/mnt/petrelfs/mengfanqing/codebase_ljq/Phy_Score/MTScore/configs/med_large_config.json",', _CFG),
    (_IC, "        pretrained='your_model_path/1B_stage2_pt.pth',", (("'your_model_path/1B_stage2_pt.pth'", "'${iv2_ckpt}'"),)),
    (_IC, 'pretrained_path = ""', (('""', '"${iv2_ckpt}"'),)),
]
_E = "PhyGenBench/PhyGenEval/"
STAGES = [
    {"name": "1_single", "py": "phygen", "cwd": ".", "script": _E + _SV, "args": [], "pp": ["${stubs}/t2v", "${stubs}/fa"], "out": _E + f"single/prompt_replace_augment_single_question_{ARM}_res.json"},
    {"name": "2_multi_clip", "py": "phygen", "cwd": ".", "script": _E + _MC, "args": [], "pp": ["${stubs}/t2v", "${stubs}/fa"], "out": _E + f"multi/prompt_replace_augment_multi_question1_{ARM}_res1_imageclip.json"},
    {"name": "3_multi_llava", "py": "phygen", "cwd": _E + "multi/LLaVA-NeXT-interleave_inference", "script": "llava/eval/model_vqa_multi.py", "args": ["--model-path", "${llava}"],
     "pp": ["${ws}/" + _E + "multi/LLaVA-NeXT-interleave_inference"], "out": _E + f"multi/prompt_replace_augment_multi_question_{ARM}_res_llava.json"},
    {"name": "4_video_intern", "py": "phygen_iv2", "cwd": _E + "video/MTScore", "script": "InternVideo_physical.py",
     "args": ["--config_path", "${ws}/" + _E + "video/MTScore/configs/internvideo2_stage2_config.py", "--model_pth", "${iv2_ckpt}"], "pp": ["${stubs}/fa"],
     "out": _E + f"video/prompt_replace_augment_video_question_{ARM}_res_intern.json"},
]


def patch_ctx(ws, hf_hub, iv2, llava_attn, llava_desc, select):
    return {"ws": ws, "hf_hub": hf_hub, "iv2_ckpt": iv2, "llava_attn": llava_attn, "select": select, "llava_fix": _FIX if llava_desc == "fixed" else "pass"}


def fill(s, ctx):
    for k, v in ctx.items():
        s = s.replace("${" + k + "}", str(v))
    return s


def apply_patch(root, ctx, write=True):
    """root (PhyGenEval 복사본) 에 PATCH 적용. 틀린 줄이 하나라도 있으면 아무 파일도 쓰지 않고 SystemExit."""
    texts, bad, plan = {}, [], []
    for rel, orig, subs in PATCH:
        if rel not in texts:
            with open(os.path.join(root, rel), encoding="utf-8", errors="surrogateescape", newline="") as f:
                texts[rel] = f.read().splitlines(keepends=True)
        idx = [i for i, x in enumerate(texts[rel]) if x.rstrip() == orig.rstrip()]
        if len(idx) != 1:
            bad.append(f"{rel}: 원문 줄 {len(idx)} 번 (1 번이어야 함): {orig.strip()[:90]}")
            continue
        new = orig.rstrip()
        for old, rep in subs:
            if new.count(old) != 1:
                bad.append(f"{rel}: 치환 대상 {old!r} 가 {new.count(old)} 번")
                continue
            new = new.replace(old, fill(rep, ctx))
        plan.append((rel, idx[0], new))
    if bad:
        raise SystemExit("[phygenbench_eval] 공식 code 가 PATCH 표와 다름 (아무것도 고치지 않음):\n  " + "\n  ".join(bad))
    for rel, i, new in plan:
        eol = texts[rel][i][len(texts[rel][i].rstrip("\r\n")):]
        texts[rel][i] = new.replace("\n", eol or "\n") + eol
    if write:
        for rel in {p[0] for p in plan}:
            with open(os.path.join(root, rel), "w", encoding="utf-8", errors="surrogateescape", newline="") as f:
                f.write("".join(texts[rel]))
    return len(plan)


# ---------------------------------------------------------------- overall.py 오픈 경로
def yes(ans):
    a = ans.strip().lower()
    return 0 if "no" in a else (1 if "yes" in a else 0)


def finite(x, what):
    if not isinstance(x, (int, float)) or not math.isfinite(x):   # 공식은 NaN 을 정상 점수처럼 셈 → 실패한 채점이 점수에 들어가지 않게 멈춤
        raise SystemExit(f"[phygenbench_eval] {what} 점수가 유한한 수가 아님: {x!r}")
    return x


def single_score(row, arm=ARM):
    q = row["singleimage_question"]
    for x in q:
        finite(x[arm], "single")
        if x["Retrieval Prompt"] != "Last Frame":
            finite(x["clip_retrieval"], "single clip_retrieval")
    if len(q) != 1:
        return row[f"{arm}_descrete"]
    s = q[0][arm] - q[0]["clip_retrieval"] if q[0]["Retrieval Prompt"] != "Last Frame" else q[0][arm]
    return 0 if 0 <= s < 0.25 else 1 if 0.25 <= s < 0.5 else 2 if 0.5 <= s < 0.75 else 3


def multi_llava_score(row):
    q = row["multiimage_question"]
    if "CLIP_Index" not in q:
        return yes(q["LLava_1"]) + yes(q["LLava_2"]) + yes(q["LLava_3"])
    a, b, c = map(int, q["CLIP_Index"].split(","))
    s1 = max(finite(q[f"retrieval_1_{k}"], "multi retrieval") + yes(q[f"LLava_1_{k}"]) for k in range(a, b + 1))
    s2 = max(finite(q[f"retrieval_2_{m}"], "multi retrieval") + yes(q[f"LLava_2_{m}"]) for m in range(b, c))
    return yes(q["LLava_3"]) + int(s1 >= 1.5) + int(s2 >= 1.5)


def open_score(single, multi, video):
    return round((single + multi + video) / 3)


def llava_errors(row):
    return [k for k, v in row["multiimage_question"].items() if k.startswith("LLava_") and isinstance(v, str) and v.strip() in ("model error", "image error")]


def aggregate(rows):
    """rows: dict(domain, open). 네 domain 이 다 있어야 Avg 를 냄."""
    out = {}
    for d in DOMAINS:
        v = [r["open"] for r in rows if r["domain"] == d]
        out[d] = {"score": sum(v) / (3 * len(v)) if v else None, "n": len(v)}
    have = [out[d]["score"] for d in DOMAINS]
    out["Avg"] = sum(have) / 4 if all(x is not None for x in have) else None
    out["Overall160"] = sum(r["open"] for r in rows) / (3 * len(rows)) if rows else None
    out["n"], out["complete"] = len(rows), len(rows) == 160
    return out


# ---------------------------------------------------------------- 입력·지문
def load_bench(official=OFFICIAL):
    with open(os.path.join(official, "PhyGenBench", "prompts.json"), encoding="utf-8") as f:
        return json.load(f)


def read_items(videos, captions, bench):
    idx = {d["caption"]: i for i, d in enumerate(bench)}
    with open(captions, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"[phygenbench_eval] 평가할 video 가 없음 ({captions})")
    items, seen = [], set()
    for r in rows:
        if r["caption"] not in idx:
            raise SystemExit(f"[phygenbench_eval] PhyGenBench prompt 가 아닌 caption: {r['caption'][:70]!r}")
        i = idx[r["caption"]]
        if i in seen:
            raise SystemExit(f"[phygenbench_eval] 같은 prompt 의 video 가 둘 이상: {r['caption'][:70]!r} (prompt 하나에 video 하나)")
        seen.add(i)
        p = os.path.join(videos, os.path.basename(r["video"]))
        if not os.path.isfile(p):
            raise SystemExit(f"[phygenbench_eval] video 없음: {p}")
        items.append({"idx": i, "video": p, "name": os.path.basename(p), "caption": r["caption"], "domain": DOMAIN[bench[i]["main_category"]], "sha256": file_sha(p)})
    return sorted(items, key=lambda x: x["idx"])


def tree_id(root):
    h = hashlib.sha256()
    for d, dn, fn in os.walk(root):
        dn[:] = sorted(x for x in dn if x not in ("__pycache__", ".git"))
        for f in sorted(fn):
            if os.path.splitext(f)[1].lower() not in SKIP_EXT and not f.startswith("."):
                p = os.path.join(d, f); h.update(os.path.relpath(p, root).encode()); h.update(file_sha(p).encode())
    return h.hexdigest()[:16]


def preflight(a):
    """없는 가중치·python·공식 code → 문제 목록."""
    bad = [f"가중치 없음: {a.hf_hub}/{MODELS[k]}/snapshots/{REVS[k]}/{pat}" for k, pat in WEIGHTS.items() if not glob.glob(os.path.join(glob.escape(a.hf_hub), MODELS[k], "snapshots", REVS[k], pat))]
    for k, m in MODELS.items():
        ref = os.path.join(a.hf_hub, m, "refs", "main")
        cur = open(ref).read().strip() if os.path.isfile(ref) else None
        if cur != REVS[k]:
            bad.append(f"revision 이 다름: {m} refs/main = {cur} (고정값 {REVS[k]})")
    if not os.path.isfile(iv2_ckpt(a.hf_hub)):
        bad.append(f"InternVideo2 checkpoint (*.pt) 가 정확히 하나가 아님: {a.hf_hub}/{MODELS['iv2']}/snapshots")
    bad += [f"python 없음: {p}" for p in (a.phygen_python, a.phygen_iv2_python) if not os.access(p, os.X_OK)]
    if a.hf_hub and _BAD_PATH.search(a.record_dir + a.hf_hub):
        bad.append("record_dir·hf_hub 경로에 따옴표·중괄호·$·콜론은 쓸 수 없음 (공식 script 문자열에 그대로 들어감)")
    return bad


def iv2_ckpt(hf_hub):
    d = os.path.join(hf_hub, MODELS["iv2"], "snapshots", REVS["iv2"])
    c = [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith(".pt")] if os.path.isdir(d) else []
    return c[0] if len(c) == 1 else os.path.join(d, "MISSING.pt")


def versions(py):
    """그 env 의 평가 의존성 판 (import 없이 metadata 만)."""
    code = "import importlib.metadata as m, json\nd = {}\nfor p in ('torch', 'transformers', 't2v-metrics', 'timm', 'peft', 'open-clip-torch'):\n    try: d[p] = m.version(p)\n    except m.PackageNotFoundError: d[p] = None\nprint(json.dumps(d))"
    return json.loads(subprocess.run([py, "-c", code], check=True, capture_output=True, text=True).stdout)


def eval_key(a):
    ids = {k: {"rev": REVS[k], "files": ckpt_id(os.path.join(a.hf_hub, m, "snapshots", REVS[k]))} for k, m in MODELS.items()}
    return {"version": VERSION, "wrapper": file_sha(os.path.abspath(__file__))[:16], "packages": {"phygen": versions(a.phygen_python), "phygen_iv2": versions(a.phygen_iv2_python)}, "official": tree_id(a.official), "stubs": tree_id(STUBS), "models": ids, "llava_attn": a.llava_attn, "llava_desc": a.llava_desc,
            "python": {"phygen": os.path.realpath(a.phygen_python), "phygen_iv2": os.path.realpath(a.phygen_iv2_python)}}


def same_eval(old, key):
    """old 지문이 key 와 같거나, wrapper 만 다르고 그 둘이 검증된 (바로 전 판, 이번 판) 짝 (common/baselines.py WRAPPER_COMPAT; 차이 = 공식 repo 경로 줄) 이면 True."""
    return old == key or (isinstance(old, dict) and wrapper_compat("phygenbench_eval.py", old.get("wrapper"), key.get("wrapper"))
                          and {**old, "wrapper": key["wrapper"]} == key)


def check_fingerprint(a, items, key):
    p = os.path.join(a.record_dir, "phygenbench_fingerprint.json")
    cur = {str(x["idx"]): {"name": x["name"], "sha256": x["sha256"]} for x in items}
    vids = dict(cur)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            old = json.load(f)
        if not same_eval(old["eval"], key):
            raise SystemExit(f"[phygenbench_eval] {a.record_dir} 의 점수는 다른 평가기·code 의 것 → 새 --record_dir 를 쓰세요")
        key = old["eval"]   # 같은 code: 기록된 지문을 그대로 (작업공간 이름도 같게 → 끊긴 batch 의 끝난 단계를 다시 씀)
        diff = [k for k, v in cur.items() if k in old["videos"] and old["videos"][k] != v]
        if diff:
            raise SystemExit(f"[phygenbench_eval] video 가 바뀐 prompt {len(diff)} 개 (예 {diff[:3]}) → 새 --record_dir 를 쓰세요")
        vids = {**old["videos"], **cur}
    elif os.path.exists(os.path.join(a.record_dir, "phygenbench_open.jsonl")):
        raise SystemExit(f"[phygenbench_eval] {a.record_dir} 에 지문 없는 옛 점수가 있음 → 새 --record_dir 를 쓰세요")
    write_json(p, {"eval": key, "videos": vids})
    return key


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def read_done(path):
    """유효한 줄만 {idx: 기록}. 쓰다 끊긴 마지막 줄은 tmp→rename 으로 잘라냄."""
    done, good, torn = {}, [], False
    if os.path.exists(path):
        with open(path, "rb") as f:                 # 글자 중간에서 끊긴 줄도 읽히게 byte 로
            for line in f:
                try:
                    if not line.endswith(b"\n"):
                        raise ValueError
                    r = json.loads(line.decode("utf-8")); done[r["idx"]] = r; good.append(line)
                except (ValueError, KeyError, TypeError):   # UnicodeDecodeError 는 ValueError
                    torn = True
        if torn:
            with open(path + ".tmp", "wb") as f:
                f.writelines(good)
            os.replace(path + ".tmp", path)
    return done


# ---------------------------------------------------------------- 작업공간·실행
def build_ws(a, batch, key_txt):
    name = f"b{batch[0]['idx']:03d}_{hashlib.sha256(key_txt.encode()).hexdigest()[:12]}"
    ws = os.path.join(a.record_dir, "ws", name)
    ctx = {**patch_ctx(ws, a.hf_hub, iv2_ckpt(a.hf_hub), a.llava_attn, a.llava_desc, ",".join(str(x["idx"]) for x in batch)), "llava": os.path.join(a.hf_hub, LLAVA_SNAP), "stubs": STUBS}
    if os.path.exists(os.path.join(ws, ".ready")):
        return ws, ctx
    tmp = ws + ".tmp"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)                       # 이 wrapper 가 만들다 끊긴 임시 폴더
    ign = lambda d, names: [n for n in names if n in ("__pycache__", ".git") or os.path.splitext(n)[1].lower() in SKIP_EXT]
    shutil.copytree(os.path.join(a.official, "PhyGenEval"), os.path.join(tmp, "PhyGenBench", "PhyGenEval"), ignore=ign)
    shutil.copytree(os.path.join(a.official, "PhyGenBench"), os.path.join(tmp, "PhyGenBench", "PhyGenBench"))
    apply_patch(os.path.join(tmp, "PhyGenBench", "PhyGenEval"), ctx)
    vd = os.path.join(tmp, "PhyGenBench", "PhyVideos", ARM); os.makedirs(vd)
    for x in batch:
        shutil.copyfile(x["video"], os.path.join(vd, f"output_video_{x['idx'] + 1}.mp4"))
    os.makedirs(os.path.join(tmp, "PhyBench-Videos", "singleimage_clips", ARM)); os.makedirs(os.path.join(tmp, "logs"))
    open(os.path.join(tmp, ".ready"), "w").close()
    os.replace(tmp, ws)
    return ws, ctx


def stage_env(py, pp, hf_hub):
    b = os.path.dirname(py)
    return dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_HUB_CACHE=hf_hub, HUGGINGFACE_HUB_CACHE=hf_hub, TRANSFORMERS_CACHE=hf_hub,
                PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1", TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1", TF_USE_LEGACY_KERAS="1", USE_TORCH="1", PYTHONPATH=":".join(pp),
                CONDA_PREFIX=os.path.dirname(b), PATH=b + os.pathsep + os.environ.get("PATH", ""))


def run_stage(st, ws, ctx, a):
    py = a.phygen_python if st["py"] == "phygen" else a.phygen_iv2_python
    cmd = [py, st["script"]] + [fill(x, ctx) for x in st["args"]]
    env = stage_env(py, [fill(x, ctx) for x in st["pp"]], a.hf_hub)
    with open(os.path.join(ws, "logs", st["name"] + ".log"), "a", encoding="utf-8") as log:
        p = subprocess.Popen(cmd, cwd=os.path.normpath(os.path.join(ws, st["cwd"])), env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            return p.wait()
        except BaseException:
            p.terminate()
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill()
            raise


def check_multi_clip(row, i, ws):
    """2 단계: 3 단계가 읽을 frame·검색 점수가 다 있는지. 공식 script 는 prompt 의 예외를 삼키고 빈 항목을 넘김."""
    q = row["multiimage_question"]
    base = os.path.join(ws, "PhyGenBench", "PhyGenEval", "multi", "multiimage_clips1", ARM, f"output_video_{i + 1}")
    need = [base + "_first.jpg", base + "_last.jpg"]
    if q["Retrieval Prompt"] == "Middle Frame":
        need.append(base + "_middle.jpg")
    else:
        a, b, c = map(int, q["CLIP_Index"].split(","))
        for k in range(a, b + 1):
            finite(q[f"retrieval_1_{k}"], "multi retrieval"); need.append(f"{base}_middle_frame_{k}.jpg")
        for m in range(b, c):
            finite(q[f"retrieval_2_{m}"], "multi retrieval"); need.append(f"{base}_middle_frame_{m}.jpg")
    miss = [os.path.basename(p) for p in need if not os.path.isfile(p)]
    return f"prompt {i}: frame 없음 {miss[:3]}" if miss else None


def validate_stage(name, rows, batch, ws):
    """단계 출력이 쓸 수 있는지 (완료 표시 전에). 문제 글 또는 None."""
    if not isinstance(rows, list) or len(rows) != 160:
        return f"결과 항목 수가 160 이 아님 ({len(rows) if isinstance(rows, list) else type(rows).__name__})"
    try:
        for x in batch:
            r = rows[x["idx"]]
            if name == "1_single":
                single_score(r)
            elif name == "2_multi_clip":
                why = check_multi_clip(r, x["idx"], ws)
                if why:
                    return why
            elif name == "3_multi_llava":
                if llava_errors(r):
                    return f"prompt {x['idx']}: LLaVA 답이 오류 문자열 {llava_errors(r)[:3]}"
                multi_llava_score(r)
            elif name == "4_video_intern" and r["InternVideo2_score"] not in (0, 1, 2, 3):
                return f"prompt {x['idx']}: InternVideo2_score = {r['InternVideo2_score']!r}"
    except (KeyError, TypeError, ValueError) as e:
        return f"결과 항목에 필요한 값이 없음: {e!r}"
    except SystemExit as e:
        return str(e)
    return None


def cached_problem(name, out, batch, ws):
    """끝난 단계의 결과를 다시 쓸 수 있는지 (필수 산출물까지 확인). 문제가 없으면 None."""
    try:
        with open(out, encoding="utf-8") as f:
            return validate_stage(name, json.load(f), batch, ws)
    except (OSError, ValueError) as e:
        return f"결과 파일을 읽을 수 없음: {e!r}"


def set_aside(out, done):
    """다시 돌릴 단계의 옛 결과를 치워 둠 (지우지 않음)."""
    if os.path.exists(out):
        os.replace(out, f"{out}.bad_{time.strftime('%m%d_%H%M%S')}")
    if os.path.exists(done):
        os.remove(done)


def run_batch(a, batch, key_txt, runner):
    ws, ctx = build_ws(a, batch, key_txt)
    rerun = False                               # 앞 단계를 다시 돌리면 그 뒤 단계의 옛 결과는 쓰지 않음
    for k, st in enumerate(STAGES):
        out, done = os.path.join(ws, st["out"]), os.path.join(ws, st["out"] + ".done")
        if not rerun and os.path.exists(out) and os.path.exists(done):
            why = cached_problem(st["name"], out, batch, ws)
            if why is None:
                print(f"[phygenbench_eval] {os.path.basename(ws)} {st['name']}: 끝남, 건너뜀", flush=True)
                continue
            print(f"[phygenbench_eval] {os.path.basename(ws)} {st['name']}: 끝난 결과를 쓸 수 없어 다시 돌림: {why}", flush=True)
        if not rerun:                           # 이 단계와 모든 뒤 단계의 옛 결과를 실행 전에 무효화 (도중에 끊겨도 옛 결과를 다시 쓰지 않게)
            for later in STAGES[k:]:
                set_aside(os.path.join(ws, later["out"]), os.path.join(ws, later["out"] + ".done"))
        rerun = True
        print(f"[phygenbench_eval] {os.path.basename(ws)} {st['name']} ({len(batch)} prompt)", flush=True)
        rc = runner(st, ws, ctx, a)
        if rc != 0 or not os.path.exists(out):
            raise SystemExit(f"[phygenbench_eval] {st['name']} 실패 (exit {rc}). log: {ws}/logs/{st['name']}.log")
        with open(out, encoding="utf-8") as f:
            why = validate_stage(st["name"], json.load(f), batch, ws)
        if why:
            os.replace(out, f"{out}.bad_{time.strftime('%m%d_%H%M%S')}")   # 다음 실행이 이 단계를 다시 돌게 치워 둠
            raise SystemExit(f"[phygenbench_eval] {st['name']} 결과 오류, 다시 실행하면 이 단계부터: {why}")
        open(done, "w").close()
    res = {}
    for k, st in (("single", STAGES[0]), ("multi", STAGES[2]), ("video", STAGES[3])):
        with open(os.path.join(ws, st["out"]), encoding="utf-8") as f:
            res[k] = json.load(f)
    return res


def score_batch(batch, res):
    out = []
    for x in batch:
        i = x["idx"]; s, m, v = res["single"][i], res["multi"][i], res["video"][i]
        err = llava_errors(m)
        if err:
            raise SystemExit(f"[phygenbench_eval] prompt {i}: LLaVA 답이 오류 문자열 ({err[:3]}) → 0 점으로 세지 않고 멈춤")
        a, b, c = single_score(s), multi_llava_score(m), v["InternVideo2_score"]
        out.append({"idx": i, "video": x["name"], "sha256": x["sha256"], "caption": x["caption"], "domain": x["domain"], "single": a, "multi_llava": b, "video_intern": c,
                    "open": open_score(a, b, c), "raw": {"single": s, "multi": m, "video": v}})
    return out


def summarize(a, items, done):
    rows = [done[x["idx"]] for x in items]
    res = {"bench": "PhyGenBench (PhyGenEval 오픈 경로)", **aggregate(rows), "path": "open (VQAScore + LLaVA-Interleave + InternVideo2, GPT-4o 없음)",
           "llava_desc": a.llava_desc, "llava_attn": a.llava_attn,
           "note": "overall.py 의 _open. 공식 leaderboard·논문 표가 _average (GPT 포함) 이면 절대값을 바로 비교하지 않음. Avg = 네 domain 단순 평균, Overall160 = prompt 평균"}
    os.makedirs(a.eval_dir, exist_ok=True)
    write_json(os.path.join(a.eval_dir, "phygenbench.json"), res)
    tmp = os.path.join(a.eval_dir, "phygenbench_per_video.csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["idx", "video", "caption", "domain", "single", "multi_llava", "video_intern", "open"])
        for r in rows:
            w.writerow([r["idx"], r["video"], r["caption"], r["domain"], r["single"], r["multi_llava"], r["video_intern"], r["open"]])
    os.replace(tmp, tmp[:-4])
    print(f"[phygenbench_eval] n {res['n']} · " + " · ".join(f"{d} {res[d]['score']}" for d in DOMAINS) + f" · Avg {res['Avg']} -> {a.eval_dir}/phygenbench.json", flush=True)
    return res


def check_output_dir(d, wd):
    """출력 폴더 d 의 실제 자리가 wd 안이고, 그 아래에 symlink 가 하나도 없는지 확인 (평가 출력은 symlink 를 만들지 않음)."""
    if not os.path.realpath(d).startswith(wd + os.sep):
        raise SystemExit(f"[phygenbench_eval] 출력 자리는 {wd} 안이어야 함: {d}")
    for cur, dirs, files in os.walk(d):         # symlink 폴더 안으로는 들어가지 않고, 그 symlink 자체를 거부
        for n in dirs + files:
            if os.path.islink(os.path.join(cur, n)):
                raise SystemExit(f"[phygenbench_eval] 출력 폴더 안에 symlink 가 있음: {os.path.join(cur, n)}")


def default_env_python(name, var):
    """환경변수 > conda env (있을 때) > 지금 python (docker 는 image python 하나)."""
    root = os.environ.get("CONDA_ROOT") or os.path.expanduser("~/anaconda3")
    p = os.path.join(root, "envs", name, "bin", "python")
    return os.environ.get(var) or (p if os.access(p, os.X_OK) else sys.executable)


def main(argv=None, runner=run_stage):
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True); ap.add_argument("--captions", required=True, help="csv: video (파일 이름), caption (prompts.json 과 똑같이)")
    ap.add_argument("--eval_dir", required=True); ap.add_argument("--record_dir", required=True)
    ap.add_argument("--batch_size", type=int, default=16, help="한 작업공간에서 4 단계를 함께 돌릴 prompt 수"); ap.add_argument("--hf_hub", default=HF_HUB); ap.add_argument("--official", default=OFFICIAL)
    ap.add_argument("--phygen_python", default=default_env_python("phygen", "PGB_PY")); ap.add_argument("--phygen_iv2_python", default=default_env_python("phygen_iv2", "PGB_IV2_PY"))
    ap.add_argument("--llava_attn", default="sdpa", choices=["sdpa", "flash_attention_2", "eager"], help="공식 기본은 flash_attention_2 이지만 env phygen 에 flash_attn 이 없음")
    ap.add_argument("--llava_desc", default="official", choices=["official", "fixed"], help="official = 공식 code 그대로 ('Middle Frame' 이 아닌 24 prompt 는 앞 prompt 의 description 으로 질문), fixed = 자기 description")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--allow_outside_workdir", action="store_true", help="시험용: eval_dir·record_dir 가 ROOT/workdir 밖이어도 허용")
    a = ap.parse_args(argv)
    if a.batch_size < 1:
        raise SystemExit("[phygenbench_eval] --batch_size 는 1 이상")
    for k in ("videos", "captions", "eval_dir", "record_dir", "hf_hub", "official", "phygen_python", "phygen_iv2_python"):
        setattr(a, k, os.path.abspath(getattr(a, k)))
    if not a.allow_outside_workdir:             # 기존 결과를 읽거나 고치기 전에 확인
        for d in (a.eval_dir, a.record_dir):
            check_output_dir(d, os.path.realpath(os.path.join(ROOT, "workdir")))
    items = read_items(a.videos, a.captions, load_bench(a.official))
    bad = preflight(a)
    n = apply_patch(os.path.join(a.official, "PhyGenEval"), patch_ctx("/ws", a.hf_hub, "/x.pt", a.llava_attn, a.llava_desc, "0"), write=False)
    done = read_done(os.path.join(a.record_dir, "phygenbench_open.jsonl")) if not a.dry_run else {}
    todo = [x for x in items if x["idx"] not in done or done[x["idx"]]["sha256"] != x["sha256"]]
    print(f"[phygenbench_eval] video {len(items)} · 남은 {len(todo)} · batch {a.batch_size} · 공식 줄 대조 {n} 개 OK · llava_attn {a.llava_attn} · llava_desc {a.llava_desc}", flush=True)
    if a.dry_run:
        for st in STAGES:
            print(f"  {st['name']:15s} env={st['py']:10s} {st['script']}")
        for b in bad:
            print("  [문제] " + b)
        return 1 if bad else 0
    if bad:
        raise SystemExit("[phygenbench_eval] 시작 전 점검 실패:\n  " + "\n  ".join(bad))
    os.makedirs(a.record_dir, exist_ok=True)
    key = check_fingerprint(a, items, eval_key(a)); key_txt = json.dumps(key, sort_keys=True)
    status = os.path.join(a.record_dir, "phygenbench_status.json")
    def on_term(sig, frame):
        raise KeyboardInterrupt
    old = signal.signal(signal.SIGTERM, on_term)
    write_json(status, {"state": "running", "time": time.strftime("%F %T")})
    try:
        with open(os.path.join(a.record_dir, "phygenbench_open.jsonl"), "a", encoding="utf-8") as f:
            for s in range(0, len(items), a.batch_size):     # 묶음은 전체 목록 기준으로 고정 → 일부만 기록하고 끊겨도 같은 작업공간의 끝난 단계를 다시 씀
                batch = items[s:s + a.batch_size]
                miss = {x["idx"] for x in todo}
                if not miss & {x["idx"] for x in batch}:
                    continue
                txt = key_txt + json.dumps([[x["idx"], x["sha256"]] for x in batch])
                for r in score_batch([x for x in batch if x["idx"] in miss], run_batch(a, batch, txt, runner)):
                    f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush(); os.fsync(f.fileno()); done[r["idx"]] = r
    except KeyboardInterrupt:
        write_json(status, {"state": "interrupted", "time": time.strftime("%F %T"), "done": len(done)})
        print("[phygenbench_eval] 중단됨 (실패 아님). 같은 명령으로 이어 감", flush=True)
        return 130
    except SystemExit as e:
        write_json(status, {"state": "failed", "time": time.strftime("%F %T"), "error": str(e)[:500]})
        raise
    finally:
        signal.signal(signal.SIGTERM, old)
    summarize(a, items, done)
    write_json(status, {"state": "done", "time": time.strftime("%F %T"), "done": len(done)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
