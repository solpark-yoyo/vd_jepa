"""[phyco] 내려받은 압축 풀기 (CPU). 압축 파일마다 <dest>/.done/<이름>.done (압축 크기·mtime·풀기 설정) → 같은 명령 다시 = 같은 것은 건너뜀 (resume).
  phyco : datasets/phyco/phyco_kubric/<scenario>/<date>.tar.gz → <scenario>/extracted/<date>/<id>/{<scenario>__<date>__<id>.mp4 (= rgba.mp4), metadata.json}
          (--phyco_members rgba.mp4,metadata.json 만 풂: depth·segmentation·pkl 은 안 씀; 영상 이름을 겹치지 않게 바꿈)
  vp2   : datasets/phyco/videophy2_train/videophy2_train.zip → videophy2_train/videos/<model 폴더>/<name>.mp4 (zip 의 cp437 이름 → UTF-8;
          ';' 앞에서 잘린 확장자 없는 이름에는 .mp4 를 붙임)
  wisa  : datasets/phyco/wisa80k_videos/data/videos/<k>.zip → wisa80k_videos/extracted/<k>/…
<dest>/.tmp_<압축>/ 에 푼 뒤 맨 위 폴더 단위로 바꿔 넣음 (옛 파일이 남지 않음). 풀다 끊기면 .done 이 없어 다음에 다시 풂. hf download 는 다 받은 뒤에만 파일을 제자리로 옮기므로 보이는 압축은 완전함.
  python -m utils_local.phyco.prep_data --what phyco,vp2,wisa [--root datasets/phyco]
"""
import argparse
import glob
import os
import sys
import shutil
import tarfile
import zipfile

from utils_local.common.progress import pbar


def mark(dest, name):
    return os.path.join(dest, ".done", name + ".done")


def sig(src, opts):
    """압축 지문 (크기·mtime_ns) + 풀기 설정 → .done 에 적고 같을 때만 건너뜀 (압축이 바뀌거나 설정이 다르면 다시 풂)."""
    st = os.stat(src)
    return f"{st.st_size}:{st.st_mtime_ns}:{opts}"


def done(dest, name, sg):
    p = mark(dest, name)
    return os.path.isfile(p) and open(p).read() == sg


def set_done(dest, name, sg):
    os.makedirs(os.path.join(dest, ".done"), exist_ok=True)
    with open(mark(dest, name) + ".tmp", "w") as f:
        f.write(sg)
    os.replace(mark(dest, name) + ".tmp", mark(dest, name))


def safe_path(dest, rel):
    p = os.path.realpath(os.path.join(dest, rel))
    if not p.startswith(os.path.realpath(dest) + os.sep):
        raise SystemExit(f"[prep_data] 압축 안 경로가 바깥을 가리킴: {rel}")
    return p


def phyco_name(scen, rel):
    """<date>/<id>/rgba.mp4 → <date>/<id>/<scen>__<date>__<id>.mp4 (뒤 단계 aux_data 가 파일 이름 stem 으로 clip 을 구별 → 겹치지 않게).
    다른 파일 (metadata.json) 은 그대로."""
    parts = rel.split("/")
    if parts[-1] == "rgba.mp4" and len(parts) >= 3:
        return "/".join(parts[:-1] + [f"{scen}__{parts[-3]}__{parts[-2]}.mp4"])
    return rel


def untar(src, dest, members, scen):
    keep = set(members.split(",")) if members else None
    with tarfile.open(src, "r:gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            if keep and os.path.basename(m.name) not in keep:
                continue
            out = safe_path(dest, phyco_name(scen, m.name))
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with tf.extractfile(m) as fi, open(out + ".tmp", "wb") as fo:
                while True:
                    b = fi.read(1 << 20)
                    if not b:
                        break
                    fo.write(b)
            os.replace(out + ".tmp", out)


def zip_name(info):
    """zip 이름 복구: UTF-8 flag (0x800) 가 없으면 python 이 cp437 로 읽음 → UTF-8 로 다시 (안 되면 그대로)."""
    if info.flag_bits & 0x800:
        return info.filename
    try:
        return info.filename.encode("cp437").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return info.filename


def unzip(src, dest, strip=0, only_ext=".mp4", noext_as=None):
    """strip: 앞 경로 단계 수를 뗌 (VideoPhy-2: 'videophy2_train/' → <model>/<name>, 같은 이름이 다른 model 폴더에 있음).
    noext_as=".mp4": 확장자 없는 파일도 영상으로 보고 이름에 붙임 (VideoPhy-2 zip 은 caption 에 ';' 가 있으면 이름이 ';' 앞에서 잘리고 확장자가 없음)."""
    with zipfile.ZipFile(src) as zf:
        for info in zf.infolist():
            name = zip_name(info)
            base = os.path.basename(name)
            if info.is_dir() or "__MACOSX" in name.split("/") or base.startswith("."):
                continue                                         # macOS 부속 (._x.mp4, .DS_Store) 은 영상이 아님
            noext = bool(noext_as) and not base.lower().endswith(only_ext or ".mp4")
            if only_ext and not base.lower().endswith(only_ext) and not noext:
                continue
            parts = name.split("/")[strip:]
            if not parts:
                continue
            rel = "/".join(parts)
            if noext:
                rel += noext_as
            out = safe_path(dest, rel)
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with zf.open(info) as fi, open(out + ".tmp", "wb") as fo:
                while True:
                    b = fi.read(1 << 20)
                    if not b:
                        break
                    fo.write(b)
            os.replace(out + ".tmp", out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="datasets/phyco"); ap.add_argument("--what", default="phyco,vp2,wisa")
    ap.add_argument("--phyco_members", default="rgba.mp4,metadata.json")
    a = ap.parse_args(argv)
    jobs = []
    if "phyco" in a.what:
        for src in sorted(glob.glob(os.path.join(a.root, "phyco_kubric", "*", "*.tar.gz"))):
            name = os.path.basename(src)
            if name.startswith("data_stats"):
                continue
            jobs.append(("tar", src, os.path.join(os.path.dirname(src), "extracted"), name))
    if "vp2" in a.what:
        src = os.path.join(a.root, "videophy2_train", "videophy2_train.zip")
        if os.path.isfile(src):
            jobs.append(("zipvp2", src, os.path.join(a.root, "videophy2_train", "videos"), "videophy2_train.zip"))
    if "wisa" in a.what:
        for src in sorted(glob.glob(os.path.join(a.root, "wisa80k_videos", "data", "videos", "*.zip"))):
            k = os.path.basename(src)[:-4]
            jobs.append(("zip", src, os.path.join(a.root, "wisa80k_videos", "extracted", k), os.path.basename(src)))
    opts = lambda kind: f"{kind}|{a.phyco_members if kind == 'tar' else ''}|v4"
    todo = [j for j in jobs if not done(j[2], j[3], sig(j[1], opts(j[0])))]
    print(f"[prep_data] 압축 {len(jobs)} 개, 남은 것 {len(todo)}", flush=True)
    bad = []
    for kind, src, dest, name in pbar(todo, desc="[prep_data]", unit="file"):
        try:
            os.makedirs(dest, exist_ok=True)
            tmp = os.path.join(dest, f".tmp_{name}")             # 새로 푼 뒤 바꿔 넣음 (설정이 바뀌어 다시 풀 때 옛 파일이 남지 않게)
            shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
            if kind == "tar":
                untar(src, tmp, a.phyco_members, os.path.basename(os.path.dirname(src)))
            else:
                unzip(src, tmp, strip=(1 if kind == "zipvp2" else 0), noext_as=(".mp4" if kind == "zipvp2" else None))
            for top in sorted(os.listdir(tmp)):                  # 맨 위 항목 (tar = <date>/, vp2 = <model>/, wisa = 그 zip 의 폴더) 단위로 교체
                old = os.path.join(dest, top)
                if os.path.lexists(old):
                    shutil.rmtree(old) if os.path.isdir(old) and not os.path.islink(old) else os.remove(old)
                os.replace(os.path.join(tmp, top), old)
            os.rmdir(tmp)
            set_done(dest, name, sig(src, opts(kind)))
        except (tarfile.TarError, zipfile.BadZipFile, EOFError, OSError) as e:
            bad.append((src, repr(e)))
            print(f"[prep_data] 실패 (다음에 다시): {src}: {e}", flush=True)
    print(f"[Done] prep_data: 실패 {len(bad)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
