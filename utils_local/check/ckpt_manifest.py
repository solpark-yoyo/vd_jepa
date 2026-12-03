"""ckpt manifest: what has to be in ROOT/ckpt/ (copied by hand on the offline server), and a check against it.

  python -m utils_local.check.ckpt_manifest make  --needs utils_local/check/ckpt_needs.json [--sha_min_mb 100]   (on a server that has ckpt/)
  python -m utils_local.check.ckpt_manifest check [--todo B1] [--sha]       → missing / short / extra files, exit 1 if any needed file is missing or short
  python -m utils_local.check.ckpt_manifest md                              → markdown tables for research_log/ckpt_structure_*.md
  python -m utils_local.check.ckpt_manifest add --top original_ckpt/<M> --src <dir>   → add one top folder from a copy elsewhere
      (a folder that is not in this ROOT's ckpt/ but must be put there by hand on the offline server; files, bytes, sha256 from the
      HF etag or computed). Its ckpt_needs.json entry should have "offline_only": true: then `check` without --todo shows it as
      "ABS … vd_jepa 에 없음 (H100 에서 넣을 것)" when the whole folder is absent, not as an error; with --todo <a TODO that needs it> it is BAD.

The manifest (utils_local/check/ckpt_manifest.json) lists every regular file under ckpt/ (path relative to ROOT/ckpt, bytes) and, for the large
ones, a sha256: the HF etag from the download metadata (<model>/.cache/huggingface/download/<file>.metadata, = sha256 of an LFS file) when there
is one, else computed here. Symlinks (hf_hub snapshots → blobs) are listed with their text, relative inside ckpt/.
ckpt_needs.json maps a top folder (e.g. "original_ckpt/vjepa2-vitl-fpc64-256") to the TODOs / shells that read it and where it came from.
Paths are relative to ROOT (= the folder with utils_local/ and shells/), so the check works wherever ROOT is copied.
"""
import argparse
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(HERE, "ckpt_manifest.json")


def sha256(path, buf=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(buf)
            if not b:
                return h.hexdigest()
            h.update(b)


def hf_meta(top_abs, rel_in_top):
    """HF download metadata of a file (commit, etag) or None. Layout: <top>/.cache/huggingface/download/<rel>.metadata (3 lines)."""
    p = os.path.join(top_abs, ".cache", "huggingface", "download", rel_in_top + ".metadata")
    try:
        lines = open(p).read().split("\n")
        return {"commit": lines[0].strip(), "etag": lines[1].strip().strip('"')}
    except (OSError, IndexError):
        return None


def top_of(rel, needs):
    for t in sorted(needs, key=len, reverse=True):
        if rel == t or rel.startswith(t + "/"):
            return t
    parts = rel.split("/")
    return "/".join(parts[:2]) if len(parts) > 2 else parts[0]


def make(a):
    ck = os.path.join(ROOT, "ckpt")
    needs = json.load(open(a.needs)) if a.needs else {}
    files, links = [], []
    for d, dirs, fs in os.walk(ck):
        dirs.sort()
        for n in sorted(fs):
            p = os.path.join(d, n)
            rel = os.path.relpath(p, ck)
            if "/.cache/huggingface/" in "/" + rel or n.endswith(".lock"):
                continue  # HF download bookkeeping: not read by the code
            if os.path.islink(p):
                links.append({"path": rel, "to": os.readlink(p), "ok": os.path.exists(p)})
                continue
            size = os.path.getsize(p)
            row = {"path": rel, "bytes": size}
            if size >= a.sha_min_mb * 2 ** 20:
                t = top_of(rel, needs)
                m = hf_meta(os.path.join(ck, t), os.path.relpath(p, os.path.join(ck, t)))
                if os.path.basename(d) == "blobs" and len(n) == 64 and all(ch in "0123456789abcdef" for ch in n):
                    row.update(sha256=n, sha_from="hf_blob_name")   # HF cache blob: its name is the LFS sha256
                elif m and len(m["etag"]) == 64:
                    row.update(sha256=m["etag"], sha_from="hf_etag", hf_commit=m["commit"])
                else:
                    print(f"[make] sha256 {rel} ({size / 2 ** 30:.1f} GiB)", flush=True)
                    row.update(sha256=sha256(p), sha_from="computed")
                    if m:
                        row["hf_commit"] = m["commit"]
            files.append(row)
    tops = {}
    for r in files:
        t = top_of(r["path"], needs)
        s = tops.setdefault(t, {"bytes": 0, "files": 0, **needs.get(t, {})})
        s["bytes"] += r["bytes"]; s["files"] += 1
        c = r.get("hf_commit")
        if c:
            s.setdefault("hf_commit", c)
    out = {"made": __import__("time").strftime("%Y-%m-%d %H:%M:%S"), "sha_min_mb": a.sha_min_mb, "tops": tops, "files": files, "symlinks": links}
    json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(f"[make] {len(files)} files, {len(links)} symlinks, {len(tops)} top folders → {a.out}")
    return 0


def check(a):
    m = json.load(open(a.manifest))
    ck = os.path.join(ROOT, "ckpt")
    tops = m["tops"]
    want = {t for t, s in tops.items() if not a.todo or a.todo in s.get("needed_by", [])}
    bad = 0
    for t in sorted(want):
        opt = tuple(tops[t].get("optional", []))   # ckpt_needs.json: path prefixes (under the top folder) the code does not read
        rows = [r for r in m["files"] if top_of(r["path"], tops) == t and not (opt and r["path"][len(t) + 1:].startswith(opt))]
        if tops[t].get("offline_only") and not os.path.isdir(os.path.join(ck, t)) and not a.todo:
            print(f"ABS ckpt/{t}: {len(rows)} files {tops[t]['bytes'] / 2 ** 30:.2f} GiB — 이 ROOT 의 ckpt 에 없음 (H100 에서 손으로 넣을 것; "
                  f"TODO={tops[t].get('needed_by', ['?'])[0]} 로 확인하면 BAD)  ← {', '.join(tops[t].get('needed_by', []))}")
            continue
        miss, short, shabad = [], [], []
        for r in rows:
            p = os.path.join(ck, r["path"])
            if not os.path.isfile(p):
                miss.append(r["path"]); continue
            if os.path.getsize(p) != r["bytes"]:
                short.append(f"{r['path']} ({os.path.getsize(p)} != {r['bytes']})"); continue
            if a.sha and r.get("sha256") and sha256(p) != r["sha256"]:
                shabad.append(r["path"])
        links = [l for l in m.get("symlinks", []) if top_of(l["path"], tops) == t]
        lbad = [l["path"] for l in links if not os.path.exists(os.path.join(ck, l["path"]))]
        st = "OK" if not (miss or short or shabad or lbad) else "BAD"
        bad += st == "BAD"
        print(f"{st:3s} ckpt/{t}: {len(rows)} files {tops[t]['bytes'] / 2 ** 30:.2f} GiB, missing {len(miss)}, size differs {len(short)}"
              f"{', sha256 differs ' + str(len(shabad)) if a.sha else ''}, broken links {len(lbad)} / {len(links)}  ← {', '.join(tops[t].get('needed_by', []))}")
        for x in (miss + short + shabad + lbad)[:a.show]:
            print(f"      {x}")
    print(f"[ckpt_check] {'OK' if not bad else f'{bad} folder(s) not ready'} (todo={a.todo or 'all'}, sha={'on' if a.sha else 'off'}, root={ROOT})")
    return 1 if bad else 0


def scan(src, rel_top, sha_min_mb, needs_top):
    """files (path = rel_top/<rel in src>, bytes, sha256 for big ones) and symlinks of one top folder at src (may be outside ROOT)."""
    files, links = [], []
    for d, dirs, fs in os.walk(src):
        dirs.sort()
        for n in sorted(fs):
            p = os.path.join(d, n)
            rin = os.path.relpath(p, src)
            if "/.cache/huggingface/" in "/" + rin or n.endswith(".lock"):
                continue
            rel = os.path.join(rel_top, rin)
            if os.path.islink(p):
                links.append({"path": rel, "to": os.readlink(p), "ok": os.path.exists(p)}); continue
            size = os.path.getsize(p)
            row = {"path": rel, "bytes": size}
            if size >= sha_min_mb * 2 ** 20:
                m = hf_meta(src, rin)
                if m and len(m["etag"]) == 64:
                    row.update(sha256=m["etag"], sha_from="hf_etag", hf_commit=m["commit"])
                else:
                    print(f"[add] sha256 {rel} ({size / 2 ** 30:.1f} GiB)", flush=True)
                    row.update(sha256=sha256(p), sha_from="computed")
            files.append(row)
    return files, links


def add(a):
    m = json.load(open(a.manifest))
    needs = json.load(open(a.needs))
    if a.top not in needs:
        raise SystemExit(f"[add] {a.top} 가 {a.needs} 에 없음 (needed_by·source 를 먼저 적기)")
    files, links = scan(os.path.abspath(a.src), a.top, m.get("sha_min_mb", 100), needs[a.top])
    m["files"] = [r for r in m["files"] if top_of(r["path"], {a.top: 1}) != a.top] + files
    m["symlinks"] = [l for l in m.get("symlinks", []) if top_of(l["path"], {a.top: 1}) != a.top] + links
    s = {"bytes": sum(r["bytes"] for r in files), "files": len(files), **needs[a.top]}
    c = next((r["hf_commit"] for r in files if r.get("hf_commit")), None)
    if c:
        s["hf_commit"] = c
    m["tops"][a.top] = s
    m.setdefault("added", {})[a.top] = __import__("time").strftime("%Y-%m-%d %H:%M:%S")
    json.dump(m, open(a.manifest, "w"), indent=1, ensure_ascii=False)
    print(f"[add] {a.top}: {len(files)} files {s['bytes'] / 2 ** 30:.2f} GiB, {len(links)} symlinks → {a.manifest}")
    return 0


def md(a):
    m = json.load(open(a.manifest))
    print("| ckpt/ 아래 자리 | 크기 | 파일 수 | 출처 (HF repo · revision) | 쓰는 TODO · shell |\n|---|---:|---:|---|---|")
    for t, s in sorted(m["tops"].items()):
        src = s.get("source", "?") + (f" @ `{s['hf_commit'][:12]}`" if s.get("hf_commit") else "")
        print(f"| `{t}` | {s['bytes'] / 2 ** 30:.2f} GiB ({s['bytes']:,} B) | {s['files']} | {src} | {', '.join(s.get('needed_by', [])) or '-'} |")
    big = [r for r in m["files"] if r.get("sha256")]
    print(f"\n주요 가중치 ({m['sha_min_mb']} MB 이상, {len(big)} 개) sha256 (hf_etag = HF 가 준 LFS sha256, computed = 이 서버에서 계산):\n")
    print("| 파일 (ckpt/ 아래) | 크기 | sha256 | 근거 |\n|---|---:|---|---|")
    for r in big:
        print(f"| `{r['path']}` | {r['bytes']:,} | `{r['sha256']}` | {r['sha_from']} |")
    if m.get("symlinks"):
        print(f"\nsymlink {len(m['symlinks'])} 개 (모두 ckpt/ 안을 가리키는 상대 경로여야 함; 복사할 때 `cp -a`/`rsync -a` 로 그대로):")
        tos = {}
        for l in m["symlinks"]:
            tos.setdefault(l["path"].split("/snapshots/")[0], 0)
            tos[l["path"].split("/snapshots/")[0]] += 1
        for k, v in sorted(tos.items()):
            print(f"- `{k}`: {v}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("make"); p.add_argument("--needs", default=os.path.join(HERE, "ckpt_needs.json"))
    p.add_argument("--out", default=MANIFEST); p.add_argument("--sha_min_mb", type=float, default=100)
    p = sub.add_parser("check"); p.add_argument("--manifest", default=MANIFEST); p.add_argument("--todo", default="")
    p.add_argument("--sha", action="store_true"); p.add_argument("--show", type=int, default=10)
    p = sub.add_parser("md"); p.add_argument("--manifest", default=MANIFEST)
    p = sub.add_parser("add"); p.add_argument("--manifest", default=MANIFEST); p.add_argument("--needs", default=os.path.join(HERE, "ckpt_needs.json"))
    p.add_argument("--top", required=True); p.add_argument("--src", required=True)
    a = ap.parse_args(argv)
    return {"make": make, "check": check, "md": md, "add": add}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
