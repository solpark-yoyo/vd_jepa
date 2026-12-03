"""env check: the packages named in a requirements file vs what this python has (installed version, import).

  python -m utils_local.check.env_check --req env/requirements.txt [--json_out <file>] [--import_mods torch,av]

A line is "name", "name==ver", "name>=ver" or "name<ver"; comments and blank lines are skipped. Status per package:
  OK (installed, version matches when pinned), MISMATCH (installed, other version), MISSING (not installed).
Exit 0 when nothing is MISSING (MISMATCH is reported, not fatal), 1 otherwise.
"""
import argparse
import importlib
import json
import re
import sys
from importlib import metadata

LINE = re.compile(r"^\s*([A-Za-z0-9_.\-\[\]]+)\s*(==|>=|<=|<|>|~=)?\s*([^\s;#]*)")


def parse(path):
    out = []
    for raw in open(path, encoding="utf-8"):
        s = raw.split("#", 1)[0].strip()
        if not s or s.startswith("-"):
            continue
        m = LINE.match(s)
        if m:
            out.append((re.sub(r"\[.*\]", "", m.group(1)), m.group(2) or "", m.group(3) or ""))
    return out


def check(reqs):
    rows = []
    for name, op, ver in reqs:
        try:
            have = metadata.version(name)
        except metadata.PackageNotFoundError:
            rows.append({"name": name, "want": op + ver, "have": None, "status": "MISSING"})
            continue
        st = "MISMATCH" if op == "==" and ver and have != ver else "OK"
        rows.append({"name": name, "want": op + ver, "have": have, "status": st})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--req", required=True)
    ap.add_argument("--json_out", default="")
    ap.add_argument("--import_mods", default="", help="comma list of modules to import as well (e.g. torch,av)")
    a = ap.parse_args(argv)
    rows = check(parse(a.req))
    imports = {}
    for mod in [m for m in a.import_mods.split(",") if m]:
        try:
            importlib.import_module(mod)
            imports[mod] = "ok"
        except Exception as e:  # noqa: BLE001 - report any import failure
            imports[mod] = f"{type(e).__name__}: {e}"
    for r in rows:
        print(f"{r['status']:8s} {r['name']:28s} want {r['want'] or '-':16s} have {r['have'] or '-'}")
    for m, v in imports.items():
        print(f"IMPORT   {m:28s} {v}")
    n = {s: sum(r["status"] == s for r in rows) for s in ("OK", "MISMATCH", "MISSING")}
    verdict = "OK" if not n["MISSING"] and all(v == "ok" for v in imports.values()) else ("MISSING_ONLY" if not n["MISMATCH"] else "CONFLICT")
    print(f"[env_check] python {sys.version.split()[0]} {sys.executable}: {n} imports {imports} → {verdict}")
    if a.json_out:
        with open(a.json_out, "w") as f:
            json.dump({"python": sys.executable, "req": a.req, "counts": n, "rows": rows, "imports": imports, "verdict": verdict}, f, indent=1)
    return 0 if verdict == "OK" else 1


if __name__ == "__main__":
    sys.exit(main())
