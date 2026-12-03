"""OpenVid-1M (HF dataset nkp37/OpenVid-1M) zip 을 HTTP Range 로 부분 읽기.

- zip 전체를 받지 않고 끝부분(EOCD / ZIP64)과 central directory 만 읽어 member index 를 만든다.
- 분할 zip (OpenVid_partN_partaa + _partab ...) 은 조각을 이어 붙인 하나의 논리 파일로 보고 offset 을 조각에 매핑.
- member 하나는 local header + 데이터만 range 로 받는다 (stored 또는 deflate).
모든 요청의 실제 전송 byte 를 Remote.bytes 에 누적.
"""
import struct
import time
import zlib

import requests
from huggingface_hub import hf_hub_url, HfApi

REPO = "nkp37/OpenVid-1M"


class Remote:
    """여러 조각을 이어 붙인 논리 파일에 대한 range 읽기."""

    def __init__(self, paths_sizes, session=None):
        self.parts = [(hf_hub_url(REPO, p, repo_type="dataset"), s) for p, s in paths_sizes]
        self.size = sum(s for _, s in paths_sizes)
        self.s = session or requests.Session()
        self.bytes = 0
        self.requests = 0

    def _get(self, url, a, b):
        for attempt in range(4):
            try:
                r = self.s.get(url, headers={"Range": f"bytes={a}-{b}"}, timeout=120, allow_redirects=True)
                if r.status_code != 206:
                    raise RuntimeError(f"Range 미지원 또는 오류: HTTP {r.status_code} ({url})")
                self.bytes += len(r.content)
                self.requests += 1
                return r.content
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(2 ** (attempt + 1))

    def read(self, off, n):
        """논리 offset 에서 n byte."""
        out, pos = [], 0
        for url, sz in self.parts:
            lo, hi = pos, pos + sz
            a, b = max(off, lo), min(off + n, hi)
            if a < b:
                out.append(self._get(url, a - lo, b - lo - 1))
            pos = hi
        data = b"".join(out)
        if len(data) != n:
            raise RuntimeError(f"읽은 길이 {len(data)} != 요청 {n}")
        return data


def zip_groups(api=None):
    """{논리 zip 이름: [(path, size), ...]} — 분할 조각은 이름순으로 묶음."""
    api = api or HfApi()
    files = [f for f in api.list_repo_tree(REPO, repo_type="dataset", recursive=False) if hasattr(f, "size")]
    groups = {}
    for f in files:
        p = f.path
        if p.endswith(".zip"):
            groups.setdefault(p[:-4], []).append((p, f.size))
        elif "_part" in p and p.rsplit("_part", 1)[-1].isalpha() and p.startswith("OpenVid_part"):
            groups.setdefault(p.rsplit("_part", 1)[0], []).append((p, f.size))
    return {k: sorted(v) for k, v in groups.items()}


def central_directory(rem, tail=1 << 16):
    """→ (entries, info). entries: {name: (local_header_offset, comp_size, method, uncomp_size, crc)}"""
    t = rem.read(rem.size - tail, tail)
    i = t.rfind(b"PK\x05\x06")
    if i < 0:
        raise RuntimeError("EOCD 없음")
    _, _, _, n_this, n_total, cd_size, cd_off, _ = struct.unpack("<IHHHHIIH", t[i:i + 22])
    j = t.rfind(b"PK\x06\x07", 0, i)      # ZIP64 locator
    zip64 = j >= 0
    if zip64:
        _, _, z64_off, _ = struct.unpack("<IIQI", t[j:j + 20])
        z = rem.read(z64_off, 56)
        (sig, _, _, _, _, _, n_this, n_total, cd_size, cd_off) = struct.unpack("<IQHHIIQQQQ", z)
        if sig != 0x06064B50:
            raise RuntimeError("ZIP64 EOCD 서명 불일치")
    cd = rem.read(cd_off, cd_size)
    entries, p = {}, 0
    while p < len(cd):
        if cd[p:p + 4] != b"PK\x01\x02":
            raise RuntimeError(f"central directory 파싱 실패 at {p}")
        (_, _, _, _, method, _, _, crc, csize, usize, nlen, elen, clen, _, _, _, loff) = struct.unpack(
            "<IHHHHHHIIIHHHHHII", cd[p:p + 46])
        name = cd[p + 46:p + 46 + nlen].decode("utf-8", "replace")
        extra = cd[p + 46 + nlen:p + 46 + nlen + elen]
        # ZIP64 extra field (0x0001): 0xFFFFFFFF 인 값만 순서대로
        q = 0
        while q + 4 <= len(extra):
            hid, hsz = struct.unpack("<HH", extra[q:q + 4])
            if hid == 1:
                vals = extra[q + 4:q + 4 + hsz]
                k = 0
                if usize == 0xFFFFFFFF:
                    usize = struct.unpack("<Q", vals[k:k + 8])[0]; k += 8
                if csize == 0xFFFFFFFF:
                    csize = struct.unpack("<Q", vals[k:k + 8])[0]; k += 8
                if loff == 0xFFFFFFFF:
                    loff = struct.unpack("<Q", vals[k:k + 8])[0]; k += 8
            q += 4 + hsz
        entries[name] = (loff, csize, method, usize, crc)
        p += 46 + nlen + elen + clen
    return entries, {"n_entries": len(entries), "cd_size": cd_size, "cd_offset": cd_off, "zip64": zip64,
                     "n_total": n_total}


def read_member(rem, entry):
    """local header 를 읽고 데이터만 받아 압축 해제. → bytes"""
    loff, csize, method, usize, crc = entry
    h = rem.read(loff, 30)
    if h[:4] != b"PK\x03\x04":
        raise RuntimeError("local header 서명 불일치")
    nlen, elen = struct.unpack("<HH", h[26:30])
    data = rem.read(loff + 30 + nlen + elen, csize)
    if method == 0:
        out = data
    elif method == 8:
        out = zlib.decompress(data, -15)
    else:
        raise RuntimeError(f"지원하지 않는 압축 방식 {method}")
    if len(out) != usize or (zlib.crc32(out) & 0xFFFFFFFF) != crc:
        raise RuntimeError("크기 또는 CRC 불일치")
    return out
