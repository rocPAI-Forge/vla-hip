#!/usr/bin/env python3
"""Fetch files of a Hugging Face repo and check each against what its tree API lists: the size,
the sha256 of LFS files and the git blob id of the others. Resumes a short file; a file already
there and right is left alone. Standard library only (docs/g1-demo.md).

    gr00t_sonic_fetch.py model|dataset REPO OUTDIR [PATH ...]     # no PATH: every file

curl can stop a large file early and still return 0 (docs/gr00t-sonic.md, section 3); this
does not trust a transfer until the bytes match.
"""
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

API = "https://huggingface.co/api/{kind}s/{repo}/tree/main?recursive=1"
URL = {"model": "https://huggingface.co/{repo}/resolve/main/{path}",
       "dataset": "https://huggingface.co/datasets/{repo}/resolve/main/{path}"}


def tree(kind, repo):
    with urllib.request.urlopen(API.format(kind=kind, repo=repo), timeout=60) as r:
        return [e for e in json.load(r) if e["type"] == "file"]


def digest(path, lfs):
    """sha256 of an LFS file, git's blob id (sha1 of "blob <size>\\0" + content) of the others."""
    h = hashlib.sha256() if lfs else hashlib.sha1(b"blob %d\0" % path.stat().st_size)
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def download(url, out, size):
    out.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(8):
        have = out.stat().st_size if out.exists() else 0
        if have == size:
            return
        if have > size:
            out.unlink()
            have = 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=60) as r, open(out, "ab" if have else "wb") as f:
                if have and r.status != 206:  # the server sent the whole file
                    f.truncate(0)
                for b in iter(lambda: r.read(1 << 20), b""):
                    f.write(b)
        except OSError as e:
            print(f"  {out.name}: {e}; retrying", file=sys.stderr)
            time.sleep(3 * (attempt + 1))
    got = out.stat().st_size if out.exists() else 0
    if got != size:
        sys.exit(f"{out}: {got} of {size} bytes after 8 tries")


def main():
    if len(sys.argv) < 4 or sys.argv[1] not in URL:
        sys.exit(__doc__)
    kind, repo, outdir, want = sys.argv[1], sys.argv[2], Path(sys.argv[3]), set(sys.argv[4:])
    entries = [e for e in tree(kind, repo) if not want or e["path"] in want]
    missing = want - {e["path"] for e in entries}
    if missing:
        sys.exit(f"{repo}: no {', '.join(sorted(missing))}")
    total = 0
    for e in entries:
        out, size = outdir / e["path"], e["size"]
        lfs = e.get("lfs")
        expect = lfs["oid"] if lfs else e["oid"]
        if out.exists() and out.stat().st_size == size and digest(out, lfs) == expect:
            continue
        print(f"  {e['path']} ({size:,} bytes)", flush=True)
        download(URL[kind].format(repo=repo, path=e["path"]), out, size)
        if digest(out, lfs) != expect:
            out.unlink()
            sys.exit(f"{out}: checksum differs from {repo}'s; removed, run again")
        total += size
    print(f"{repo}: {len(entries)} files in {outdir}, checked ({total:,} bytes fetched now)")


if __name__ == "__main__":
    main()
