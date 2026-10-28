#!/usr/bin/env python
"""verify_data.py: check the data files of the reproduction package against data/MANIFEST.json
(SHA-256 of every committed file; presence of the optional local-only files).

    python data/verify_data.py            exit code 0 if every committed file is present and intact
    python data/verify_data.py --write    recompute the manifest hashes (maintainers only)
"""
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MAN = Path(__file__).resolve().parent / "MANIFEST.json"


def sha256(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def main():
    man = json.loads(MAN.read_text(encoding="utf-8"))
    write = "--write" in sys.argv
    bad = 0
    for ds in man["datasets"]:
        for f in ds.get("files", []):
            p = REPO / f["path"]
            if not p.exists():
                print(f"  MISSING   {f['path']}"); bad += 1; continue
            if write:
                f["sha256"], f["bytes"] = sha256(p), p.stat().st_size; continue
            ok = sha256(p) == f["sha256"]
            print(f"  {'ok' if ok else 'CHANGED':9s} {f['path']}"); bad += (not ok)
        for f in ds.get("optional", []):
            print(f"  {'present' if (REPO / f).exists() else 'absent':9s} {f}  (optional, local only)")
    if write:
        MAN.write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print("manifest hashes written")
    else:
        print("committed data intact" if not bad else f"{bad} committed data file(s) missing or changed")
    sys.exit(1 if bad and not write else 0)


if __name__ == "__main__":
    main()
