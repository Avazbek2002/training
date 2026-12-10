#!/usr/bin/env python3
"""download_minio.py - download an object (or everything under a prefix) from MinIO, resumable.

Credentials come from environment variables, never from the command line or this file:
  export MINIO_ENDPOINT=minio.example.com:9000     # host:port (an http(s):// prefix is also fine)
  export MINIO_ACCESS_KEY=...
  export MINIO_SECRET_KEY=...
  export MINIO_SECURE=true                         # false for plain http (ignored if the endpoint has a scheme)

Usage:
  pip install minio
  python download_minio.py --bucket raw-videos --object videos.zip --out ./incoming
  python download_minio.py --bucket raw-videos --prefix parts/ --out ./incoming --join videos.zip
  python download_minio.py --bucket raw-videos --list                      # see what is there

An interrupted download continues from the bytes already on disk (<file>.part), so just re-run
the same command. Finished files with the right size are skipped. With --join, the pieces
(part_*) are concatenated in order and, if SHA256SUMS / ORIGINAL_SHA256 were uploaded with them
(split_zip.sh creates both), every piece and the final file are checked against them.
"""
import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

from minio import Minio


def make_client():
    ep = os.environ.get("MINIO_ENDPOINT", "").strip()
    ak, sk = os.environ.get("MINIO_ACCESS_KEY"), os.environ.get("MINIO_SECRET_KEY")
    if not (ep and ak and sk):
        sys.exit("set MINIO_ENDPOINT, MINIO_ACCESS_KEY and MINIO_SECRET_KEY in your environment first")
    secure = os.environ.get("MINIO_SECURE", "true").lower() not in ("0", "false", "no")
    if ep.startswith(("http://", "https://")):
        secure = ep.startswith("https://")
        ep = ep.split("://", 1)[1]
    return Minio(ep.rstrip("/"), access_key=ak, secret_key=sk, secure=secure)


def sha256(path, block=8 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def download(c, bucket, obj, dest, retries):
    """Download obj to dest, resuming from dest.part. Returns dest."""
    size = c.stat_object(bucket, obj).size
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == size:
        print(f"  {obj}: already here ({size / 1e6:,.0f} MB), skipped")
        return dest
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        if have > size:                                   # stale/corrupt partial: start over
            part.unlink()
            have = 0
        t0 = time.time()
        try:
            if have < size:
                r = c.get_object(bucket, obj, offset=have)
                try:
                    with open(part, "ab") as f:
                        for chunk in r.stream(1 << 20):
                            f.write(chunk)
                            got = f.tell()
                            print(f"\r  {obj}: {100 * got / max(size, 1):5.1f}%  {got / 1e6:,.0f}/"
                                  f"{size / 1e6:,.0f} MB  {(got - have) / 1e6 / max(time.time() - t0, 1e-6):5.1f} MB/s",
                                  end="", flush=True)
                finally:
                    r.close()
                    r.release_conn()
                print()
            if part.stat().st_size == size:
                part.replace(dest)
                return dest
            raise IOError(f"got {part.stat().st_size} of {size} bytes")
        except Exception as e:
            print(f"\n  attempt {attempt}/{retries} failed: {e} (will resume from the bytes on disk)")
            if attempt == retries:
                raise
            time.sleep(min(30, 2 ** attempt))


def join_parts(folder, out_path):
    folder = Path(folder)
    parts = sorted(folder.rglob("part_*"))
    parts = [p for p in parts if not p.name.endswith(".part")]
    if not parts:
        sys.exit(f"no part_* files found under {folder}")
    sums = next(iter(folder.rglob("SHA256SUMS")), None)
    if sums:
        want = dict(line.split()[::-1] for line in sums.read_text().splitlines() if line.strip())
        bad = [p.name for p in parts if p.name in want and sha256(p) != want[p.name]]
        if bad:
            sys.exit(f"CORRUPT pieces (delete them and re-run to fetch them again): {bad}")
        print(f"all {len(parts)} pieces match SHA256SUMS")
    else:
        print("no SHA256SUMS found, skipping per-piece check")
    with open(out_path, "wb") as out:
        for p in parts:
            with open(p, "rb") as f:
                while chunk := f.read(8 << 20):
                    out.write(chunk)
    print(f"joined {len(parts)} pieces -> {out_path} ({Path(out_path).stat().st_size / 1e6:,.0f} MB)")
    orig = next(iter(folder.rglob("ORIGINAL_SHA256")), None)
    if orig:
        ok = sha256(out_path) == orig.read_text().strip()
        print("whole-file SHA-256:", "MATCHES the original" if ok else "DOES NOT MATCH the original")
        if not ok:
            sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bucket", required=True)
    ap.add_argument("--object", help="one object name, e.g. videos.zip or parts/part_aa")
    ap.add_argument("--prefix", help="download everything under this prefix, e.g. parts/")
    ap.add_argument("--out", default=".", help="destination folder")
    ap.add_argument("--join", metavar="FILE", help="after downloading a prefix, concatenate part_* into FILE")
    ap.add_argument("--list", action="store_true", help="just list objects (under --prefix if given)")
    ap.add_argument("--retries", type=int, default=8)
    a = ap.parse_args()

    c = make_client()
    if a.list or not (a.object or a.prefix is not None):
        for o in c.list_objects(a.bucket, prefix=a.prefix or "", recursive=True):
            print(f"{o.size / 1e6:10,.1f} MB  {o.object_name}")
        if not a.list:
            print("\n(give --object NAME or --prefix PREFIX to download)")
        return
    out = Path(a.out)
    if a.object:
        download(c, a.bucket, a.object, out / Path(a.object).name, a.retries)
    else:
        objs = [o.object_name for o in c.list_objects(a.bucket, prefix=a.prefix, recursive=True)
                if not o.object_name.endswith("/")]
        if not objs:
            sys.exit(f"nothing under {a.bucket}/{a.prefix}")
        print(f"downloading {len(objs)} object(s) from {a.bucket}/{a.prefix}")
        for name in objs:
            download(c, a.bucket, name, out / name[len(a.prefix):], a.retries)
        if a.join:
            join_parts(out, out / a.join)
    print("done")


if __name__ == "__main__":
    main()
