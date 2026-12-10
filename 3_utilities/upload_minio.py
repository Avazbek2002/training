#!/usr/bin/env python3
"""upload_minio.py - upload a file (or every file in a folder) to MinIO.

Credentials come from environment variables, never from the command line or this file:
  export MINIO_ENDPOINT=minio.example.com:9000     # host:port (an http(s):// prefix is also fine)
  export MINIO_ACCESS_KEY=...
  export MINIO_SECRET_KEY=...
  export MINIO_SECURE=true                         # false for plain http (ignored if the endpoint has a scheme)

Usage:
  pip install minio
  python upload_minio.py videos.zip --bucket raw-videos
  python upload_minio.py videos_parts/ --bucket raw-videos --prefix parts/     # all pieces from split_zip.sh
  python upload_minio.py videos.zip --bucket raw-videos --presign              # also print a 24 h download URL

Large files are sent as multipart uploads. If the connection drops, each failed upload is retried;
for a folder of pieces, files already uploaded with the same size are skipped, so re-running the
same command resumes where it stopped. (A single big file restarts from zero, which is why
splitting into pieces helps on a flaky connection.)
"""
import argparse
import os
import sys
import time
from datetime import timedelta
from pathlib import Path

from minio import Minio
from minio.error import S3Error


class Bar:
    """Progress callback in the shape minio-py expects (set_meta + update)."""

    def __init__(self):
        self.name, self.total, self.done, self.t0 = "", 0, 0, time.time()

    def set_meta(self, object_name, total_length):
        self.name, self.total, self.done, self.t0 = object_name, total_length, 0, time.time()

    def update(self, size):
        self.done += size
        mb = self.done / 1e6
        rate = mb / max(time.time() - self.t0, 1e-6)
        print(f"\r  {self.name}: {100 * self.done / max(self.total, 1):5.1f}%  "
              f"{mb:,.0f}/{self.total / 1e6:,.0f} MB  {rate:5.1f} MB/s", end="", flush=True)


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


def upload(c, bucket, path, obj, retries, part_mb):
    size = path.stat().st_size
    try:
        if c.stat_object(bucket, obj).size == size:
            print(f"  {obj}: already there ({size / 1e6:,.0f} MB), skipped")
            return
    except S3Error as e:
        if e.code not in ("NoSuchKey", "NoSuchObject"):
            raise
    for attempt in range(1, retries + 1):
        try:
            c.fput_object(bucket, obj, str(path), part_size=part_mb * 1024 * 1024, progress=Bar())
            print()
            return
        except Exception as e:                                   # network drop, timeout, ...
            print(f"\n  attempt {attempt}/{retries} failed: {e}")
            if attempt == retries:
                raise
            time.sleep(min(30, 2 ** attempt))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", help="a file, or a folder whose files are all uploaded")
    ap.add_argument("--bucket", required=True)
    ap.add_argument("--prefix", default="", help="object-name prefix, e.g. parts/")
    ap.add_argument("--create-bucket", action="store_true", help="create the bucket if it does not exist")
    ap.add_argument("--retries", type=int, default=5)
    ap.add_argument("--part-mb", type=int, default=64, help="multipart size; lower it on a flaky link")
    ap.add_argument("--presign", action="store_true", help="print a 24 h download URL per object")
    a = ap.parse_args()

    p = Path(a.path)
    if not p.exists():
        sys.exit(f"not found: {p}")
    files = [(p, a.prefix + p.name)] if p.is_file() else [
        (f, a.prefix + f.relative_to(p).as_posix()) for f in sorted(p.rglob("*")) if f.is_file()]
    if not files:
        sys.exit("nothing to upload")

    c = make_client()
    if not c.bucket_exists(a.bucket):
        if not a.create_bucket:
            sys.exit(f"bucket '{a.bucket}' does not exist (use --create-bucket to create it)")
        c.make_bucket(a.bucket)
    print(f"uploading {len(files)} file(s) to {a.bucket}/{a.prefix}")
    for f, obj in files:
        upload(c, a.bucket, f, obj, a.retries, a.part_mb)
        if a.presign:
            print("  download URL (24 h, treat as a secret):",
                  c.presigned_get_object(a.bucket, obj, expires=timedelta(hours=24)))
    print("done")


if __name__ == "__main__":
    main()
