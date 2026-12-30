# /// script
# requires-python = ">=3.10"
# dependencies = ["boto3"]
# ///
"""Upload a site's files to the app's R2 bucket (the last step before the landmarks.json entry, README.md step 6).

Each file goes to the bucket's root under its own name, which is the name landmarks.json gives. A file the bucket
already has with the same content is skipped. A file the bucket has with different content is refused unless
--replace is given: the live site may be loading it right now, and replacing it changes the live site before the
code that goes with the new file is deployed. Give a changed file a new name instead (e.g. <id>_center_v2.splat)
and switch landmarks.json in the same commit.

The key lives outside the repo in ~/.config/splatacama/r2.env (R2_ENDPOINT, R2_BUCKET, R2_ACCESS_KEY_ID,
R2_SECRET_ACCESS_KEY; an R2 token with Object Read & Write on this bucket only). Another file can be given with
the R2_ENV environment variable. Nothing here prints the key.

Usage (from ~/datasets/pircas-work; uv fetches boto3 from the header above):
  uv run tools/upload_r2.py --site <scene id> [--dry-run] [--replace]     # build_scene.py's outputs
  uv run tools/upload_r2.py <file>... [--dry-run] [--replace]             # anything else (previews, thumbnails)
"""
import argparse
import hashlib
import json
import os
import sys

import boto3
from botocore.exceptions import ClientError

WORK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
TYPES = {".splat": "application/octet-stream", ".psplat": "application/octet-stream", ".glb": "model/gltf-binary", ".jpg": "image/jpeg",
         ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp", ".json": "application/json", ".bin": "application/octet-stream", ".mp3": "audio/mpeg"}


def site_files(scene_id):
    """build_scene.py's outputs for a site, with the atlas its scrub JSON names."""
    out_dir = os.path.join(WORK, json.load(open(os.path.join(WORK, "scenes.json")))[scene_id]["build"]["out"])
    prefix = os.path.join(out_dir, scene_id)
    files = [prefix + suffix for suffix in ("_center.splat", "_terrain.glb", "_sky.jpg", "_scrub.json")]
    if os.path.exists(prefix + "_scrub.json"):
        files.append(os.path.join(out_dir, json.load(open(prefix + "_scrub.json"))["atlas"]))
    missing = [path for path in files if not os.path.exists(path)]
    for path in missing:
        print(f"not built, skipped: {path}")
    return [path for path in files if path not in missing]


def credentials():
    path = os.environ.get("R2_ENV", os.path.expanduser("~/.config/splatacama/r2.env"))
    if not os.path.exists(path):
        raise SystemExit(f"no R2 key at {path} (see this script's docstring)")
    env = {}
    for line in open(path):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            name, value = line.split("=", 1)
            env[name.strip()] = value.strip().strip('"').strip("'")
    return env


def md5(path):
    digest = hashlib.md5()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def live_etag(s3, bucket, key):
    try:
        return s3.head_object(Bucket=bucket, Key=key)["ETag"].strip('"')
    except ClientError as error:
        if error.response["Error"]["Code"] in ("404", "NoSuchKey", "NotFound"):
            return None
        raise


ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="*")
ap.add_argument("--site", help="upload build_scene.py's outputs for this scene id")
ap.add_argument("--dry-run", action="store_true", help="say what would happen, upload nothing")
ap.add_argument("--replace", action="store_true", help="also overwrite files the bucket has with other content")
args = ap.parse_args()

files = (site_files(args.site) if args.site else []) + args.files
if not files:
    ap.error("give --site or files")
for path in files:
    if not os.path.isfile(path):
        raise SystemExit(f"not a file: {path}")
    if os.path.splitext(path)[1].lower() not in TYPES:
        raise SystemExit(f"unknown file type: {path}")
keys = [os.path.basename(path) for path in files]
if len(set(keys)) < len(keys):
    raise SystemExit("two files have the same name; the bucket is flat")

env = credentials()
s3 = boto3.client("s3", endpoint_url=env["R2_ENDPOINT"], aws_access_key_id=env["R2_ACCESS_KEY_ID"],
                  aws_secret_access_key=env["R2_SECRET_ACCESS_KEY"], region_name="auto")
bucket = env["R2_BUCKET"]

refused = 0
for path, key in zip(files, keys):
    local, live = md5(path), live_etag(s3, bucket, key)
    size = f"{os.path.getsize(path) / 1e6:.1f} MB"
    if live == local:
        print(f"already there  {key}")
        continue
    if live is not None and not args.replace:
        print(f"REFUSED        {key}: the bucket has a different {key}, which the live site may load. "
              f"Upload it under a new name, or pass --replace.")
        refused += 1
        continue
    action = "replace" if live else "upload"
    if args.dry_run:
        print(f"would {action:8} {key} ({size})")
        continue
    with open(path, "rb") as body:
        # One PUT per file (R2 takes up to 5 GB), so the ETag is the MD5 and the check below holds.
        s3.put_object(Bucket=bucket, Key=key, Body=body, ContentType=TYPES[os.path.splitext(key)[1].lower()])
    if live_etag(s3, bucket, key) != local:
        raise SystemExit(f"{key}: the bucket's copy doesn't match after uploading")
    print(f"{action + 'd' if live else 'uploaded':14} {key} ({size})")

sys.exit(1 if refused else 0)
