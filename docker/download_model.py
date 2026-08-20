import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

parser = argparse.ArgumentParser()
parser.add_argument("--repo", required=True)
parser.add_argument("--revision", required=True)
parser.add_argument("--target", required=True)
parser.add_argument("--required", required=True)
parser.add_argument("--max-workers", type=int, default=2)
parser.add_argument("--include", action="append", default=[])
args = parser.parse_args()

snapshot_download(repo_id=args.repo, revision=args.revision, local_dir=args.target,
                  allow_patterns=args.include, max_workers=args.max_workers)
required = Path(args.target, args.required)
if not required.is_file() or required.stat().st_size == 0:
    raise SystemExit(f"download completed without required file: {required}")
