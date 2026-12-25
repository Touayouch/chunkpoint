r"""Upload a model directory and its card to a Hugging Face repo, private by default.

python hub/push_model.py outputs/release/chunkpoint-small \
    hub/chunkpoint-small.md <user>/chunkpoint-small
"""

import argparse
from pathlib import Path

from huggingface_hub import HfApi

FILES = [
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "onnx/model.onnx",
    "onnx/model_int8.onnx",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("card")
    ap.add_argument("repo")
    ap.add_argument("--public", action="store_true", help="allow an upload to a public repo")
    ap.add_argument("--dry-run", action="store_true", help="only check the files")
    args = ap.parse_args()

    missing = [f for f in FILES if not Path(args.model, f).exists()]
    if missing:
        raise SystemExit(f"missing files: {missing}")
    for f in FILES:
        print(f"{Path(args.model, f).stat().st_size / 1e6:8.1f} MB  {f}")
    if args.dry_run:
        return

    api = HfApi()
    api.create_repo(args.repo, private=not args.public, exist_ok=True)
    if not args.public and not api.model_info(args.repo).private:
        raise SystemExit(f"{args.repo} is public, pass --public to update it")
    api.upload_folder(repo_id=args.repo, folder_path=args.model, allow_patterns=FILES)
    api.upload_file(path_or_fileobj=args.card, path_in_repo="README.md", repo_id=args.repo)


if __name__ == "__main__":
    main()
