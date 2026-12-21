"""Upload a built dataset to a private Hugging Face dataset repo.

python -m data.push_hub outputs/data <user>/cutpoint-data
"""

import argparse
from pathlib import Path

from huggingface_hub import HfApi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("repo")
    args = ap.parse_args()

    api = HfApi()
    api.create_repo(args.repo, repo_type="dataset", private=True, exist_ok=True)
    if not api.dataset_info(args.repo).private:
        raise SystemExit(f"{args.repo} is not private, nothing uploaded")

    api.upload_file(
        path_or_fileobj=Path(__file__).with_name("card.md"),
        path_in_repo="README.md",
        repo_id=args.repo,
        repo_type="dataset",
    )
    # resumable: run again after a network failure
    api.upload_large_folder(
        repo_id=args.repo,
        repo_type="dataset",
        folder_path=args.root,
        allow_patterns=["*/*.parquet"],
    )


if __name__ == "__main__":
    main()
