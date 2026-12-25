#!/usr/bin/env bash
# Upload src/chunkpoint/, data/, train/ and eval/ as a private Kaggle dataset used by the kernels.
# Kaggle keeps no folders here, so a/b.py is stored as a--b.py.
set -euo pipefail

user=$(kaggle config view | awk -F': ' '/username/ {print $2}')
stage=outputs/kaggle_code
rm -rf "$stage"
mkdir -p "$stage"
for f in src/chunkpoint/*.py data/*.py data/*.md train/*.py train/configs/*.yaml eval/*.py eval/*.sh; do
    cp "$f" "$stage/${f//\//--}"
done
printf '{"id": "%s/cutpoint-code", "title": "cutpoint-code", "licenses": [{"name": "apache-2.0"}]}\n' \
    "$user" > "$stage/dataset-metadata.json"

if kaggle datasets status "$user/cutpoint-code" >/dev/null 2>&1; then
    kaggle datasets version -p "$stage" -m "${1:-update}"
else
    kaggle datasets create -p "$stage"
fi
