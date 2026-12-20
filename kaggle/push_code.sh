#!/usr/bin/env bash
# Upload the data/ package as a private Kaggle dataset used by the kernels.
set -euo pipefail

user=$(kaggle config view | awk -F': ' '/username/ {print $2}')
stage=outputs/kaggle_code
rm -rf "$stage"
mkdir -p "$stage"
cp data/*.py "$stage/"
cat > "$stage/dataset-metadata.json" <<EOF
{"id": "$user/cutpoint-code", "title": "cutpoint-code", "licenses": [{"name": "apache-2.0"}]}
EOF

if kaggle datasets status "$user/cutpoint-code" >/dev/null 2>&1; then
    kaggle datasets version -p "$stage" -m "${1:-update}"
else
    kaggle datasets create -p "$stage"
fi
