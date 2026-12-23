#!/usr/bin/env bash
# Pull the ShareGPT v3 "Vicuna unfiltered" JSON from Hugging Face. ~200 MB.
# Writes to data/sharegpt_v3.json. Does nothing if the file already exists.
#
# The committed data/sharegpt_sample.json is a synthetic 20-conversation
# cutdown that mirrors the format and exercises the prefix-locality signal.
# The real dataset gives much more statistical weight to policy differences;
# use it when producing headline numbers.

set -euo pipefail

DEST="data/sharegpt_v3.json"
URL="https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json"

mkdir -p data
if [[ -f "$DEST" ]]; then
  echo "already have $DEST"
  exit 0
fi

echo "downloading ShareGPT V3 to $DEST"
curl --fail --location --output "$DEST" "$URL"
echo "done"
