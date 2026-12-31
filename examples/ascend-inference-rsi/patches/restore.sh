#!/usr/bin/env bash
# Revert the valid retained #88 patch in a vLLM-Ascend checkout.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
repo="${1:?usage: restore.sh <vllm-ascend-repo>}"

patch="$here/rsi-e28-blockverify.patch"
git -C "$repo" apply -R --check "$patch"
git -C "$repo" apply -R "$patch"
echo "reverted $(basename "$patch") in $repo (back to 0c002b4)"
