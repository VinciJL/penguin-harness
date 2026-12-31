#!/usr/bin/env bash
# Apply the valid retained #88 patch (0c002b4 -> a2d740f) to a vLLM-Ascend checkout.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
repo="${1:?usage: apply.sh <vllm-ascend-repo>}"
base="0c002b4b44cd2e7e12a094e6f778b62ed793afba"
head="$(git -C "$repo" rev-parse HEAD 2>/dev/null || true)"

if [ "$head" != "$base" ]; then
  echo "error: expected base $base, got ${head:-no-git-repo}" >&2
  exit 1
fi
if [ -n "$(git -C "$repo" status --porcelain)" ]; then
  echo "error: $repo working tree is not clean" >&2
  exit 1
fi

patch="$here/rsi-e28-blockverify.patch"
git -C "$repo" apply --check "$patch"
git -C "$repo" apply "$patch"
echo "applied $(basename "$patch") to $repo (retained surface a2d740f)"
