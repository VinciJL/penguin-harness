# Patch bundle (#88)

The inference search touched only the `vllm-ascend` source tree; serving launch
flags are recorded in the evaluator. The pinned base commit is in `base.txt`
(`0c002b4b44cd2e7e12a094e6f778b62ed793afba`). Each `*.patch` is a binary-safe
`git diff base..branch`; `branches.tsv` maps branch names to commits and subjects.

## Retained patch

`rsi-e28-blockverify.patch` is the cumulative diff from `0c002b4` to the valid
retained commit `a2d740f` (phase-1 CUDA graph capture sizing and MTP cap relaxed
to 3, plus phase-2 int8 `lm_head`, window top-k/top-p sampler and exact block
verification). Apply it to a clean `0c002b4` checkout with:

```bash
bash apply.sh /opt/vllm-ascend
bash restore.sh /opt/vllm-ascend
```

The retained launch line adds `draft_sample_method: probabilistic` and
`rejection_sampler_config.enable_block_verify: true` (see the top-level README
and `eval.sh`).

## Historical and voided patches

The other patches are the complete evolution record, including rejected and
policy-void candidates. In particular:

- `incumbent-1e3cef9.patch` and `rsi-e36-tritongdn.patch` contain the fused GDN
  kernel. The `1e3cef9` kernel had a sequence-length bug (the `e38_tritongdn` /
  `e38_confirm` rows, 2540.440 / 2452.304 tok/s, are void); the corrected kernel
  at `d541b0a` (`e419`) measured 1972.901 tok/s and was discarded.
- `rsi-e21-ssmbf16.patch` and any bf16-state launch variants are void for policy
  (they change the recurrent-state dtype); they are kept only as history.
- `rsi-e41-gdn-d4.patch` is depth 4 on the fused kernel; its provisional keep was
  superseded by `e41_verdict` (discard).

None of these historical patches is part of the retained surface.
