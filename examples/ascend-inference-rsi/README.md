# Ascend Inference RSI (#88)

Records from the PenguinHarness RSI search on Qwen3.8-27B-w8a8 inference serving
on one node with 2 × Ascend 950PR. The benchmark package is
`ascend-qwen38-infer-rsi` in `Prism-Shadow/penguin-harness-benchmark`.

## Valid retained result

- **Baseline** (vLLM-Ascend `0c002b4`, baseline launch line): **1135.435 tok/s**,
  mean TPOT 18.723 ms, accuracy 20/20.
- **Retained surface:** vLLM-Ascend **`a2d740f`** (`patches/rsi-e28-blockverify.patch`)
  plus the canonical launch line in `eval.sh` (DP=2, `FULL_DECODE_ONLY`, MTP depth 3,
  `draft_sample_method: probabilistic`, `rejection_sampler_config.enable_block_verify: true`).
- **Evaluations:** `e29_probdraft` **2006.232 tok/s** (TPOT 11.553 ms, 20/20),
  `e29_confirm` 1977.435 tok/s (11.544 ms, 20/20), `e29_final` 1870.939 tok/s
  (11.748 ms, 20/20). Best confirmed improvement: **+76.7 % (1.77×)** over the baseline.
- The 5–6× stretch target was not reached; the report gives the measured ceiling
  and the closed directions.

### Correction: fused GDN kernel rows are void

The rows `e38_tritongdn` and `e38_confirm` (2540.440 and 2452.304 tok/s at commit
`1e3cef9`) are **void**: the kernel read `actual_seq_lengths` as `cu_seqlens`, so
31 of 32 sequences received a zero-length window (report §2.4). The corrected
kernel at `d541b0a` (`e419`) measured 1972.901 tok/s and was discarded. The
report header at the top is a historical update that predates this correction;
§2.4–2.5 are authoritative. The valid retained source surface is `a2d740f` with
the launch flags above.

## Contents

| Path | Content |
| --- | --- |
| `report.md` | Full experiment report, append-only across sessions; see the correction above before reading the header update. |
| `results.tsv` | One row per attempt, including rejected, void and superseded rows. |
| `eval.sh` | Canonical fixed evaluator at the retained launch line (md5 `0751d09063464c16b33508597bf21399`). |
| `AGENTS.md` | Search contract used by the RSI agent. |
| `patches/` | Base pin, cumulative retained patch, all candidate branch patches and apply/restore scripts. |
| `logs/` | Per-round bench/accuracy JSON, bench logs and server logs. |
| `prof_decode/` | One compressed profiler trace used for the per-step cost analysis. |

## Reproduction

The benchmark data repository
`VinciJL/ascend-qwen38-infer-rsi` holds the fixed evaluator split into
`eval.sh`, `bench.sh`, `accuracy.py`, `qa.jsonl` and the baseline `serve.sh`.

```bash
git clone --depth 1 https://github.com/VinciJL/ascend-qwen38-infer-rsi.git
export RUN_ROOT=/opt/ascend-rsi
mkdir -p "$RUN_ROOT"
install -m 0755 ascend-qwen38-infer-rsi/evaluator/eval.sh "$RUN_ROOT/"
install -m 0755 ascend-qwen38-infer-rsi/evaluator/bench.sh "$RUN_ROOT/"
install -m 0644 ascend-qwen38-infer-rsi/evaluator/accuracy.py "$RUN_ROOT/"
install -m 0644 ascend-qwen38-infer-rsi/evaluator/qa.jsonl "$RUN_ROOT/"
install -m 0644 ascend-qwen38-infer-rsi/evaluator/serve.sh "$RUN_ROOT/"

cd /opt/vllm-ascend
git checkout 0c002b4b44cd2e7e12a094e6f778b62ed793afba
bash <this-dir>/patches/apply.sh /opt/vllm-ascend     # -> a2d740f

# edit $RUN_ROOT/serve.sh's speculative/ additional config to the retained launch line:
#   --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":3,"draft_sample_method":"probabilistic"}'
#   --additional-config '{"rejection_sampler_config":{"enable_block_verify":true}}'
bash "$RUN_ROOT/eval.sh" retained_check
bash <this-dir>/patches/restore.sh /opt/vllm-ascend   # back to baseline
```

Expected on the retained surface: throughput ~1870–2050 tok/s, TPOT ~11.5 ms,
accuracy 20/20. The archived `eval.sh` is the monolithic evaluator used for the
recorded runs and carries that same final launch line directly.
