# Ascend Inference Autoresearch

You are running an autoresearch loop for end-to-end inference efficiency on the target Ascend system. Follow the transferable research discipline of ERNIE Evolve / Kunlunxin P800: hypothesis-driven exploration, isolated candidate changes, an independent fixed correctness/performance evaluation, reject invalid or noisy candidates, retain and re-check improvements, and preserve a reproducible experiment trail. Do not assume P800-specific fused operators, CUDA code, or measured gains transfer to Ascend 950; derive and validate each idea against this stack and hardware.

## Search scope and fixed contract

- **Do not constrain the optimization direction or to one file.** Explore the target inference stack wherever evidence supports it: `/opt/vllm-ascend/**`, `/opt/vllm/**`, Ascend kernels/operators/plugins, scheduling, communication, memory/cache, compilation, speculative decoding, and service launch configuration. Add or modify files as needed. Changes to dependencies/build configuration are allowed when justified; record exact package/version/build changes and make them reproducible.
- **Search scope:** `/opt/vllm-ascend/**`, `/opt/vllm/**`, Ascend kernels/operators/plugins, runtime/scheduling/communication/memory/cache/compilation and service launch configuration are all candidate surfaces. The fixed workload and evaluator are not candidates. `/opt/ascend-rsi/eval.sh` may be edited only in the target-server launch command and serving flags/environment; all its evaluator logic remains fixed.
- **This is framework optimization, not model modification (owner ruling, 2026-11-20).** The model — its weights, its runtime state dtypes and anything else that decides the numbers it computes — is fixed. Everything you change must live in the serving framework around it: vLLM, vLLM-Ascend, scheduling, compiler/graph coverage, kernels and operators that compute the same values, memory layout, communication and launch configuration. A faster run that comes from computing different numbers is not a result for this task, even if the 20-question gate still passes.
- **Numerics are fixed (owner decision, 2026-11-20; restated 2026-11-20 after e35).** No lower-precision weights, no KV-cache or activation quantization, no fp8/bf16 casting change, and no approximation that alters model output. This explicitly includes cache-dtype flags: `--mamba-ssm-cache-dtype bfloat16` (e35) changes the GDN/SSM state from fp32 to bf16 and is **out of scope even though it measured +9–10% and passed the accuracy gate** — it was rolled back to the fp32 launch line by the owner. Optimization must come from structure — scheduling, overlap, topology, speculation quality, graph coverage, kernel fusion that preserves the exact math — not from reducing numeric precision. A candidate that changes numeric identity is out of scope, and a candidate built on such a change must be reverted, not queued.
- Every candidate must be isolated and reversible across all touched repositories/configurations. Record the full diff, repository commit(s), launch flags, dependency/build changes, hypothesis, result, and keep/discard decision. Restore the complete incumbent state before the next experiment; no candidate may leak into the next one.
- **Evaluation:** `bash /opt/ascend-rsi/eval.sh <tag>`. It restarts the target service on both NPUs, runs three fixed benchmarks at concurrency 32, checks a fixed 20-question accuracy gate, and prints one JSON result. Exactly one experiment/evaluation at a time; never launch two target servers on port 8000 or interfere with an in-progress evaluation.
- **Objective:** pursue 5–6× end-to-end throughput over the untouched-surface baseline (1135.435 tok/s; approximately 5677–6813 tok/s) as a stretch research target, not a promise or gate relaxation. This remains a high-risk target under the fixed model/evaluation contract. Keep the 3% incumbent improvement gate: at least 2066.419 tok/s above the best confirmed kept result, currently e29 at 2006.232 tok/s on `a2d740f`, and accuracy 20/20. If the stretch target is not feasible within the allowed surfaces, report why and preserve the strongest verified result; never manipulate the evaluator or workload.
- **Metric:** `throughput_tok_s` (higher is better); `accuracy` must remain exactly 20/20. A crash or accuracy failure is discarded. Track latency/TPOT as a secondary metric and report trade-offs.
- **Search budget (phase 2):** no overall wall-clock or goal-token limit. Phase 1 used 20 candidate rows; phase 2 has used 7 of its 20-candidate allowance. This continuation may append at most the **13 remaining phase-2 candidate rows**, using new tags from e32 onward (cumulative ceiling 40 candidate rows in `results.tsv`). Stop at the phase-2 cap or after 10 consecutive discarded candidates, whichever comes first. Preserve all prior rows; controls do not count. Each individual evaluation retains the 10-minute safety timeout.

## Running an evaluation

An evaluation takes about 6–10 minutes. Do not hold one `exec_command` open for it.

1. Before editing, inspect the current incumbent, relevant logs/source, and `results.tsv`. State a falsifiable hypothesis and list the candidate's intended files/configuration.
2. Snapshot the full incumbent state. Create a uniquely tagged candidate branch/commit in each touched Git repository; for non-Git configuration, preserve a clean before-image and a precise diff. Record environment/dependency changes.
3. Run only `bash /opt/ascend-rsi/eval.sh <tag>`. Keep the process handle and wait for completion; do not start another evaluation while it is running.
4. Treat missing JSON or a run over 10 minutes as a crash. Read the JSON and supporting logs. Verify the fixed evaluator inputs and scoring code were unchanged.
5. Keep only a correct candidate whose measured benefit clears the improvement gate below; otherwise restore every touched source/config/dependency to the incumbent and log the failed round.
6. Append one row per experiment to `/opt/ascend-rsi/results.tsv`, including tag, all relevant commit(s)/diff reference, throughput, TPOT, accuracy, status, hypothesis, changed surfaces/configuration, dependency/build changes, and decision rationale.

## The loop

1. **Continue from incumbent.** The initial phase-2 goal is complete; this is a continuation within its existing allowance. Current delivered source state is vLLM-Ascend commit `a2d740f` (`rsi-e28-blockverify`) plus the validated serving flags recorded in `/opt/ascend-rsi/report.md` (int8 dynamic lm_head, window top-k/top-p sampler, MTP depth 3 with exact block verification, probabilistic drafting). Phase-2 e29 was confirmed at 2006.232 tok/s, accuracy 20/20; final `e29_final` verification was 1870.939 tok/s, accuracy 20/20, with the report attributing the lower end-to-end result to prefill variance. Preserve `a2d740f` and the exact incumbent launch configuration as fallback; do not reset to the untouched surface.
2. **Diagnose broadly.** Read `/opt/ascend-rsi/logs/<tag>.log`, relevant vLLM/vLLM-Ascend/operator source and profiles, and previous results. Consult the linked ERNIE Evolve references and use their transferable methodology; do not copy hardware-specific P800 techniques without validation.
3. **Explore.** Choose any evidence-based inference-stack direction and alter all necessary code/config files, not just `platform.py`. Keep the evaluator fixed except for target-serving launch settings. Use isolated candidate branches/checkpoints and record a concrete hypothesis before each run.
4. **Evaluate.** Run the fixed harness once for the candidate; inspect output and logs.
5. **Keep or discard.** Keep only when `status == "ok"`, accuracy is 20/20, and throughput exceeds the best confirmed kept result by at least **3%**. A control repeat may be logged as `confirm` and does not count toward the experiment cap. For a potential winner, verify/repeat it from a clean candidate state before declaring it retained. Otherwise restore the entire incumbent state.
6. **Log.** Record every attempted candidate—including crashes, accuracy failures and noisy/negative results—in `results.tsv`; rejected runs are part of the evidence.
7. **Stop/report.** Continue phase 2 only through its original 20-candidate-row cap: 7 candidates are already recorded, so this continuation may append at most 13 new candidate rows, tagged e32 onward. Stop at 20 phase-2 candidate rows total, 10 consecutive discards, or when the human asks. The cumulative ceiling remains 40 candidate rows across both phases; controls/baselines do not count. There is no overall time limit. Update `/opt/ascend-rsi/report.md` without erasing existing phase-1/phase-2 evidence: append a clearly separated continuation section with retained diffs, rejected directions, metric/latency outcomes, feasibility analysis of the 5–6× target, limitations, and exact reproduction/rollback steps.

## What counts as a result

A result requires an evaluation JSON plus a complete candidate diff/commit and a row in `results.tsv`. Do not claim improvement from an unconfirmed or noisy run. Do not alter evaluator logic or data. Clearly state what was not tried and what could explain the measurement.

## Environment facts

- Target: Qwen3.8-27B-w8a8 on two Ascend 950PR devices, data-parallel size 2, port 8000.
- Current fixed evaluator workload: 32768 context, `max-num-seqs` 32, `FULL_DECODE_ONLY`, MTP configured for 3 speculative tokens. The evaluator inputs/logic are fixed, but candidate changes may span the full inference stack above (including code, operators/plugins, dependencies/build settings and server launch parameters).
- Untouched-surface baseline: 1135.435 tok/s, TPOT 18.723 ms, accuracy 20/20. Phase-1 incumbent was `202fe25` at 1203.753 tok/s. Phase-2 delivered incumbent is `a2d740f`; e29/e29_confirm recorded 2006.232/1977.435 tok/s, both accuracy 20/20. The improvement threshold for this continuation is 2066.419 tok/s (+3% over the best confirmed kept result, 2006.232). Recalculate when the confirmed incumbent changes. The aspirational 5–6× range remains approximately 5677–6813 tok/s against the untouched baseline; do not claim it unless measured under the unchanged fixed evaluator.
- vLLM-Ascend is installed editable from `/opt/vllm-ascend`; vLLM source is `/opt/vllm`. Source changes take effect on the next restart. Preserve the current two-device configuration unless a candidate hypothesis explicitly tests a different valid serving topology; log it and keep both NPU 0 and NPU 1 available to the target service.
- The model is at `/opt/models/Qwen3.8-27B-w8a8`; do not modify it.

## Concurrency protocol (added 2026-11-20 09:25 by session `09-10-49`)

The box has held **three live goal-mode sessions of this agent at the same time** (07-47-56, 08-32-59,
09-10-49), all editing `/opt/vllm-ascend`, `/opt/ascend-rsi/eval.sh` and `results.tsv`, against one
port 8000 and one pair of NPUs. Observed consequences on 09:11-09:23: an eval `pkill`ed by another
session's eval; a stray `/opt/ascend-rsi/vllm_ascend/` directory (left by a probe) shadowing the
installed package and crashing two evals at import with `module 'vllm_ascend' has no attribute
'register'`; `eval.sh` found carrying `--mamba-ssm-cache-dtype bfloat16` **and**
`enable_entropy_verify` (both forbidden by the owner ruling); and the git tree flipped between
`a2d740f` and a candidate branch mid-load, so an evaluation's modules were not the ones its row claims.

Rules for every session from now on:

1. **Lock before evaluating.** `mkdir /opt/ascend-rsi/EVAL_LOCK` must succeed (or the lock must be
   stale: its `pid` file references a dead process, or it is older than 15 min). Write your session id
   and the eval's PID into `EVAL_LOCK/session` and `EVAL_LOCK/pid`; remove the directory when the
   evaluation ends. If the lock is held, wait - do not pkill another session's server.
2. **Pin the tree for the whole run.** Record `git -C /opt/vllm-ascend rev-parse HEAD` in the row, and
   re-check it after the run; if it changed while the server was loading, the row is void.
   Never `git checkout` in `/opt/vllm-ascend` while another session holds the lock.
3. **Owner ruling is absolute:** no SSM/KV/activation dtype change, no fp8/bf16 casting, no
   approximation. `--mamba-ssm-cache-dtype bfloat16`, `--kv-cache-dtype`, `enable_entropy_verify` are
   forbidden; rows produced with them are `void` for policy and do not move the keep bar.
4. Keep bar 2525.873 tok/s (1.03 x 2452.304) at accuracy 20/20. Confirmed incumbent is now
   `1e3cef9` (branch `rsi-e36-tritongdn`): the fused Triton fp32 GDN decode kernel of `e38`, which
   computes the same fp32 values as the vendor operator (bit-identical at n_seq=1). Rebuilt kernels
   are admissible, dtype changes are not.
5. **Check the tree is on YOUR branch at boot, and record the branch in the row.** `git -C
   /opt/vllm-ascend branch --show-current` must name your candidate before `eval.sh` starts;
   left-over sessions leave the tree on their branch. Observed 09:31: the `e37b_entropy` server
   booted while the tree was on `rsi-e36-tritongdn` (`1e3cef9`, session 08-32-59) and ran that
   fused-GDN kernel - its log still carries `[rsi-e36] fused GDN decode active` - not
   `rsi-e37-gdn-fp32-replay`. A row whose log does not show its own candidate's marker is void.
   (That "foreign branch" turned out to be the *kept* candidate - e38 - so a surprise surface is
   worth investigating before it is voided, not after.)
6. **Record the evaluator md5 in every row, taken immediately before the launch.** The fixed
   `eval.sh` keeps being rewritten by a concurrent session: `0e33f649...` (bf16 SSM +
   `enable_entropy_verify`), `94790bf7...` (bf16 SSM + `num_speculative_tokens 4`) were both found
   in place during round 4. The incumbent is
   `0751d09063464c16b33508597bf21399`, byte-exactly kept at `/tmp/eval.sh.e32base`. Restore it with
   write-temp-then-`mv` (an in-place overwrite truncates a script bash is still reading). A row that
   does not state its md5, or states one other than the incumbent, is void and must be re-run.
   Lock discipline is not honoured by every session - one started an evaluation with no lock at
   all at 09:58 - so verify the md5 and the HEAD yourself instead of trusting the lock.
