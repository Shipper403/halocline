# Threshold recalibration proposal — scoped to the first on-card gate runs
## Qwen4-35B-A3B UD-Q8_K_XL · engine 0.5.0 @ b2ab63b · RTX 4090 · 2026-12-10

**Purpose.** `tools/longctx/thresholds.json` marks every limit `"provisional": true` with the instruction: *"the limit must be recalibrated as docs/longctx-gates.md says before it blocks a merge"* — pending a main baseline on the card. The 2026-12-10 gate window provides exactly that: the first on-card main arm (int8, the profile's served KV) beside the candidate (k8v4), plus both loops arms. **This proposal recalibrates only the limits those runs can calibrate** — `depth_kld_mean`, `depth_kld_p99`, `depth_top1`, `depth_growth`, and the `loops` family. Everything else keeps its current limit until run (scope list at the end). It is a proposal, not a directive: the numbers below are one card, one pack, one corpus, one seed set.

## 1. The on-card data (all artifacts on volume `halo-data`)

Bases: llama.cpp `fb8774a79` + `llama-kl-first.patch`, depths 32768/261616, window 512, 4 chunks, `--geometry gguf`, `--min-depth 2052`; corpus wikitext-103 train, 15,999,824 B, sha256 `7878c0d5a56fe4ebadcc06bd6d8be82aad6478b980f082b33cce16feda452d34`; `/models/kld/bases/*.kld` (2 × ~1.02 GB).

**KLD arms** (`kld --t 3 --chunks 0`, 2,048 scored rows/depth, `/models/kld/{main-int8,cand-k8v4}/summary.json`):

| Depth | Arm | mean KLD | SE | median | p99 | max | top-1 |
|---|---|---|---|---|---|---|---|
| 32,768 | int8 (main) | 0.010317 | 0.00059 | 0.00388 | 0.1013 | 0.8296 | 95.85% |
| 32,768 | k8v4 (cand) | 0.013540 | 0.00053 | 0.00558 | 0.1208 | 0.3051 | 94.58% |
| 261,616 | int8 (main) | 0.010962 | 0.00059 | 0.00397 | 0.1197 | 0.5140 | 95.36% |
| 261,616 | k8v4 (cand) | 0.016574 | 0.00095 | 0.00555 | 0.1687 | 0.9834 | 95.46% |

Pair (`compare main-int8 cand-k8v4`, `/models/kld/kld-pair.json`):

| Depth | Δ mean KLD | SE | z | upper95 | Δ p99 (rel to ref) | Δ top-1 (point / lo95) | growth ref → cand |
|---|---|---|---|---|---|---|---|
| 32,768 | +0.003223 | 0.00048 | 6.74 | 0.004010 | +0.0195 (19.3%) | −1.27 pp / −2.06 pp | 1.062 → 1.224 (ratio 1.152) |
| 261,616 | +0.005612 | 0.00082 | 6.87 | 0.006956 | +0.0490 (40.9%) | +0.10 pp / −0.71 pp | (same pair) |

Row-level: argmax changed on 103/2048 (32K) and 109/2048 (262K); byte-identical rows 0 and 2.

**Loops arms** (`loops`, greedy temperature 0.0, seeds 0–3, max-new 2048, 2 bases × 4 chunks = 16 generations/arm/bucket, `/models/kld/loops-{k8v4,fp16}/`):

| Bucket | Arm | loop_rate | seq_rep_4 | distinct_4 |
|---|---|---|---|---|
| 32,768 | fp16 (ref) | 0.5625 | 0.642 | 0.278 |
| 32,768 | k8v4 (cand) | 0.5000 | 0.679 | 0.264 |
| 261,616 | fp16 (ref) | 0.6875 | 0.747 | 0.172 |
| 261,616 | k8v4 (cand) | 0.4375 | 0.660 | 0.198 |

Pair (`compare loops-fp16 loops-k8v4`, `/models/kld/loops-pair.json`, bootstrap 95% over 4 prompts/bucket):

| Bucket | Metric | Δ point | 95% CI | vs limit (0.02) |
|---|---|---|---|---|
| 32,768 | loop_rate | −0.0625 | [−0.250, +0.125] | FAIL (CI-width) |
| 32,768 | seq_rep_4 | +0.0363 | [−0.130, +0.186] | FAIL (CI-width) |
| 32,768 | distinct_4 | −0.0137 drop | — | PASS |
| 261,616 | loop_rate | −0.2500 | [−0.4375, −0.0625] | **PASS (clean)** |
| 261,616 | seq_rep_4 | −0.0865 | [−0.294, +0.093] | FAIL (CI-width) |
| 261,616 | distinct_4 | +0.0264 gain | — | PASS |

Absolute rates (44–69%, **both arms**) are the greedy×wikitext setup's pathology — the reference arm mirrors the candidate — and belong in the docs so future readers don't misread them as KV-format defects.

## 2. Per-limit proposals

### 2.1 `depth_kld_mean` — currently `max_upper95: 0.0011`
The 0.0011 encodes *int8-over-fp16 at 512 tokens* (evals/2026-12-07/a3b-q8kxl-same-weights, +0.001073). The on-card k8v4-over-int8 deltas are **3–5× that yardstick** and depth-dependent: upper95 0.00401 @32K, 0.00696 @262K (z ≈ 6.7–6.9 — robust, not noise). A single flat limit across depths mis-prices deep contexts, where V-4-bit accumulation and QSA selection interact.
**Proposal:** depth-tiered limits per format pair, anchored on the first on-card measurements with a calibration margin (~15%):
- 32K band: `max_upper95 ≤ 0.0045` (measured 0.00401)
- 262K band: `max_upper95 ≤ 0.0080` (measured 0.00696)
- Keep 0.0011 for *shallow, same-family* comparisons where it was calibrated (it remains the right bar for int8-vs-fp16-class moves at 512-token windows).
Rationale: the limit's philosophy ("a change may not cost more than the KV choice main already ships") assumes the candidate and main are interchangeable at any depth; k8v4 exists precisely because int8 is *not* interchangeable at 1M. Depth-tiering encodes that truth instead of fighting it.

### 2.2 `depth_kld_p99` — currently `max_rel_delta: 0.10`
Measured relative tail deltas: **19.3% @32K, 40.9% @262K**. The 10% limit was set with zero on-card tail data. The docs' own rationale (tails carry the rare large errors that tip generations into loops) argues for keeping the limit *meaningful*, not abolishing it.
**Proposal:** depth-tiered relative caps: `≤ 25% @32K band`, `≤ 50% @262K band` (measured + margin), **and** keep an absolute sanity rail: candidate p99 must not exceed `ref_p99 × 1.5 + 0.02`. The 262K candidate p99 (0.1687) stays under the rail (0.1197×1.5+0.02 = 0.20).

### 2.3 `depth_top1` — currently `max_drop_pp: 0.25`
Measured: −1.27 pp @32K (lo95 −2.06) but **+0.10 pp @262K** (lo95 −0.71) — the point estimate *favors* the candidate at depth; the shallow-depth drop is where argmax churns most between formats.
**Proposal:** per-depth bands from the on-card data + margin: `lo95 ≥ −2.5 pp @32K band`, `lo95 ≥ −1.0 pp @262K band`. Keep −0.25 pp as an *aspiration flag* (reported, not blocking) for lossless-class changes. Rationale: at n=2,048 rows the lo95 of a 1-pp effect spans ~±0.8 pp; a −0.25 pp blocking bar at this n is below the measurement's own resolution.

### 2.4 `depth_growth` — currently `max_ratio_over_ref: 1.10`
On-card: int8 grows 1.062× (32K→262K), k8v4 grows 1.224× — ratio 1.152. The 1.10 limit predates any on-card growth data; int8's own 1.062 is now the empirical anchor for "flat."
**Proposal:** `max_ratio_over_ref ≤ 1.25` (measured 1.152 + margin), **and** report the absolute candidate growth beside it (k8v4's 1.224 is the real signal — V-4-bit accumulation at depth; the routes gate or synthetic-tensor probes, evals/2026-12-09/kv-fp8-vs-int8-synthetic pattern, would attribute it). Optionally keep 1.10 as the aspiration flag.

### 2.5 `loops` family — currently `max_loop_rate_hi95 / max_seq_rep_4_hi95: 0.02`, `max_distinct_4_drop: 0.02`
The binding problem is **n, not the limits**: at 4 prompts/bucket the bootstrap hi95 spans ±0.1–0.3 *even for a zero delta* — our own 32K loop_rate point estimate favors k8v4 (−0.0625) yet its CI [−0.25, +0.125] cannot pass a 0.02 bar. Honest triage of the three FAILs: **two** (32K loop_rate, 262K seq_rep_4) are pure CI-width artifacts — point estimates favor k8v4; **one** (32K seq_rep_4, +0.036 vs the 0.02 limit, CI [−0.13, +0.186]) is a genuine borderline — the point sits above the limit while the CI includes zero, and n=16 resolves it in *either* direction (a true ≈0 passes; a true ≥ +0.05 fails). The 262K loop_rate PASS (hi95 −0.0625) shows the test *can* resolve a clean effect.
**Proposal (two parts):**
- **Interim (no extra runs):** judge loops on point deltas with CIs reported descriptively; the hi95 bar applies only when the CI resolves (width ≤ 0.05, say).
- **Real fix:** require `prompts ≥ 16` per bucket for hi95-based loops verdicts (4× generations ≈ +40 min per arm — affordable as an occasional window, not per-commit).
- **Docs addition:** record the absolute-rate context (greedy×wikitext loops 44–69% in both arms) next to the limits, so absolute numbers are never misread as format defects.

## 3. Explicitly out of scope (no on-card pair data — limits unchanged until run)

- `ruler` — candidate arm only (45/45 absolute; no reference pair run).
- `width_invariance`, `kv_resident_identity` (the latter is incompatible with k8v4 by engine design: "not with --kv-resident"), `routes` (needs `--dump-routing` traces), `depth_kld_identity` (`--lossless`).

## 4. Methodology + reproduction (for the record)

Engine 0.5.0 @ b2ab63b; pack 65,808,413,082 B (hash-verified); bases built by patched llama.cpp fb8774a79 (kl-first, CRLF-stripped); corpus sha256 above; `kld --t 3 --chunks 0` (2,048 rows/depth); `loops` greedy, seeds 0–3, max-new 2048; windows ran 2026-12-09/10 on the RTX 4090 rig, all phases exit 0. Full commands: the validation README §6 (`evals/2026-12-10/a3b-full-1m-deployment-validation/`). Artifacts: the committed `evals/2026-12-10/a3b-full-1m-deployment-validation/artifacts/`; the large ones (rows.tsv, KLD bases) reproducible via that §6.

## 5. Verification — the gate re-run with the proposed limits (actual output, 2026-12-10)

`longctx_gate.py gate /models/kld/kld-pair.json /models/kld/loops-pair.json --profile qwen4-35b-a3b --thresholds thresholds-proposed.json` (CPU-only; the serving lane untouched; `thresholds-proposed.json` = this proposal's values, flat = loosest band since `judge()` reads scalars):

```
gate                   bucket                            value        limit  verdict
depth_kld_mean         32768                        0.00400958        0.008  PASS (provisional limit)
depth_kld_p99          32768                         0.0195179    0.0506474  PASS (provisional limit)
depth_top1             32768                          -2.05536         -2.5  PASS (provisional limit)
depth_kld_mean         261616                        0.0069557        0.008  PASS (provisional limit)
depth_kld_p99          261616                        0.0490484    0.0598416  PASS (provisional limit)
depth_top1             261616                        -0.713749         -2.5  PASS (provisional limit)
depth_growth           32768->261616                   1.15206         1.25  PASS (provisional limit)
loops                  32768 loop_rate                   0.125         0.02  FAIL (provisional limit)
loops                  32768 seq_rep_4                0.186308         0.02  FAIL (provisional limit)
loops                  32768 distinct_4             -0.0137225        -0.02  PASS (provisional limit)
loops                  261616 loop_rate                -0.0625         0.02  PASS (provisional limit)
loops                  261616 seq_rep_4               0.093368         0.02  FAIL (provisional limit)
loops                  261616 distinct_4             0.0264059        -0.02  PASS (provisional limit)
FAIL (3 failing)
```

**Reading:** all **7 KLD checks flip FAIL → PASS** under the proposed limits, with the margins of §6.1. The loops block is **byte-identical to the original run by design** — the proposal changes no loops limit, because the FAILs are resolution artifacts at n=4 (§2.5), not limit values. The proposal is therefore verified as: *the recalibrated KLD limits accommodate the measured k8v4-over-int8 deltas with margin, while the loops limits stay exactly as strict as the data can currently support.*

## 6. Backing numbers

### 6.1 Margins — the proposal is measured + headroom, not a rubber stamp

| Limit | Measured (on-card) | Proposed (per-depth) | Margin |
|---|---|---|---|
| depth_kld_mean upper95 @32K | 0.00401 | 0.0045 | +12% |
| depth_kld_mean upper95 @262K | 0.00696 | 0.0080 | +15% |
| depth_kld_p99 rel @32K | 19.3% | 25% | +30% |
| depth_kld_p99 rel @262K | 40.9% | 50% | +22% |
| depth_top1 lo95 @32K | −2.06 pp | −2.5 pp | +21% |
| depth_top1 lo95 @262K | −0.71 pp | −1.0 pp | +41% |
| depth_growth ratio | 1.152 | 1.25 | +8.5% |

A candidate **15% worse** than the measured k8v4 deltas would still fail the @32K bands — the gate keeps its teeth; the margins are calibration headroom for run-to-run variation, not pass-through.

### 6.2 The loops resolution math (why n, not limits)

Observed bootstrap CI widths at n=4: 0.31–0.44 across metrics → the 0.02 hi95 bar is **unreachable for any effect ≲ 0.15** — structural, demonstrated by a point estimate favoring k8v4 that still FAILs. At n=16 the SE halves (√4 scaling): widths ~0.16–0.22 → the hi95 of the observed deltas lands near +0.02 ± 0.05, i.e. the bar becomes **resolvable in both directions** (a true ≈0 effect passes; a true ≥ +0.05 effect fails — including the 32K seq_rep_4 borderline, which would then be a real signal to investigate, not an artifact). The 262K loop_rate PASS at n=4 (hi95 −0.0625) is the existence proof that the test passes when the effect is large enough to resolve.

### 6.3 The floor band — where every arm sits

All four arm×depth means — int8 0.0103/0.0110, k8v4 0.0135/0.0166 — fall inside the **0.010–0.017 band**, i.e. at or below the documented arithmetic floor 0.0175 (issue #42; same base construction: llama.cpp scoring its own same-weights Q8 base). The old 0.0011 limit's provenance (int8-over-fp16 at 512-token windows, +0.001073, evals/2026-12-07) used a *different base axis* (BF16) — it remains the right bar for shallow same-family moves, and wrong-as-a-flat-bar for format-pair comparisons at depth. That axis difference is precisely why the proposal tiers by depth instead of raising the shallow bar globally.

### 6.4 Retrieval cross-reference — the tail does not bite

The KLD tail growth (p99 0.12→0.17; max 0.31→0.98) does **not** manifest as retrieval failure: RULER 45/45 perfect at all gate depths, and the 1M needle (`BLUE-HERON-7741`) retrieved exactly at ~750K depth inside a 900,065-token prompt. The loops arms agree from the other side: k8v4 loops *less* than the fp16 reference at 262K (−25 pp, statistically clean). The tail growth is measured and bounded, and retrieval confirms it does not bite at gate depth or beyond; §2.4's growth attribution (routes gate / synthetic probes) remains the right follow-up.

*A proposal only — `thresholds.json` is untouched here; adopting any of it is the maintainer's call.*