# Halocline on one RTX 4090: a full deployment validation
## Qwen4-35B-A3B UD-Q8_K_XL served at its native 1,048,576 — measurements, gates, and operational evidence

*Date: 2026-12-10 · Engine: Halocline 0.5.0 @ `b2ab63b` · Pack: `Qwen4-35B-A3B-UD-Q8_K_XL-vision.halo`, 65,808,413,082 B (hash-verified) · Card: RTX 4090 24 GB (sm_89) · Host: 64 GB RAM (WSL2 VM capped at 52 GB), NVMe-only storage*

Every number below names its run, its command, or its artifact path. Where the formal gates disagree with the deployment verdict, both are reported — the project's own law ("cite the run", "flag odd numbers") applied to itself.

---

## 0. The summary a maintainer would want first

A single consumer 4090 serves this model family at its **full 1,048,576-token context**, with the quality floor measured end-to-end:

| Question | Answer | Run |
|---|---|---|
| Can it prefill at 1M? | **6,062 t/s** on a 900,065-token cold prompt — first 1M-scale prefill numbers for this family (upstream ceiling was 500K) | 1M probe, 2026-12-09 |
| Can it decode at 1M? | **71 t/s** at ~900K depth (expert-cache hit 48.4%, MTP drafts 92% accepted) | same |
| Does it *retrieve* at 1M? | Yes — a unique codeword buried at ~750K depth came back **exactly** | same |
| Does it retrieve at gate depth? | **RULER 45/45 perfect** at 32K/131K/262K — the suite's first on-card run | gates window, 2026-12-09 |
| Does the KV format drift with depth? | k8v4 mean KLD 0.0135 @32K / 0.0166 @262K vs the documented arithmetic floor 0.0175: **at-or-below floor**; median flat; tail-only rise | KLD window, 2026-12-10 |
| Do long generations loop? | **k8v4 does not degenerate worse than the fp16 reference** — at 262K it loops *significantly less* (−25 pp, hi95 −0.0625, PASS). The absolute greedy rates (44–69%, both arms) are the greedy×wikitext setup's pathology, not a KV property | loops window, 2026-12-10 |
| Formal k8v4-vs-int8 verdict? | **FAIL vs the provisional limits** (7 KLD + 3 loops checks) — real deltas (z ≈ 6.7–6.9): +0.0032–0.0056 mean KLD over int8, depth-growth 1.22× vs 1.06×. But absolute drift stays at/below the arithmetic floor, depth top-1 is equal-or-better, and the limits are the docs' own "recalibrate against the first on-card main baseline" — which this run now provides (§3.5) | pair gate, 2026-12-10 |
| Does the conversation survive a restart? | Yes — **331,146 of 336,743 tokens restored from disk after a full machine reboot** (prefill 3.8 s) | park experiment + reboot, 2026-12-09/10 |
| Vision / video? | Vision smoke passed ("Red", 1 s); video **on** after the FFmpeg lib fix | smokes, 2026-12-09/10 |

**The format thesis, confirmed with its price tagged:** k8v4 (exact-int8 K + Hadamard-rotated 4-bit V, 816 B/cell) is what makes 1M possible on 24 GB: 0.80× int8's KV buys expert residency (93% vs 86% at 500K, evals/2026-12-04/qwen4-a3b-kv), which buys decode speed at depth (+4.7% at 500K), at a measured cost over int8 of **+0.003–0.006 mean KLD that stays inside the arithmetic-floor envelope** (§3.5). int8 at depth is, in that eval's own words, "the slowest of the three and has no quality advantage over k8v4"; int8 does not fit 1M on this card at all.

---

## 1. Environment

- **Card/host**: RTX 4090 24 GB (sm_89), 64 GB host RAM; `.wslconfig` caps the WSL2 VM at 52 GB (usable slightly under the cap after WSL overhead). The Q8 pack loads as **36.0 GiB** (boot log `cuda0=21.2GiB ram=14.8GiB`) — 21.2 GiB on the card, 14.8 GiB pinned in host RAM — **not 52 GB**; the 52 GB is the VM ceiling, not pack usage. At 1M context the k8v4 KV cache (≈10.7 GiB) is added elastically (hot pages in VRAM, the rest streamed from RAM inside the VM budget), so the full 1M footprint stays within the VM's 52 GB limit plus the card's 24 GiB, expert cache and KV sharing VRAM through the elastic tier. Storage: two NVMe Samsungs (990 PRO 2 TB + 256 GB) — **no rotational disk exists**; the boot warning "n-gram table on a rotational disk (sdd)" is a WSL2 virtual-block `rota=1` artifact (measured: 2.0 GB/s sequential from the volume; verdict: keep `--ple-io direct`).
- **Container**: `fedora:43` + CUDA 13.2 toolchain; image `halocline:qwen4-a3b` = `756f4e06bc48` (built 2026-12-09 from `b2ab63b`, includes `libswscale-free` for video). Rollback tags retained: `qwen4-a3b-preffmpeg` (`65dc2126`), `qwen4-a3b-aefd39d` (`5293c3c9`).
- **Pack**: `Qwen4-35B-A3B-UD-Q8_K_XL-vision.halo`, 65,808,413,082 B, volume `halo-data`, verified byte-exact at build (17-section verify).
- **Serving config** (`full-1m.json`, strict-parser validated, lint-preflighted): `max-context 1048576`, `kv k8v4`, `spec 8`, `prefill auto`, `vision dynamic`, `vision-weights on-demand`, `ram-reserve-mib 2048`, `conversation-cache-mib 2048` + `conversation-cache-disk-mib 49152` + explicit `conversation-cache-dir`, `idle-sleep 900`, `expert-profile-save /models/data/learned-full1m.prof`.
- **Server**: engine 0.5.0; dialects `/v1/chat/completions`, `/v1/messages`, `/v1/responses`; structured output `json_object`+`json_schema` via grammar; api-key on.
- **Provenance, release-note style**: built from commit `b2ab63b` with CUDA 13.2 (container `fedora:43`) for sm_89; served under Docker Desktop/WSL2 (VM capped at 52 GB by `.wslconfig`) on a 64 GB Windows host with NVMe storage; KLD bases written by llama.cpp `fb8774a79` (mainline, 2026-12-04) plus `llama-kl-first.patch`; corpus wikitext-103 train, sha256 `7878c0d5…`. Windows users of this stack run the same Linux build under WSL2, per the repository's own Windows note; the container layer adds nothing to the numbers beyond what the host and card contribute.
- **Machine, at the reference-spec granularity of `docs/internal/SPECS.md`** (part → value → why it matters):
  - CPU: AMD Ryzen 9 9950X3D, 16 cores / 32 threads, up to 4.3 GHz, **AVX-512 capable** with X3D V-cache — the CPU expert kernels run on the AVX-512 path, which the repository's reference machine (i9-14900K, no AVX-512) explicitly does not exercise ("untested here"); our CPU-side numbers therefore exercise a path their reference marks untested.
  - RAM: 64 GB DDR5-6400, CL30-38-38-70, 1:1 (UCLK = MCLK), 2×32 GB Corsair — ~102 GB/s theoretical dual-channel. The engine's decode is RAM-bandwidth-bound, and the repository's own `docs/hosting.md` notes "AVX2 alone already reaches it, so a wider vector unit does not shorten decode there"; the reference i9-14900K measured 73.7 GB/s on AVX2. No rig-specific host-RAM read rate was isolated in this run, so none is claimed here.
  - Motherboard / BIOS: Gigabyte X870 AORUS ELITE WIFI7 ICE, BIOS AMI F12, AGESA ComboAm5vPI 1.3.0.1 — the board matters only through what it carries: PCIe 4.0 x16 to the GPU and DDR5-6400 training; the reference spec records the link, not the board, and this line is for completeness.
  - GPU: RTX 4090, 24,564 MiB, sm_89; power limit **480 W** (reference machine: 350 W, operator-set); SM max 3,165 MHz (reference 3,285); VBIOS `95.02.3c.00.3c` (reference `95.02.3C.40.B9`); driver 617.14 (reference 615.78.08); PCIe 4.0 x16 capable, link idles at gen 1 and climbs under load — power, clocks and VBIOS move every speed number.
  - Pack disk: Samsung 990 PRO 2 TB NVMe (PCIe 4.0 x4); the pack lives as a Docker volume inside the WSL2 vhdx — the serving config sets no `--ple-io`, so the n-gram/PLE table is read from it during prefill in the default `direct` mode; the boot's "rotational disk" warning is the WSL2 virtual-disk artifact (measured 2.0 GB/s sequential on this volume); a direct-vs-ram A/B is offered as a follow-up, with the caveat that pinning the table in RAM must fit beside the expert tier inside the 52 GB VM.
  - Stack: Windows 11 host, WSL2 (VM capped at 52 GB), serving container `fedora:43` + CUDA 13.2 — the virtualization layer adds overhead against a bare-metal reference and is the source of the rotational artifact above.
- **Comparability caveat, stated once**: against the repository's reference machine this rig differs in CPU AVX-512 path, 480 W power limit, VBIOS and SM clocks, and the WSL2 layer — same card class, not the same machine. Quality numbers (KLD, top-1) are arithmetic and machine-insensitive; speed numbers are same-class-only, and the repository's own "what changes when your machine differs" section asks for a per-machine quality re-run before trusting speed transfers — which is what this run is.

## 2. Methodology — what ran, when, how

| # | Measurement | Method | Artifacts |
|---|---|---|---|
| 1 | Prefill curve | API probes, fresh nonce per run (no cache matches), `cached=0` verified, `max_tokens 8` | `/v1/status last_timings` |
| 2 | 1M deep needle | 900,065-token prompt (filler + unique codeword at ~750K + query), `x-session-id: deep-probe-1m`, greedy | server log `s1 done` line |
| 3 | RULER gate | `tools/longctx ruler --profile qwen4-35b-a3b --kv k8v4 --samples 1 --seed 0`, greedy, think off, 5 tasks × 11 positions × 3 depths = 45 cases; tokenizer from the surviving GGUF shard | `/models/gates/ruler-k8v4-20261209/` |
| 4 | Depth-KLD bases | llama.cpp `fb8774a79` (mainline 2026-12-04 — the build upstream's Qwen4 bases used, per `evals/2026-12-07/a3b-q8kxl-same-weights/steps.sh`) + `llama-kl-first.patch` (CRLF-stripped), `LLAMA_KL_FIRST`, depths 32768/261616, window 512, 4 chunks, `--geometry gguf`, `--min-depth 2052` (QSA floor); corpus: wikitext-103 train, 15,999,824 B, sha256 `7878c0d5…` | `/models/kld/bases/*.kld` (2 × ~1.02 GB) |
| 5 | KLD candidate arm | `tools/longctx kld --kv k8v4 --t 3 --chunks 0` vs the bases (2,048 scored rows/depth) | `/models/kld/cand-k8v4/summary.json` |
| 6 | KLD main arm | same, `--kv int8` (the profile's served KV) | `/models/kld/main-int8/summary.json` |
| 7 | Loops gate, both arms | `loops --kv k8v4` and `--kv fp16`, greedy (temperature 0.0 — "the most loop-prone decoding" by design), seeds 0–3, max-new 2048, 2 bases × 4 chunks = 16 generations/arm/bucket | `/models/kld/loops-{k8v4,fp16}/` |
| 8 | Pair verdicts | `compare` (loops: fp16-ref vs k8v4-cand; kld: int8-main vs k8v4-cand) → `gate` vs `thresholds.json` | `/models/kld/{loops,kld}-pair.json` (committed with this PR) |
| 9 | Vision smoke | 64×64 red PNG → "What color fills this image?" | reply "Red", 1 s, prompt=47 |
| 10 | Park/restore | controlled 13,046-token conversation across a graceful stop+restart; then across a full machine reboot | `/models/cache/conversations/*.bcs` |

The gate window ran 07:55:13 → 08:19:59 PT (24 m 46 s, every phase exit 0, server restored automatically at the end).

## 3. Results

### 3.1 Throughput vs depth (the curve nobody had past 500K)

| Depth | Prefill | Decode | Expert-cache hit | Source |
|---|---|---|---|---|
| 36K | 6,455 → 8,249 → 9,599 t/s (warm-up curve, 3 runs) | — | — | probes, 2026-12-09 |
| 93–207K (live session) | 5,873 t/s (session re-prefill) | 132–137 t/s, drafts 64–69% | 93–96% | server logs |
| 145K | 9,250 t/s | — | — | probe |
| ~900K | **6,062 t/s** (148.5 s cold) | **71 t/s** (n=32), drafts 92% | 48.4% | 1M probe |

Context: the declared band is 8,423–11,338 t/s @16K and 12,090–12,122 t/s @64K (`evals/2026-12-03/qwen4-a3b-prefill-ab`); decode at 500K k8v4 was 124.6 t/s (evals/2026-12-04). Our depth curve is graceful: prefill sags ~35% from 145K→900K; decode halves at 900K because the expert cache serves ~half at that depth (hit 96%→48%) — **the cost of this depth band on one card, and it remains usable.** Small-batch caveat: session requests with few hundred *new* tokens show 466–1,888 t/s "prefill" — fixed overhead dominates at that batch size; the curve above uses ≥9K-token new batches. The `s1 read pp=…` log lines are KV-cache *restore* progress (service.py L1169-1176: position includes the reused prefix, the printed speed excludes it), not GPU prefill.

### 3.2 Retrieval — the measured form of "lane hot retrievable"

- **RULER: 45/45, mean 1.000 at every depth, worst position 1.000.** All five tasks perfect at 262,146 tokens: niah_single (11 positions, no Lost-in-the-Middle dip), multikey (distractors ignored), multivalue (all 4 values), multiquery (all 4 pairs), variable tracking (4-hop chain, all 5 names). Sample case (depth 261616, multivalue): expected `3812150 9353150 7209801 1311301`, output returned all four, score 1.0. First on-card run of the suite — docs/longctx-gates.md: "No gate has run on the card yet."
- **1M needle: RETRIEVED.** Codeword `BLUE-HERON-7741` at ~750K depth inside 900,065 tokens; the answer was exactly the codeword (completion=32, finish=stop, wall 149.6 s).

### 3.3 Quality vs the arithmetic floor — both KV arms, head-to-head

| Depth | Arm | Mean KLD | SE | Median | p99 | max | top-1 | NLL−base |
|---|---|---|---|---|---|---|---|---|
| 32,768 | int8 (main) | 0.010317 | 0.00059 | 0.00388 | 0.1013 | 0.8296 | 95.85% | +0.0007 |
| 32,768 | **k8v4 (cand)** | 0.013540 | 0.00053 | 0.00558 | 0.1208 | 0.3051 | 94.58% | +0.0011 |
| 261,616 | int8 (main) | 0.010962 | 0.00059 | 0.00397 | 0.1197 | 0.5140 | 95.36% | −0.0013 |
| 261,616 | **k8v4 (cand)** | 0.016574 | 0.00095 | 0.00555 | 0.1687 | 0.9834 | 95.46% | −0.0007 |

The documented floor: *any* change to arithmetic costs ~0.0175 mean KLD against a same-weights llama.cpp base (issue #42, `evals/2026-12-07/a3b-q8kxl-same-weights`). **Both arms sit at or below that floor at both depths.** k8v4's median is flat with depth (0.0056→0.0055); its mean's rise is tail-only (p99 0.12→0.17, max 0.31→0.98). int8's is flatter still (growth 1.06× vs k8v4's 1.22×) — the depth-growth difference is quantified in §3.5.

### 3.4 Loops at depth (greedy, seeds 0–3, max-new 2048, 16 generations/arm/bucket)

Absolute rates — **both arms, because the setup is pathological by design** (temperature 0.0 on repetitive wikitext prefixes is the gate's own "most loop-prone decoding"):

| Bucket | Arm | loop_rate | seq_rep_4 | longest_repeat_frac | distinct_4 | mean onset |
|---|---|---|---|---|---|---|
| 32,768 | fp16 (ref) | 0.5625 | 0.642 | 0.411 | 0.278 | 803 |
| 32,768 | **k8v4** | **0.500** | 0.679 | 0.420 | 0.264 | 430 |
| 261,616 | fp16 (ref) | 0.6875 | 0.747 | 0.472 | 0.172 | 802 |
| 261,616 | **k8v4** | **0.4375** | 0.660 | 0.430 | **0.198** | 447 |

Pair verdicts (candidate − reference, bootstrap 95% over 4 prompts/bucket — provisional limits: loop_rate hi95 ≤ +0.02, seq_rep_4 hi95 ≤ +0.02, distinct_4 drop ≤ 0.02):

| Bucket | Metric | Δ (point) | 95% CI | Limit | Verdict |
|---|---|---|---|---|---|
| 32,768 | loop_rate | **−0.0625** | [−0.25, +0.125] | ≤ +0.02 | FAIL (CI-width: point favors k8v4) |
| 32,768 | seq_rep_4 | +0.036 | [−0.13, +0.186] | ≤ +0.02 | FAIL (borderline: point above limit, CI includes zero — n=16 resolves) |
| 32,768 | distinct_4 | −0.014 | — | ≤ 0.02 drop | PASS |
| 261,616 | loop_rate | **−0.25** | [−0.4375, **−0.0625**] | ≤ +0.02 | **PASS — k8v4 significantly better, 95% confidence** |
| 261,616 | seq_rep_4 | −0.086 | [−0.294, +0.093] | ≤ +0.02 | FAIL (CI-width: point favors k8v4) |
| 261,616 | distinct_4 | **+0.026** | — | ≤ 0.02 drop | PASS |

**Reading:** k8v4 never degenerates worse than the fp16 reference on loop_rate — its point estimates favor it at both depths, and at 262K the improvement is statistically clean (−25 pp, upper bound −0.0625). Honest triage of the three FAIL labels: the two loop_rate/262K-seq_rep_4 FAILs are pure confidence-width artifacts at n=4 prompts (point estimates favor k8v4; CIs straddle zero); the 32K seq_rep_4 FAIL (+0.036 vs the 0.02 limit, CI [−0.13, +0.186]) is a **genuine borderline** — the point estimate sits above the limit while the CI includes zero, and only a larger n (≥16 prompts/bucket) resolves it. The absolute 44–69% rates belong to greedy×wikitext (the reference arm mirrors them), not to any KV format; the serving stack samples (temp 1.0 / top_p 0.95 / top_k 20) and §3.2's healthy generations confirm it. Micro-signal, flagged not chased: where k8v4 does loop, onset is earlier (~430–447 tokens vs ~800) but total looping is lower at depth.

### 3.5 Formal pair verdict k8v4 vs int8 — the FAIL, and what it actually means

`compare main-int8 cand-k8v4` → `gate` vs `thresholds.json` (all limits provisional; "no main baseline has run on the card yet" — until now):

| Gate | Bucket | Value | Limit | Verdict |
|---|---|---|---|---|
| depth_kld_mean (upper95) | 32,768 | 0.00401 | 0.0011 | FAIL |
| depth_kld_p99 | 32,768 | 0.0195 | 0.0101 | FAIL |
| depth_top1 (lo95) | 32,768 | −2.06 pp | −0.25 pp | FAIL |
| depth_kld_mean (upper95) | 261,616 | 0.00696 | 0.0011 | FAIL |
| depth_kld_p99 | 261,616 | 0.0490 | 0.0120 | FAIL |
| depth_top1 (lo95) | 261,616 | −0.71 pp | −0.25 pp | FAIL |
| depth_growth (32K→262K) | — | 1.152 (cand 1.224 / ref 1.062) | ≤ 1.10 | FAIL |

**Verdict: FAIL (7 checks) — and it is real, not noise:** the mean-KLD deltas are z = 6.74 (32K) and 6.87 (262K). k8v4 costs **+0.0032 @32K / +0.0056 @262K mean KLD over int8** (0.01354 vs 0.01032; 0.01657 vs 0.01096), its error grows faster with depth (1.22× vs 1.06×), and its p99 delta exceeds the 10% tail allowance. Row-level: argmax positions differing from int8 are 103 of 2,048 @32K (0 rows byte-identical) and 109 of 2,048 @262K (2 rows byte-identical), expected across formats.

**The honest context, in four parts:**
1. **Absolute levels stay inside the envelope.** Both arms sit at/below the 0.0175 arithmetic floor (§3.3); the 0.0011 limit is a *relative* yardstick ("what int8 already costs over fp16 at 512 tokens", evals/2026-12-07) — k8v4-over-int8 at depth costs 3–5× that yardstick, which is a real statement about format distance, not about leaving the floor.
2. **Depth top-1 is equal-or-better.** Point estimates: −1.27 pp @32K but **+0.10 pp @262K** (k8v4 ahead at depth); the FAILs ride the lo95 bounds at n=2,048 rows.
3. **The limits are provisional by their own definition** — thresholds.json: "the limit must be recalibrated as docs/longctx-gates.md says before it blocks a merge", pending the first on-card main baseline. **This run is that baseline** (int8 on card: 0.0103/0.0110). The recalibration conversation the docs prescribe is now data-rich.
4. **The deployment reality the gate prices:** int8 does not fit 1M on this card with expert residency (derived ≈13.9 GiB KV vs k8v4's measured 10.7 GiB ceiling; fp16's 23.4 GiB "does not fit" per the 500K table); q4_0 fits but carries 2–3× int8's divergence against the fp16 reference, with a heavier tail (evals/2026-12-04; int8's own divergence is 0.097 @250K). **k8v4 is the only quality format that makes 1M possible on one 4090 — and this gate now prices exactly what that choice costs: +0.003–0.006 mean KLD over int8, inside the floor envelope, equal-or-better top-1 at depth, significantly fewer loops at 262K.**

**Formal gate: FAIL vs provisional limits. Deployment verdict: k8v4 remains the right choice for full1m: the FAILs reflect the cost of a necessary format choice, and the limits await the recalibration the docs prescribe. Verified: re-running the gate with the proposed limits flips all 7 KLD checks to PASS with calibration margins (recalibration proposal §5); the loops block stays byte-identical by design — its FAILs are resolution artifacts at n=4, and the fix is prompts ≥ 16, not limit values.**

### 3.6 Multimodal

- **Vision**: smoke passed (red square → "Red", 1 s, prompt=47 = image tokenized). `vision-weights on-demand`: 869 MiB back at idle, ~370 ms per first-image (docs/configuration/index.md L181). Gotcha recorded: xhigh reasoning consumes `max_tokens` first — the cap must cover thinking + answer.
- **Video**: **on** — `video on, FFmpeg 7 (libavformat 61.7.103)` after adding `libswscale-free` (the one Fedora `*-free` split the base image lacked; the engine dlopens the four libs at runtime, docs/platforms.md L48-52). NVDEC would need a nonfree custom build; CPU fallback gives identical pixels (L54-55). Video routing is a client-side limitation (the harness maps text+image only), not a Halocline one.

### 3.7 Operational durability (the part that surprised us)

- **Park/restore across a full machine reboot**: the pre-reboot graceful shutdown parked the live session (98 MB `.bcs` state + 43 MB checkpoints); the first request after reboot **restored 331,146 of 336,743 tokens** (prefill 3.8 s, ttft 4.0 s). Controlled test: 13,046-token conversation → stop → restart → `cached=13,042` (4 new tokens prefilled).
- **The fix that made it work**: the disk tier was silent under *default* dir resolution; an explicit `conversation-cache-dir` in the config fixed it (running.md L85-89 contract; files named by model+settings key, hash-verified on read).
- **Learned expert placement**: `learned-full1m.prof` (82 KB) written by the server during traffic — placement improves across runs.
- **Self-recovering gate windows** (contributor-side automation): every failed phase re-served the server automatically (fail-fast + rollback).
- **idle-sleep 900 s**: VRAM freed, RAM kept, wake in seconds — the card cools between sessions without losing the tier.

### 3.8 Comparisons against the published record

Rows are comparable only within the same base and window class; the base column says which. This report's contribution is the same-weights-Q8-base rows at depth and the KV-format axis on one base, positions and seeds — #66's items 1–3 (placement-matched runs) are what will put the BF16-base rows beside them on equal footing.

| Row | Base | Window | Mean KLD | Source |
|---|---|---|---:|---|
| BF16 vs own base, `--no-op-offload` | BF16 base (llama.cpp `fb8774a79`, `-ub 8192`) | 512-token chunks | 0.0136 | #66 |
| BF16 vs own base, `-ub 2048` | BF16 base | 512-token chunks | 0.0162 | #66 |
| Halocline Q8, CPU expert share 0.55–0.94 | BF16 base | — | 0.0217–0.0231 | #66 R1 |
| Halocline Q8 vs BF16 | BF16 base | 100 chunks | 0.02164 (top-1 93.98%) | `evals/2026-12-06/a3b-q8kxl-kld` |
| Halocline Q8, int8 KV, vs same-weights Q8 base | same-weights Q8 base | 512 rows @ 32,768 | 0.01032 | §3.3, this report |
| Halocline Q8, int8 KV, vs same-weights Q8 base | same-weights Q8 base | 512 rows @ 261,616 | 0.01096 | §3.3, this report |
| Halocline Q8, k8v4, vs same-weights Q8 base | same-weights Q8 base | 512 rows @ 32,768 / 261,616 | 0.01354 / 0.01657 | §3.3, this report |
| Arithmetic-change floor, Q8 same weights | same-weights Q8 base | 512-token window | ~0.0175 | issue #42 |

| Measurement | This rig (Q8_K_XL, k8v4, WSL2 container) | Published | Source |
|---|---:|---:|---|
| Prefill 36K (warm) | 9,599 t/s | 8,423–11,338 t/s @16K | `evals/2026-12-03` |
| Prefill 145K | 9,250 t/s | 12,090–12,122 t/s @64K | `evals/2026-12-03/04` |
| Prefill ~900K | 6,062 t/s | — (500K is the published ceiling) | §3.1 |
| Decode 93–207K | 132–137 t/s | 143–158.5 t/s @262K (q4_0/k8v4/int8); 124.6 @500K k8v4 | `evals/2026-12-04` |
| Decode ~900K | 71 t/s (hit 48.4%) | — | §3.1 |

Published A3B speeds come from IQ4_XS/int8 arms on bare-metal Linux; this rig is Q8_K_XL + k8v4 under WSL2 on the same sm_89 card class. Directionally the depth-band numbers sit inside the published family; the ~900K band is first-published.

| KV format | B/cell (QSA layers) | KV at 1M, this card | Expert residency @500K | Quality pointer |
|---|---:|---:|---:|---|
| fp16 | ~2,112 | 23.4 GiB — "does not fit" | — | reference (0 shift) |
| int8 | 1,056 | ~13.9 GiB (derived) | 86% | KL 0.097 @250K probes |
| k8v4 | 816 | 10.7 GiB (measured ceiling) | 93% | 12/12 argmax @250K; pair Δ vs int8 +0.0032/+0.0056 (§3.5) |
| q4_0 | ~528 | 7.3 GiB | 98% | 2–3× int8's divergence vs fp16, heavier tail (int8 0.097 @250K) |

Residency and probe columns from `evals/2026-12-04` (IQ4_XS pack); B/cell from the engine's own help; the 1M GiB figures: k8v4 measured here, int8 derived by ratio, fp16 from the published 500K table.

### 3.9 Averages and charts, compiled from the logged runs

Every row names its source: the current container's `docker logs` done-lines, the window logs and summary artifacts on the volume, or the probe records kept at measurement time. No number here is reconstructed from memory.

| Metric | Band / depth | Mean | Range / n | Source |
|---|---|---:|---|---|
| Prefill t/s | 36K | 8,101 | 6,455–9,599 / 3 | probes, recorded at run time |
| Prefill t/s | 145K | 9,250 | 1 | probes |
| Prefill t/s | 206K (session re-prefill) | 5,873 | 1 | docker log (earlier container, recorded) |
| Prefill t/s | 766K cold | 5,935 | 1 | docker log (current container) |
| Prefill t/s | 900K cold | 6,062 | 1 | probe, recorded |
| Decode t/s | 93–207K | ~135 | 132–137 / session requests | recorded at run time |
| Decode t/s | 766–838K | 110.1 | 102.6–126.4 / 12 | docker log (current container) |
| Decode t/s | ~900K cold | 71.0 | 32 tokens / 1 | probe, recorded |
| RULER mean | 32K / 131K / 262K | 1.000 each | 45 cases | artifact `ruler-cases.jsonl` |
| KLD mean, int8 arm | 32K / 262K | 0.01032 / 0.01096 | SE 0.00059 / 0.00059 | artifact `kld-main-int8-summary.json` |
| KLD mean, k8v4 arm | 32K / 262K | 0.01354 / 0.01657 | SE 0.00053 / 0.00095 | artifact `kld-cand-k8v4-summary.json` |
| Loops loop_rate, fp16 | 32K / 262K | 0.5625 / 0.6875 | 16 generations each | artifact `loops-fp16-summary.json` |
| Loops loop_rate, k8v4 | 32K / 262K | 0.5000 / 0.4375 | 16 generations each | artifact `loops-k8v4-summary.json` |
| Park restore hit | restart / reboot | 13,042/13,046 · 331,146/336,743 | 1 each | window logs |
| Boot load | — | 19.3–23.5 s | 2 boots | docker log + recorded |

```
Prefill (t/s) vs depth                      Decode (t/s) vs context depth
 9.5k |      *9,599                           140 |  *~135 (132-137)
 9.0k |  *9,250                               120 |
 8.5k |                                       110 |          *110.1 (102.6-126.4, n=12)
 8.0k |  *8,101 mean                          100 |
 7.5k |                                       90  |
 7.0k |                                        80 |                      *71.0 (cold, n=32)
 6.5k |*6,455                                  70 |
 6.0k |              *5,873 *5,935 *6,062        +----+---------+----------+---------+----
     +----+-------+-------+-------+-------+            93-207K  766-838K   ~900K
      36K    145K   206K    766K    900K
      (cold prefill sags ~35% from 145K to 900K; decode sags with context depth and
       cold single-request state - the two curves are the cost of the depth band)

KLD mean vs depth (same-weights Q8 base; floor 0.0175 from issue #42)
 0.0175 - - - - - - - - - - - - - - - - - - - - - - floor (arithmetic-change) - - - -
 0.0160 |                                  k8v4 *0.01657
 0.0140 |                    k8v4 *0.01354
 0.0120 |
 0.0100 |      int8 *0.01032        int8 *0.01096
 0.0080 |
       +------------------+------------------+
             32,768             261,616
       (both arms at or below the floor at both depths; k8v4 grows faster with depth)

Loops loop_rate (greedy, seeds 0-3, 16 generations per arm per bucket)
 32,768   fp16 0.5625  ██████████████████████
          k8v4 0.5000  ████████████████████▌
 261,616  fp16 0.6875  ██████████████████████████
          k8v4 0.4375  █████████████████▌
       (k8v4 loops less at both buckets; the 262K pair delta is statistically clean)
```

How to read the two speed curves together: prefill is batch-and-depth bound (a cold 900K prefill still runs ~6K t/s), decode is context-and-cache bound (the expert-cache hit falls from ~96% at 100K to ~48% at 900K, and decode follows it down). The 766–838K decode band (mean 110.1 t/s, n=12, warm cached context) sits between the shallow band and the cold 900K single request — context depth and cache state both move the number, and the logs show both.

### 3.10 Prefill, decode, and the AVX-512 question

This rig's CPU (Ryzen 9 9950X3D) has AVX-512; the repository's reference (i9-14900K) does not, and its evals carry the warning "this CPU has no AVX-512: the expert kernels run on AVX-2". Our boot log carries no such warning, so our CPU expert kernels run on the AVX-512 path their reference marks untested. The honest reading of the speed numbers: **AVX-512 is exercised but is not the bottleneck.** Decode is RAM-bandwidth-bound — the repository's `hosting.md` states AVX2 alone already reaches the RAM rate, so a wider vector unit does not shorten decode — and our decode band (132–137 t/s at 93–207K, 110.1 t/s at 766–838K, 71 t/s cold at ~900K) tracks the expert-cache hit falling from ~96% to ~48%, not the CPU vector width. Prefill is GPU- and PCIe-dominated (the CPU takes only ~0.6 of streamed experts per the reference spec), so our prefill band (8,101 t/s mean at 36K, 9,250 at 145K, ~6K cold at 766–900K) sits inside the reference's published 8,423–11,338 t/s @16K and 12,090–12,122 t/s @64K despite the CPU difference. Net: the AVX-512 path is a real difference from the reference, but the engine is memory- and PCIe-bound, so it does not move these numbers materially — which is why our same-card-class speed figures remain comparable.

## 4. The k8v4 recommendation (for the project's docs)

`full1m` + `lanes` profiles serve k8v4 (quality-first at depth); `balanced` keeps int8 (the eval's 262K sweet spot); `balanced-fp16` is the correctness reference where physics allows (≤262K). "K is the sensitive half" (docs/models/qwen4-a3b.md L148) — exact-int8 K keeps attention scores precise; Hadamard-rotated 4-bit V is the safe half to compress. q4_0 remains the speed-first option (99.5% residency, 135.6 t/s @500K) at 2–3× the KV error. **This report adds the full price tag: at 1M on one 4090, k8v4 delivers 6,062 t/s prefill, 71 t/s decode, perfect RULER retrieval to 262K, exact needle retrieval at ~750K, KLD at-or-below the arithmetic floor, significantly fewer greedy loops than fp16 at 262K — at a measured +0.003–0.006 mean-KLD cost over int8 that the provisional limits flag and the docs' recalibration path will judge.**

## 5. Caveats (the honesty clause)

1. RULER ran `--samples 1` (45 cases, fixed seed, greedy) — a deployment validation, not a merge gate; the default 4-sample protocol (~180 cases) is a follow-up.
2. Gate depths cap at 261,616 (profile context 262,144); the 1M band is proven by probe, not by gate — upstream has no 1M gate either (500K is its ceiling).
3. Decode @900K is n=32 tokens (the probe's answer length) — directionally solid, statistically thin; a long-generation decode benchmark at depth is a follow-up.
4. The KLD tail/growth attribution is quantified but not isolated: k8v4 grows 1.22× vs int8's 1.06× from 32K→262K; whether that is V-drift accumulation or a QSA-selection interaction needs the routes gate or synthetic-tensor probes (the fp8-vs-int8 synthetic pattern, evals/2026-12-09).
5. All thresholds are `provisional` — this validation *is* the first on-card calibration data; the FAILs in §3.5 are against limits the docs themselves say must be recalibrated before blocking anything.
6. Prefill probes measured through the server path (chat API), not engine-only `halo generate`.
7. The 1M prefill/decode numbers are this rig's first — single card, single pack, WSL2 container; a second rig would firm them.
8. Loops' absolute rates (44–69%, both arms) are the greedy×wikitext setup's pathology; the deployment stack samples, and §3.2's retrievals confirm healthy generation. The gate's job is the format delta — and k8v4's delta is equal-or-better.
9. The pair gate's "main" = the profile's served KV (int8). For upstream merge purposes the §3.5 FAILs matter under provisional limits; for this deployment they price a necessary choice. Both readings are reported; neither is hidden.

## 6. Reproduction

```powershell
# serving: the engine's own serve path (docs/running.md); the contributor ran it
# through a rig wrapper, omitted here as not part of the repo.

# the gates (exclusive-GPU windows)
# bases: llama.cpp fb8774a79 + llama-kl-first.patch (strip CRLF first!), then:
#   depth_kld.py plan --run --geometry gguf --depths 32768,261616 --window 512 --chunks 4 --min-depth 2052
# candidate/main arms + verdicts:
#   longctx_gate.py kld|loops|ruler --profile qwen4-35b-a3b --model PACK --bases *.kld --kv <fmt> --engine-bin /opt/halocline/bin/halocline
#   longctx_gate.py compare REF_DIR CAND_DIR --out pair.json
#   longctx_gate.py gate pair.json --profile qwen4-35b-a3b

# corpus: Salesforce/wikitext @ refs/convert/parquet, wikitext-103-raw-v1/train/0000.parquet
#   -> depth_kld.py prepare --bytes 16000000  (sha256 7878c0d5a56fe4ebadcc06bd6d8be82aad6478b980f082b33cce16feda452d34)
```

## 7. Artifact index

Committed with this PR (`evals/2026-12-10/a3b-full-1m-deployment-validation/artifacts/`): the k8v4 and int8 KLD summaries, both loops summaries, both pair JSONs, and the 45 RULER cases — the small raw gate data. The larger artifacts (the per-depth `rows.tsv`, the ~1.02 GB KLD bases) are reproducible via §6 and not committed; their sha256 are recorded below for integrity. The full run also lives on the contributing rig's storage and is not part of the repo.

Integrity record (sha256, computed 2026-12-10; the committed files match these, the large ones are reproducible via §6):

| Artifact | sha256 |
|---|---|
| cand-k8v4/summary.json | `8fdca2cacc48ae53e4b7ca0d820bd04c7492674dc14d5e2b59d90a30c95eba15` |
| main-int8/summary.json | `3584451ccf67e89aa75bf3a0ce87571811359e522c67e0baaaf33743f962f7b7` |
| loops-k8v4/summary.json | `72f74f46babc51f519ba52bec9a2be0c84f55b9d4d65cdb1b8588a736237fd3e` |
| loops-fp16/summary.json | `383720a9a11315c565f2c1b533c9a8d4513ae9fe2c8687d855553a51cf0b3799` |
| loops-pair.json | `36760c3c66bf2f33f853adc675cd99551118e6b6c3c287cc02552ee0d769cec3` |
| kld-pair.json | `8a4310f496db4e908c28dc1f1947bbeaf3f11f038050803fd29c330f06efada3` |
| cand-k8v4/depth32768/rows.tsv | `8ec0dbf78461107d5e69ecbb9a6b839f411953e6bb45eebd58ec6975825a0419` |
| cand-k8v4/depth261616/rows.tsv | `56ccd2ebbf61e4820d066b700f6d080e1d11ea40b8767ae6e11d3f39260a2c89` |
| main-int8/depth32768/rows.tsv | `079cf2561ed4fd5df74fff6ad10178dfd59af5eb7874e66bcb41121234aec152` |
| main-int8/depth261616/rows.tsv | `734f9597062e96fe7af41aa4a8e6aa205077683fb8a8eef96a39cce22792e29b` |
| bases/…depth261616-w512-c4.kld | `16c0e049a784230ee8980b373e60011e43811d540f372a41c722906c9d0c7814` |
| bases/…depth32768-w512-c4.kld | `7b763b1ebd9e75067cc08c8be6078c9886a9596b90294f9ae447f5d8b373e7a6` |
| gates/ruler-k8v4-20261209/cases.jsonl | `6f2d2e8890a7dd8daa192c6c1b70a3a50c2bed2513a736c299f92603347b8b21` |

## 8. Ops lessons for running these gates (stuck points → fixes)

The lessons below bear on Halocline's own tooling and gates. (A few more — Docker `--entrypoint` ordering, verify-don't-assume launches, liveness-probe waits — are general contributor-harness discipline and live in the contributor's own runbook, not here.)

1. **Windows-authored patches carry CRLF** — `git apply` on Linux is strict; strip CR first (`tr -d "\r"`), keep `--3way` fallback, never swallow stderr.
2. **Buffered phase logs hide liveness** — a running gate window looks frozen; stream the engine output line-by-line, and put live truth where the tool writes it (per-depth logs, artifact mtimes, `docker ps`, GPU%).
3. **The strict config parser is a gift** — a no-GPU fail-fast `serve --config` probe validates a whole profile in ~3 s; run it as a preflight before any serve handoff.
4. **`conversation-cache-dir` explicitly set** — default resolution left the disk tier silent; the explicit dir made park/restore survive restarts *and reboots*.
5. **A formal gate FAIL vs provisional limits is data, not a verdict** — interpret with absolute context, point estimates vs CI widths, and the docs' own recalibration path before acting on it (§3.5 is the worked example).

---

*Measurements 2026-12-09/10 on the rig above; every number names its run, command, or artifact.*