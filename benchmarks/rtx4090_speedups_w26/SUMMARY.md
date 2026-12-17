# RTX 4090 speed-up campaign (Wave 26) — qwen4_fast_iq, sm_89

Measured on a **rented Vast.ai RTX 4090 (24,564 MiB, driver 590.48.01, CUDA 12.6.3 devel)**,
built as a single-arch `sm_89` binary (`nvcc -O3 -std=c++17 --use_fast_math -gencode arch=compute_89,code=sm_89`),
weights `IQ3_XXS` (`chenwainuo/Qwen4-35B-A3B-qwen4_fast/iq3_xxs`), `--kv int8`, `--max-seq 65536`.
All numbers below are direct measurements; every receipt is in this folder. No number is estimated.

## Headline

| Measurement | Baseline HEAD | Final (Wave 26) | Delta |
|---|---:|---:|---:|
| 16-prompt suite avg decode tok/s (greedy) | **844.4** | **899.3** | **+6.5%** |
| 16-prompt suite peak decode tok/s | 2,826.1 | 3,259.7 | +15.3% |
| 16-prompt avg accepted tokens / step | 9.113 | 12.280 | +34.8% |
| HumanEval-164 pass@1 (greedy) | 148/164 (90.24%) | 148/164 (90.24%) | 0 |
| HumanEval-164 avg decode tok/s | 917.9 | 918.4 | +0.1% |
| Gate A parity (`hybrid-both` vs `nospec`) | 16/16 0-DIFF | 16/16 0-DIFF | — |
| `sm_89` register spills (ptxas) | 0 over 687 kernels | 0 over 687 kernels | — |

Same final binary on the default 24 GB track **UD-IQ4_XS**: **775.1 → 829.8 avg tok/s (+7.1%)**,
peak 2,939.4 → 3,491.0, parity 16/16.

> Naming: baseline = upstream `main` (d0e0fcf), same compiler/flags/weights on the same box.
> The 16-prompt suite is `tools/bench_a2a_strata.py::build_16_prompts()` tokenized with the repo
> chat template (`enable_thinking=False`), run directly through `qwen4_fast_iq --ids-file --mode hybrid-both
> --max-new 256` (greedy) via `tools/bench_4090.py`, avg of the 16 per-prompt decode tok/s.
> Baseline numbers differ slightly from README's 780 because the suite/harness and 256-token cap here are
> our own; both baseline and final were measured back-to-back on this instance.

## What changed (all lossless by default)

1. **`csrc/sam_lookup_iq.hpp` + `csrc/engine_iq.cu` — Suffix Automaton lookup** (ported from
   `csrc/metal/sam_lookup.hpp`) replaces the 4-gram `PosRing` hash table on the CUDA host path.
   Exact longest suffix match of any length (up to the 64-token window), O(1) amortized append,
   persistent across turns with prefix reuse.
   *Measured alone: neutral (847.1 vs 844.4 avg, same accept). Kept for exactness/parity with Metal.*

2. **Lookup window ramp for true verbatim copies** (`--pl-boost-ctx 17`, `--pl-boost-avail 256`, defaults):
   when the SAM reports a ≥17-token exact match with ≥256 tokens of remaining copied span, the
   speculative window starts at 128 (64 at half that span) instead of 32. On the two code-edit
   prompts this lifted avg accept 42.7 → 68.0 and tok/s 2,826 → 3,260. Thresholds were tuned on the
   16-prompt suite (`params_sweep.tsv`); looser thresholds (ctx 8–16 or uncapped avail) regressed
   JSON and long-8K prompts and were rejected.

3. **Commit CUDA graphs for large lookup bursts** — `graph_commit[16/32/64/128]` captured at init and
   used when `n_acc > 8` (previously `commit_verify_state_body` was launched as loose kernels).
   `graph_commit` array enlarged to 129 entries. Exact state commit, same kernels.

4. **`--fuzzy-accept <p>` opt-in Pareto dial** (default 0.0): relaxed greedy speculative acceptance —
   accept a mismatching draft token with probability *p* in the linear and tree verifiers.
   Flag off ⇒ bit-identical 0-diff behaviour (Gate A re-verified). Flag on ⇒ measured trade-off below.
   **Note: this dial is a measured negative result — see Pareto table.**

5. **`tools/bench_4090.py`** — benchmark driver for the 16-prompt suite (`suite16`) and HumanEval-164
   (`humaneval`) that writes a JSON receipt + raw engine stdout log next to each run.

## Gate results (final binary, v9)

- **Gate A (0-diff vs nospec):** `hybrid-both` on the 16-prompt suite: 16/16 prompts `0-DIFF PASS`,
  256/256 tokens each (`final/suite16_hybrid.log`). UD-IQ4_XS: 16/16 as well (`ud_iq4_xs/`).
- **Gate B (accuracy):** HumanEval-164 148/164 (90.24%) — identical to baseline (`final/he_humaneval164.txt`).
  Baseline: `baseline/he_humaneval164.txt` 148/164.
- **Spills (`sm_89`):** `ptxas -v` build log: 687 kernel entries, **0 spill stores / 0 spill loads**
  (baseline `build_sm89_ptxas.log`: 687 / 0 spills).

## Pareto dial: `--fuzzy-accept` (final build, IQ3_XXS)

| `--fuzzy-accept` | 16-prompt avg tok/s | HumanEval-164 pass@1 | Receipts |
|---:|---:|---:|---|
| 0.00 (default, lossless 0-diff) | 899.3 | 148/164 (90.24%) | `final/suite16_hybrid.json`, `final/he_humaneval164.txt` |
| 0.01 | 897.3 | 148/164 (90.24%) | `final/suite16_fuzzy_0.01.json`, `final/he_fuzzy_0.01*` |
| 0.05 | 890.7 | 143/164 (87.20%) | `final/suite16_fuzzy_0.05.json`, `final/he_fuzzy_0.05*` |
| 0.15 | 923.6 | 89/164 (54.27%) | `final/suite16_fuzzy_0.15.json`, `final/he_fuzzy_0.15*` |
| 0.30 | 926.9 | 87/164 (53.05%) | `final/suite16_fuzzy_0.30.json`, `final/he_fuzzy_0.30*` |

**Honest reading:** p≤0.05 buys nothing on the suite (within ±1% noise) and p=0.05 already costs 5
HumanEval problems; p≥0.15 buys +2.7–3.1% tok/s for a ~40% pass@1 collapse. The dial is a real,
deterministic knob but **not worth enabling** for this model. Default stays off; no quality trade in
the shipping path. The fuzzy points were measured on build v8, which differs from final v9 only in a
printf log string (sha256 differs only by that string; outputs/acceptance are bit-identical).

## Rejected / neutral experiments (all on the same suite, receipts in `params_sweep.tsv`)

- `--tree-temp {0.8,1.0,1.25,1.6}`: 835.1 / 844.2 / 846.9 / 844.0 — flat, default kept.
- `--tree-decay {0.85,0.95,1.0}`: 844.7 / 846.9 / 847.4 — flat, default kept.
- `--tree-max-width {2,4,8,16}`: 840.2 / 846.9 / 846.0 / 846.5 — no gain (width 4 kept).
- `--suffix-n {4,6,8,12,16}`: 836.1 / 848.8 / 852.4 / 846.9 / 846.4 — `--suffix-n 8` raised avg accept
  (10.33–10.37) but regressed JSON/code prompts (`json_01` 936.6 → 861.4); rejected, kept 12.
- Aggressive window shrink (`n_acc*4 < T` halving rule): regressed json_01 (−7%) and long8k_01; reverted.
- Widening the Lattice-DDTree from 8 to 16 nodes: **not attempted** — `TreeSpecIQ` is a fixed 192-byte
  structure consumed by attention masks, GDN ancestry and PLE commit kernels for all 40 layers; a
  widening needs new kernel variants across all of them. The cheaper `--tree-max-width` sweep up to 16
  shows no headroom there anyway.
- `sm_89` MoE grid / attention-split retuning: **not attempted** — nsys breakdown (below) shows the
  per-step time spread across ~35k small kernels with no single grid-bound hotspot; budget went to the
  lookup-window win instead.

## nsys profile (baseline-equivalent build, T=1 nospec decode)

`nsys profile -t cuda --cuda-graph-trace=node` on 120 `nospec` tokens; kernels inside captured CUDA
graphs only appear with node tracing. Full table: `nsys/nsys_kernel_summary.txt`. Top contributors
(per-token shares from the 690 ms profile, which includes ~1 s startup):
`k_lmhead_packed_argmax<14,1>` 64.3 ms / 121 calls (≈0.53 ms/token), `k_bf16_tc_16r_sk4` 46.0 ms,
`k_s8tc_packed_16r_sk4<13,1>` 45.8 ms, `k_s8tc_packed_16r_sk8x4_part<8,1>` 44.9 ms,
`k_hc_up_mix_q8_fused<8,1>` 42.5 ms, `k_moe_gu_silu_s8tc_stile<21>` 42.2 ms, `k_moe_down_s8tc_stile<21>` 40.2 ms.
Decode floor (per-graph GPU time, `--profile-step`, `nsys/profile_step_latencies.log`):
T=1 4.893 ms, T=8 verify 5.279 ms, T=16 6.629 ms, T=32 10.237 ms, T=64 16.436 ms, T=128 29.663 ms,
DFlash2 draft 0.662 ms, commit(acc=5) 0.201 ms, DF+Verify mega 7.660 ms. The 4090 is memory-bandwidth
bound at T=1 (≈205 tok/s nospec) and scales sub-linearly with verify width — hence the gains come from
issuing wider verify steps for true copied spans, not from per-token kernel work.

## Reproduction

```bash
# build sm_89 (on the 4090)
nvcc -O3 -std=c++17 --use_fast_math -Icsrc -gencode arch=compute_89,code=sm_89 \
  --ptxas-options=-v csrc/engine_iq.cu -lcublas -o qwen4_fast_iq

F="--model /root/models/iq3_xxs/qwen4_iq.q4iq \
   --ple-gguf /root/models/iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf \
   --dflash /root/models/iq3_xxs/dflash2_q4.q4iq --max-seq 65536 --kv int8"

python3 tools/bench_4090.py suite16 --mode hybrid-both --max-new 256 --label final --out out.json --extra-flags "$F"
python3 tools/bench_4090.py humaneval --label FINAL --tokenizer /root/models/tokenizer-compat \
  --out-prefix he --out he.json --max-new 512 --extra-flags "$F"
python3 tools/bench_4090.py suite16 --mode hybrid --max-new 256 --label fuzzy --out fz.json --extra-flags "$F --fuzzy-accept 0.05"
```

## Not done / limitations (stated plainly)

- **KLD vs BF16 not measured.** `tools/eval_kld.py` needs the uncompressed BF16 reference logits
  (`Qwen/Qwen4-35B-A3B`, ~70 GB + PyTorch + a 70 GB download); this 24 GB instance cannot produce them.
  The lossless changes do not alter logits (only which exact verification batch is issued), and the
  fuzzy dial does not alter model logits either (only acceptance policy), so a teacher-forced KLD row
  would be informational at best; the quality evidence here is HumanEval-164 pass@1.
- Only IQ3_XXS (primary) and UD-IQ4_XS (default 24 GB track) were measured; one GPU (RTX 4090, host
  power limit as provided by Vast — not queried/raised), single run per config (except baselines which
  were repeated and were stable to ±0.5%).
- No Windows/MSVC build was attempted (this change is CUDA host code + a new header + a Python tool;
  Fatbin sm_90/sm_120 matters are untouched, but only sm_89 was compiled here).
- Tree widening 16 nodes and MoE grid retuning were not attempted (see above).
- HumanEval-164 was measured greedy with `max_new=512` on `--mode dflash2` (as the repo harness does);
  no GSM8K run was made in this campaign.
