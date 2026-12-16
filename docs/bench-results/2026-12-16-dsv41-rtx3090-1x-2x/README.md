# DeepSeek-V4.1 (`strata-dsv41`) on 1x and 2x RTX 3090 (Ampere, sm_86)

Zero-GGML opt-in `strata-dsv41` measurements on single- and dual-GPU RTX 3090, comparing the pre-optimization baseline against the zero-flag `sm_86` + AVX2 stack (`feat/dsv41-zero-ggml-opt`, rebased on Strata `0.2.33`).

## Machine

- GPUs: 2x NVIDIA GeForce RTX 3090 24 GB (`24576 MiB`, `sm_86`, PCIe Gen4 x16 measured `26.2 GB/s`), driver `595.112.07`, CUDA `13.2.86`
- CPU / RAM: AMD Ryzen Threadripper PRO 3945WX (12C/24T Zen 2, AVX2+FMA+F16C), `125 GiB` DDR4 (`~101-108 GiB` available RAM during measurements)
- OS / Storage: Ubuntu 24.04.5 LTS, kernel `7.0.0-44-generic`, Lexar SSD PLAY 2TB NVMe (`ntfs3`)
- Strata: `0.2.33` (`4f07a6b18`), `strata-dsv41 0.1.83` (`-DSTRATA_BUILD_DSV41=ON -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_BUILD_TESTS=OFF`)

## Method

- Zero extra tuning flags on all final runs: `--max-context 8192 --dspark on --vision off` (`--gpus 0` for 1x, `--gpus 0,1` for 2x).
- Short prompt: `42` input tokens, `DS4_BENCH_REPEAT=2` where Pass 1 -> Pass 2 warm-state numbers are reported.
- Long prompt (`2K`): `2,048` input tokens with chunked GPU flow prefill (`--window 4096`).
- Greedy parity verified with `--dspark off --no-expert-cache --n 32` against full-control (`DS4_SM86_DEFAULTS=0 DS4_STREAM_WC=0 DS4_STREAM_MMAP=0 DS4_GG_Q3K_MT=0 DS4_IQ3V=0 DS4_HP_EVICT=0`).
- Not a `strata bench run` standard-v1 run (standard-v1 targets the Qwen3.8/Qwen4 serve path); these are direct `strata-dsv41` measurements for the opt-in DeepSeek-V4.1 engine.

## Results — DeepSeek-V4.1-Flash-1214 (UD-IQ3_XXS, 368 GiB, SSD-backed)

| Hardware | Prompt | Baseline (`pp` / `tg`) | Final zero-flag (`pp` / `tg`) | Telemetry (`layers` / `CPU` / `head` / `draft` / `disk`) |
| --- | --- | ---: | ---: | --- |
| 1x RTX 3090 | `42 tok` | `2.96 / 6.51` (pre-port)<br>`12.57 / 11.65` (S1 cold) | `14.70-35.35 / 17.62-19.12 tok/s` | `layers 10.17 ms`, `CPU 30.74 ms`, `head 30.43 ms`, `draft 10.10 ms/rd`, `disk 17.4 MB/tok` |
| 1x RTX 3090 | `2,048 tok` | `195.61 / —` (S1) | `274.08 / 18.75 tok/s` | `7.47 s` prefill, `layers 14.24 ms`, `CPU 46.18 ms`, `head 37.63 ms`, `disk 38.6 MB/tok` |
| 2x RTX 3090 | `42 tok` (P1 -> P2) | `20.19 / 17.73` -> `19.76 / 22.63` | `22.94 / 33.48` -> `22.34-22.59 / 34.24-37.87 tok/s` | `layers 1.18 ms`, `CPU 16.72 ms`, `head 19.75 ms`, `draft 4.08 ms/rd`, `ver 1,595 ms`, `disk 10.5 MB/tok` |
| 2x RTX 3090 | `2,048 tok` | — | `362.59 / 28.15 tok/s` (`275.03 / 34.70` S2) | `5.65 s` prefill, `layers 2.89-3.80 ms`, `disk 17.1-26.4 MB/tok` |

## Results — Maya-XS (109 GiB, RAM-backed)

| Hardware | Prompt | Baseline (`pp` / `tg`) | Final zero-flag (`pp` / `tg`) | Telemetry (`layers` / `CPU` / `head` / `draft` / `disk`) |
| --- | --- | ---: | ---: | --- |
| 1x RTX 3090 | `42 tok` (P1 -> P2) | `8.86 / 8.39` (pre-port)<br>`24.34 / 21.49` -> `25.34 / 25.55` (S1) | `24.30 / 27.62` -> `36.77 / 29.90 tok/s` | `layers 9.92 ms`, `CPU 16.47 ms`, `head 16.82 ms`, `draft 4.82 ms/rd`, `disk 3.3 MB/tok` |
| 1x RTX 3090 | `2,048 tok` | `564.37 / 23.95` (S1) | `556.49-564.09 / 28.51-33.62 tok/s` | `3.63 s` prefill, `layers 11.66-11.71 ms`, `disk 3.7-5.4 MB/tok` |
| 2x RTX 3090 | `42 tok` (P1 -> P2) | `36.83 / 29.16` -> `54.16 / 33.00` | `50.03 / 41.19` -> `80.46 / 44.54 tok/s` | `layers 2.00 ms`, `CPU 7.02 ms`, `head 14.93 ms`, `draft 3.98 ms/rd`, `85.3%` VRAM hit, `0.0 MB/tok` disk |
| 2x RTX 3090 | `2,048 tok` | — | `669.31 / 48.45 tok/s` (`651.79 / 52.63` S2) | `3.06 s` prefill, `layers 1.50-1.88 ms`, `CPU 9.03 ms`, `0.0 MB/tok` disk |

## CPU kernel microbenchmarks (Zen 2 3945WX, 0-ULP bit-exact)

| Kernel | Measurement | Before | After | Delta | Parity gate |
| --- | --- | ---: | ---: | ---: | --- |
| `IQ3_S` (`rows_iq3s`, 2nd-gen AVX2) | 1T (`nt=1` / `nt=4`) | `154 / 205 us` | `129 / 173 us` | `-16.2% / -15.6%` | Startup `own_check(GGML_TYPE_IQ3_S)` `0-ULP` |
| `IQ3_XXS/IQ3_XXS/IQ3_S` expert | 12C full expert | `0.395-0.423 ms` | `0.318 ms` | `-19.5%` to `-24.8%` | `0-ULP` |
| `Q3_K x Q8_K` (`q3k_rows_avx2<1..4>`) | 1214 CPU-lane/expert | `0.551 ms` | `0.507 ms` | `-8.0%` | `memcmp == 0` vs `traits(11).dot` (`nt=1..16`) |
| `IQ1_S` (exact `int16` + 64-bit load) | 1T `2304x5120` (`nt=1/2/4`) | `0.641 / 0.895 / 1.370 ms` | `0.584 / 0.803 / 1.197 ms` | `-8.9% / -10.3% / -12.6%` | Exact FNV hash match (`0-ULP`) |
| Fused parallel `MXFP4` + `Q8_K` quant | 1214 `IQ3_XXS/MXFP4` 12C | `0.297 ms` | `0.254 ms` | `-14.5%` | `0-ULP` |

## PCIe Gen4 streaming throughput (`1x RTX 3090`, `26.2 GB/s` link)

Using `cudaHostAllocWriteCombined` staging + direct `mmap` memcpy + `__ldcs` streaming loads (`DS4_STREAM_WC=1 DS4_STREAM_MMAP=1`):

- Unlocked PCIe streaming across `8/8` mixed `1214` layer classes (up from `1/8`): `IQ2_S/IQ2_S/MXFP4` (`13.82 MB`) `1.369 -> 0.532 ms` (`26.0 GB/s`, `2.57x`); `IQ3_XXS/IQ3_XXS/IQ3_S` (`14.10 MB`) `1.479 -> 0.573 ms` (`24.6 GB/s`, `2.58x`); `Q3_K/Q3_K/MXFP4` (`16.40 MB`) `1.524 -> 0.665 ms` (`24.7 GB/s`, `2.29x`).
- `Maya-XS` `IQ1_S/IQ1_S/IQ2_XXS` (`7.65 MB`): `0.701 -> 0.311 ms` (`24.6 GB/s`, `2.25x`).

## Verification

- Greedy parity (`--dspark off --no-expert-cache --n 32`, zero-flag vs control): `32/32` identical token IDs on `1214 1x`, `1214 2x`, `Maya-XS 1x`, and `Maya-XS 2x` (re-verified live on rebased `strata-dsv41 0.1.83` build `3273c60b0`).
- Unit tests (`10/10` pass): `ds4_slot_test`, `ds4_marks_test`, `ds4_ring_link_test`, `ds4_evt_test`, `ds4_experts_rule_test`, `ds4_path_policy_test`, `ds4_pick_rule_test`, `ds4_route_guard_test`, `ds4_mixed_mx_test` (`max=0.00e+00`, `cos=1.000000`), `ds4_dq_test --quick` (`fails=0`, `ulp1=0`, `old_vs_new=0`).
- Zero-GGML checks: `ldd build-sm86/strata-dsv41 | grep -ic ggml` = `0`; `python3 tools/check_no_ggml.py build-sm86/strata-dsv41` = `bytes CLEAN; nm CLEAN`; `python3 tools/check_no_ggml.py --sources` = `0 problem(s)`.
- Docs check: `python3 tools/check --only docs` = `7 passed, 0 failed`.

## Notes

- Auto `DS4_DRAFT_VRAM` sets `0` on 1x `sm_86` SSD-backed (`1214`), `32` on 1x RAM-backed (`Maya-XS`) and 2x SSD-backed (`1214`), and uncapped (`128`) on 2x RAM-backed (`Maya-XS`).
- Multi-GPU auto `STREAM_WIN=1 + LAND=1 + RAM-fit RECENT` is gated strictly on RAM-backed packs (`copy_mode` guaranteed, `0.0 MB/tok` disk) and stays off on SSD-backed packs (`1214`) where `LAND=1` would trade static hot VRAM for NVMe faults.
- Coldest-first `read_ahead` + DSpark MRU ordering + `buf_max=0` on RAM-oversubscribed 1-GPU `mmap` packs prevent prompt streaming from evicting hot decode experts from the Linux page cache.
- On `1214 1x 3090` with `--dspark on`, Pass 2 (`DS4_BENCH_REPEAT=2`) can exhibit topic-branch variance if dynamic cache swaps shift a near-tied argmax token into unvisited cold SSD experts; strict determinism is verified with `--dspark off --no-expert-cache` (`32/32` identical).
