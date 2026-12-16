# Run DeepSeek-V4.1 (`strata-dsv41`, opt-in, zero-GGML)

Opt-in CUDA and HIP inference path for DeepSeek-V4.1-Flash (`strata-dsv41`), built only when `-DSTRATA_BUILD_DSV41=ON` (`OFF` by default — no changes to the default `strata` build).

Ported from [Project Maya](https://github.com/mw00/project-maya) (`v1.1.83`, MIT — see [PROJECT-MAYA-MIT.txt](../../notices/PROJECT-MAYA-MIT.txt) and [NOTICE.md](../../third_party/project-maya/NOTICE.md)), adapted to Strata's zero-GGML native CPU quantization pool (`STRATA_OWN_CPU_QUANT=ON`), single- and dual-GPU Ampere (`sm_86`) defaults, and bit-exact (`0-ULP`) AVX2 CPU kernels.

Measured `1x` and `2x` RTX 3090 results are recorded in [2026-12-16-dsv41-rtx3090-1x-2x](../bench-results/2026-12-16-dsv41-rtx3090-1x-2x/README.md).

## Zero-GGML build

With `-DSTRATA_BUILD_DSV41=ON -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_BUILD_TESTS=OFF`, the release `strata-dsv41` binary builds and links no `ggml` or `llama.cpp` code. Optional oracle tests that compare against `ggml-cpu` (`ds4_gg_bench`, `ds4_gguf_test`, `ds4_iq_test`) are `EXCLUDE_FROM_ALL` and only configured when `STRATA_BUILD_TESTS=ON`.

```bash
cmake -S engine -B build-sm86 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DSTRATA_OWN_CPU_QUANT=ON \
  -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_BUILD_DSV41=ON

cmake --build build-sm86 --target strata-dsv41 -j16
```

Verify zero `ggml` linkage and symbols:

```bash
ldd build-sm86/strata-dsv41 | grep -i ggml || echo "zero ggml linked"
python3 tools/check_no_ggml.py build-sm86/strata-dsv41
```

## Supported GGUF quantization formats (including GSQ / IQ3_S)

`tools/dsv41/pack_gguf.py` prepares a lightweight index beside the GGUF shards without duplicating weights. Both the CUDA GPU kernels (`ds4_iq.cu`, `ds4_gguf.cu`) and the zero-GGML CPU kernels (`ds4_iq_cpu.cpp`, `ds4_gg_cpu.cpp`, `cpu/iq2v_rows.cpp`, `cpu/iq3v_rows.cpp`) support mixed-precision layers across:

| Format | GGUF type ID | GPU (CUDA) | CPU (zero-GGML AVX2) | Notes |
| --- | ---: | --- | --- | --- |
| `IQ3_S` | `21` | Yes | Yes (`rows_iq3s`) | 2nd-gen vectorized AVX2, `-16%` to `-25%` CPU latency, startup `own_check` (`0-ULP`) |
| `IQ3_XXS` | `18` | Yes | Yes (`iq3v_rows`) | Primary routed expert format in `UD-IQ3_XXS` |
| `IQ2_XXS` / `IQ2_XS` / `IQ2_S` | `16` / `17` / `22` | Yes | Yes (`iq2v_rows`) | Mixed-layer support with `MXFP4` and `Q3_K` |
| `IQ1_S` / `IQ1_M` | `19` / `29` | Yes | Yes (exact `int16` `IQ1_S`) | `-8.9%` to `-12.6%` 1T CPU latency (`0-ULP` hash match) |
| `IQ4_NL` / `IQ4_XS` | `20` / `23` | Yes | Yes | 32-value and 256-value non-linear IQ4 blocks |
| `Q3_K` | `11` | Yes | Yes (`q3k_rows_avx2<1..4>`) | Multi-token AVX2 (`-8.0%` CPU-lane time/expert, `memcmp == 0`) |
| `Q2_K` / `Q4_K` / `Q5_K` / `Q6_K` | `10` / `12` / `13` / `14` | Yes | Yes | Dense, embedding and routed expert support |
| `Q8_0` | `8` | Yes | Yes | DSpark drafter (`Q8_0`) and dense matrices |
| `MXFP4` / `MXFP8` | `39` / `43` (`67`) | Yes | Yes (fused parallel `MXFP4`) | Intermediate quant fused into `gate_up` workers (`0-ULP`) |
| `BF16` / `F16` / `F32` | `30` / `1` / `0` | Yes | Yes | Attention, router and shared MLP |

Note: GSQ-RCO variants built from `IQ3_S`, `IQ3_XXS`, `IQ2_*`, `IQ1_*`, `IQ4_NL`/`IQ4_XS`, `Q2_K`–`Q6_K`, `Q8_0`, and `MXFP4` work out of the box. If a fork uses `Q2_0` (GGUF type `42`) on down projections, type `42` is not mapped in `ds4_iq.cu` yet.

## Pack and run

Create the pack directory beside the GGUF shards:

```bash
python3 tools/dsv41/pack_gguf.py \
  --model /path/to/DeepSeek-V4.1-Flash-1214-GGUF/UD-IQ3_XXS \
  --dspark-gguf /path/to/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf \
  --out /path/to/pack
```

Inspect a pack without loading weights or initializing CUDA:

```bash
./build-sm86/strata-dsv41 --pack /path/to/pack --pack-info
```

Run inference (zero extra tuning environment variables required on `sm_86`):

```bash
# 1x RTX 3090 (24 GB)
./build-sm86/strata-dsv41 --pack /path/to/pack \
  --gpus 0 --max-context 8192 --dspark on --vision off --serve

# 2x RTX 3090 (2x 24 GB)
./build-sm86/strata-dsv41 --pack /path/to/pack \
  --gpus 0,1 --max-context 8192 --dspark on --vision off --serve
```
