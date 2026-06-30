# Changes from Upstream GEMMul8

This repository is a fork of [GEMMul8](https://github.com/RIKEN-RCCS/GEMMul8) (MIT License).
The changes described here were made for the research paper:

> S. Kawakami and D. Takahashi, "Improved Scaling for Fast Mode of Ozaki Scheme II," arXiv:2606.29129, 2026. https://arxiv.org/abs/2606.29129

This repository is cited as `[Kawakami2026]` in the paper above.

---

## Summary of Changes

There are two independent changes to the source code:

1. **Revert fast mode to v2.0.19 implementation** (`dea592c`, 2026-06-10)
2. **Proposed scaling method (OS II-prop)** (`17314e1`, 2026-06-17)

---

## 1. Fast Mode Reverted to Algorithm 1 (`src/oz2/scaling/fast/calc_sft.hpp`)

The `calc_sft()` function was reverted to match the fast mode scaling procedure from [Uchino2025a], so that results in [Kawakami2026] can be discussed in the context of [Uchino2025a].
GEMMul8 v3.0.4 (the latest version at the time of writing) contains a fast mode implementation that differs from this procedure and exhibits worse accuracy; this fork restores the v2.0.19 behavior.

---

## 2. Proposed Scaling Method (OS II-prop)

The proposed scaling formula is derived directly from the CRT uniqueness condition via the Cauchy–Schwarz inequality and is scale-invariant by construction.
For details, see [Kawakami2026].

### Core change (`src/oz2/scaling/fast/calc_sft.hpp`)

A new function `calc_sft_prop()` (Algorithm 2 in [Kawakami2026]) was added to implement the proposed scaling.

### API change (`include/gemm.hpp` and all other `include/*.hpp`)

A `bool use_prop = false` parameter was added after `work` in `gemm()`, `gemmLt()`, and all other BLAS-level wrappers:

```cpp
// Before
gemm(..., num_moduli, fastmode, work, workA, workB, ...);

// After: pass use_prop = true to enable OS II-prop
gemm(..., num_moduli, fastmode, work, /*use_prop=*/true, workA, workB, ...);
```

`use_prop = true` is only meaningful when `fastmode = true`; it is ignored when `fastmode = false`.

The same parameter was propagated to: `hemm`, `herk`, `her2k`, `herkx`, `symm`, `syrk`, `syr2k`, `syrkx`, `trmm`, `trsm`, `trtrmm`.

---

## Changes to Test Programs

The test programs were modified to reproduce the experiments in [Kawakami2026], including measurement of OS II-prop alongside OS II-fast and OS II-accu.

---

## New Directories

### `experience/`

Stand-alone CUDA programs for the numerical experiments in Section 3.2 of [Kawakami2026].

### `data/`

Raw CSV outputs from the experiments run on an NVIDIA GH200 GPU (CUDA Toolkit 13.2, 2026-06-10 to 2026-06-11), used to produce all figures in [Kawakami2026].
Plotting scripts are in `data/scripts/` and generated figures are in `data/figures/`.

---

## References

- **[Uchino2025a]** Y. Uchino, K. Ozaki, and T. Imamura, "High-Performance and Power-Efficient Emulation of Matrix Multiplication using INT8 Matrix Engines," *Proc. SC '25 Workshops*, pp. 1824–1831, Nov. 2025. doi:[10.1145/3731599.3767539](https://doi.org/10.1145/3731599.3767539)
- **[Uchino2026b]** Y. Uchino, GEMMul8, GitHub, Jun. 2026. [https://github.com/RIKEN-RCCS/GEMMul8](https://github.com/RIKEN-RCCS/GEMMul8)
- **[Kawakami2026]** S. Kawakami, GEMMul8 (fork with improved fast mode scaling), GitHub, Jun. 2026. [https://github.com/kotatsumuri/GEMMul8](https://github.com/kotatsumuri/GEMMul8)
