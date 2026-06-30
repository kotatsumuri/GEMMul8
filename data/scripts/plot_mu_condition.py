import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import os

# ── CLI arguments ─────────────────────────────────────────────────────────────
_parser = argparse.ArgumentParser()
_parser.add_argument("--output-dir", default="../figures",
                     help="Directory to save output figures")
_args = _parser.parse_args()

OUTPUT_DIR  = _args.output_dir
OUTPUT_NAME = "mu_condition"
OUTPUT_PDF  = f"{OUTPUT_DIR}/{OUTPUT_NAME}.pdf"
OUTPUT_PNG  = f"{OUTPUT_DIR}/{OUTPUT_NAME}.png"

# ── Data settings ─────────────────────────────────────────────────────────────
# P     = product of moduli used by GEMMul8 (CRT basis)
# P_HALF = P/2 (upper bound for CRT unique reconstruction)
# Approximate value shown in legend: P/2 ≈ 2.95 × 10^46
moduli_int8 = [256, 255, 253, 251, 247, 241, 239, 233, 229, 227, 223, 217, 211, 199, 197, 193, 191, 181, 179, 173]

P = 1
for p in moduli_int8:
    P *= p

P_HALF = P / 2.0

# Internal parameter of Fast mode: P_fast ≈ log2(P)/2 - 0.5
P_FAST = np.log2(P - 1.0) / 2.0 - 1.5

# ── Target parameters ─────────────────────────────────────────────────────────
LOG2_ALPHA = np.arange(-10, 11, 1)   # x-axis: log2(alpha)
K_VALUES   = [1024, 16384]            # matrix sizes (distinguished by line width)

# ── Layout ────────────────────────────────────────────────────────────────────
FIG_W = 9
FIG_H = 6

XLIM = (-10, 10)   # x-axis range
X_STEP = 2         # x-axis tick interval

LEGEND_LOC = "lower left"

# ── Font sizes ────────────────────────────────────────────────────────────────
FS_LABEL  = 20  # axis labels
FS_TICK   = 20  # axis tick labels
FS_LEGEND = 20  # legend

# ── Plot style ────────────────────────────────────────────────────────────────
LINE_WIDTH_THIN  = 1.2  # line width for k=1024
LINE_WIDTH_THICK = 2.2  # line width for k=16384
BASELINE_WIDTH   = 1.5  # line width for P/2 horizontal baseline
FILL_ALPHA_ABOVE = 0.12  # shading opacity for CRT-violated region (above P/2)
FILL_ALPHA_BELOW = 0.03  # shading opacity for CRT-satisfied region (below P/2)

# ── matplotlib global settings ────────────────────────────────────────────────
plt.rcParams.update({
    "axes.facecolor":   "white",
    "axes.edgecolor":   "black",
    "axes.grid":        True,
    "grid.color":       "#cccccc",
    "grid.linestyle":   "-",
    "grid.linewidth":   0.6,
    "axes.axisbelow":   True,
    "font.family":      "sans-serif",
    "font.sans-serif":  ["Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "cm",
})

# ── Computation ───────────────────────────────────────────────────────────────
def product_elem_fast(log2_alpha, k):
    """
    For A = B = alpha*ones(k,k), returns (A'B')_{ij} = k * round(mu * alpha)^2,
    where mu is the GEMMul8 Fast mode scaling factor. Only supports alpha = 2^log2_alpha
    (integer powers of 2).

    Fast mode mu formula (GEMMul8 implementation):
        exp = floor(P_fast - max(1, delta * log2(sum_sq))) - floor(log2(max_abs))
        mu  = 2^exp
    where sum_sq = k * alpha^2, max_abs = |alpha|.
    """
    alpha       = 2.0 ** log2_alpha
    sum_sq      = k * (alpha ** 2)
    log2_sum_sq = np.log2(sum_sq)
    # floor(log2(|alpha|)) = log2_alpha exactly for integer powers of 2
    log2_max_abs = float(log2_alpha)
    delta        = float.fromhex('0x1.000006p-1')
    exp         = np.floor(P_FAST - np.maximum(1.0, delta * log2_sum_sq)) - log2_max_abs
    mu          = 2.0 ** exp
    scaled_elem = np.floor(mu * alpha)  # = 2^(exp + log2_alpha), exact power of 2
    return k * scaled_elem ** 2

results = {k: np.array([product_elem_fast(L, k) for L in LOG2_ALPHA])
           for k in K_VALUES}

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))

lws = {K_VALUES[0]: LINE_WIDTH_THIN, K_VALUES[1]: LINE_WIDTH_THICK}
for k in K_VALUES:
    ax.plot(LOG2_ALPHA, results[k], "--", color="black",
            linewidth=lws[k], label=f"$k = {k}$")

ax.axhline(P_HALF, color="black", linestyle="-", linewidth=BASELINE_WIDTH,
           label=r"$P/2 \approx 2.95 \times 10^{46}$")

ax.set_yscale("log")

ymin, ymax = ax.get_ylim()
ax.fill_between(LOG2_ALPHA, P_HALF, ymax,
                color="black", alpha=FILL_ALPHA_ABOVE, label="CRT condition violated")
ax.fill_between(LOG2_ALPHA, ymin, P_HALF,
                color="black", alpha=FILL_ALPHA_BELOW, label="CRT condition satisfied")
ax.set_ylim(ymin, ymax)

ax.set_xlabel(r"$\log_2(\alpha)$", fontsize=FS_LABEL)
ax.set_ylabel(r"$(A'B')_{ij}$",   fontsize=FS_LABEL)
ax.set_xlim(XLIM)
ax.xaxis.set_major_locator(ticker.MultipleLocator(X_STEP))
ax.tick_params(labelsize=FS_TICK)
ax.legend(fontsize=FS_LEGEND, loc=LEGEND_LOC)
ax.grid(True, which="both", linestyle=":", alpha=0.5)

plt.tight_layout()

os.makedirs(OUTPUT_DIR, exist_ok=True)
fig.savefig(OUTPUT_PDF, bbox_inches="tight")
fig.savefig(OUTPUT_PNG, bbox_inches="tight")
print(f"Saved: {OUTPUT_PDF}")
plt.show()
