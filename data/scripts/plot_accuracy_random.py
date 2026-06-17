import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import os
from matplotlib.lines import Line2D

# ── CLI arguments ─────────────────────────────────────────────────────────────
_parser = argparse.ArgumentParser()
_parser.add_argument("--csv",        default="../csv/scaler_random_mat_test_NVIDIA_GH200_120GB_2026-06-11_15-34-35.csv",
                     help="Path to input CSV")
_parser.add_argument("--output-dir", default="../figures",
                     help="Directory to save output figures")
_args = _parser.parse_args()

CSV        = _args.csv
OUTPUT_DIR = _args.output_dir

OUTPUT_NAME = "accuracy_random"
OUTPUT_PDF  = f"{OUTPUT_DIR}/{OUTPUT_NAME}.pdf"
OUTPUT_PNG  = f"{OUTPUT_DIR}/{OUTPUT_NAME}.png"

# ── Target parameters ─────────────────────────────────────────────────────────
PHIS = [0.5, 1.0, 2.0, 3.0, 4.0]  # phi values (one column each)
KS   = [1024, 16384]               # matrix sizes (distinguished by line width)

# ── Layout ────────────────────────────────────────────────────────────────────
FIG_W         = 16   # figure width
FIG_H_PER_ROW = 3.0  # figure height per row
WSPACE        = 0.08  # horizontal spacing between subplots

X_STEP = 5  # x-axis tick interval (log2_scale)

YLABEL_X = 0.065  # x position of "Max relative error" label (figure coords, aligned with plot_accuracy.py)
XLABEL_Y = -0.12  # y position of "$\log_2 \alpha$" label
LEGEND_Y = -0.5   # y position of legend

# y-axis range (unified across columns): specify as (ymin, ymax) tuple, None for auto
Y_LIM = [1e-17, 1e12]   # e.g. (1e-16, 1e1)

# ── Font sizes ────────────────────────────────────────────────────────────────
FS_TITLE  = 20  # subplot title (phi label)
FS_TICK   = 20  # axis tick labels
FS_LABEL  = 20  # axis labels
FS_LEGEND = 20  # legend

# ── Plot style ────────────────────────────────────────────────────────────────
LINE_WIDTH_THIN   = 1.2  # line width for k=1024
LINE_WIDTH_THICK  = 2.2  # line width for k=16384
LEGEND_LINE_WIDTH = 1.5  # legend line width

METHOD_COLS = {
    "cuBLAS":     ("cublas_error",          ":"),
    "OS II-fast": ("gemmul8_fast_error",    "--"),
    "OS II-accu": ("gemmul8_accurate_error","-."),
}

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

# ── Utility ───────────────────────────────────────────────────────────────────
def load_csv(path):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df

def phi_label(phi):
    return f"$\\phi={phi:.1f}$" if phi != int(phi) else f"$\\phi={int(phi)}$"

# ── Plot ──────────────────────────────────────────────────────────────────────
df_all = load_csv(CSV)
lws    = {KS[0]: LINE_WIDTH_THIN, KS[1]: LINE_WIDTH_THICK}

N_COLS = len(PHIS)
fig, axes = plt.subplots(1, N_COLS,
                          figsize=(FIG_W, FIG_H_PER_ROW),
                          gridspec_kw={"wspace": WSPACE})

for col, phi in enumerate(PHIS):
    ax = axes[col]
    for _, (col_name, ls) in METHOD_COLS.items():
        for k in KS:
            df = df_all[(np.abs(df_all["phi"] - phi) < 1e-6) & (df_all["k"] == k)].sort_values("log2_scale")
            ax.plot(df["log2_scale"].values, df[col_name].values,
                    color="k", linestyle=ls, linewidth=lws[k])
    ax.set_yscale("log")
    ax.set_title(phi_label(phi), fontsize=FS_TITLE)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(X_STEP))
    ax.tick_params(labelsize=FS_TICK)
    if col > 0:
        ax.tick_params(labelleft=False)
    ax.grid(True, which="both", linestyle=":", linewidth=0.5, alpha=0.7)

# Unify y-axis range across columns
if Y_LIM is not None:
    for ax in axes:
        ax.set_ylim(Y_LIM)
else:
    ylims = [ax.get_ylim() for ax in axes]
    ymin  = min(yl[0] for yl in ylims)
    ymax  = max(yl[1] for yl in ylims)
    for ax in axes:
        ax.set_ylim(ymin, ymax)

# ── Axis labels ───────────────────────────────────────────────────────────────
fig.canvas.draw()

pos_l = axes[0].get_position()
pos_r = axes[-1].get_position()
fig.text((pos_l.x0 + pos_r.x1) / 2, XLABEL_Y,
         r"$\log_2(\alpha)$", ha="center", va="bottom",
         fontsize=FS_LABEL, transform=fig.transFigure)

fig.text(YLABEL_X, pos_l.y0 + (pos_l.y1 - pos_l.y0) / 2,
         "Max relative error", ha="left", va="center",
         fontsize=FS_LABEL, rotation=90, transform=fig.transFigure)

# ── Legend ────────────────────────────────────────────────────────────────────
method_handles = [
    Line2D([0], [0], color="k", linestyle=ls, linewidth=LEGEND_LINE_WIDTH, label=label)
    for label, (_, ls) in METHOD_COLS.items()
]
k_handles = [
    Line2D([0], [0], color="k", linestyle="-", linewidth=LINE_WIDTH_THIN,  label=f"$m=n=k={KS[0]}$"),
    Line2D([0], [0], color="k", linestyle="-", linewidth=LINE_WIDTH_THICK, label=f"$m=n=k={KS[1]}$"),
]
fig.legend(handles=method_handles + k_handles,
           fontsize=FS_LEGEND, loc="lower center",
           bbox_to_anchor=(0.5, LEGEND_Y),
           ncol=(len(method_handles) + len(k_handles) + 1) // 2,
           frameon=True, framealpha=1.0,
           edgecolor="black")

os.makedirs(OUTPUT_DIR, exist_ok=True)
fig.savefig(OUTPUT_PDF, dpi=150, bbox_inches="tight")
fig.savefig(OUTPUT_PNG, dpi=150, bbox_inches="tight")
print(f"Saved: {OUTPUT_PDF}")
