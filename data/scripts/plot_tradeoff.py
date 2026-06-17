import argparse
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import os
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# ── CLI arguments ─────────────────────────────────────────────────────────────
_parser = argparse.ArgumentParser()
_parser.add_argument("--dacc",       default="../csv/oz2_results_dgemm_accuracy_square_n_n_NVIDIA_GH200_120GB_2026-06-10_21-37-58.csv",
                     help="Path to DGEMM accuracy CSV")
_parser.add_argument("--sacc",       default="../csv/oz2_results_sgemm_accuracy_square_n_n_NVIDIA_GH200_120GB_2026-06-10_21-37-58.csv",
                     help="Path to SGEMM accuracy CSV")
_parser.add_argument("--dtime",      default="../csv/oz2_results_dgemm_time_square_n_n_NVIDIA_GH200_120GB_2026-06-10_21-55-41.csv",
                     help="Path to DGEMM timing CSV")
_parser.add_argument("--stime",      default="../csv/oz2_results_sgemm_time_square_n_n_NVIDIA_GH200_120GB_2026-06-10_21-55-41.csv",
                     help="Path to SGEMM timing CSV")
_parser.add_argument("--output-dir", default="../figures",
                     help="Directory to save output figures")
_args = _parser.parse_args()

D_ACC_CSV  = _args.dacc
S_ACC_CSV  = _args.sacc
D_TIME_CSV = _args.dtime
S_TIME_CSV = _args.stime
OUTPUT_DIR = _args.output_dir

OUTPUT_NAME = "tradeoff"
OUTPUT_PDF  = f"{OUTPUT_DIR}/{OUTPUT_NAME}.pdf"
OUTPUT_PNG  = f"{OUTPUT_DIR}/{OUTPUT_NAME}.png"

# ── Target parameters ─────────────────────────────────────────────────────────
K      = 16384                       # matrix size to use
D_PHIS = [0.5, 1.0, 2.0, 3.0, 4.0]  # phi values for DGEMM row (one column each)
S_PHIS = [0.0, 0.5, 1.0, 1.5]       # phi values for SGEMM row (5th column hidden)

# ── Layout ────────────────────────────────────────────────────────────────────
FIG_W         = 16   # figure width
FIG_H_PER_ROW = 3.5  # figure height per row (fixed 2 rows: DGEMM + SGEMM)
HSPACE   = 0.47    # vertical spacing between rows
WSPACE   = 0.13    # horizontal spacing between subplots

X_MIN_DGEMM = 25   # x-axis lower bound for DGEMM row (TFLOPS)
X_MIN_SGEMM = 0    # x-axis lower bound for SGEMM row (TFLOPS)
X_NBINS     = 4    # number of x-axis tick intervals

# y-axis range (per row): (ymin, ymax) tuple, None for auto
Y_LIM_DGEMM = None   # e.g. (1e-15, 1e0)
Y_LIM_SGEMM = None
# number of major ticks on log-scale y-axis; None for matplotlib auto
Y_NUMTICKS  = 5   # e.g. 4 → ~4 major ticks

YLABEL_X     = 0.065   # x position of "Max relative error" label
YLABEL_Y     = None    # y position of "Max relative error" label (None = auto-centered between rows)
XLABEL_Y     = 0.01    # y position of "TFLOPS" label
ROW_LABEL_DY = 0.04    # vertical offset of DGEMM/SGEMM label above subplot top
LEGEND_Y     = -0.15   # y position of legend

# ── Font sizes ────────────────────────────────────────────────────────────────
FS_TITLE  = 20   # subplot title (phi label)
FS_TICK   = 20   # axis tick labels
FS_LABEL  = 20   # axis labels and row labels
FS_LEGEND = 20   # legend

# ── Plot style ────────────────────────────────────────────────────────────────
CUBLAS_SCATTER_SIZE = 60    # cuBLAS scatter point size
LINE_WIDTH          = 1.5   # method line width
LEGEND_LINE_WIDTH   = 1.5   # legend line width
SHADE_ALPHA         = 0.08  # shading opacity for region superior to cuBLAS

METHOD_STYLE = {
    "OS2-i8-fast": ("OS II-fast", "--"),
    "OS2-i8-accu": ("OS II-accu", "-."),
    "OS2-i8-prop": ("OS II-prop", "-"),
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

def parse_func(s):
    if s in ("DGEMM", "SGEMM"):
        return "baseline", None
    m = re.match(r'^(OS2-i8-fast|OS2-i8-accu|OS2-i8-prop)-?(\d+)$', s)
    if m:
        return m.group(1), int(m.group(2))
    return None, None

def get_tflops(df_time, method_key, k):
    rows = df_time[df_time["k"] == k].copy()
    rows = rows.assign(
        method=[parse_func(f)[0] for f in rows["function"]],
        n_mod =[parse_func(f)[1] for f in rows["function"]],
    )
    sub = rows[rows["method"] == method_key].sort_values("n_mod")
    if sub.empty:
        return None, None
    return sub["n_mod"].values, sub["TFLOPS"].values

def get_baseline_tflops(df_time, k):
    rows = df_time[df_time["k"] == k]
    base = rows[[parse_func(f)[0] == "baseline" for f in rows["function"]]]
    if base.empty:
        return None
    return float(base["TFLOPS"].iloc[0])

def get_accuracy(df_acc, phi, method_key, k):
    mask = (np.abs(df_acc["phi"] - phi) < 1e-6) & (df_acc["k"] == k) & (df_acc["function"] == method_key)
    row = df_acc[mask]
    if row.empty:
        return None, None
    mod_cols = [c for c in df_acc.columns
                if c not in ["phi", "m", "n", "k", "function"] and not str(c).startswith("Unnamed")]
    mods = np.array([int(c) for c in mod_cols])
    errs = row.iloc[0][mod_cols].values.astype(float)
    return mods, errs

def get_baseline_accuracy(df_acc, phi, baseline_func, k):
    mask = (np.abs(df_acc["phi"] - phi) < 1e-6) & (df_acc["k"] == k) & (df_acc["function"] == baseline_func)
    row = df_acc[mask]
    if row.empty:
        return None
    mod_cols = [c for c in df_acc.columns
                if c not in ["phi", "m", "n", "k", "function"] and not str(c).startswith("Unnamed")]
    return float(row.iloc[0][mod_cols].mean())

def phi_label(phi):
    return f"$\\phi={phi:.1f}$" if phi != int(phi) else f"$\\phi={int(phi)}$"

def plot_row(axes, phis, time_csv, df_acc, baseline_func):
    df_time_all = load_csv(time_csv)
    cublas_vals = {}
    for col, phi in enumerate(phis):
        ax = axes[col]
        df_time = df_time_all[np.abs(df_time_all["phi"] - phi) < 1e-6].copy()

        bl_t = get_baseline_tflops(df_time, K)
        bl_e = get_baseline_accuracy(df_acc, phi, baseline_func, K)
        cublas_vals[col] = (bl_t, bl_e)
        if bl_t is not None and bl_e is not None:
            ax.scatter([bl_t], [bl_e], color="k", s=CUBLAS_SCATTER_SIZE, zorder=5)

        for method_key, (label, ls) in METHOD_STYLE.items():
            mods_t, tflops = get_tflops(df_time, method_key, K)
            mods_a, errs   = get_accuracy(df_acc, phi, method_key, K)
            if mods_t is None or mods_a is None:
                continue
            common = np.intersect1d(mods_t, mods_a)
            t_vals = np.array([tflops[mods_t == m][0] for m in common])
            e_vals = np.array([errs[mods_a == m][0]  for m in common])
            ax.plot(t_vals, e_vals, color="k", linestyle=ls, linewidth=LINE_WIDTH)

        ax.set_yscale("log")
        ax.set_title(phi_label(phi), fontsize=FS_TITLE)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=X_NBINS))
        ax.tick_params(labelsize=FS_TICK)
        if col > 0:
            ax.tick_params(labelleft=False)
        ax.grid(True, which="both", linestyle=":", linewidth=0.5, alpha=0.7)
    return cublas_vals

# ── Plot ──────────────────────────────────────────────────────────────────────
N_COLS = len(D_PHIS)  # 5
N_S    = len(S_PHIS)  # 4

fig, axes = plt.subplots(2, N_COLS, figsize=(FIG_W, FIG_H_PER_ROW * 2),
                          gridspec_kw={"hspace": HSPACE, "wspace": WSPACE})

df_d_acc = load_csv(D_ACC_CSV)
df_s_acc = load_csv(S_ACC_CSV)

cv_d = plot_row(axes[0], D_PHIS, D_TIME_CSV, df_d_acc, "DGEMM")
cv_s = plot_row(axes[1], S_PHIS, S_TIME_CSV, df_s_acc, "SGEMM")
axes[1, N_S].set_visible(False)

# Unify x/y-axis ranges within each row and shade the region superior to cuBLAS
for row, (n, cublas_vals, xmin, ylim_override) in enumerate([
        (N_COLS, cv_d, X_MIN_DGEMM, Y_LIM_DGEMM),
        (N_S,    cv_s, X_MIN_SGEMM, Y_LIM_SGEMM),
]):
    xlims = [axes[row, c].get_xlim() for c in range(n)]
    xmax  = max(xl[1] for xl in xlims)
    if ylim_override is not None:
        ymin, ymax = ylim_override
    else:
        ylims = [axes[row, c].get_ylim() for c in range(n)]
        ymin  = min(yl[0] for yl in ylims)
        ymax  = max(yl[1] for yl in ylims)
    for c in range(n):
        axes[row, c].set_ylim(ymin, ymax)
        axes[row, c].set_xlim(xmin, xmax)
        if Y_NUMTICKS is not None:
            axes[row, c].yaxis.set_major_locator(
                ticker.LogLocator(base=10, numticks=Y_NUMTICKS))
        bl_t, bl_e = cublas_vals[c]
        if bl_t is not None and bl_e is not None:
            axes[row, c].fill_between([bl_t, xmax], [ymin, ymin], [bl_e, bl_e],
                                       color="black", alpha=SHADE_ALPHA, zorder=0)

# ── Axis labels and row labels ────────────────────────────────────────────────
fig.canvas.draw()

pos_top = axes[0, 0].get_position()
pos_bot = axes[1, 0].get_position()
y_mid = YLABEL_Y if YLABEL_Y is not None else (pos_top.y0 + pos_bot.y1) / 2
fig.text(YLABEL_X, y_mid, "Max relative error", ha="left", va="center",
         fontsize=FS_LABEL, rotation=90, transform=fig.transFigure)

pos_dl = axes[0, 0].get_position()
pos_dr = axes[0, N_COLS - 1].get_position()
fig.text((pos_dl.x0 + pos_dr.x1) / 2, XLABEL_Y, "TFLOPS",
         ha="center", va="bottom", fontsize=FS_LABEL, transform=fig.transFigure)

for row, (label, n) in enumerate([("DGEMM", N_COLS), ("SGEMM", N_S)]):
    pos_l = axes[row, 0].get_position()
    pos_r = axes[row, n - 1].get_position()
    xc = (pos_l.x0 + pos_r.x1) / 2
    yt = pos_l.y1 + ROW_LABEL_DY
    fig.text(xc, yt, label, ha="center", va="bottom",
             fontsize=FS_LABEL, fontweight="bold", transform=fig.transFigure)

# ── Legend ────────────────────────────────────────────────────────────────────
handles = [
    Line2D([0], [0], color="k", marker="o", markersize=5, linewidth=0, label="cuBLAS"),
] + [
    Line2D([0], [0], color="k", linestyle=ls, linewidth=LEGEND_LINE_WIDTH, label=label)
    for _, (label, ls) in METHOD_STYLE.items()
] + [
    Patch(facecolor="black", alpha=0.15, label="Better accuracy and performance than cuBLAS"),
]
fig.legend(handles=handles,
           fontsize=FS_LEGEND, loc="lower center",
           bbox_to_anchor=(0.5, LEGEND_Y),
           ncol=(len(handles) + 1) // 2,
           frameon=True, framealpha=1.0,
           edgecolor="black")

os.makedirs(OUTPUT_DIR, exist_ok=True)
fig.savefig(OUTPUT_PDF, dpi=150, bbox_inches="tight")
fig.savefig(OUTPUT_PNG, dpi=150, bbox_inches="tight")
print(f"Saved: {OUTPUT_PDF}")
