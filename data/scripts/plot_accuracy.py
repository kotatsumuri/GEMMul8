import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import os
from matplotlib.lines import Line2D

# ── CLI arguments ─────────────────────────────────────────────────────────────
_parser = argparse.ArgumentParser()
_parser.add_argument("--dcsv",       default="../csv/oz2_results_dgemm_accuracy_square_n_n_NVIDIA_GH200_120GB_2026-06-10_21-37-58.csv",
                     help="Path to DGEMM accuracy CSV")
_parser.add_argument("--scsv",       default="../csv/oz2_results_sgemm_accuracy_square_n_n_NVIDIA_GH200_120GB_2026-06-10_21-37-58.csv",
                     help="Path to SGEMM accuracy CSV")
_parser.add_argument("--output-dir", default="../figures",
                     help="Directory to save output figures")
_args = _parser.parse_args()

D_CSV      = _args.dcsv
S_CSV      = _args.scsv
OUTPUT_DIR = _args.output_dir

OUTPUT_NAME = "accuracy"
OUTPUT_PDF  = f"{OUTPUT_DIR}/{OUTPUT_NAME}.pdf"
OUTPUT_PNG  = f"{OUTPUT_DIR}/{OUTPUT_NAME}.png"

# ── Target parameters ─────────────────────────────────────────────────────────
D_PHIS = [0.5, 1.0, 2.0, 3.0, 4.0]   # phi values for DGEMM row (one column each)
S_PHIS = [0.0, 0.5, 1.0, 1.5]         # phi values for SGEMM row (5th column hidden)
KS     = [1024, 16384]                 # matrix sizes (distinguished by line width)

# ── Layout ────────────────────────────────────────────────────────────────────
FIG_W         = 16    # figure width
FIG_H_PER_ROW = 3.5   # figure height per row
HSPACE        = 0.47  # vertical spacing between rows
WSPACE        = 0.04  # horizontal spacing between subplots

X_STEP_DGEMM = 3  # x-axis tick interval for DGEMM (number of moduli)
X_STEP_SGEMM = 3  # x-axis tick interval for SGEMM

YLABEL_X     = 0.065  # x position of "Max relative error" label
XLABEL_Y     = 0.01   # y position of "Number of moduli" label
ROW_LABEL_DY = 0.04   # vertical offset of DGEMM/SGEMM label above subplot top
LEGEND_Y     = -0.15  # y position of legend

# y-axis range (per row): specify as (ymin, ymax) tuple, None for auto (unified within row)
Y_LIM_DGEMM = None   # e.g. (1e-16, 1e1)
Y_LIM_SGEMM = None

# ── Font sizes ────────────────────────────────────────────────────────────────
FS_TITLE  = 20  # subplot title (phi label)
FS_TICK   = 20  # axis tick labels
FS_LABEL  = 20  # axis labels and row labels
FS_LEGEND = 20  # legend

# ── Plot style ────────────────────────────────────────────────────────────────
LINE_WIDTH_THIN   = 1.2  # line width for k=1024
LINE_WIDTH_THICK  = 2.2  # line width for k=16384
LEGEND_LINE_WIDTH = 1.5  # legend line width

D_METHODS = {
    "DGEMM":       ("cuBLAS",     ":"),
    "OS2-i8-fast": ("OS II-fast", "--"),
    "OS2-i8-accu": ("OS II-accu", "-."),
    "OS2-i8-prop": ("OS II-prop", "-"),
}
S_METHODS = {
    "SGEMM":       ("cuBLAS",     ":"),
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

def get_series(df, phi, k, func):
    mask = (np.abs(df["phi"] - phi) < 1e-6) & (df["k"] == k) & (df["function"] == func)
    rows = df[mask]
    if rows.empty:
        return None, None
    mod_cols = [c for c in df.columns if c not in ["phi", "m", "n", "k", "function"]
                and not str(c).startswith("Unnamed")]
    x = np.array([int(c) for c in mod_cols])
    y = rows.iloc[0][mod_cols].values.astype(float)
    return x, y

def phi_label(phi):
    return f"$\\phi={phi:.1f}$" if phi != int(phi) else f"$\\phi={int(phi)}$"

def plot_row(axes, phis, df, methods, x_step):
    lws = {KS[0]: LINE_WIDTH_THIN, KS[1]: LINE_WIDTH_THICK}
    for col, phi in enumerate(phis):
        ax = axes[col]
        for func, (_, ls) in methods.items():
            for k in KS:
                x, y = get_series(df, phi, k, func)
                if x is not None:
                    ax.plot(x, y, color="k", linestyle=ls, linewidth=lws[k])
        ax.set_yscale("log")
        ax.set_title(phi_label(phi), fontsize=FS_TITLE)
        ax.xaxis.set_major_locator(ticker.MultipleLocator(x_step))
        ax.tick_params(labelsize=FS_TICK)
        if col > 0:
            ax.tick_params(labelleft=False)
        ax.grid(True, which="both", linestyle=":", linewidth=0.5, alpha=0.7)

# ── Plot ──────────────────────────────────────────────────────────────────────
N_COLS = len(D_PHIS)  # 5
N_S    = len(S_PHIS)  # 4

df_d = load_csv(D_CSV)
df_s = load_csv(S_CSV)

fig, axes = plt.subplots(2, N_COLS,
                          figsize=(FIG_W, FIG_H_PER_ROW * 2),
                          gridspec_kw={"hspace": HSPACE, "wspace": WSPACE})

plot_row(axes[0], D_PHIS, df_d, D_METHODS, X_STEP_DGEMM)
plot_row(axes[1], S_PHIS, df_s, S_METHODS, X_STEP_SGEMM)
axes[1, N_S].set_visible(False)

# Unify y-axis range within each row (overridden if Y_LIM is specified)
for row, (n, ylim_override) in enumerate([(N_COLS, Y_LIM_DGEMM), (N_S, Y_LIM_SGEMM)]):
    if ylim_override is not None:
        for c in range(n):
            axes[row, c].set_ylim(ylim_override)
    else:
        ylims = [axes[row, c].get_ylim() for c in range(n)]
        ymin  = min(yl[0] for yl in ylims)
        ymax  = max(yl[1] for yl in ylims)
        for c in range(n):
            axes[row, c].set_ylim(ymin, ymax)

# ── Axis labels and row labels ────────────────────────────────────────────────
fig.canvas.draw()

pos_top = axes[0, 0].get_position()
pos_bot = axes[1, 0].get_position()
y_mid   = (pos_top.y0 + pos_bot.y1) / 2
fig.text(YLABEL_X, y_mid, "Max relative error", ha="left", va="center",
         fontsize=FS_LABEL, rotation=90, transform=fig.transFigure)

pos_dl = axes[0, 0].get_position()
pos_dr = axes[0, N_COLS - 1].get_position()
fig.text((pos_dl.x0 + pos_dr.x1) / 2, XLABEL_Y, "Number of moduli",
         ha="center", va="bottom", fontsize=FS_LABEL, transform=fig.transFigure)

for row, (label, n) in enumerate([("DGEMM", N_COLS), ("SGEMM", N_S)]):
    pos_l = axes[row, 0].get_position()
    pos_r = axes[row, n - 1].get_position()
    xc    = (pos_l.x0 + pos_r.x1) / 2
    yt    = pos_l.y1 + ROW_LABEL_DY
    fig.text(xc, yt, label, ha="center", va="bottom",
             fontsize=FS_LABEL, fontweight="bold", transform=fig.transFigure)

# ── Legend ────────────────────────────────────────────────────────────────────
method_handles = [
    Line2D([0], [0], color="k", linestyle=ls, linewidth=LEGEND_LINE_WIDTH, label=label)
    for _, (label, ls) in D_METHODS.items()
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
