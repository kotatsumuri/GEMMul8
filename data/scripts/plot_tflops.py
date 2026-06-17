import argparse
import math
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import os
from matplotlib.lines import Line2D

# ── CLI arguments ─────────────────────────────────────────────────────────────
_parser = argparse.ArgumentParser()
_parser.add_argument("--dcsv",       default="../csv/oz2_results_dgemm_time_square_n_n_NVIDIA_GH200_120GB_2026-06-10_21-55-41.csv",
                     help="Path to DGEMM timing CSV")
_parser.add_argument("--scsv",       default="../csv/oz2_results_sgemm_time_square_n_n_NVIDIA_GH200_120GB_2026-06-10_21-55-41.csv",
                     help="Path to SGEMM timing CSV")
_parser.add_argument("--output-dir", default="../figures",
                     help="Directory to save output figures")
_args = _parser.parse_args()

D_CSV      = _args.dcsv
S_CSV      = _args.scsv
OUTPUT_DIR = _args.output_dir

# Figure configurations: each entry defines rows as (label, CSV, phi)
CONFIGS = [
    # DGEMM: phi=0.5 and phi=4 stacked vertically
    {
        "rows": [
            ("DGEMM", D_CSV, 0.5),
            ("DGEMM", D_CSV, 4.0),
        ],
        "out": f"{OUTPUT_DIR}/tflops_dgemm",
    },
    # SGEMM: phi=0.5 and phi=1.5 stacked vertically
    {
        "rows": [
            ("SGEMM", S_CSV, 0.5),
            ("SGEMM", S_CSV, 1.5),
        ],
        "out": f"{OUTPUT_DIR}/tflops_sgemm",
    },
]

# ── Target matrix sizes ────────────────────────────────────────────────────────
SIZES = [1024, 2048, 4096, 8192, 16384]  # matrix sizes (one column each)

# ── Layout ────────────────────────────────────────────────────────────────────
FIG_W         = 16    # figure width
FIG_H_PER_ROW = 3.5   # figure height per row
HSPACE        = 0.47  # vertical spacing between rows
WSPACE        = 0.32  # horizontal spacing between subplots (larger = narrower subplots)
X_STEP_DGEMM  = 3     # x-axis tick interval for DGEMM (None = auto via X_NBINS)
X_STEP_SGEMM  = 3     # x-axis tick interval for SGEMM
X_NBINS       = 4     # number of x-axis intervals when X_STEP is None

YLABEL_X          = 0.065  # x position of "TFLOPS" label
XLABEL_Y          = 0.00   # y position of "Number of moduli" label
ROW_LABEL_DY_1ROW = 0.11   # vertical offset of row label above subplot top (single row)
ROW_LABEL_DY_NROW = 0.05   # vertical offset of row label above subplot top (multiple rows)
LEGEND_Y_1ROW     = -0.15  # y position of legend (single row)
LEGEND_Y_NROW     = -0.10  # y position of legend (multiple rows)

# ── y-axis tick interval ───────────────────────────────────────────────────────
# Per matrix size and GEMM type. None = auto via Y_NBINS.
Y_STEP_DGEMM = {
    1024:  15,
    2048:  20,
    4096:  30,
    8192:  40,
    16384: 50,
}
Y_STEP_SGEMM = {
    1024:  10,
    2048:  30,
    4096:  80,
    8192:  100,
    16384: 150,
}
Y_NBINS = 4  # number of y-axis intervals when Y_STEP is None

# y-axis range: (ymin, ymax) tuple, None for auto (starts from 0, unified within column)
Y_LIM_DGEMM = {
    1024:  [0, 45],
    2048:  [0, 60],
    # 4096:  [0, 90],
    # 8192:  [0, 120],
    # 16384: [0, 150],
}
Y_LIM_SGEMM = {
    1024:  None,
    2048:  None,
    4096:  [0, 240],
    8192:  None,
    16384: None,
}

# ── Font sizes ────────────────────────────────────────────────────────────────
FS_TITLE  = 20  # subplot title (m=n=k=...)
FS_TICK   = 20  # axis tick labels
FS_LABEL  = 20  # axis labels and row labels
FS_LEGEND = 20  # legend

# ── Plot style ────────────────────────────────────────────────────────────────
BASELINE_LINE_WIDTH = 1.5  # cuBLAS horizontal baseline line width
LINE_WIDTH          = 1.2  # method line width
LEGEND_LINE_WIDTH   = 1.5  # legend line width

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
def parse_func(s):
    if s in ("DGEMM", "SGEMM"):
        return "baseline", None
    m = re.match(r'^(OS2-i8-fast|OS2-i8-accu|OS2-i8-prop)-?(\d+)$', s)
    if m:
        return m.group(1), int(m.group(2))
    return None, None

def load_csv(path):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df

def build_series(df, matrix_size, method_key):
    rows = df[df["m"] == matrix_size].copy()
    parsed = rows["function"].apply(parse_func)
    rows = rows.assign(method=[p[0] for p in parsed],
                       n_mod =[p[1] for p in parsed])
    sub = rows[rows["method"] == method_key].sort_values("n_mod")
    if sub.empty:
        return None, None
    return sub["n_mod"].values, sub["TFLOPS"].values

def baseline_tflops(df, matrix_size):
    rows = df[df["m"] == matrix_size]
    parsed = rows["function"].apply(parse_func)
    base = rows[[p[0] == "baseline" for p in parsed]]
    if base.empty:
        return None
    return float(base["TFLOPS"].iloc[0])

# ── Figure generation ─────────────────────────────────────────────────────────
def make_figure(row_configs, out_base):
    N_ROWS = len(row_configs)
    parsed_rows = [(r[0], r[1], r[2] if len(r) > 2 else None) for r in row_configs]
    dfs = [(label, load_csv(csv), row_phi) for label, csv, row_phi in parsed_rows]

    N_COLS    = len(SIZES)
    row_label_dy = ROW_LABEL_DY_1ROW if N_ROWS == 1 else ROW_LABEL_DY_NROW
    legend_y     = LEGEND_Y_1ROW     if N_ROWS == 1 else LEGEND_Y_NROW

    fig, axes = plt.subplots(N_ROWS, N_COLS,
                              figsize=(FIG_W, FIG_H_PER_ROW * N_ROWS),
                              squeeze=False,
                              gridspec_kw={"hspace": HSPACE, "wspace": WSPACE})

    for row_idx, (base_label, df_all, row_phi) in enumerate(dfs):
        df = df_all[np.abs(df_all["phi"] - row_phi) < 1e-6].copy() if row_phi is not None else df_all.copy()

        # Compute x-axis ticks from available n_mods
        parsed = df["function"].apply(parse_func)
        df_tmp = df.copy()
        df_tmp["mkey"] = [p[0] for p in parsed]
        df_tmp["nmod"] = [p[1] for p in parsed]
        n_mods = sorted(df_tmp[df_tmp["mkey"] == "OS2-i8-fast"]["nmod"].dropna().astype(int).unique())
        if n_mods:
            x_step_val = X_STEP_DGEMM if base_label == "DGEMM" else X_STEP_SGEMM
            step = x_step_val if x_step_val is not None else max(1, math.ceil((n_mods[-1] - n_mods[0]) / X_NBINS))
            x_ticks = list(range(n_mods[0], n_mods[-1] + 1, step))
        else:
            x_ticks = None

        y_lim_map  = Y_LIM_DGEMM  if base_label == "DGEMM" else Y_LIM_SGEMM
        y_step_map = Y_STEP_DGEMM if base_label == "DGEMM" else Y_STEP_SGEMM

        for col, sz in enumerate(SIZES):
            ax = axes[row_idx, col]

            bl = baseline_tflops(df, sz)
            if bl is not None:
                ax.axhline(bl, color="k", linestyle=":", linewidth=BASELINE_LINE_WIDTH)

            for method_key, (label, ls) in METHOD_STYLE.items():
                x, y = build_series(df, sz, method_key)
                if x is not None:
                    ax.plot(x, y, color="k", linestyle=ls, linewidth=LINE_WIDTH)

            ax.set_title(f"$m=n=k={sz}$", fontsize=FS_TITLE)
            if x_ticks:
                ax.set_xticks(x_ticks)
            ax.tick_params(labelsize=FS_TICK)
            ax.grid(True, which="both", linestyle=":", linewidth=0.5, alpha=0.7)

            # y-axis range (manual override)
            ylim = y_lim_map.get(sz)
            if ylim is not None:
                ax.set_ylim(ylim)

            # y-axis tick interval
            step = y_step_map.get(sz)
            if step is not None:
                ax.yaxis.set_major_locator(ticker.MultipleLocator(step))
            else:
                ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=Y_NBINS, steps=[1, 2, 2.5, 5, 10]))
            ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%g'))

    # Unify y-axis range within each column (same matrix size, different phi); skip if Y_LIM is set manually
    y_lim_map = Y_LIM_DGEMM if dfs[0][0] == "DGEMM" else Y_LIM_SGEMM
    for col, sz in enumerate(SIZES):
        if y_lim_map.get(sz) is None:
            ymax = max(axes[r, col].get_ylim()[1] for r in range(N_ROWS))
            for r in range(N_ROWS):
                axes[r, col].set_ylim(0, ymax)

    # ── Axis labels and row labels ────────────────────────────────────────────
    fig.canvas.draw()

    pos_top = axes[0, 0].get_position()
    pos_bot = axes[N_ROWS - 1, 0].get_position()
    y_mid   = (pos_top.y1 + pos_bot.y0) / 2
    fig.text(YLABEL_X, y_mid, "TFLOPS", ha="left", va="center",
             fontsize=FS_LABEL, rotation=90, transform=fig.transFigure)

    pos_left  = axes[N_ROWS - 1, 0].get_position()
    pos_right = axes[N_ROWS - 1, N_COLS - 1].get_position()
    x_center  = (pos_left.x0 + pos_right.x1) / 2
    fig.text(x_center, XLABEL_Y, "Number of moduli", ha="center", va="bottom",
             fontsize=FS_LABEL, transform=fig.transFigure)

    for row_idx, (base_label, _, row_phi) in enumerate(dfs):
        if row_phi is not None:
            phi_str = f"{row_phi:.1f}" if row_phi != int(row_phi) else f"{int(row_phi)}"
            label = base_label + r" $(\phi=" + phi_str + r")$"
        else:
            label = base_label
        pos_l = axes[row_idx, 0].get_position()
        pos_r = axes[row_idx, N_COLS - 1].get_position()
        xc = (pos_l.x0 + pos_r.x1) / 2
        yt = pos_l.y1 + row_label_dy
        fig.text(xc, yt, label, ha="center", va="bottom",
                 fontsize=FS_LABEL, fontweight="bold", transform=fig.transFigure)

    # ── Legend ────────────────────────────────────────────────────────────────
    handles = [
        Line2D([0], [0], color="k", linestyle=":", linewidth=LEGEND_LINE_WIDTH, label="cuBLAS"),
    ] + [
        Line2D([0], [0], color="k", linestyle=ls, linewidth=LEGEND_LINE_WIDTH, label=lbl)
        for _, (lbl, ls) in METHOD_STYLE.items()
    ]
    fig.legend(handles=handles,
               fontsize=FS_LEGEND, loc="lower center",
               bbox_to_anchor=(0.5, legend_y),
               ncol=len(handles),
               frameon=True, framealpha=1.0,
               edgecolor="black")

    os.makedirs(os.path.dirname(out_base), exist_ok=True)
    fig.savefig(out_base + ".pdf", dpi=150, bbox_inches="tight")
    fig.savefig(out_base + ".png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_base}.pdf")

for cfg in CONFIGS:
    make_figure(cfg["rows"], cfg["out"])
