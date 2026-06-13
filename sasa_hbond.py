import argparse
import os
import warnings
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import pandas as pd

warnings.filterwarnings("ignore")

# ── STYLE & CONFIGURATION ─────────────────────────────
FONT_SIZE_LABEL = 24  
TICK_SIZE = 22        

plt.rcParams['font.weight'] = 'bold'
plt.rcParams['axes.labelweight'] = 'bold'

# ── UPDATED COLORS ────────────────────────────────────
sys_names = ["Control", "Hit1", "Hit2", "Hit3", "Apo-TREM2"]
colors = ['#FF8C00', '#1928B8', '#F72DD6', '#00FFFF', '#1B5E20']
color_map = dict(zip(sys_names, colors))

# ── SYSTEMS & SCALES ──────────────────────────────────
sasa_scales = {
    "as48": 8500,
    "c1": 8000,
    "en020": 8000,
    "s9": 8000
}

project_series = {
    "as48": {"as48": "Control", "93466": "Hit1", "57135": "Hit2", "98314": "Hit3", "apo": "Apo-TREM2"},
    "c1":   {"c1": "Control", "58788": "Hit1", "48615": "Hit2", "74580": "Hit3", "apo": "Apo-TREM2"},
    "en020": {"en020": "Control", "38898": "Hit1", "41715": "Hit2", "60585": "Hit3", "apo": "Apo-TREM2"},
    "s9":   {"s9": "Control", "25576": "Hit1", "77023": "Hit2", "16685": "Hit3", "apo": "Apo-TREM2"}
}

ROLLING_WINDOW = 50

def load(path):
    df = pd.read_excel(path, header=0)
    df.columns = ["Frame", "Time_ns", "Value"]
    return df

def find_xls(directory, stem, suffix):
    path = os.path.join(directory, f"{stem}{suffix}.xls")
    return path if os.path.isfile(path) else None

# ── LINE PLOT LOGIC ───────────────────────────────────
def make_line_plot(series_name, compounds, series_dir, out_dir, mode="hbond"):
    display_name = "As48" if series_name == "as48" else series_name.upper()
    
    fig, ax = plt.subplots(figsize=(10, 7))
    
    if mode == "hbond":
        ordered_labels = ["Control", "Hit1", "Hit2", "Hit3"]
        suffix = ""
        ylabel = "H-Bond Count"
        save_name = f"{series_name}_hbond.svg"
        y_tick_spacing = 2.0
    else: # SASA
        ordered_labels = ["Apo-TREM2", "Control", "Hit1", "Hit2", "Hit3"]
        suffix = "_sasa"
        ylabel = "SASA (Å²)"
        save_name = f"{series_name}_sasa_line.svg"
        y_tick_spacing = 500.0

    label_to_stem = {v: k for k, v in compounds.items()}
    max_val_observed = 0
    min_val_observed = 99999

    for label in ordered_labels:
        stem = label_to_stem.get(label)
        if stem is None: continue

        if stem == "apo" and mode == "sasa":
            fpath = os.path.join(os.path.dirname(series_dir), "apo", "apo_sasa.xls")
        else:
            fpath = find_xls(series_dir, stem, suffix)

        if fpath is None or not os.path.isfile(fpath):
            continue

        df = load(fpath)
        frame = df["Frame"].values - df["Frame"].values[0]
        values = df["Value"].values
        
        max_val_observed = max(max_val_observed, np.max(values))
        min_val_observed = min(min_val_observed, np.min(values))

        avg = pd.Series(values).rolling(window=ROLLING_WINDOW, center=True, min_periods=1).mean().values
        color = color_map.get(label, "#555555")
        plot_label = f"Control-{display_name}" if label == "Control" else label

        ax.plot(frame, values, color=color, linewidth=0.4, alpha=0.15)
        ax.plot(frame, avg, color=color, linewidth=1.5, label=plot_label)

    # ── AXIS AND TICK CONFIGURATION ───────────────────
    ax.set_xlabel("Frame", fontweight='bold', fontsize=FONT_SIZE_LABEL)
    ax.set_ylabel(ylabel, fontweight='bold', fontsize=FONT_SIZE_LABEL)
    
    # Force Origin at 0,0 and remove white space
    ax.set_xlim(left=0)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(1000))
    
    if mode == "hbond":
        ax.set_ylim(bottom=0, top=np.ceil(max_val_observed / 2) * 2 + 2)
    else:
        explicit_max = sasa_scales.get(series_name, 8000)
        ax.set_ylim(bottom=np.floor(min_val_observed / 500) * 500, top=explicit_max)

    ax.yaxis.set_major_locator(plt.MultipleLocator(y_tick_spacing))
    
    # Ensure Spines (axis lines) are visible
    for spine in ['left', 'bottom']:
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_color('black')
        ax.spines[spine].set_linewidth(2.0)

    # Explicitly turn on outward Tick Marks
    ax.tick_params(axis='both', which='major', labelsize=TICK_SIZE, 
                   direction='out', length=8, width=2.0, colors='black',
                   bottom=True, left=True)

    # Grid settings
    ax.grid(visible=True, linestyle="--", alpha=0.3)
    ax.margins(x=0, y=0) 
    
    # Legend
    leg = ax.legend(loc='upper right', frameon=True, fontsize=14)
    for text in leg.get_texts():
        text.set_fontweight('normal')

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, save_name), format='svg', dpi=600)
    plt.close()
    print(f"Saved: {save_name}")

# ── MAIN ──────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    args = parser.parse_args()

    root = os.path.abspath(args.root)

    for series_name, compounds in project_series.items():
        series_dir = os.path.join(root, series_name)
        if not os.path.isdir(series_dir): continue

        make_line_plot(series_name, compounds, series_dir, series_dir, mode="hbond")
        make_line_plot(series_name, compounds, series_dir, series_dir, mode="sasa")

if __name__ == "__main__":
    main()