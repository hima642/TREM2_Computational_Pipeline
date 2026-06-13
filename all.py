import MDAnalysis as mda
from MDAnalysis.analysis import rms, align
from MDAnalysis.analysis.rms import RMSF
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os
import warnings

# Suppress minor MDAnalysis warnings
warnings.filterwarnings('ignore')

# --- CONFIGURATION ---
output_folder = "Results_S9_Zero_Aligned"
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

LIG_RESNAME = "UNK" 
WINDOW_SIZE = 50 
TOTAL_NS = 500  

# --- UPDATED FONT SIZES (v22 Style) ---
FONT_SIZE_LABEL = 24  # Main labels
TICK_SIZE = 22        # Axis numbers (Font Number)

# --- STYLE SETTINGS ---
plt.rcParams['font.weight'] = 'bold'
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['legend.fontsize'] = 14

# --- UPDATED COLOR PALETTE ---
colors = ['#FF8C00', '#1928B8', '#F72DD6', '#00FFFF', '#1B5E20']

# --- S9 SYSTEMS CONFIG ---
systems = {
    "Control-S9": {"pdb": "s9/s9.pdb",       "dcd": "s9/s9.dcd"},
    "Hit1":       {"pdb": "25576/25576.pdb", "dcd": "25576/25576.dcd"},
    "Hit2":       {"pdb": "77023/77023.pdb", "dcd": "77023/77023.dcd"},
    "Hit3":       {"pdb": "16685/16685.pdb", "dcd": "16685/16685.dcd"},
    "Apo-TREM2":  {"pdb": "apo/apo.pdb",     "dcd": "apo/apo.dcd"}
}
sys_names = list(systems.keys())

# --- STRUCTURAL REGIONS ---
CDR_REGIONS = [(37, 47, "CDR1"), (66, 74, "CDR2"), (86, 92, "CDR3")]
BETA_STRANDS = [(22, 26, "βA"), (32, 36, "βB"), (48, 54, "βC"), (58, 65, "βC′"), 
                 (77, 79, "βC″"), (82, 85, "βD"), (93, 97, "βE"), (106, 112, "βF")]

results = {}

# --- 1. DATA PROCESSING ---
for name in sys_names:
    print(f"--- Processing: {name} ---")
    pdb_path, dcd_path = systems[name]["pdb"], systems[name]["dcd"]
    if not os.path.exists(pdb_path): continue
    u, ref = mda.Universe(pdb_path, dcd_path), mda.Universe(pdb_path) 
    align.AlignTraj(u, ref, select="backbone", in_memory=True).run()
    
    results[name] = {
        "rmsd_prot": rms.RMSD(u, ref, select="backbone").run().results.rmsd[:, 2],
        "rmsd_lig": rms.RMSD(u, ref, select=f"resname {LIG_RESNAME}").run().results.rmsd[:, 2] if name != "Apo-TREM2" else np.zeros(len(u.trajectory)),
        "rog": np.array([u.select_atoms("protein").radius_of_gyration() for ts in u.trajectory]),
        "rmsf": RMSF(u.select_atoms("protein and name CA")).run().results.rmsf
    }

# --- 2. TIME-BASED PLOTS (RMSD & RoG) ---
metrics = [
    ("rmsd_prot", "RMSD (Å)", "Protein_RMSD_S9.svg", [0, 3.5], 1.0),
    ("rmsd_lig", "RMSD (Å)", "Ligand_RMSD_S9.svg", [0, 4.5], 1.0),
    ("rog", "RoG (Å)", "RoG_S9.svg", [13.0, 14.5], 0.5) # Adjusted base to 13.0 for 0-meeting logic
]

for m_key, ylabel, fname, y_lim, y_tick in metrics:
    plt.figure(figsize=(10, 7))
    for i, name in enumerate(sys_names):
        if name not in results or (m_key == "rmsd_lig" and name == "Apo-TREM2"): continue
        y = results[name][m_key]
        x_ns = np.linspace(0, TOTAL_NS, len(y))
        
        plt.plot(x_ns, y, color=colors[i], alpha=0.15, linewidth=0.4)
        smooth_y = pd.Series(y).rolling(window=WINDOW_SIZE, center=True).mean()
        plt.plot(x_ns, smooth_y, color=colors[i], label=name, linewidth=1.5)

    ax = plt.gca()
    plt.xlabel("Time (ns)", fontsize=FONT_SIZE_LABEL, fontweight='bold')
    plt.ylabel(ylabel, fontsize=FONT_SIZE_LABEL, fontweight='bold')
    
    # --- ORIGIN ALIGNMENT ---
    ax.set_xlim(left=0, right=TOTAL_NS)
    if y_lim: ax.set_ylim(bottom=y_lim[0], top=y_lim[1])
    ax.margins(x=0, y=0) # Remove padding so 0s meet perfectly

    ax.tick_params(axis='both', labelsize=TICK_SIZE, width=2.0, length=6)
    ax.yaxis.set_major_locator(plt.MultipleLocator(y_tick))
    
    leg = plt.legend(loc='upper right', frameon=True)
    for text in leg.get_texts(): text.set_fontweight('normal')

    plt.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, fname), format='svg', dpi=600)
    plt.close()

# --- 3. RMSF WITH ORIGIN ALIGNED ---
if results:
    plt.figure(figsize=(12, 7))
    n_res = len(results[sys_names[0]]["rmsf"])
    for i, name in enumerate(sys_names):
        if name in results:
            plt.plot(results[name]["rmsf"], color=colors[i], label=name, linewidth=1.5)

    ax = plt.gca()
    
    # --- ORIGIN ALIGNMENT FOR RMSF ---
    ax.set_xlim(left=0, right=n_res + 2)
    ax.set_ylim(bottom=0)
    ax.margins(x=0, y=0) 

    ax.tick_params(axis='both', labelsize=TICK_SIZE, width=2.0, length=6)

    y_top = ax.get_ylim()[1]

    # Beta-sheets Background
    for start, end, label in BETA_STRANDS:
        ax.axvspan(start, end, color='#F5DEB3', alpha=0.4)
        ax.text((start+end)/2, y_top*0.75, label, ha='center', color='#8B4513', fontsize=14)

    # CDR Background
    for start, end, label in CDR_REGIONS:
        ax.axvspan(start, end, color='#F08080', alpha=0.35)
        ax.text((start+end)/2, y_top*0.9, label, ha='center', color='#B22222', fontweight='bold', fontsize=16)

    plt.xlabel("Residue Number", fontsize=FONT_SIZE_LABEL, fontweight='bold')
    plt.ylabel("RMSF (Å)", fontsize=FONT_SIZE_LABEL, fontweight='bold')
    
    ax.yaxis.set_major_locator(plt.MultipleLocator(1.0))
    
    leg = plt.legend(loc='upper right', ncol=2)
    for text in leg.get_texts(): text.set_fontweight('normal')
    
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, "RMSF_S9_annotated.svg"), format='svg')
    plt.close()

print(f"\n✅ S9 Series Origin Aligned. Ticks: {TICK_SIZE}, Labels: {FONT_SIZE_LABEL}.")