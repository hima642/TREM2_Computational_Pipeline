import os
import re
import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import MDAnalysis as mda

# Suppress minor MDAnalysis warnings
warnings.filterwarnings("ignore")

# --- PREREQUISITES / PLUG-IN CONFIGURATION ---
# Note: Ensure these variables match your global project specifications
output_folder = "Results_S9_Zero_Aligned"
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

FONT_SIZE_LABEL = 24
TICK_SIZE = 22
colors = ["#FF8C00", "#1928B8", "#F72DD6", "#00FFFF", "#1B5E20"]

# Ensure you map your input directories properly here
systems = {
    "Control-S9": {"pdb": "s9/s9.pdb", "dcd": "s9/s9.dcd"},
    "Hit1": {"pdb": "25576/25576.pdb", "dcd": "25576/25576.dcd"},
    "Hit2": {"pdb": "77023/77023.pdb", "dcd": "77023/77023.dcd"},
    "Hit3": {"pdb": "16685/16685.pdb", "dcd": "16685/16685.dcd"},
    "Apo-TREM2": {"pdb": "apo/apo.pdb", "dcd": "apo/apo.dcd"},
}
sys_names = list(systems.keys())

# Global configuration flags for Matplotlib presentation style
plt.rcParams["font.weight"] = "bold"
plt.rcParams["axes.labelweight"] = "bold"
plt.rcParams["legend.fontsize"] = 14

# --- BINDING RESIDUES RMSF EXTRACTION & STACKED BAR PLOTTING ---
target_residues_input = [
    "Trp50",
    "Arg52",
    "Gln61",
    "Val62",
    "Val63",
    "Asn79",
    "Ser81",
    "Thr82",
    "Leu97",
    "Asn98",
    "Asn99",
    "Leu100",
    "Asp104",
    "Tyr108",
    "His103",
]

# Extract numerical IDs and sort them by position along the peptide chain
res_ids = [int(re.findall(r"\d+", res)[0]) for res in target_residues_input]
binding_pairs = sorted(zip(res_ids, target_residues_input), key=lambda x: x[0])
sorted_res_ids = [pair[0] for pair in binding_pairs]
sorted_res_labels = [pair[1] for pair in binding_pairs]

csv_data = {"Residue": sorted_res_labels, "Residue_Number": sorted_res_ids}

# If running this completely fresh, we extract the raw RMSF matrix from trajectories
active_systems = []
for name in sys_names:
    pdb_path, dcd_path = systems[name]["pdb"], systems[name]["dcd"]
    if not (os.path.exists(pdb_path) and os.path.exists(dcd_path)):
        continue
    active_systems.append(name)

    u = mda.Universe(pdb_path, dcd_path)
    ref = mda.Universe(pdb_path)

    # Align trajectory structures against backbone coordinates
    from MDAnalysis.analysis import align, rms

    align.AlignTraj(u, ref, select="backbone", in_memory=True).run()

    # Calculate full atom alpha-carbon fluctuations
    from MDAnalysis.analysis.rms import RMSF

    full_rmsf = RMSF(u.select_atoms("protein and name CA")).run().results.rmsf
    ca_atoms = u.select_atoms("protein and name CA")

    binding_rmsf = []
    for r_id in sorted_res_ids:
        try:
            idx = np.where(ca_atoms.resids == r_id)[0][0]
            binding_rmsf.append(full_rmsf[idx])
        except IndexError:
            binding_rmsf.append(np.nan)

    csv_data[name] = binding_rmsf

# Setup canvas matching your primary figure specifications
plt.figure(figsize=(14, 8))
x_indices = np.arange(len(sorted_res_labels))

# Convert records to calculate multi-level stacking base lines
rmsf_matrix = np.array([csv_data[name] for name in active_systems])
rmsf_matrix = np.nan_to_num(rmsf_matrix, nan=0.0)

# Render individual stacked columns sequentially
for i, name in enumerate(active_systems):
    if i == 0:
        plt.bar(
            x_indices,
            rmsf_matrix[i],
            width=0.6,
            color=colors[i],
            label=name,
            edgecolor="black",
            linewidth=0.8,
        )
    else:
        running_bottom = np.sum(rmsf_matrix[:i], axis=0)
        plt.bar(
            x_indices,
            rmsf_matrix[i],
            width=0.6,
            bottom=running_bottom,
            color=colors[i],
            label=name,
            edgecolor="black",
            linewidth=0.8,
        )

ax = plt.gca()

# --- ORIGIN ALIGNMENT FOR STACKED PLOT ---
ax.set_ylim(bottom=0)
ax.set_xlim(left=x_indices[0] - 0.6, right=x_indices[-1] + 0.6)
ax.margins(y=0.05)

plt.xticks(x_indices, sorted_res_labels, rotation=45, ha="right")
ax.tick_params(axis="both", labelsize=TICK_SIZE, width=2.0, length=6)

plt.xlabel("Binding Residue", fontsize=FONT_SIZE_LABEL, fontweight="bold")
plt.ylabel("Cumulative RMSF (Å)", fontsize=FONT_SIZE_LABEL, fontweight="bold")

leg = plt.legend(loc="upper right", ncol=2)
for text in leg.get_texts():
    text.set_fontweight("normal")

plt.grid(True, linestyle="--", alpha=0.3, axis="y")
plt.tight_layout()

# Save Vector Graphic Output File
svg_out_path = os.path.join(output_folder, "Binding_Residues_Stacked_RMSF_S9.svg")
plt.savefig(svg_out_path, format="svg", dpi=600)
plt.close()

# --- EXPORT RESULTS TO CSV ---
df_rmsf = pd.DataFrame(csv_data)
csv_out_path = os.path.join(output_folder, "Binding_Residues_RMSF_S9.csv")
df_rmsf.to_csv(csv_out_path, index=False)

print(f"   Isolated Stacked Bar Plot Saved -> {svg_out_path}")
print(f"   Isolated Targeted CSV Data Saved -> {csv_out_path}")