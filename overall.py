import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# --- STYLE CONFIGURATION (V22) ---
FONT_SIZE_LABEL = 24
TICK_SIZE = 22

plt.rcParams['font.weight'] = 'bold'
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.linewidth'] = 2.0  # Thicker axis lines

# 1. Configuration (Original dictionary)
systems_config = {
    "as48": {
        "Control-AS48": "desmond_md_as48",
        "AS48-Hit1": "desmond_md_as48_93466",
        "AS48-Hit2": "desmond_md_as48_57135",
        "AS48-Hit3": "desmond_md_as48_98314"
    },
    "c1": {
        "Control-C1": "desmond_md_c1",
        "C1-Hit1": "desmond_md_c1_58788",
        "C1-Hit2": "desmond_md_c1_48615",
        "C1-Hit3": "desmond_md_c1_74580"
    },
    "en020": {
        "Control-EN020": "desmond_md_en020",
        "EN020-Hit1": "desmond_md_en020_38898",
        "EN020-Hit2": "desmond_md_en020_41715",
        "EN020-Hit3": "desmond_md_en020_60585"
    },
    "s9": {
        "Control-S9": "desmond_md_job_S9",
        "S9-Hit1": "desmond_md_S9_25576",
        "S9-Hit2": "desmond_md_S9_77023",
        "S9-Hit3": "desmond_md_job_s9_16685"
    }
}

# ENFORCED PLOT ORDER
ordered_systems = ["s9", "c1", "as48", "en020"]

energy_cols = {
    'Total': 'r_psp_MMGBSA_dG_Bind',
    'Coulomb': 'r_psp_MMGBSA_dG_Bind_Coulomb',
    'vdW': 'r_psp_MMGBSA_dG_Bind_vdW',
    'Lipo': 'r_psp_MMGBSA_dG_Bind_Lipo',
    'Hbond': 'r_psp_MMGBSA_dG_Bind_Hbond',
    'Solv_GB': 'r_psp_MMGBSA_dG_Bind_Solv_GB'
}

comp_colors = ['#2c3e50', '#2980b9', '#27ae60', '#e67e22', '#8e44ad', '#c0392b']
target_file = "mmgbsa_last200ns-prime-out.csv"

# 2. Data Extraction
data = []
for sys_name, compounds in systems_config.items():
    for label, folder in compounds.items():
        path = os.path.join(folder, target_file)
        if os.path.exists(path):
            try:
                df = pd.read_csv(path)
                entry = {'Label': label, 'System': sys_name}
                for comp, col in energy_cols.items():
                    clean_val = pd.to_numeric(df[col], errors='coerce').dropna().mean()
                    entry[comp] = clean_val
                data.append(entry)
            except Exception as e:
                print(f"Error in {path}: {e}")

summary_df = pd.DataFrame(data)

# 3. Plotting: 4-Panel Summary (Arranged: S9, C1, As48, EN020)
fig, axes = plt.subplots(2, 2, figsize=(24, 18))
axes = axes.flatten()
plot_comps = ['Total', 'Coulomb', 'vdW', 'Lipo', 'Hbond', 'Solv_GB']

for i, sys_name in enumerate(ordered_systems):
    ax = axes[i]
    sys_df = summary_df[summary_df['System'] == sys_name].copy()
    
    if sys_df.empty:
        ax.text(0.5, 0.5, f"Data for {sys_name} not found", ha='center', va='center', fontsize=20)
        continue

    x = np.arange(len(sys_df))
    width = 0.14 
    
    for j, comp in enumerate(plot_comps):
        # Legend only for the first plot (top-left, which is now S9)
        ax.bar(x + j*width, sys_df[comp], width, label=comp if i == 0 else "", 
               color=comp_colors[j], edgecolor='black', linewidth=1.0)
    
    # Styling - v22 Standard
    ax.set_title(f'{sys_name.upper()} ', fontsize=FONT_SIZE_LABEL + 6, fontweight='bold', pad=25)
    ax.set_ylabel('Energy (kcal/mol)', fontsize=FONT_SIZE_LABEL, fontweight='bold')
    
    # Tick Label Settings
    ax.set_xticks(x + width * 2.5)
    ax.set_xticklabels(sys_df['Label'], rotation=25, ha='right', fontsize=TICK_SIZE - 4)
    
    ax.tick_params(axis='both', which='major', labelsize=TICK_SIZE, 
                   direction='out', length=10, width=2.5, colors='black',
                   bottom=True, left=True)

    # Origin and Spines
    ax.axhline(0, color='black', linewidth=2.0)
    ax.spines['left'].set_linewidth(2.5)
    ax.spines['bottom'].set_linewidth(2.5)
    ax.grid(axis='y', linestyle='--', alpha=0.4)

# Global Legend
fig.legend(title="Energy Components", loc='upper center', bbox_to_anchor=(0.5, 0.98), 
           ncol=6, fontsize=TICK_SIZE, title_fontsize=FONT_SIZE_LABEL, 
           frameon=True, shadow=True)

plt.tight_layout(rect=[0, 0, 1, 0.92])
plt.savefig('overall_mmgbsa_ordered_v22.svg', format='svg', dpi=600)
print(f"Success: Generated overall_mmgbsa_ordered_v22.svg (Order: S9, C1, As48, EN020)")