import matplotlib
matplotlib.use('Agg')

import MDAnalysis as mda
from MDAnalysis.analysis import align, dssp
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import os
import warnings

# ─────────────────────────────────────────────
# GLOBAL STYLE SETTINGS
# ─────────────────────────────────────────────
warnings.filterwarnings('ignore')

FONT_SIZE_TITLE = 30
FONT_SIZE_LABEL = 28
TICK_SIZE = 30

plt.rcParams['font.weight'] = 'bold'
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.linewidth'] = 1.2

# ─────────────────────────────────────────────
# DSSP LINE COLORS
# ─────────────────────────────────────────────
dssp_colors = {
    'Structure': '#696969',   # Dark Gray
    'Coil': '#00CED1',        # Cyan
    'B-Sheet': '#FF0000',     # Red
    'B-Bridge': '#2F4F4F',    # Dark Grey
    'Turn': '#32CD32',        # Green
    'Bend': '#DAA520',        # Golden
    'A-Helix': '#000080',     # Dark Blue
    '3-Helix': '#808080'      # Gray
}

# ─────────────────────────────────────────────
# DSSP GROUPING
# ─────────────────────────────────────────────
dssp_groups = {
    'Coil': ['-', 'C'],
    'B-Sheet': ['E'],
    'B-Bridge': ['B'],
    'Turn': ['T'],
    'Bend': ['S'],
    'A-Helix': ['H'],
    '3-Helix': ['G', 'I']
}

# ─────────────────────────────────────────────
# SYSTEMS
# ─────────────────────────────────────────────
s9_systems = [
    ("Control-S9", "s9/s9.pdb", "s9/s9.dcd"),
    ("Hit1", "25576/25576.pdb", "25576/25576.dcd"),
    ("Hit2", "77023/77023.pdb", "77023/77023.dcd"),
    ("Hit3", "16685/16685.pdb", "16685/16685.dcd")
]

# ─────────────────────────────────────────────
# INITIALIZE FIGURES
# ─────────────────────────────────────────────
fig_dssp, axes_dssp = plt.subplots(
    1,
    4,
    figsize=(32, 8),
    sharey=True
)

fig_dccm, axes_dccm = plt.subplots(
    1,
    4,
    figsize=(28, 8)
)

# ─────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────
for idx, (name, pdb, dcd) in enumerate(s9_systems):

    if not os.path.exists(pdb):
        print(f"❌ Missing file: {pdb}")
        continue

    print(f"\nProcessing: {name}")

    # LOAD TRAJECTORY
    u = mda.Universe(pdb, dcd)

    protein = u.select_atoms("protein")
    ca = u.select_atoms("name CA")

    # =========================================================
    # DCCM CALCULATION
    # =========================================================
    print("Calculating DCCM...")

    average = align.AverageStructure(
        u,
        u,
        select='name CA',
        ref_frame=0
    ).run()

    align.AlignTraj(
        u,
        average.results.universe,
        select='name CA',
        in_memory=True
    ).run()

    coords = np.array([
        ca.positions.copy()
        for ts in u.trajectory
    ])

    disp = coords - coords.mean(axis=0)

    cov = np.einsum(
        'fid,fjd->ij',
        disp,
        disp
    ) / len(u.trajectory)

    norm = np.sqrt(
        np.outer(
            np.diag(cov),
            np.diag(cov)
        )
    )

    dccm = np.divide(
        cov,
        norm,
        out=np.zeros_like(cov),
        where=norm != 0
    )

    # =========================================================
    # DCCM PLOT
    # =========================================================
    ax_c = axes_dccm[idx]

    im_c = ax_c.imshow(
        dccm,
        cmap='seismic',
        origin='lower',
        vmin=-1,
        vmax=1
    )

    ax_c.set_title(
        name,
        fontsize=FONT_SIZE_TITLE,
        fontweight='bold'
    )

    ax_c.set_xlabel(
        "Residue",
        fontsize=FONT_SIZE_LABEL,
        fontweight='bold'
    )

    if idx == 0:
        ax_c.set_ylabel(
            "Residue",
            fontsize=FONT_SIZE_LABEL,
            fontweight='bold'
        )

    # TICKS
    ax_c.tick_params(
        axis='both',
        labelsize=TICK_SIZE,
        width=1.5,
        length=6,
        direction='out',
        pad=8
    )

    # BORDER
    for spine in ax_c.spines.values():
        spine.set_linewidth(1.2)

    # =========================================================
    # DSSP LINE PLOT
    # =========================================================
    print("Calculating DSSP line plot...")

    try:

        dssp_ana = dssp.DSSP(protein).run()

        dssp_data = dssp_ana.results.dssp

        n_frames = len(dssp_data)
        n_residues = len(dssp_data[0])

        # 500 ns TIME AXIS
        time = np.linspace(0, 500, n_frames)

        ax_s = axes_dssp[idx]

        # -----------------------------------------------------
        # PLOT EACH DSSP TYPE
        # -----------------------------------------------------
        for structure, codes in dssp_groups.items():

            percentages = []

            for frame in dssp_data:

                count = sum(
                    1 for residue in frame
                    if residue in codes
                )

                percent = (count / n_residues) * 100

                percentages.append(percent)

            ax_s.plot(
                time,
                percentages,
                lw=0.5,
                color=dssp_colors[structure],
                label=structure
            )

        # -----------------------------------------------------
        # TOTAL STRUCTURED CONTENT
        # -----------------------------------------------------
        structured_codes = ['H', 'E', 'B', 'G', 'I', 'T', 'S']

        structured_percent = []

        for frame in dssp_data:

            count = sum(
                1 for residue in frame
                if residue in structured_codes
            )

            percent = (count / n_residues) * 100

            structured_percent.append(percent)

        ax_s.plot(
            time,
            structured_percent,
            lw=0.7,
            color=dssp_colors['Structure'],
            label='Structure'
        )

        # =====================================================
        # AXIS SETTINGS
        # =====================================================
        ax_s.set_title(
            name,
            fontsize=FONT_SIZE_TITLE,
            fontweight='bold'
        )

        ax_s.set_xlabel(
            "Time (ns)",
            fontsize=FONT_SIZE_LABEL,
            fontweight='bold'
        )

        if idx == 0:
            ax_s.set_ylabel(
                "Secondary Structure (%)",
                fontsize=FONT_SIZE_LABEL,
                fontweight='bold'
            )

        ax_s.set_xlim(0, 500)
        ax_s.set_ylim(0, 100)

        ax_s.set_xticks(np.arange(0, 501, 100))
        ax_s.set_yticks(np.arange(0, 101, 20))

        # SCALE TICKS
        ax_s.tick_params(
            axis='both',
            labelsize=TICK_SIZE,
            width=1.5,
            length=6,
            direction='out',
            pad=8
        )

        # BORDER
        for spine in ax_s.spines.values():
            spine.set_linewidth(1.2)

        # LIGHT GRID
        ax_s.grid(
            True,
            linestyle='--',
            linewidth=0.4,
            alpha=0.25
        )

    except Exception as e:
        print(f"❌ DSSP Error in {name}: {e}")

# ─────────────────────────────────────────────
# DSSP LEGEND
# ─────────────────────────────────────────────
legend_elements = [

    Line2D(
        [0], [0],
        color=dssp_colors['Structure'],
        lw=1,
        label='Structure'
    ),

    Line2D(
        [0], [0],
        color=dssp_colors['Coil'],
        lw=1,
        label='Coil'
    ),

    Line2D(
        [0], [0],
        color=dssp_colors['B-Sheet'],
        lw=1,
        label='B-Sheet'
    ),

    Line2D(
        [0], [0],
        color=dssp_colors['B-Bridge'],
        lw=1,
        label='B-Bridge'
    ),

    Line2D(
        [0], [0],
        color=dssp_colors['Turn'],
        lw=1,
        label='Turn'
    ),

    Line2D(
        [0], [0],
        color=dssp_colors['Bend'],
        lw=1,
        label='Bend'
    ),

    Line2D(
        [0], [0],
        color=dssp_colors['A-Helix'],
        lw=1,
        label='A-Helix'
    ),

    Line2D(
        [0], [0],
        color=dssp_colors['3-Helix'],
        lw=1,
        label='3-Helix'
    )
]

fig_dssp.legend(
    handles=legend_elements,
    loc='center right',
    bbox_to_anchor=(1.08, 0.5),
    fontsize=18,
    frameon=False
)

# ─────────────────────────────────────────────
# DCCM COLORBAR
# ─────────────────────────────────────────────
cbar_c = fig_dccm.colorbar(
    im_c,
    ax=axes_dccm,
    shrink=0.8,
    pad=0.02
)

cbar_c.ax.tick_params(
    labelsize=TICK_SIZE,
    width=1.5,
    length=6
)

for spine in cbar_c.ax.spines.values():
    spine.set_linewidth(1.2)

# ─────────────────────────────────────────────
# LAYOUT
# ─────────────────────────────────────────────
fig_dssp.tight_layout()
fig_dccm.tight_layout()

# ─────────────────────────────────────────────
# SAVE FIGURES
# ─────────────────────────────────────────────
fig_dssp.savefig(
    "S9_DSSP_LinePlot_500ns.svg",
    format='svg',
    bbox_inches='tight',
    dpi=600
)

fig_dccm.savefig(
    "S9_DCCM_Publication.svg",
    format='svg',
    bbox_inches='tight',
    dpi=600
)

print("\n✅ DSSP line plots and DCCM figures saved successfully.")