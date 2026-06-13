import matplotlib
matplotlib.use('Agg')
import MDAnalysis as mda
from MDAnalysis.analysis import align
import matplotlib.pyplot as plt
import numpy as np
import os

# --- 1. CONFIGURATION ---
# Path to your reference structure (usually the Apo state)
REFERENCE_PDB = "apo/apo.pdb" 

# Dictionary of all systems in your project
systems = {
    "16685": {"pdb": "16685/16685.pdb", "dcd": "16685/16685.dcd"},
    "25576": {"pdb": "25576/25576.pdb", "dcd": "25576/25576.dcd"},
    "77023": {"pdb": "77023/77023.pdb", "dcd": "77023/77023.dcd"},
    "s9":    {"pdb": "s9/s9.pdb",       "dcd": "s9/s9.dcd"},
    "apo":   {"pdb": "apo/apo.pdb",     "dcd": "apo/apo.dcd"} 
}

total_time_ns = 500  # Total simulation time
n_samples = 250      # Number of frames to sample for PCA

# Load reference universe for alignment
ref_u = mda.Universe(REFERENCE_PDB)

for name, files in systems.items():
    # Check if the system directory and PDB exist before processing
    if not os.path.exists(files['pdb']):
        print(f"Skipping {name}: File not found.")
        continue
    
    print(f"Processing System: {name}")
    path = os.path.dirname(files['pdb'])
    
    # Load trajectory
    u = mda.Universe(files['pdb'], files['dcd'])
    backbone = u.select_atoms("protein and backbone")
    
    # 2. GLOBAL ALIGNMENT
    # Aligning all frames to the reference to remove global rotation/translation
    align.AlignTraj(u, ref_u, select="backbone", in_memory=True).run()

    # 3. PCA CALCULATION
    # Sample frames evenly across the trajectory
    indices = np.linspace(0, len(u.trajectory) - 1, n_samples, dtype=int)
    coords = np.array([backbone.positions.copy() for i in indices for _ in [u.trajectory[i]]])
    
    # Flatten coordinates and center the data
    X = coords.reshape(len(coords), -1)
    X_centered = X - X.mean(axis=0)
    
    # Compute Covariance Matrix and Eigenvectors
    eigvals, eigvecs = np.linalg.eigh(np.cov(X_centered, rowvar=False))
    idx = np.argsort(eigvals)[::-1]  # Sort by highest eigenvalue
    eigvecs = eigvecs[:, idx]
    
    # Project data onto the first two Principal Components
    pc1_proj = X_centered @ eigvecs[:, 0]
    pc2_proj = X_centered @ eigvecs[:, 1]

    # 4. SAVE EXTREMES WITH MINIMAL NAMES
    # These will be saved as p1_min.pdb, p1_max.pdb, etc., in each folder
    extremes = {
        "p1_min": indices[np.argmin(pc1_proj)],
        "p1_max": indices[np.argmax(pc1_proj)],
        "p2_min": indices[np.argmin(pc2_proj)],
        "p2_max": indices[np.argmax(pc2_proj)]
    }

    for filename, frame_idx in extremes.items():
        u.trajectory[frame_idx]
        # Save only backbone atoms for cleaner Porcupine Plots in PyMOL
        backbone.write(f"{path}/{filename}.pdb")

    # 5. PUBLICATION QUALITY SVG PLOT
    plt.figure(figsize=(6, 5))
    scatter = plt.scatter(pc1_proj, pc2_proj, c=np.linspace(0, total_time_ns, len(pc1_proj)), cmap='plasma')
    
    cbar = plt.colorbar(scatter)
    cbar.set_label('Time (ns)', fontsize=18, fontweight='bold')
    cbar.ax.tick_params(labelsize=16)
    
    plt.xlabel("PC1", fontsize=20, fontweight='bold')
    plt.ylabel("PC2", fontsize=20, fontweight='bold')
    plt.title(f"PCA Projection: {name}", fontsize=22, fontweight='bold')
    
    ax = plt.gca()
    ax.tick_params(axis='both', labelsize=18)
    
    # Save as SVG for high-resolution vector output
    plt.savefig(f"{path}/{name}_PCA_Plot.svg", format='svg')
    plt.close()

print("All systems processed successfully.")