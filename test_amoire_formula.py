import numpy as np
import matplotlib.pyplot as plt

# =====================================================================
# CONFIGURATION BENCH
# =====================================================================
#SYSTEM = 'H2'      # Toggle between 'H2' or 'C'
SYSTEM = 'C'      # Toggle between 'H2' or 'C'
theta = 0.5        # Twist angle in radians
c = 1.5            # Scaling constant

# Define spatial coordinate grid along the z-axis
z_grid = np.linspace(-6.0, 6.0, 600)
# =====================================================================

# 1. Setup system parameters and calculate alpha (interatomic distance)
if SYSTEM == 'H2':
    # Two Hydrogen nuclei positioned symmetrically around the origin
    atom_positions = np.array([-0.7, 0.7]) 
    charges = np.array([1.0, 1.0])
    
    # alpha is the physical distance between the two nuclei
    alpha = np.abs(atom_positions[0] - atom_positions[1]) # 1.4 Bohr
    title_label = fr"$H_2$ Potential Landscape ($\alpha$ = {alpha:.1f} Bohr)"
    
elif SYSTEM == 'C':
    # Single Carbon atom sitting exactly at the origin r=0
    atom_positions = np.array([0.0])
    charges = np.array([6.0])
    
    # Single atom fallback for baseline scaling
    alpha = 2.0 
    title_label = fr"Carbon Atom Potential Landscape ($\alpha$ baseline = {alpha:.1f} Bohr)"

# 2. Calculate the moiré scale
a_moire = alpha / theta 

# 3. Compute the Curves
# V_wall = c * (r / a_moire)^3
v_wall = c * (np.abs(z_grid) / a_moire)**3

# Coulomb potential (with epsilon smoothing to handle nuclear points nicely)
v_coulomb = np.zeros_like(z_grid)
for idx, z in enumerate(z_grid):
    v_coulomb[idx] = -np.sum(charges / np.sqrt((z - atom_positions)**2 + 0.05))

# Total physical potential landscape
v_total = v_coulomb + v_wall

# 4. Generate the Dark-Style Plot matching your drawing
plt.figure(figsize=(9, 6), facecolor='black')
ax = plt.gca()
ax.set_facecolor('black')

# Plot White Line (Total landscape) and Red Line (Soft Wall)
plt.plot(z_grid, v_total, color='white', linewidth=2.5, label='Total Potential ($V_{coulomb} + V_{wall}$)')
plt.plot(z_grid, v_wall, color='#FF4500', linestyle='--', linewidth=2.5, label=r'$V_{wall} = c(r/a_{moire})^3$')

# Draw vertical boundaries highlighting where r = a_moire
plt.axvline(x=-a_moire, color='white', linestyle=':', alpha=0.4)
plt.axvline(x=a_moire, color='white', linestyle=':', alpha=0.4)
plt.text(a_moire + 0.1, V_0 := np.max(v_wall)*0.5, '$a_{moire}$ boundary', color='white', alpha=0.7)

# Highlight origin (r = 0)
plt.axvline(x=0, color='#FF4500', linestyle=':', alpha=0.3)
plt.text(0.1, np.min(v_total) * 0.9, 'r = 0\norigin', color='#FF4500', fontsize=11)

# Style formatting
plt.title(fr"{title_label} | $\theta$ = {theta} rad | $a_{{moire}}$ = {a_moire:.2f} Bohr", color='white', fontsize=12)
plt.xlabel('Spatial position $z$ (Bohr)', color='white')
plt.ylabel('Potential Energy', color='white')
plt.tick_params(colors='white')
plt.grid(True, color='gray', alpha=0.15, linestyle='--')
plt.legend(facecolor='black', edgecolor='white', labelcolor='white', loc='upper center')

# Dynamic scaling to keep things proportional
plt.ylim(np.min(v_total) - 2, np.max(v_wall) + 2)

# Save image
filename = f'moire_test_{SYSTEM.lower()}.png'
plt.savefig(filename, dpi=300, facecolor='black')
print(f"Plot successfully saved as '{filename}'!")
