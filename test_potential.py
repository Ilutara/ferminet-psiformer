import numpy as np
import matplotlib.pyplot as plt

# 1. Define the spatial grid across the origin (r=0)
z_grid = np.linspace(-6.0, 6.0, 500)

# 2. Define static positions of the nuclei (White Curve minimums)
# Let's place two H nuclei at z = -1.0 and z = 1.0
atom_z = np.array([-1.0, 1.0])
charge = 1.0

# 3. Soft Wall Parameters (Red Curve)
R_c = 4.0      # Wall boundary radius
sigma = 0.15   # Sharpness
V_0 = 5.0      # Height scale for visualization

# 4. Calculate the potentials across space
v_coulomb = np.zeros_like(z_grid)
v_wall = np.zeros_like(z_grid)

for i, z in enumerate(z_grid):
    # Electron-Nuclear attractive potential (smooth epsilon to avoid dividing by 0 right at the nucleus)
    v_coulomb[i] = -np.sum(charge / np.sqrt((z - atom_z)**2 + 0.05))
    
    # Absolute distance from origin (r = 0)
    r = np.abs(z)
    v_wall[i] = V_0 / (1.0 + np.exp(-(r - R_c) / sigma))

# Combine to get total potential landscape
v_total = v_coulomb + v_wall

# 5. Generate the Plot to match your sketch
plt.figure(figsize=(9, 6), facecolor='black')
ax = plt.gca()
ax.set_facecolor('black')

# Plot White Line (Coulomb Landscape)
plt.plot(z_grid, v_total, color='white', linewidth=2.5, label='Total Molecular Potential ($V_{coulomb} + V_{wall}$)')

# Plot Red Line (Soft Wall Barrier)
plt.plot(z_grid, v_wall, color='#FF4500', linestyle='--', linewidth=2.5, label='Soft Wall ($V_{wall}$)')

# Draw vertical dashed boundary lines at r = Rc
plt.axvline(x=-R_c, color='gray', linestyle=':', alpha=0.5)
plt.axvline(x=R_c, color='gray', linestyle=':', alpha=0.5)

# Label the origin
plt.axvline(x=0, color='red', linestyle=':', alpha=0.3)
plt.text(0.1, np.min(v_total), 'r = 0\norigin', color='#FF4500', fontsize=12)

# Formatting to match dark style sketch
plt.xlabel('Spatial Position $z$ (Bohr)', color='white')
plt.ylabel('Potential Energy', color='white')
plt.title('Potential Landscape with Confining Soft Wall', color='white', fontsize=14)
plt.tick_params(colors='white')
plt.grid(True, color='gray', alpha=0.2, linestyle='--')
plt.legend(facecolor='black', edgecolor='white', labelcolor='white')

# Set clean limits
plt.ylim(np.min(v_total) - 0.5, V_0 + 1.0)

plt.savefig('molecular_potential_landscape.png', dpi=300, facecolor='black')
print("Landscape plot successfully generated as 'molecular_potential_landscape.png'!")
