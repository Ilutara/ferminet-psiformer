import sys, os, tempfile, shutil
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap

from absl import logging
from ferminet.utils import system
from ferminet import base_config
from ferminet import train

# ── Logging ───────────────────────────────────────────────────────────────────
logging.get_absl_handler().python_handler.stream = sys.stdout
logging.set_verbosity(logging.INFO)

# ── Config ────────────────────────────────────────────────────────────────────
cfg = base_config.default()
cfg.system.electrons = (4, 2)
cfg.system.molecule  = [system.Atom('C', (0, 0, 0))]

cfg.batch_size = 1024
cfg.pretrain.iterations = 200    #default 1000
cfg.optim.iterations = 500     #default 1000000

# Disable checkpoint writes to disk
cfg.log.save_checkpoints  = False
cfg.log.save_frequency    = 999999

#intercept checkpoint writes to capture params in memory 
_captured = {}   # will hold 'params', 'network'

try:
    from ferminet import checkpoint as _ckpt_mod

    _orig_save = _ckpt_mod.save

    def _hooked_save(ckpt_dir, t, data, params, opt_state=None, mcmc_width=None, **kw):
        """Shadow checkpoint.save: stash params in memory, skip disk write."""
        _captured['params'] = params
        _captured['t'] = t

    _ckpt_mod.save = _hooked_save
    print("checkpoint.save hook installed.")
except Exception as e:
    print(f"Could not hook checkpoint.save ({e}). Will use walker fallback.")

#also intercept make_fermi_net to capture the network callable
try:
    from ferminet import networks as _net_mod

    _orig_make = _net_mod.make_fermi_net

    def _hooked_make(*args, **kwargs):
        result = _orig_make(*args, **kwargs)
        #result is (init_fn, signed_network, network, ...) depending on version
        _captured['make_result'] = result
        return result

    _net_mod.make_fermi_net = _hooked_make
    print("networks.make_fermi_net hook installed.")
except Exception as e:
    print(f"Could not hook make_fermi_net ({e}).")

#train
print("\n" + "="*60)
print("  Training FermiNet on C (no checkpoints)")
print("="*60 + "\n")

train.train(cfg) #---!

#restore hooks
try:
    _ckpt_mod.save = _orig_save
except Exception:
    pass

try:
    _net_mod.make_fermi_net = _orig_make
except Exception:
    pass

#read training stats
logs_dir = Path("logs")
latest_run = max(
    (d for d in logs_dir.iterdir() if d.is_dir() and d.name.startswith("ferminet_")),
    key=lambda d: d.stat().st_mtime,
)
csv_path = latest_run / "train_stats.csv"
df = pd.read_csv(csv_path)

final_energy = df['energy'].iloc[-1]
final_mean = df['ewmean'].iloc[-1]
final_variance = df['ewvar'].iloc[-1]

print(f"\nFinal Ground-State Energy : {final_energy:.5f} Ha")
print(f"Final EWMA Energy         : {final_mean:.5f} Ha")
print(f"Final EWMA Variance       : {final_variance:.8f}")
print(f"Exact C energy            : -37.84446 Ha\n")

#reconstruct wavefunction for plotting
def _eval_psi_sq_1d(signed_network, params, atoms_j, charges_j,
                    z_range=(-4, 4), n=300):
    """1-D scan: electron 1 along bond axis, electron 2 at midpoint."""
    import jax
    import jax.numpy as jnp
    from ferminet.networks import FermiNetData

    zs = np.linspace(*z_range, n)
    e2 = jnp.array([0.0, 0.0, 0.0])
    log_sq = []
    for z in zs:
        e1  = jnp.array([0.0, 0.0, float(z)])
        pos = jnp.concatenate([e1, e2])[None, :]
        data = FermiNetData(positions=pos, atoms=atoms_j,
                            charges=charges_j, spins=None)
        _, log_psi = signed_network(params, data)
        log_sq.append(float(2 * log_psi[0]))
    log_sq = np.array(log_sq)
    log_sq -= log_sq.max()
    return zs, np.exp(log_sq)


def _eval_psi_sq_2d(signed_network, params, atoms_j, charges_j,
                    xy_range=(-3, 3), z_range=(-4, 4), n=60):
    """2-D heat map: electron 1 in xz plane, electron 2 at midpoint."""
    import jax.numpy as jnp
    from ferminet.networks import FermiNetData

    xs = np.linspace(*xy_range, n)
    zs = np.linspace(*z_range, n)
    XX, ZZ = np.meshgrid(xs, zs)
    e2 = jnp.array([0.0, 0.0, 0.0])
    log_sq = np.zeros((n, n))
    for i, z in enumerate(zs):
        for j, x in enumerate(xs):
            e1  = jnp.array([float(x), 0.0, float(z)])
            pos = jnp.concatenate([e1, e2])[None, :]
            data = FermiNetData(positions=pos, atoms=atoms_j,
                                charges=charges_j, spins=None)
            _, log_psi = signed_network(params, data)
            log_sq[i, j] = float(2 * log_psi[0])
    log_sq -= log_sq.max()
    return XX, ZZ, np.exp(log_sq)

def _sto_density_2d(xy_range=(-4,4), z_range=(-4,4), n=80):
    """
    Full carbon electron density: sum over all 6 electrons.
    Clementi-Raimondi optimized zeta values.
    """
    xs = np.linspace(*xy_range, n)
    zs = np.linspace(*z_range, n)
    XX, ZZ = np.meshgrid(xs, zs)
    r = np.sqrt(XX**2 + ZZ**2) + 1e-10
    cos_theta = ZZ / r  # angle from z-axis

    # ── Orbital definitions (n, zeta, occupancy) ──────────────────────
    # 1s: 2 electrons, tightly bound
    zeta_1s = 5.6727
    psi_1s  = np.exp(-zeta_1s * r)                          # ~ R_1s
    rho_1s  = 2 * psi_1s**2                                 # 2 electrons

    # 2s: 2 electrons, radial node
    zeta_2s = 1.6083
    psi_2s  = (1 - zeta_2s * r / 2) * np.exp(-zeta_2s * r) # ~ R_2s (approx node)
    rho_2s  = 2 * psi_2s**2                                 # 2 electrons

    # 2pz: 1 electron, lobes along z
    zeta_2p = 1.5679
    psi_2pz = r * np.exp(-zeta_2p * r) * cos_theta          # ~ R_2p * Y_1,0
    rho_2pz = 1 * psi_2pz**2                                # 1 electron

    # 2px: 1 electron, lobes along x
    sin_theta = np.sqrt(np.clip(1 - cos_theta**2, 0, None))
    psi_2px = r * np.exp(-zeta_2p * r) * sin_theta          # ~ R_2p * Y_1,±1
    rho_2px = 1 * psi_2px**2                                # 1 electron

    # ── Total density ──────────────────────────────────────────────────
    rho_total = rho_1s + rho_2s + rho_2pz + rho_2px
    return XX, ZZ, rho_total / rho_total.max()


def _sto_density_1d(z_range=(-4,4), n=300):
    """1D slice along z-axis through full carbon density."""
    z  = np.linspace(*z_range, n)
    r  = np.abs(z) + 1e-10

    zeta_1s = 5.6727
    zeta_2s = 1.6083
    zeta_2p = 1.5679

    rho_1s  = 2 * np.exp(-2 * zeta_1s * r)
    rho_2s  = 2 * ((1 - zeta_2s * r / 2) * np.exp(-zeta_2s * r))**2
    rho_2pz = 1 * (r * np.exp(-zeta_2p * r))**2  # cos²θ=1 on z-axis
    rho_2px = 0                                    # sin²θ=0 on z-axis

    rho_total = rho_1s + rho_2s + rho_2pz + rho_2px
    return z, rho_total / rho_total.max()

# Try FermiNet evaluation
source_label = None
z_1d = rho_1d = XX = ZZ = rho_2d = None

if 'params' in _captured and 'make_result' in _captured:
    try:
        import jax.numpy as jnp
        from ferminet.utils import system as sys_utils

        make_result     = _captured['make_result']
        # make_fermi_net returns (init_fn, signed_network, network, feature_layer)
        # or (init_fn, signed_network, network) depending on version
        signed_network  = make_result[1]
        params          = _captured['params']

        atoms_j   = jnp.array([list(a.coords) for a in cfg.system.molecule])
        charges_j = jnp.array([sys_utils.ATOMIC_SYMBOL_TO_CHARGE[a.symbol]
                                for a in cfg.system.molecule])

        print("Evaluating ψ on grid (FermiNet)…")
        z_1d, rho_1d = _eval_psi_sq_1d(signed_network, params, atoms_j, charges_j)
        print("  1-D slice done.")
        XX, ZZ, rho_2d = _eval_psi_sq_2d(signed_network, params, atoms_j, charges_j)
        print("  2-D map done.")
        source_label = f"{cfg.network.network_type.capitalize()} wavefunction"
    except Exception as e:
        print(f"  FermiNet grid eval failed: {e}")
        source_label = None

# Fallback: KDE over MCMC walkers from train_stats.csv (if walker cols exist)
if source_label is None:
    walker_cols = [c for c in df.columns if 'walker' in c.lower() or 'pos' in c.lower()]
    if walker_cols:
        try:
            from scipy.stats import gaussian_kde
            walkers_z = df[walker_cols].values.flatten()
            walkers_z = walkers_z[np.isfinite(walkers_z)]
            kde       = gaussian_kde(walkers_z)
            z_1d      = np.linspace(-4, 4, 300)
            rho_1d    = kde(z_1d);  rho_1d /= rho_1d.max()
            source_label = "MCMC walker KDE"
            print("Using MCMC walker KDE for density.")
        except Exception:
            pass

# Final fallback: STO-3G analytical density
if source_label is None:
    print("Using STO-3G analytical density as fallback.")
    z_1d, rho_1d = _sto_density_1d()
    source_label  = "STO-3G 1σg analytical"

if XX is None:
    XX, ZZ, rho_2d = _sto_density_2d()

# ── Plot ───────────────────────────────────────────────────────────────────────
DARK    = '#0d1117'
BGPANE  = '#161b22'
PURPLE  = '#9966FF'
CYAN    = '#00e5ff'
GREEN   = '#3fb950'
RED     = '#ff4d4d'
YELLOW  = '#ffd700'
TEXT    = '#e6edf3'
DIMTEXT = '#8b949e'

fig = plt.figure(figsize=(15, 11), facecolor=DARK)
gs  = gridspec.GridSpec(2, 2, figure=fig,
                         left=0.08, right=0.96,
                         top=0.91,  bottom=0.08,
                         hspace=0.40, wspace=0.32)

ax_kw = dict(color=TEXT, fontsize=11, fontweight='bold', pad=10)

# ── Subplot 1: Energy convergence (full-width) ────────────────────────────────
ax1 = fig.add_subplot(gs[0, :])
ax1.set_facecolor(BGPANE)

ax1.plot(df['step'], df['energy'], color=PURPLE, lw=0.9, alpha=0.55,
         label='Per-step energy', zorder=2)
ax1.plot(df['step'], df['ewmean'], color=CYAN, lw=2.2, label='EWMA energy', zorder=3)
ax1.fill_between(df['step'],
                 df['ewmean'] - np.sqrt(df['ewvar'].clip(0)),
                 df['ewmean'] + np.sqrt(df['ewvar'].clip(0)),
                 color=CYAN, alpha=0.10, zorder=1)
ax1.axhline(-37.84446, color=RED, ls='--', lw=1.5,
            label='Exact: −37.84446 Ha', zorder=4)

ax1.set_xlabel('Training step', color=TEXT, fontsize=10)
ax1.set_ylabel('Energy (Hartrees)', color=TEXT, fontsize=10)
ax1.set_title(f'{cfg.network.network_type.capitalize()} C  Energy Convergence', **ax_kw)
ax1.tick_params(colors=TEXT)
for sp in ax1.spines.values(): sp.set_edgecolor('#30363d')
ax1.grid(True, alpha=0.13, color='white')
ax1.legend(fontsize=9, facecolor='#21262d', labelcolor=TEXT,
           edgecolor='#30363d', framealpha=0.9)

# Annotation: final EWMA
ax1.annotate(f'EWMA: {final_mean:.5f} Ha',
             xy=(df['step'].iloc[-1], final_mean),
             xytext=(-95, 20), textcoords='offset points',
             color=CYAN, fontsize=8.5,
             arrowprops=dict(arrowstyle='->', color=CYAN, lw=1.2))

# ── Subplot 2: 1-D electron density ───────────────────────────────────────────
ax2 = fig.add_subplot(gs[1, 0])
ax2.set_facecolor(BGPANE)

ax2.plot(z_1d, rho_1d, color=PURPLE, lw=2.4, zorder=3)
ax2.fill_between(z_1d, rho_1d, alpha=0.20, color=PURPLE, zorder=2)

ax2.axvline(0, color=YELLOW, ls=':', lw=1.3, alpha=0.8)
ax2.text(0, 0.97, 'C', color=YELLOW, fontsize=9,
         ha='center', va='top', transform=ax2.get_xaxis_transform())

ax2.set_xlabel('z  (Bohr, bond axis)', color=TEXT, fontsize=10)
ax2.set_ylabel('ψ  (normalised)', color=TEXT, fontsize=10)
ax2.set_title(f'1-D Density  [{source_label}]\n'
              f'e⁻₁ along z-axis · e⁻₂ fixed at nucleus', **ax_kw)
ax2.tick_params(colors=TEXT)
for sp in ax2.spines.values(): sp.set_edgecolor('#30363d')
ax2.set_ylim(-0.02, 1.08)
ax2.grid(True, alpha=0.12, color='white')

# Small table of energy stats
table_text = (f'E  = {final_energy:.5f} Ha\n'
              f'⟨E⟩ = {final_mean:.5f} Ha\n'
              f'Exact: -37.84446 Ha')
ax2.text(0.02, 0.97, table_text, transform=ax2.transAxes,
         color=GREEN, fontsize=8.0, va='top', ha='left',
         bbox=dict(boxstyle='round,pad=0.4', facecolor='#21262d',
                   edgecolor='#30363d', alpha=0.9))

# ── Subplot 3: 2-D heat map ────────────────────────────────────────────────────
ax3 = fig.add_subplot(gs[1, 1])
ax3.set_facecolor(BGPANE)

# Custom magma-ish colourmap with dark background
cmap_colours = ['#0d1117', '#3a1060', '#7b2d8b', '#c23b6e', '#f4845f', '#ffd700']
cmap_custom  = LinearSegmentedColormap.from_list('ferminet', cmap_colours, N=256)

img  = ax3.pcolormesh(ZZ, XX, rho_2d, cmap=cmap_custom,
                      shading='gouraud', vmin=0, vmax=1)
cbar = fig.colorbar(img, ax=ax3, fraction=0.046, pad=0.04)
cbar.ax.tick_params(colors=TEXT, labelsize=8)
cbar.outline.set_edgecolor('#30363d')
cbar.set_label('ψ  (normalised)', color=TEXT, fontsize=9)

ax3.plot(0, 0, 'o', color=YELLOW, ms=7,
         markeredgecolor='white', mew=0.8, zorder=5)
ax3.text(0, 0.5, 'C nucleus', color=DIMTEXT, fontsize=7.5,
         ha='center', transform=ax3.get_xaxis_transform(), alpha=0.7)

ax3.set_xlabel('z  (Bohr, bond axis)', color=TEXT, fontsize=10)
ax3.set_ylabel('x  (Bohr)', color=TEXT, fontsize=10)
ax3.set_title(f'2-D Density  [{source_label}]\n'
              f'xz plane · e⁻₁ scanned · e⁻₂ at nucleus', **ax_kw)
ax3.tick_params(colors=TEXT)
for sp in ax3.spines.values(): sp.set_edgecolor('#30363d')

# ── Super-title ────────────────────────────────────────────────────────────────
fig.suptitle(
    f'FermiNet · C Ground State  '
    f'(pretrain {cfg.pretrain.iterations} + optim {cfg.optim.iterations} steps)',
    color=TEXT, fontsize=13.5, fontweight='bold', y=0.975)

out_path = 'c_example_wavefunction.png'
plt.savefig(out_path, dpi=180, bbox_inches='tight', facecolor=DARK)
plt.close()
print(f"\n✓ Saved → {out_path}")
print(f"✓ Training log → {csv_path}")
