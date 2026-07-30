"""
LiH in a soft-wall moire lattice — real Hartree-Fock/STO-3G calculation,
all in one file. No external quantum chemistry package required (just
numpy, scipy, matplotlib).

WHAT'S REAL: overlap/kinetic/nuclear-attraction/two-electron integrals are
computed analytically (McMurchie-Davidson scheme), SCF is solved
self-consistently, and the "lattice" potential is added as a genuine
one-electron operator via numerical grid integration. Electron-electron
repulsion is treated exactly by the SCF two-electron integrals (not
re-approximated). Validated against the textbook H2/STO-3G RHF benchmark
(-1.116714 Ha) before trusting it on LiH.

CAVEATS: STO-3G is a small/minimal basis (not quantitatively accurate —
real LiH RHF/CBS is closer to -7.98 Ha, and correlation would push it
toward -8.0 to -8.07 Ha). This is RHF, not FCI/CCSD/DMC, so electron
correlation is missing. The wall/moire parameters below are physically
reasonable choices, not fit to a specific real material.

======================= EDIT THESE VALUES TO CHANGE THE RESULT =======================
"""
d_bond   = 3.015   # Li-H bond length, Bohr  (~1.596 Angstrom, close to experiment)
c_wall   = 0.05    # soft-wall strength, Ha
a_wall   = 4.6      # soft-wall radius, Bohr
n_wall   = 6         # wall steepness exponent:  V_wall = c_wall * (r/a_wall)^n_wall
A_moire  = 0.02    # moire corrugation amplitude, Ha
a_moire  = 3.2       # moire lattice period, Bohr
grid_extent  = 9.0   # half-width of the numerical integration box, Bohr
grid_spacing = 0.18  # grid spacing, Bohr (smaller = more accurate, much slower)
# ========================================================================================

import numpy as np
from scipy.special import hyp1f1
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

# ----------------------------------------------------------------------------
# 1. Gaussian integral engine (McMurchie-Davidson)
# ----------------------------------------------------------------------------
def double_fact(n):
    if n <= 0:
        return 1.0
    res = 1.0
    while n > 0:
        res *= n; n -= 2
    return res

def boys(n, x):
    return hyp1f1(n + 0.5, n + 1.5, -x) / (2.0 * n + 1.0)

def E(i, j, t, Qx, a, b):
    p = a + b; q = a * b / p
    if t < 0 or t > (i + j):
        return 0.0
    if i == 0 and j == 0 and t == 0:
        return np.exp(-q * Qx * Qx)
    if j == 0:
        return (1/(2*p))*E(i-1,j,t-1,Qx,a,b) - (q*Qx/a)*E(i-1,j,t,Qx,a,b) + (t+1)*E(i-1,j,t+1,Qx,a,b)
    else:
        return (1/(2*p))*E(i,j-1,t-1,Qx,a,b) + (q*Qx/b)*E(i,j-1,t,Qx,a,b) + (t+1)*E(i,j-1,t+1,Qx,a,b)

def overlap(a, lmn1, A, b, lmn2, B):
    l1,m1,n1 = lmn1; l2,m2,n2 = lmn2
    S1 = E(l1,l2,0,A[0]-B[0],a,b); S2 = E(m1,m2,0,A[1]-B[1],a,b); S3 = E(n1,n2,0,A[2]-B[2],a,b)
    return S1*S2*S3*(np.pi/(a+b))**1.5

def kinetic(a, lmn1, A, b, lmn2, B):
    l1,m1,n1 = lmn1; l2,m2,n2 = lmn2
    term0 = b*(2*(l2+m2+n2)+3)*overlap(a,(l1,m1,n1),A,b,(l2,m2,n2),B)
    term1 = -2*b**2*(overlap(a,(l1,m1,n1),A,b,(l2+2,m2,n2),B)
                     + overlap(a,(l1,m1,n1),A,b,(l2,m2+2,n2),B)
                     + overlap(a,(l1,m1,n1),A,b,(l2,m2,n2+2),B))
    term2 = -0.5*(l2*(l2-1)*overlap(a,(l1,m1,n1),A,b,(l2-2,m2,n2),B)
                  + m2*(m2-1)*overlap(a,(l1,m1,n1),A,b,(l2,m2-2,n2),B)
                  + n2*(n2-1)*overlap(a,(l1,m1,n1),A,b,(l2,m2,n2-2),B))
    return term0 + term1 + term2

def R(t,u,v,n,p,PCx,PCy,PCz,RPC):
    T = p*RPC*RPC
    val = 0.0
    if t==u==v==0:
        val += (-2*p)**n * boys(n,T)
    elif t==u==0:
        if v>1: val += (v-1)*R(t,u,v-2,n+1,p,PCx,PCy,PCz,RPC)
        val += PCz*R(t,u,v-1,n+1,p,PCx,PCy,PCz,RPC)
    elif t==0:
        if u>1: val += (u-1)*R(t,u-2,v,n+1,p,PCx,PCy,PCz,RPC)
        val += PCy*R(t,u-1,v,n+1,p,PCx,PCy,PCz,RPC)
    else:
        if t>1: val += (t-1)*R(t-2,u,v,n+1,p,PCx,PCy,PCz,RPC)
        val += PCx*R(t-1,u,v,n+1,p,PCx,PCy,PCz,RPC)
    return val

def gpc(a,A,b,B):
    return (a*np.array(A)+b*np.array(B))/(a+b)

def nuclear_attraction(a, lmn1, A, b, lmn2, B, C):
    l1,m1,n1 = lmn1; l2,m2,n2 = lmn2
    p = a+b; P = gpc(a,A,b,B); RPC = np.linalg.norm(P-np.array(C))
    val = 0.0
    for t in range(l1+l2+1):
        for u in range(m1+m2+1):
            for v in range(n1+n2+1):
                val += (E(l1,l2,t,A[0]-B[0],a,b)*E(m1,m2,u,A[1]-B[1],a,b)*E(n1,n2,v,A[2]-B[2],a,b)
                        * R(t,u,v,0,p,P[0]-C[0],P[1]-C[1],P[2]-C[2],RPC))
    return 2*np.pi/p*val

def eri(a, lmn1, A, b, lmn2, B, c, lmn3, C, d, lmn4, D):
    l1,m1,n1=lmn1; l2,m2,n2=lmn2; l3,m3,n3=lmn3; l4,m4,n4=lmn4
    p=a+b; q=c+d; alpha=p*q/(p+q)
    P=gpc(a,A,b,B); Q=gpc(c,C,d,D); RPQ=np.linalg.norm(P-Q)
    val = 0.0
    for t1 in range(l1+l2+1):
     for u1 in range(m1+m2+1):
      for v1 in range(n1+n2+1):
        Ex1=E(l1,l2,t1,A[0]-B[0],a,b); Ey1=E(m1,m2,u1,A[1]-B[1],a,b); Ez1=E(n1,n2,v1,A[2]-B[2],a,b)
        for t2 in range(l3+l4+1):
         for u2 in range(m3+m4+1):
          for v2 in range(n3+n4+1):
            Ex2=E(l3,l4,t2,C[0]-D[0],c,d); Ey2=E(m3,m4,u2,C[1]-D[1],c,d); Ez2=E(n3,n4,v2,C[2]-D[2],c,d)
            phase = (-1)**(t2+u2+v2)
            val += (Ex1*Ey1*Ez1*Ex2*Ey2*Ez2*phase
                    * R(t1+t2,u1+u2,v1+v2,0,alpha,P[0]-Q[0],P[1]-Q[1],P[2]-Q[2],RPQ))
    return val*2*np.pi**2.5/(p*q*np.sqrt(p+q))

class Primitive:
    def __init__(self, alpha, coef, lmn, A):
        self.alpha=alpha; self.lmn=lmn; self.A=np.array(A,dtype=float)
        l,m,n = lmn
        self.norm = (2*alpha/np.pi)**0.75 * (4*alpha)**((l+m+n)/2.0) \
                    / np.sqrt(double_fact(2*l-1)*double_fact(2*m-1)*double_fact(2*n-1))
        self.coef = coef*self.norm

class BasisFunction:
    def __init__(self, alphas, coefs, lmn, A):
        self.lmn=lmn; self.A=np.array(A,dtype=float)
        self.prims=[Primitive(a,c,lmn,A) for a,c in zip(alphas,coefs)]
        s=0.0
        for pi in self.prims:
            for pj in self.prims:
                s += pi.coef*pj.coef*overlap(pi.alpha,self.lmn,self.A,pj.alpha,self.lmn,self.A)
        scale = 1.0/np.sqrt(s)
        for p in self.prims: p.coef *= scale

# ----------------------------------------------------------------------------
# 2. RHF SCF driver
# ----------------------------------------------------------------------------
def build_S_T_V(basis, atoms):
    n=len(basis); S=np.zeros((n,n)); T=np.zeros((n,n)); V=np.zeros((n,n))
    for i,bi in enumerate(basis):
        for j,bj in enumerate(basis):
            s=t=v=0.0
            for pi in bi.prims:
                for pj in bj.prims:
                    c = pi.coef*pj.coef
                    s += c*overlap(pi.alpha,bi.lmn,bi.A,pj.alpha,bj.lmn,bj.A)
                    t += c*kinetic(pi.alpha,bi.lmn,bi.A,pj.alpha,bj.lmn,bj.A)
                    for (Z,Ccoord) in atoms:
                        v += -Z*c*nuclear_attraction(pi.alpha,bi.lmn,bi.A,pj.alpha,bj.lmn,bj.A,Ccoord)
            S[i,j]=s; T[i,j]=t; V[i,j]=v
    return S,T,V

def build_eri(basis):
    n=len(basis); ERI=np.zeros((n,n,n,n))
    for i,bi in enumerate(basis):
        for j,bj in enumerate(basis):
            for k,bk in enumerate(basis):
                for l,bl in enumerate(basis):
                    val=0.0
                    for pi in bi.prims:
                        for pj in bj.prims:
                            for pk in bk.prims:
                                for pl in bl.prims:
                                    c = pi.coef*pj.coef*pk.coef*pl.coef
                                    val += c*eri(pi.alpha,bi.lmn,bi.A,pj.alpha,bj.lmn,bj.A,
                                                 pk.alpha,bk.lmn,bk.A,pl.alpha,bl.lmn,bl.A)
                    ERI[i,j,k,l]=val
    return ERI

def rhf_scf(S, Hcore, ERI, n_elec, atoms, max_iter=200, tol=1e-9):
    n=S.shape[0]; n_occ=n_elec//2
    sval,svec = np.linalg.eigh(S)
    X = svec@np.diag(sval**-0.5)@svec.T
    D = np.zeros((n,n)); E_old=0.0
    E_nuc = sum(Z1*Z2/np.linalg.norm(np.array(C1)-np.array(C2))
                for i,(Z1,C1) in enumerate(atoms) for j,(Z2,C2) in enumerate(atoms) if j>i)
    damp = 0.3
    for it in range(max_iter):
        J = np.einsum('ls,mnls->mn', D, ERI)
        K = np.einsum('ls,mlns->mn', D, ERI)
        F = Hcore + 2*J - K
        Fp = X.T@F@X
        eps,Cp = np.linalg.eigh(Fp)
        C = X@Cp
        Docc = C[:,:n_occ]
        D_raw = Docc@Docc.T
        D_new = D_raw if it==0 else (1-damp)*D_raw + damp*D
        E_tot = np.sum(D_new*(Hcore+F)) + E_nuc
        if abs(E_tot-E_old) < tol and it>3:
            D=D_new; break
        D=D_new; E_old=E_tot
    return E_tot, C, eps, D, E_nuc

# ----------------------------------------------------------------------------
# 3. Sanity check against the textbook H2/STO-3G benchmark
# ----------------------------------------------------------------------------
h_exp=[3.42525091,0.62391373,0.16885540]; h_coef=[0.15432897,0.53532814,0.44463454]
_A=(0,0,-0.7); _B=(0,0,0.7)
_basis=[BasisFunction(h_exp,h_coef,(0,0,0),_A), BasisFunction(h_exp,h_coef,(0,0,0),_B)]
_atoms=[(1.0,_A),(1.0,_B)]
_S,_T,_V = build_S_T_V(_basis,_atoms)
_ERI = build_eri(_basis)
_E,*_ = rhf_scf(_S,_T+_V,_ERI,2,_atoms)
print(f"[sanity check] H2/STO-3G @ 1.4 Bohr RHF energy = {_E:.6f} Ha  (reference: -1.116714 Ha)")
assert abs(_E - (-1.116714)) < 1e-4, "Integral engine failed sanity check!"

# ----------------------------------------------------------------------------
# 4. Build LiH (STO-3G) and run the real calculation
# ----------------------------------------------------------------------------
H_exp=[3.42525091,0.62391373,0.16885540]; H_coef=[0.15432897,0.53532814,0.44463454]
Li_1s_exp=[16.1195750,2.9362007,0.7946505]; Li_1s_coef=[0.15432897,0.53532814,0.44463454]
Li_2s_exp=[0.6362897,0.1478601,0.0480887];  Li_2s_coef=[-0.09996723,0.39951283,0.70011547]
Li_2p_exp=[0.6362897,0.1478601,0.0480887];  Li_2p_coef=[0.15591627,0.60768372,0.39195739]

z_Li, z_H = -d_bond/2, d_bond/2
Li_pos=(0,0,z_Li); H_pos=(0,0,z_H)

basis = [
    BasisFunction(Li_1s_exp, Li_1s_coef, (0,0,0), Li_pos),
    BasisFunction(Li_2s_exp, Li_2s_coef, (0,0,0), Li_pos),
    BasisFunction(Li_2p_exp, Li_2p_coef, (1,0,0), Li_pos),
    BasisFunction(Li_2p_exp, Li_2p_coef, (0,1,0), Li_pos),
    BasisFunction(Li_2p_exp, Li_2p_coef, (0,0,1), Li_pos),
    BasisFunction(H_exp, H_coef, (0,0,0), H_pos),
]
atoms = [(3.0, Li_pos), (1.0, H_pos)]

print("Building integrals for LiH...")
S,T,V = build_S_T_V(basis, atoms)
Hcore0 = T+V
ERI = build_eri(basis)

E0, C0, eps0, D0, E_nuc = rhf_scf(S, Hcore0, ERI, 4, atoms)
print(f"E(free LiH)        = {E0:.6f} Ha")

# ----------------------------------------------------------------------------
# 5. Soft-wall + moire external potential, added as a real one-electron operator
# ----------------------------------------------------------------------------
def eval_basis_on_grid(bf, X, Y, Z):
    l,m,n = bf.lmn; Ax,Ay,Az = bf.A
    dx,dy,dz = X-Ax, Y-Ay, Z-Az
    r2 = dx*dx+dy*dy+dz*dz
    val = np.zeros_like(X)
    for p in bf.prims:
        val += p.coef*np.exp(-p.alpha*r2)
    if l: val *= dx**l
    if m: val *= dy**m
    if n: val *= dz**n
    return val

ax_ = np.arange(-grid_extent, grid_extent+1e-9, grid_spacing)
X,Y,Z = np.meshgrid(ax_,ax_,ax_,indexing="ij")
dV = grid_spacing**3

r = np.sqrt(X**2+Y**2+Z**2)
V_wall = c_wall*(r/a_wall)**n_wall
V_moire = A_moire*((1-np.cos(2*np.pi*X/a_moire)) + (1-np.cos(2*np.pi*Y/a_moire)))
Vext_grid = V_wall + V_moire

print("Evaluating basis functions on the integration grid...")
phis = [eval_basis_on_grid(bf, X, Y, Z) for bf in basis]
n = len(basis)
Vext_mat = np.zeros((n,n))
for i in range(n):
    for j in range(i,n):
        val = np.sum(phis[i]*phis[j]*Vext_grid)*dV
        Vext_mat[i,j]=Vext_mat[j,i]=val

Hcore_lat = Hcore0 + Vext_mat
E1, C1, eps1, D1, _ = rhf_scf(S, Hcore_lat, ERI, 4, atoms)
print(f"E(LiH in lattice)  = {E1:.6f} Ha")
print(f"Confinement shift  = {E1-E0:+.6f} Ha")

# electron-count sanity check
rho = np.zeros_like(X)
for i in range(n):
    for j in range(n):
        rho += 2*D1[i,j]*phis[i]*phis[j]
rho = np.clip(rho, 0, None)
N_check = np.sum(rho)*dV
print(f"Grid-integrated electron count (should be ~4): {N_check:.4f}")

# ----------------------------------------------------------------------------
# 6. Plot the real 1-D and 2-D densities (Goldilocks Aspect Ratio)
# ----------------------------------------------------------------------------
BG,PANEL,GRID = "#0c0e16","#12141f","#2a2d3d"
PURPLE,CYAN,ORANGE,YELLOW,WHITE = "#8a6bff","#35e6e6","#ff7f3f","#f2e94e","#f2f2f5"
plt.rcParams.update({"figure.facecolor":BG,"axes.facecolor":PANEL,"axes.edgecolor":GRID,
    "axes.labelcolor":WHITE,"text.color":WHITE,"xtick.color":WHITE,"ytick.color":WHITE,
    "grid.color":GRID,"font.size":12})

rho_1d = rho.sum(axis=(0,1))*grid_spacing**2
N_check_1d = np.trapezoid(rho_1d, ax_)
iy0 = np.argmin(np.abs(ax_))
rho_2d = rho[:, iy0, :]

# Figure width adjusted to 16 for a balanced aspect ratio
fig = plt.figure(figsize=(16, 6.2))
fig.suptitle("LiH — Real Hartree-Fock/STO-3G Density in a Soft-Wall Moire Lattice",
             fontsize=16, fontweight="bold", color=WHITE, y=0.98)

gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.25, left=0.06, right=0.92, top=0.86, bottom=0.13)

# 1D Density Plot
ax1 = fig.add_subplot(gs[0])
ax1.set_title("1-D Density  [RHF/STO-3G, LiH, soft-wall lattice]", fontsize=12.5, color=WHITE, pad=10)
ax1.fill_between(ax_, 0, rho_1d, color=PURPLE, alpha=0.28)
ax1.plot(ax_, rho_1d, color=PURPLE, lw=2.4)
ax1.axvline(z_Li, color=ORANGE, ls=":", lw=1.4)
ax1.axvline(z_H, color=YELLOW, ls=":", lw=1.4)
ymax = rho_1d.max()
ax1.text(z_Li, ymax*1.08, "Li", color=ORANGE, ha="center", fontsize=12, fontweight="bold")
ax1.text(z_H, ymax*1.08, "H", color=YELLOW, ha="center", fontsize=12, fontweight="bold")
for edge in (-a_wall, a_wall):
    ax1.axvline(edge, color="#ff5f5f", ls="--", lw=1.3, alpha=0.8)
ax1.text(a_wall, -ymax*0.09, r"$a_{wall}$", color="#ff5f5f", fontsize=10, ha="left")
ax1.text(-a_wall, -ymax*0.09, r"$-a_{wall}$", color="#ff5f5f", fontsize=10, ha="right")
ax1.set_xlim(-grid_extent, grid_extent); ax1.set_ylim(-ymax*0.12, ymax*1.22)
ax1.set_xlabel("z  (Bohr, bond axis)"); ax1.set_ylabel(r"Linear density  ($e^-$/Bohr)")
ax1.grid(alpha=0.35)
info = (f"E(free LiH)      = {E0:.4f} Ha  (RHF/STO-3G, real SCF)\n"
        f"E(in lattice)    = {E1:.4f} Ha\n"
        f"Confinement shift = {E1-E0:+.4f} Ha\n"
        f"$\\int\\rho\\,dz$ = {N_check_1d:.3f}  ($e^-$, should be 4)")
ax1.text(0.02, 0.97, info, transform=ax1.transAxes, va="top", ha="left", fontsize=9.6,
         color="#8effb0", bbox=dict(boxstyle="round,pad=0.4", fc="#1a1d2b", ec="#2f3348"))

# 2D Density Plot
ax2 = fig.add_subplot(gs[1])
ax2.set_title("2-D Density  [RHF/STO-3G, LiH, soft-wall lattice]\nxz plane (y = 0 slice)", fontsize=12.5, color=WHITE, pad=6)
im = ax2.imshow(np.clip(rho_2d,1e-6,None), extent=[ax_[0],ax_[-1],ax_[0],ax_[-1]], origin="lower",
                 cmap="magma", norm=LogNorm(vmin=1e-4, vmax=rho.max()), aspect="auto")
wall_circle = plt.Circle((0,0), a_wall, fill=False, ls="--", lw=1.6, color="#ff5f5f", alpha=0.85)
ax2.add_patch(wall_circle)
theta = np.linspace(0,2*np.pi,7); hex_r = a_wall*1.35
hx,hy = hex_r*np.cos(theta+np.pi/6), hex_r*np.sin(theta+np.pi/6)
ax2.plot(hx,hy,color=CYAN,ls=":",lw=1.2,alpha=0.7)
ax2.scatter([z_Li],[0],s=140,facecolors="none",edgecolors=ORANGE,linewidths=2)
ax2.scatter([z_H],[0],s=90,facecolors="none",edgecolors=YELLOW,linewidths=2)
ax2.text(z_Li,0.5,"Li",color=ORANGE,ha="center",fontsize=11,fontweight="bold")
ax2.text(z_H,0.5,"H",color=YELLOW,ha="center",fontsize=11,fontweight="bold")
ax2.set_xlim(-grid_extent,grid_extent); ax2.set_ylim(-7,7)
ax2.set_xlabel("z  (Bohr, bond axis)"); ax2.set_ylabel("x  (Bohr)")
cbar = fig.colorbar(im, ax=ax2, pad=0.02, fraction=0.046)
cbar.set_label(r"$\rho(x,0,z)$   ($e^-$/Bohr$^3$)", color=WHITE)
cbar.ax.yaxis.set_tick_params(color=WHITE)
plt.setp(plt.getp(cbar.ax.axes,"yticklabels"), color=WHITE)

fig.savefig("lih_soft_wall_density.png", dpi=180, facecolor=BG, bbox_inches="tight")
print("Saved lih_soft_wall_density.png")
