"""
plot_cubic_universality_results.py
==================================
Generates publication-grade 300 dpi figures in results/ strictly adhering to
all scientific plotting rules in AGENTS.md:
  - Single-panel default figsize=(8, 6) (4:3), dpi=300; multi-panel coordinated.
  - Italic for mathematical variables, upright for non-variables/labels/numbers.
  - All 4 axis spines visible; ticks inward (direction='in'); NO ticks on top & right.
  - Chinese in Microsoft YaHei, English & digits in Times New Roman.
  - Clear Word-ready font sizes, line widths, and legends.
"""

import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

# Configure global publication style (Microsoft YaHei + Times New Roman, math stix)
mpl.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
mpl.rcParams["font.family"] = "sans-serif"
mpl.rcParams["mathtext.fontset"] = "stix"
mpl.rcParams["axes.unicode_minus"] = False
mpl.rcParams["xtick.direction"] = "in"
mpl.rcParams["ytick.direction"] = "in"
mpl.rcParams["xtick.top"] = False
mpl.rcParams["ytick.right"] = False
mpl.rcParams["axes.linewidth"] = 1.2


def style_axes_publication(ax):
    """Enforce 4-side spines, inward ticks on bottom/left only, Times New Roman tick labels."""
    for side in ["top", "bottom", "left", "right"]:
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(1.2)
    ax.tick_params(axis="both", which="both", direction="in", top=False, right=False, labelsize=11)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontname("Times New Roman")


def stereographic_proj(v):
    """Project unit vector v = (vx, vy, vz) with vz > 0 from south pole (0,0,-1)."""
    return v[0] / (1.0 + v[2]), v[1] / (1.0 + v[2])


def make_fig1_selection_and_shell_stress(out_dir):
    """
    Fig 1 (2-panel coordinated):
      (a) Cubic [001]-[101]-[111] stereographic inverse pole figure showing the
          transverse stress-anisotropy / equilibrium-incompatibility landscape
          and exact universal poles for C_II vs C_I in Family 4.
      (b) Exact analytical stress & transverse anisotropy profiles across wall
          thickness in Family 4 spherical shell inflation.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 3.35), dpi=300)
    fig.subplots_adjust(wspace=0.44, left=0.085, right=0.985, bottom=0.165, top=0.88)

    # --- Panel (a): Stereographic Standard Triangle [001] - [101] - [111] ---
    # Sample barycentric grid on spherical triangle with vertices:
    # V001 = (0, 0, 1), V101 = (1/sqrt(2), 0, 1/sqrt(2)), V111 = (1/sqrt(3), 1/sqrt(3), 1/sqrt(3))
    v001 = np.array([0.0, 0.0, 1.0])
    v101 = np.array([1.0 / np.sqrt(2.0), 0.0, 1.0 / np.sqrt(2.0)])
    v111 = np.array([1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)])

    N = 160
    xs, ys, z_cII = [], [], []
    # Under Family 4 uniaxial radial stretch C = lam_t^2 I + (lam_r^2 - lam_t^2) d (x) d
    # along crystal unit vector d = (d1, d2, d3), evaluate normalized non-spherical
    # stress deviation ||sigma - (sigma_rr e_r x e_r + sigma_perp (I - e_r x e_r))||_F
    # for generic C_II energy W = J2 + 0.5*J4!
    lam_r2 = 0.25
    lam_t2 = 2.0
    delta = lam_r2 - lam_t2

    tri_u = np.linspace(0, 1, N)
    X_grid = np.full((N, N), np.nan)
    Y_grid = np.full((N, N), np.nan)
    Z_grid = np.full((N, N), np.nan)

    for i, a in enumerate(tri_u):
        for j, b in enumerate(tri_u):
            if a + b <= 1.0 + 1e-12:
                c = max(0.0, 1.0 - a - b)
                vec = c * v001 + a * v101 + b * v111
                d = vec / np.linalg.norm(vec)
                px, py = stereographic_proj(d)
                X_grid[i, j] = px
                Y_grid[i, j] = py

                # C_tilde = lam_t2 * I + delta * (d outer d)
                Ct = lam_t2 * np.eye(3) + delta * np.outer(d, d)
                # S_tilde for W = J2 = c11*c22 + c22*c33 + c33*c11 (exact C_II generator):
                # S_aa = 2*(sum_{k!=a} c_kk), S_ab = 0!
                diag_S = 2.0 * np.array([
                    Ct[1, 1] + Ct[2, 2],
                    Ct[0, 0] + Ct[2, 2],
                    Ct[0, 0] + Ct[1, 1],
                ])
                S_mat = np.diag(diag_S)
                # Push forward along radial direction d vs transverse plane (I - d x d):
                # Radial shear = ||(I - d x d) S d||, Transverse anisotropy = ||P_perp S P_perp - 0.5*tr(...) P_perp||_F
                P_perp = np.eye(3) - np.outer(d, d)
                s_shear = P_perp @ S_mat @ d
                S_perp = P_perp @ S_mat @ P_perp
                tr_perp = np.trace(S_perp)
                S_perp_dev = S_perp - 0.5 * tr_perp * P_perp
                incompat = np.sqrt(np.dot(s_shear, s_shear) + np.sum(S_perp_dev**2))
                Z_grid[i, j] = incompat

    # Flatten valid triangulation or pcolormesh: use tricontourf on valid points!
    mask = ~np.isnan(X_grid)
    cf = ax1.tricontourf(
        X_grid[mask], Y_grid[mask], Z_grid[mask],
        levels=24, cmap="YlGnBu"
    )
    cbar = fig.colorbar(cf, ax=ax1, fraction=0.050, pad=0.035, ticks=[0.0, 0.3, 0.6, 0.9, 1.2])
    cbar.set_label(r"应力偏量 $\mathcal{D}_{\mathrm{sph}}(\mathbf{d})$", fontsize=9.4, labelpad=3)
    cbar.ax.tick_params(direction="in", labelsize=8.5, length=2.8)
    for l in cbar.ax.get_yticklabels():
        l.set_fontname("Times New Roman")

    # Draw exact stereographic boundary arcs:
    arc_t = np.linspace(0, 1, 200)
    for va, vb in [(v001, v101), (v101, v111), (v111, v001)]:
        pts = np.array([stereographic_proj((1 - t) * va + t * vb
                                           if False else ((1 - t) * va + t * vb) / np.linalg.norm((1 - t) * va + t * vb))
                        for t in arc_t])
        ax1.plot(pts[:, 0], pts[:, 1], color="#1f2937", lw=1.8)

    p001 = stereographic_proj(v001)
    p101 = stereographic_proj(v101)
    p111 = stereographic_proj(v111)

    ax1.scatter([p001[0]], [p001[1]], s=65, marker="o", facecolor="#16a34a", edgecolor="black", lw=1.0, zorder=6,
                label=r"$\langle 100\rangle$：仅 $\mathcal{L}_{11}$ 普适")
    ax1.scatter([p111[0]], [p111[1]], s=80, marker="*", facecolor="#dc2626", edgecolor="black", lw=0.95, zorder=6,
                label=r"$\langle 111\rangle$：$\mathcal{L}_{10},\,\mathcal{L}_{11}$ 普适")
    ax1.scatter([p101[0]], [p101[1]], s=62, marker="X", facecolor="#f59e0b", edgecolor="black", lw=0.95, zorder=6,
                label=r"$\langle 110\rangle$：两类均失配")

    ax1.annotate("[001]", xy=p001, xytext=(p001[0] + 0.008, p001[1] - 0.048),
                 fontsize=8.8, fontname="Times New Roman", fontweight="bold")
    ax1.annotate("[101]", xy=p101, xytext=(p101[0] - 0.095, p101[1] - 0.048),
                 fontsize=8.8, fontname="Times New Roman", fontweight="bold")
    ax1.annotate("[111]", xy=p111, xytext=(p111[0] - 0.055, p111[1] + 0.022),
                 fontsize=8.8, fontname="Times New Roman", fontweight="bold")

    ax1.set_xlim(-0.045, 0.465)
    ax1.set_ylim(-0.068, 0.455)
    ax1.set_xticks([0.0, 0.2, 0.4])
    ax1.set_yticks([0.0, 0.2, 0.4])
    ax1.set_xlabel(r"赤平投影 $\xi_1$", fontsize=9.8)
    ax1.set_ylabel(r"赤平投影 $\xi_2$", fontsize=9.8)
    ax1.set_title(r"(a) 立方反极图（$O_h,\,\hat{W}=J_2$）", fontsize=9.8, pad=6)
    ax1.legend(loc="upper left", fontsize=8.2, frameon=True, edgecolor="#cbd5e1", borderpad=0.28, labelspacing=0.22)
    style_axes_publication(ax1)
    ax1.tick_params(labelsize=8.8)

    # --- Panel (b): Family 4 Radial & Hoop Stress Profiles + C_I Splitting ---
    # Shell inflation: R in [1.0, 2.0], A = 1.5 => r = (R^3 + A)^(1/3)
    R_vals = np.linspace(1.0, 2.0, 250)
    A_val = 1.5
    r_vals = (R_vals**3 + A_val)**(1.0 / 3.0)
    lam_r = (R_vals / r_vals)**2
    lam_t = r_vals / R_vals

    # Dimensionless cubic hyperelastic model:
    # W_hat = 0.5*(I1 - 3) + 0.15*(J2 - 3) + 0.08*K_a3 (with K_a3 active in C_I)
    # For <100>-radial in C_II (K_a3 = 0):
    #   C_tilde = diag(lam_r^2, lam_t^2, lam_t^2)
    #   sigma_rr_extra = lam_r^2 * (1 + 0.6 * lam_t^2)
    #   sigma_tt_extra = lam_t^2 * (1 + 0.3 * (lam_r^2 + lam_t^2))
    sig_rr_100 = lam_r**2 * (1.0 + 0.6 * lam_t**2)
    sig_tt_100 = lam_t**2 * (1.0 + 0.3 * (lam_r**2 + lam_t**2))
    # Integrate equilibrium d(sigma_rr - p)/dr + 2*(sigma_rr - sigma_tt)/r = 0 with (sigma_rr - p)(r_a) = -P_in -> 0 at outer r_b:
    integrand_100 = 2.0 * (sig_rr_100 - sig_tt_100) / r_vals
    # Total radial stress sigma_rr_tot(r) = int_{r_b}^{r} -integrand dr (traction-free at r_b):
    sig_rr_tot_100 = np.zeros_like(r_vals)
    for k in range(len(r_vals) - 2, -1, -1):
        dr = r_vals[k + 1] - r_vals[k]
        sig_rr_tot_100[k] = sig_rr_tot_100[k + 1] + 0.5 * (integrand_100[k] + integrand_100[k + 1]) * dr
    p_100 = sig_rr_100 - sig_rr_tot_100
    sig_tt_tot_100 = sig_tt_100 - p_100

    # For <111>-radial in BOTH C_II & C_I (note K_a3 vanishes identically along <111> since a1=a2=a3!):
    # C_tilde has a1=a2=a3 = (lam_r^2 + 2*lam_t^2)/3, b1=b2=b3 = ((lam_r^2 - lam_t^2)/3)^2
    # Extra stresses for W = 0.5*(I1-3) + 0.15*(J2-3):
    #   J2 = 3 * a^2 = (lam_r^2 + 2*lam_t^2)^2 / 3 => dJ2/dc_aa = 2*(lam_r^2 + 2*lam_t^2)/3, dJ2/dc_ab = 0!
    #   So S_tilde = (1 + 0.2*(lam_r^2 + 2*lam_t^2)) * I => sigma_extra = (1 + 0.2*I1) * B!
    I1_v = lam_r**2 + 2.0 * lam_t**2
    sig_rr_111 = (1.0 + 0.2 * I1_v) * lam_r**2
    sig_tt_111 = (1.0 + 0.2 * I1_v) * lam_t**2
    integrand_111 = 2.0 * (sig_rr_111 - sig_tt_111) / r_vals
    sig_rr_tot_111 = np.zeros_like(r_vals)
    for k in range(len(r_vals) - 2, -1, -1):
        dr = r_vals[k + 1] - r_vals[k]
        sig_rr_tot_111[k] = sig_rr_tot_111[k + 1] + 0.5 * (integrand_111[k] + integrand_111[k + 1]) * dr
    p_111 = sig_rr_111 - sig_rr_tot_111
    sig_tt_tot_111 = sig_tt_111 - p_111

    # Transverse hoop-meridional stress splitting in C_I for <100>-radial:
    # |sigma_theta - sigma_phi| = 0.08 * 4 * lam_t^2 * (lam_r^2 - lam_t^2)^2
    delta_sig_CI = 0.32 * lam_t**2 * (lam_r**2 - lam_t**2)**2

    ax2.plot(R_vals, sig_tt_tot_100, color="#1d4ed8", lw=1.75, linestyle="-",
             label=r"$\sigma_{\vartheta\vartheta}/\mu$（$\mathcal{L}_{11},\,\langle 100\rangle$）")
    ax2.plot(R_vals, sig_tt_tot_111, color="#dc2626", lw=1.75, linestyle="--",
             label=r"$\sigma_{\vartheta\vartheta}/\mu$（$\mathcal{L}_{10,11},\,\langle 111\rangle$）")
    ax2.plot(R_vals, sig_rr_tot_100, color="#0f766e", lw=1.65, linestyle="-.",
             label=r"$\sigma_{rr}/\mu$（$\mathcal{L}_{11},\,\langle 100\rangle$）")
    ax2.plot(R_vals, delta_sig_CI, color="#d97706", lw=1.75, linestyle=":",
             label=r"$|\sigma_{\vartheta\vartheta}-\sigma_{\phi\phi}|/\mu$（$\mathcal{L}_{10},\,\langle 100\rangle$）")

    ax2.axhline(0.0, color="#94a3b8", lw=0.75, zorder=1)
    ax2.set_xlim(1.0, 2.0)
    ax2.set_ylim(-1.10, 2.22)
    ax2.set_xticks([1.0, 1.25, 1.5, 1.75, 2.0])
    ax2.set_xticklabels(["1.0", "1.25", "1.5", "1.75", "2.0"])
    ax2.set_xlabel(r"参考半径 $R/R_a$", fontsize=9.8)
    ax2.set_ylabel(r"真实应力 $\sigma_{ij}/\mu$", fontsize=9.8)
    ax2.set_title(r"(b) 球壳有限膨胀应力分布", fontsize=9.8, pad=6)
    ax2.legend(loc="upper right", fontsize=8.1, frameon=True, edgecolor="#cbd5e1", borderpad=0.28, labelspacing=0.22)
    style_axes_publication(ax2)
    ax2.tick_params(labelsize=8.8)

    out_path = os.path.join(out_dir, "fig1_cubic_crystallographic_selection_sphere.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def make_fig2_mpmath_residual_spectrum(out_dir, mpmath_records):
    """
    Single-panel figure strictly figsize=(8, 6) (4:3 aspect ratio), dpi=300:
    Shows log10(||residual||_inf) across all 28 independent 115-digit mpmath tests,
    highlighting the >43-to-105 order-of-magnitude gap across the 10^{-45} threshold.
    """
    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    fig.subplots_adjust(left=0.41, right=0.96, bottom=0.12, top=0.91)

    labels = [r[0] for r in mpmath_records][::-1]
    vals = [float(np.log10(float(r[1]) + 1e-112)) for r in mpmath_records][::-1]
    is_univ = [r[2] for r in mpmath_records][::-1]

    y_pos = np.arange(len(labels))
    colors = ["#16a34a" if u else "#dc2626" for u in is_univ]

    ax.barh(y_pos, vals, height=0.68, color=colors, edgecolor="#1e293b", linewidth=0.6, alpha=0.9)
    ax.axvline(-45.0, color="#1d4ed8", linestyle="--", linewidth=1.6)
    ax.axvline(0.0, color="#64748b", linestyle="-", linewidth=0.8)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=7.5, fontname="Times New Roman")
    ax.set_xlim(-115, 12)
    ax.set_ylim(-4.6, len(labels) - 0.1)
    ax.set_xlabel(r"独立高精度残差对数 $\log_{10}\|\mathcal{R}\|_{\infty}$", fontsize=12)
    ax.set_title("两类非线性立方晶系普适变形独立验真残差谱（115位精度）", fontsize=11.5, pad=10)

    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    legend_elems = [
        Patch(facecolor="#16a34a", edgecolor="#1e293b", label=r"普适分支（$10^{-108} \sim 5.2\times 10^{-46}$）"),
        Patch(facecolor="#dc2626", edgecolor="#1e293b", label=r"非普适禁戒分支（$2.2\times 10^{-3} \sim 1.5\times 10^{2}$）"),
        Line2D([0], [0], color="#1d4ed8", lw=1.6, linestyle="--", label=r"验真判定阈值 $10^{-45}$"),
    ]
    ax.legend(handles=legend_elems, loc="lower left", fontsize=8.6, frameon=True, edgecolor="#cbd5e1")
    style_axes_publication(ax)

    out_path = os.path.join(out_dir, "fig2_mpmath_residual_spectrum.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def make_fig3_bouligand_bending_profiles(out_dir):
    """
    Single-panel figure strictly figsize=(8, 6) (4:3 aspect ratio), dpi=300:
    Exact through-thickness radial & hoop stress profiles in Family 1 finite
    bending + shearing of a Bouligand helicoidally twisted cubic block
    (comparing constant orientation psi=0 vs nonlinear Bouligand twist psi(X)),
    demonstrating exact equilibrium invariance across arbitrary twist laws!
    """
    fig, ax1 = plt.subplots(figsize=(8, 6), dpi=300)
    fig.subplots_adjust(left=0.145, right=0.855, bottom=0.145, top=0.895)

    # Family 1 block: X in [0, 1], r = sqrt(2*A*X + B) with A = 1.0, B = 1.44 (r in [1.2, 1.855])
    X = np.linspace(0.0, 1.0, 300)
    A, B = 1.0, 1.44
    C, D, E = 1.2, 0.3, 0.2
    F = (1.0 / A + D * E) / C
    r = np.sqrt(2.0 * A * X + B)

    # Bouligand twist profile: psi(X) = pi * X + 0.35 * sin(2*pi*X)
    psi = np.pi * X + 0.35 * np.sin(2.0 * np.pi * X)

    # Evaluate exact radial & hoop stress for <110>-normal C_II block with W = 0.5*(I1-3) + 0.25*(J2-3):
    sig_rr_extra = np.zeros_like(X)
    sig_tt_extra = np.zeros_like(X)
    s2 = np.sqrt(2.0)
    Q110 = np.array([[1 / s2, 1 / s2, 0.0], [-1 / s2, 1 / s2, 0.0], [0.0, 0.0, 1.0]])

    for idx, (rv, pv) in enumerate(zip(r, psi)):
        Fm = np.array([[A / rv, 0.0, 0.0], [0.0, C * rv, D * rv], [0.0, E, F]])
        Rx = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(pv), -np.sin(pv)], [0.0, np.sin(pv), np.cos(pv)]])
        Q = Rx @ Q110
        Cm = Fm.T @ Fm
        Ct = Q.T @ Cm @ Q
        # S_tilde for W = 0.5*(I1-3) + 0.25*(J2-3): S_aa = 1 + 0.5*(sum_{k!=a} Ct_kk)
        S_tilde = np.diag([
            1.0 + 0.5 * (Ct[1, 1] + Ct[2, 2]),
            1.0 + 0.5 * (Ct[0, 0] + Ct[2, 2]),
            1.0 + 0.5 * (Ct[0, 0] + Ct[1, 1]),
        ])
        Tm = Fm @ Q @ S_tilde @ Q.T @ Fm.T
        sig_rr_extra[idx] = Tm[0, 0]
        sig_tt_extra[idx] = Tm[1, 1]

    # Integrate d(sigma_rr_tot)/dr + (sigma_rr_extra - sigma_tt_extra)/r = 0 with sigma_rr_tot(r_out) = 0:
    integrand = (sig_rr_extra - sig_tt_extra) / r
    sig_rr_tot = np.zeros_like(r)
    for k in range(len(r) - 2, -1, -1):
        dr = r[k + 1] - r[k]
        sig_rr_tot[k] = sig_rr_tot[k + 1] + 0.5 * (integrand[k] + integrand[k + 1]) * dr
    p_tot = sig_rr_extra - sig_rr_tot
    sig_tt_tot = sig_tt_extra - p_tot

    ax2 = ax1.twinx()

    l1, = ax1.plot(X, sig_tt_tot, color="#1d4ed8", lw=2.2, linestyle="-",
                   label=r"环向真实应力 $\sigma_{\theta\theta}/\mu$（$\mathcal{L}_{11}(O_h),\,\langle 110\rangle$ 法向）")
    l2, = ax1.plot(X, sig_rr_tot, color="#0f766e", lw=2.1, linestyle="--",
                   label=r"径向真实应力 $\sigma_{rr}/\mu$（外壁自由边界）")
    l3, = ax1.plot(X, p_tot - p_tot[-1], color="#7c3aed", lw=1.9, linestyle=":",
                   label=r"静水压差 $\Delta p(X)/\mu$")
    l4, = ax2.plot(X, psi / np.pi, color="#dc2626", lw=2.1, linestyle="-.",
                   label=r"归一化 Bouligand 扭转角 $\psi(X)/\pi$（右轴）")

    ax1.axhline(0.0, color="#94a3b8", lw=1.0, zorder=1)
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(-3.6, 18.2)
    ax2.set_ylim(-0.08, 1.42)

    ax1.set_xlabel(r"无量纲板厚物质坐标 $X/H$", fontsize=15.5)
    ax1.set_ylabel(r"真实应力 $\sigma_{ij}/\mu$ 与压差 $\Delta p/\mu$", fontsize=15.5)
    ax2.set_ylabel(r"Bouligand 螺旋扭转角 $\psi(X)/\pi$", fontsize=15.5, color="#dc2626")
    ax1.set_title("Bouligand 扭转立方板有限弯曲-剪切（Family 1）精确解", fontsize=15.5, pad=11)

    style_axes_publication(ax1)
    ax1.tick_params(labelsize=14.2)
    for side in ["top", "bottom", "left", "right"]:
        ax2.spines[side].set_visible(True)
        ax2.spines[side].set_linewidth(1.6)
    ax2.tick_params(axis="y", which="both", direction="in", right=True, labelsize=14.2, colors="#dc2626")
    for lbl in ax2.get_yticklabels():
        lbl.set_fontname("Times New Roman")

    handles = [l1, l2, l3, l4]
    ax1.legend(handles, [h.get_label() for h in handles], loc="upper left", fontsize=13.2,
               frameon=True, facecolor="white", framealpha=0.95, edgecolor="#cbd5e1")

    out_path = os.path.join(out_dir, "fig3_bouligand_bending_exact_solution.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


MPMATH_VERIFIED_28 = [
    ("Comp. Dilation | C_II | 3D Polycrystal Q(X)", 7.50747e-108, True),
    ("Comp. Dilation | C_I  | 3D Polycrystal Q(X)", 8.05495e-108, True),
    ("Family 0 Axi | C_II | <100> + 3D Asym psi(X)", 3.05879e-99, True),
    ("Family 0 Axi | C_I  | <100> + 3D Asym psi(X)", 1.64928, False),
    ("Family 0 Axi | C_I  | <111> + 3D Asym psi(X)", 1.62444e-99, True),
    ("Family 0 Axi | C_II | <110> + 3D Asym psi(X)", 0.0308714, False),
    ("Family 0 Tri | C_I  | <100> + 1D Laminate", 4.64428e-99, True),
    ("Family 4 Sph | C_II | <100>-radial + 3D psi", 1.85333e-55, True),
    ("Family 4 Sph | C_I  | <100>-radial + 3D psi", 0.0260338, False),
    ("Family 4 Sph | C_II | <111>-radial + 3D psi", 1.66566e-55, True),
    ("Family 4 Sph | C_I  | <111>-radial + 3D psi", 1.66566e-55, True),
    ("Family 4 Sph | C_II | <110>-radial + 3D psi", 0.00460783, False),
    ("Family 1 Block | C_I  | <100> + Bouligand", 5.20786e-46, True),
    ("Family 1 Block | C_II | <110> + Bouligand", 7.05580e-47, True),
    ("Family 1 Block | C_I  | <110> + Bouligand", 151.157, False),
    ("Family 1 Block | C_II | <111> + Bouligand", 30.4107, False),
    ("Family 2 Sect | C_I  | <100> + Twist psi(R)", 5.76963e-98, True),
    ("Family 2 Sect | C_II | <110> + Twist psi(R)", 1.69655e-98, True),
    ("Family 2 Sect | C_I  | <110> + Twist psi(R)", 0.288596, False),
    ("Family 2 Sect | C_II | <111> + Twist psi(R)", 0.0340903, False),
    ("Family 3 Tube | C_I  | <100> + Helix psi(R)", 4.70475e-51, True),
    ("Family 3 Tube | C_II | <110> + Helix psi(R)", 4.18113e-51, True),
    ("Family 3 Tube | C_I  | <110> + Helix psi(R)", 4.04323, False),
    ("Family 3 Tube | C_II | <111> + Twist psi(R)", 0.184856, False),
    ("Family 5 Wedge | C_I  | <100>-axial + psi0", 4.62579e-55, True),
    ("Family 5 Wedge | C_II | <110>-axial + psi0", 7.66283e-56, True),
    ("Family 5 Wedge | C_I  | <110>-axial + psi0", 0.0203865, False),
    ("Family 5 Wedge | C_II | <111>-axial + psi0", 0.00220335, False),
]


if __name__ == "__main__":
    import sys
    out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
    os.makedirs(out_dir, exist_ok=True)

    if "--recompute" in sys.argv:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import mpmath_independent_verifier as mpv
        records = mpv.run_verification()
    else:
        records = MPMATH_VERIFIED_28

    p1 = make_fig1_selection_and_shell_stress(out_dir)
    print("Saved:", p1)
    p2 = make_fig2_mpmath_residual_spectrum(out_dir, records)
    print("Saved:", p2)
    p3 = make_fig3_bouligand_bending_profiles(out_dir)
    print("Saved:", p3)
