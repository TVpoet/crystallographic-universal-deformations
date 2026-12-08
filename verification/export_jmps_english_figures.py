"""
export_jmps_english_figures.py
==============================
Exports camera-ready 300 dpi English figures designed at 1:1 physical print
scale (textwidth = 6.27 in -> figsize width = 6.3 in for multi-panel figures;
figsize = (8, 6) 4:3 scaled appropriately for single-panel Fig. 2) so that
rendered PDF font sizes match JMPS typography (~9.5-10.2 pt titles/axis labels,
~8.4-9.2 pt ticks and legends):
  - Fig. 1: fig1_cubic_selection_and_shell_en.png  (1x2, 6.3 x 3.2 in)
  - Fig. 2: fig2_bouligand_bending_en.png          (1x1, 8.0 x 6.0 in, 4:3)
  - Fig. 3: fig3_grand_taxonomy_and_resonance_en.png (2x1 stacked, 6.3 x 7.5 in)
  - Fig. 4: fig4_chiral_grade2_rectification_en.png  (1x2, 6.3 x 3.2 in)
"""

import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

mpl.rcParams["font.family"] = "serif"
mpl.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
mpl.rcParams["mathtext.fontset"] = "stix"
mpl.rcParams["axes.unicode_minus"] = False
mpl.rcParams["xtick.direction"] = "in"
mpl.rcParams["ytick.direction"] = "in"
mpl.rcParams["xtick.top"] = False
mpl.rcParams["ytick.right"] = False
mpl.rcParams["axes.linewidth"] = 1.05


def style_ax(ax, fs=8.8, lw=1.05, right_ticks=False):
    for s in ["top", "bottom", "left", "right"]:
        ax.spines[s].set_visible(True)
        ax.spines[s].set_linewidth(lw)
    ax.tick_params(axis="both", which="both", direction="in", top=False, right=right_ticks,
                   labelsize=fs, length=3.5, width=0.9)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontname("Times New Roman")


def stereographic_proj(v):
    return v[0] / (1.0 + v[2]), v[1] / (1.0 + v[2])


def export_fig1_en(fig_dir):
    """1:1 print width (6.3 in -> 1.0 textwidth): rendered fonts 8.5-10.0 pt."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 3.25), dpi=300)
    fig.subplots_adjust(wspace=0.44, left=0.085, right=0.985, bottom=0.165, top=0.88)

    v001 = np.array([0.0, 0.0, 1.0])
    v101 = np.array([1.0 / np.sqrt(2.0), 0.0, 1.0 / np.sqrt(2.0)])
    v111 = np.array([1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)])

    N = 150
    tri_u = np.linspace(0, 1, N)
    X_g = np.full((N, N), np.nan)
    Y_g = np.full((N, N), np.nan)
    Z_g = np.full((N, N), np.nan)
    lam_r2, lam_t2 = 0.25, 2.0
    delta = lam_r2 - lam_t2

    for i, a in enumerate(tri_u):
        for j, b in enumerate(tri_u):
            if a + b <= 1.0 + 1e-12:
                c = max(0.0, 1.0 - a - b)
                vec = c * v001 + a * v101 + b * v111
                d = vec / np.linalg.norm(vec)
                X_g[i, j], Y_g[i, j] = stereographic_proj(d)
                Ct = lam_t2 * np.eye(3) + delta * np.outer(d, d)
                S_mat = 2.0 * np.diag([Ct[1, 1] + Ct[2, 2], Ct[0, 0] + Ct[2, 2], Ct[0, 0] + Ct[1, 1]])
                P_perp = np.eye(3) - np.outer(d, d)
                s_sh = P_perp @ S_mat @ d
                S_p = P_perp @ S_mat @ P_perp
                S_dev = S_p - 0.5 * np.trace(S_p) * P_perp
                Z_g[i, j] = np.sqrt(np.dot(s_sh, s_sh) + np.sum(S_dev**2))

    mask = ~np.isnan(X_g)
    cf = ax1.tricontourf(X_g[mask], Y_g[mask], Z_g[mask], levels=24, cmap="YlGnBu")
    cbar = fig.colorbar(cf, ax=ax1, fraction=0.050, pad=0.035, ticks=[0.0, 0.3, 0.6, 0.9, 1.2])
    cbar.set_label(r"Deviator $\mathcal{D}_{\mathrm{sph}}(\mathbf{d})$", fontsize=9.4, labelpad=3)
    cbar.ax.tick_params(direction="in", labelsize=8.5, length=2.8)
    for lbl in cbar.ax.get_yticklabels():
        lbl.set_fontname("Times New Roman")

    arc_t = np.linspace(0, 1, 200)
    for va, vb in [(v001, v101), (v101, v111), (v111, v001)]:
        pts = np.array([
            stereographic_proj(((1 - t) * va + t * vb) / np.linalg.norm((1 - t) * va + t * vb))
            for t in arc_t
        ])
        ax1.plot(pts[:, 0], pts[:, 1], color="#1f2937", lw=1.4)

    p001, p101, p111 = stereographic_proj(v001), stereographic_proj(v101), stereographic_proj(v111)
    ax1.scatter([p001[0]], [p001[1]], s=65, marker="o", facecolor="#16a34a", edgecolor="black", lw=1.0, zorder=6,
                label=r"$\langle 100\rangle$: $\mathcal{L}_{11}$ only")
    ax1.scatter([p111[0]], [p111[1]], s=80, marker="*", facecolor="#dc2626", edgecolor="black", lw=0.95, zorder=6,
                label=r"$\langle 111\rangle$: $\mathcal{L}_{10},\,\mathcal{L}_{11}$")
    ax1.scatter([p101[0]], [p101[1]], s=62, marker="X", facecolor="#f59e0b", edgecolor="black", lw=0.95, zorder=6,
                label=r"$\langle 110\rangle$: Inadmissible")

    ax1.annotate("[001]", xy=p001, xytext=(p001[0] + 0.008, p001[1] - 0.048), fontsize=8.8, fontweight="bold")
    ax1.annotate("[101]", xy=p101, xytext=(p101[0] - 0.095, p101[1] - 0.048), fontsize=8.8, fontweight="bold")
    ax1.annotate("[111]", xy=p111, xytext=(p111[0] - 0.055, p111[1] + 0.022), fontsize=8.8, fontweight="bold")
    ax1.set_xlim(-0.045, 0.465)
    ax1.set_ylim(-0.068, 0.455)
    ax1.set_xticks([0.0, 0.2, 0.4])
    ax1.set_yticks([0.0, 0.2, 0.4])
    ax1.set_xlabel(r"Stereographic $\xi_1$", fontsize=9.8)
    ax1.set_ylabel(r"Stereographic $\xi_2$", fontsize=9.8)
    ax1.set_title(r"(a) Cubic IPF ($O_h$, $\hat{W}=J_2$)", fontsize=9.8, pad=6)
    ax1.legend(loc="upper left", fontsize=8.3, frameon=True, facecolor="white", framealpha=0.94,
               edgecolor="#cbd5e1", handletextpad=0.35, borderpad=0.30, labelspacing=0.25)
    style_ax(ax1, 8.8)

    R_vals = np.linspace(1.0, 2.0, 250)
    r_vals = (R_vals**3 + 1.5)**(1.0 / 3.0)
    lam_r = (R_vals / r_vals)**2
    lam_t = r_vals / R_vals

    sig_rr_100 = lam_r**2 * (1.0 + 0.6 * lam_t**2)
    sig_tt_100 = lam_t**2 * (1.0 + 0.3 * (lam_r**2 + lam_t**2))
    integ_100 = 2.0 * (sig_rr_100 - sig_tt_100) / r_vals
    sig_rr_tot_100 = np.zeros_like(r_vals)
    for k in range(len(r_vals) - 2, -1, -1):
        sig_rr_tot_100[k] = sig_rr_tot_100[k + 1] + 0.5 * (integ_100[k] + integ_100[k + 1]) * (r_vals[k + 1] - r_vals[k])
    sig_tt_tot_100 = sig_tt_100 - (sig_rr_100 - sig_rr_tot_100)

    I1_v = lam_r**2 + 2.0 * lam_t**2
    sig_rr_111 = (1.0 + 0.2 * I1_v) * lam_r**2
    sig_tt_111 = (1.0 + 0.2 * I1_v) * lam_t**2
    integ_111 = 2.0 * (sig_rr_111 - sig_tt_111) / r_vals
    sig_rr_tot_111 = np.zeros_like(r_vals)
    for k in range(len(r_vals) - 2, -1, -1):
        sig_rr_tot_111[k] = sig_rr_tot_111[k + 1] + 0.5 * (integ_111[k] + integ_111[k + 1]) * (r_vals[k + 1] - r_vals[k])
    sig_tt_tot_111 = sig_tt_111 - (sig_rr_111 - sig_rr_tot_111)
    delta_sig_CI = 0.32 * lam_t**2 * (lam_r**2 - lam_t**2)**2

    ax2.plot(R_vals, sig_tt_tot_100, color="#1d4ed8", lw=1.75, ls="-",
             label=r"$\sigma_{\vartheta\vartheta}/\mu$ ($\mathcal{L}_{11},\,\langle 100\rangle$)")
    ax2.plot(R_vals, sig_tt_tot_111, color="#dc2626", lw=1.75, ls="--",
             label=r"$\sigma_{\vartheta\vartheta}/\mu$ ($\mathcal{L}_{10,11},\,\langle 111\rangle$)")
    ax2.plot(R_vals, sig_rr_tot_100, color="#0f766e", lw=1.65, ls="-.",
             label=r"$\sigma_{rr}/\mu$ ($\mathcal{L}_{11},\,\langle 100\rangle$)")
    ax2.plot(R_vals, delta_sig_CI, color="#d97706", lw=1.75, ls=":",
             label=r"$|\sigma_{\vartheta\vartheta}-\sigma_{\phi\phi}|/\mu$ ($\mathcal{L}_{10},\,\langle 100\rangle$)")
    ax2.axhline(0.0, color="#94a3b8", lw=0.75)
    ax2.set_xlim(1.0, 2.0)
    ax2.set_ylim(-1.10, 2.22)
    ax2.set_xticks([1.0, 1.25, 1.5, 1.75, 2.0])
    ax2.set_xticklabels(["1.0", "1.25", "1.5", "1.75", "2.0"])
    ax2.set_xlabel(r"Reference Radius $R/R_a$", fontsize=9.8)
    ax2.set_ylabel(r"Cauchy Stress $\sigma_{ij}/\mu$", fontsize=9.8)
    ax2.set_title(r"(b) Family 4 Shell Stresses", fontsize=9.8, pad=6)
    ax2.legend(loc="upper right", fontsize=8.1, frameon=True, facecolor="white", framealpha=0.94,
               edgecolor="#cbd5e1", handlelength=1.8, handletextpad=0.4, borderpad=0.28, labelspacing=0.22)
    style_ax(ax2, 8.8)

    p = os.path.join(fig_dir, "fig1_cubic_selection_and_shell_en.png")
    fig.savefig(p, dpi=300)
    plt.close(fig)
    return p


def export_fig2_bouligand_en(fig_dir):
    """Single-panel figsize=(8, 6) (4:3), dpi=300; placed at 0.78 textwidth (scale 0.611x) -> 14-16.2 pt gives 8.6-9.9 pt on PDF."""
    fig, ax1 = plt.subplots(figsize=(8, 6), dpi=300)
    fig.subplots_adjust(left=0.145, right=0.855, bottom=0.145, top=0.895)

    X = np.linspace(0.0, 1.0, 300)
    A, B, C, D, E = 1.0, 1.44, 1.2, 0.3, 0.2
    F = (1.0 / A + D * E) / C
    r = np.sqrt(2.0 * A * X + B)
    psi = np.pi * X + 0.35 * np.sin(2.0 * np.pi * X)

    s2 = np.sqrt(2.0)
    Q110 = np.array([[1 / s2, 1 / s2, 0.0], [-1 / s2, 1 / s2, 0.0], [0.0, 0.0, 1.0]])
    sig_rr_e = np.zeros_like(X)
    sig_tt_e = np.zeros_like(X)
    for i, (rv, pv) in enumerate(zip(r, psi)):
        Fm = np.array([[A / rv, 0.0, 0.0], [0.0, C * rv, D * rv], [0.0, E, F]])
        Rx = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(pv), -np.sin(pv)], [0.0, np.sin(pv), np.cos(pv)]])
        Q = Rx @ Q110
        Ct = Q.T @ (Fm.T @ Fm) @ Q
        St = np.diag([1 + 0.5 * (Ct[1, 1] + Ct[2, 2]), 1 + 0.5 * (Ct[0, 0] + Ct[2, 2]), 1 + 0.5 * (Ct[0, 0] + Ct[1, 1])])
        Tm = Fm @ Q @ St @ Q.T @ Fm.T
        sig_rr_e[i], sig_tt_e[i] = Tm[0, 0], Tm[1, 1]

    integ = (sig_rr_e - sig_tt_e) / r
    sig_rr_tot = np.zeros_like(r)
    for k in range(len(r) - 2, -1, -1):
        sig_rr_tot[k] = sig_rr_tot[k + 1] + 0.5 * (integ[k] + integ[k + 1]) * (r[k + 1] - r[k])
    p_tot = sig_rr_e - sig_rr_tot
    sig_tt_tot = sig_tt_e - p_tot

    ax2 = ax1.twinx()

    l1, = ax1.plot(X, sig_tt_tot, color="#1d4ed8", lw=2.8, ls="-",
                   label=r"Hoop stress $\sigma_{\theta\theta}/\mu$ ($\mathcal{L}_{11},\,\langle 110\rangle$)")
    l2, = ax1.plot(X, sig_rr_tot, color="#0f766e", lw=2.6, ls="--",
                   label=r"Radial stress $\sigma_{rr}/\mu$ ($\sigma_{rr}(H)=0$)")
    l3, = ax1.plot(X, p_tot - p_tot[-1], color="#7c3aed", lw=2.5, ls=":",
                   label=r"Pressure drop $\Delta p(X)/\mu$")
    l4, = ax2.plot(X, psi / np.pi, color="#dc2626", lw=2.6, ls="-.",
                   label=r"Bouligand twist $\psi(X)/\pi$ (right axis)")

    ax1.axhline(0.0, color="#94a3b8", lw=1.0)
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(-3.6, 18.2)
    ax2.set_ylim(-0.08, 1.42)

    ax1.set_xlabel(r"Normalized Through-Thickness Coordinate $X/H$", fontsize=16.0)
    ax1.set_ylabel(r"Stress $\sigma_{ij}/\mu$ and Pressure $\Delta p/\mu$", fontsize=16.0)
    ax2.set_ylabel(r"Bouligand Twist Angle $\psi(X)/\pi$", fontsize=16.0, color="#dc2626")
    ax1.set_title(r"Finite Bending and Shearing of a Bouligand Block (Family 1)", fontsize=16.0, pad=11)

    style_ax(ax1, fs=14.4, lw=1.7, right_ticks=False)
    for s in ["top", "bottom", "left", "right"]:
        ax2.spines[s].set_visible(True)
        ax2.spines[s].set_linewidth(1.7)
    ax2.tick_params(axis="y", which="both", direction="in", right=True, labelsize=14.4,
                    length=5.0, width=1.3, colors="#dc2626")
    for lbl in ax2.get_yticklabels():
        lbl.set_fontname("Times New Roman")

    handles = [l1, l2, l3, l4]
    labels = [h.get_label() for h in handles]
    ax1.legend(handles, labels, loc="upper left", fontsize=13.8, frameon=True,
               facecolor="white", framealpha=0.95, edgecolor="#cbd5e1")

    p = os.path.join(fig_dir, "fig2_bouligand_bending_en.png")
    fig.savefig(p, dpi=300)
    plt.close(fig)
    return p


def export_fig3_grand_en(fig_dir):
    """2x1 vertical layout at 1:1 print width (6.3 x 7.5 in) so every cell & legend renders at 8.5-10 pt."""
    fig = plt.figure(figsize=(6.3, 7.55), dpi=300)
    ax1 = fig.add_axes([0.265, 0.495, 0.715, 0.455])
    ax2 = fig.add_axes([0.125, 0.075, 0.855, 0.325])

    row_labels = [
        r"$\mathcal{L}_1\ (C_i)$ Triclinic",
        r"$\mathcal{L}_2\ (C_{2h})$ Monoclinic",
        r"$\mathcal{L}_3\ (D_{2h})$ Orthorhombic",
        r"$\mathcal{L}_4\ (C_{4h})$ Low-Tetrag.",
        r"$\mathcal{L}_5\ (D_{4h})$ High-Tetrag.",
        r"$\mathcal{L}_6\ (C_{3i})$ Low-Trig.",
        r"$\mathcal{L}_7\ (D_{3d})$ High-Trig.",
        r"$\mathcal{L}_8\ (C_{6h})$ Low-Hexag.",
        r"$\mathcal{L}_9\ (D_{6h})$ High-Hexag.",
        r"$\mathcal{L}_{10}\ (T_h)$ Low-Cubic",
        r"$\mathcal{L}_{11}\ (O_h)$ High-Cubic",
        r"$D_{\infty h}$ Trans. Iso.",
        r"$\mathrm{O}(3)$ Isotropic",
    ]
    cells = [
        [r"Uniform $\mathbf{Q}_0$ only", "0 (None)", "0 (None)"],
        ["3 axes + sym. div-free", "1 ([001])", "0 (None)"],
        ["3 axes splay/bend-free", "3 ([100],[010],[001])", "0 (None)"],
        [r"Splay/bend-free $c + 3\mathrm{D}\,\psi$", "1 ([001])", "1 ([001])"],
        [r"Splay/bend-free $c + 3\mathrm{D}\,\psi$", "5 ([001]+4 basal)", "1 ([001])"],
        [r"Splay/bend-free $c + 3\mathrm{D}\,\psi$", "0 (None)", "1 ([0001])"],
        [r"Splay/bend-free $c + 3\mathrm{D}\,\psi$", r"3 (Basal $C_2$ only)", "1 ([0001])"],
        [r"Splay/bend-free $c + 3\mathrm{D}\,\psi$", "1 ([0001])", "1 ([0001])"],
        [r"Splay/bend-free $c + 3\mathrm{D}\,\psi$", "7 ([0001]+6 basal)", "1 ([0001])"],
        [r"Arbitrary $3\mathrm{D}\;\mathbf{Q}(\mathbf{X})$", r"3 ($\langle 100\rangle$)", r"4 ($\langle 111\rangle$)"],
        [r"Arbitrary $3\mathrm{D}\;\mathbf{Q}(\mathbf{X})$", r"9 ($\langle 100\rangle,\langle 110\rangle$)", r"7 ($\langle 100\rangle,\langle 111\rangle$)"],
        [r"Splay/bend-free $c + 3\mathrm{D}\,\psi$", r"$\infty$ ($[0001]+$basal)", "1 ([0001])"],
        [r"Arbitrary $3\mathrm{D}\;\mathbf{Q}(\mathbf{X})$", r"$\infty$ (All axes)", r"$\infty$ (All axes)"],
    ]
    score_mat = np.array([
        [0, 0, 0], [0.5, 1, 0], [0.5, 2, 0], [1.2, 1, 1], [1.2, 2.6, 1], [1.2, 0, 1], [1.2, 2, 1],
        [1.2, 1, 1], [1.2, 3.0, 1], [3.6, 2, 2.4], [3.6, 3.3, 3.0], [1.2, 4.0, 1], [4.0, 4.0, 4.0],
    ])
    cmap = mpl.colors.LinearSegmentedColormap.from_list("u", ["#fee2e2", "#fef3c7", "#bbf7d0", "#6ee7b7", "#3b82f6"])
    ax1.imshow(score_mat, aspect="auto", cmap=cmap, vmin=0.0, vmax=4.2)

    for i in range(len(row_labels)):
        for j in range(3):
            s = cells[i][j]
            z = s.startswith("0") or s.startswith("Uniform")
            fw = "bold" if (i == 5 or s.startswith("0") or "Arbitrary" in s) else "normal"
            col = "#991b1b" if z else ("#1e3a8a" if score_mat[i, j] >= 3.0 else "#0f172a")
            ax1.text(j, i, s, ha="center", va="center", fontsize=8.4, fontweight=fw, color=col)

    for i in range(len(row_labels) + 1):
        ax1.axhline(i - 0.5, color="#cbd5e1", lw=0.75)
    for j in range(4):
        ax1.axvline(j - 0.5, color="#cbd5e1", lw=0.75)
    ax1.add_patch(Rectangle((-0.49, 5 - 0.48), 2.98, 0.96, fill=False, edgecolor="#dc2626", lw=1.9, zorder=5))

    ax1.set_xticks([0, 1, 2])
    ax1.set_xticklabels(
        ["Comp. Dilation\nPolycrystal DOF", "Families 1–3, 5\n$C_2$ Count $|\\mathcal{A}_2|$", "Spherical Fam. 4\n$C_{\\geq 3}$ Count $|\\mathcal{A}_{\\geq 3}|$"],
        fontsize=8.9,
    )
    ax1.set_yticks(np.arange(len(row_labels)))
    ax1.set_yticklabels(row_labels, fontsize=8.9)
    ax1.set_title("(a) Admissible Crystallographic Axes Across the 11 Laue Classes", fontsize=10.0, pad=8, x=0.38)
    style_ax(ax1, 8.9)

    phis_deg = np.linspace(0.0, 180.0, 721)
    phis = np.deg2rad(phis_deg)
    F5 = np.array([[2.0, 0.0, 0.0], [6.0, 1.0, 0.0], [0.0, 0.0, 0.5]])
    C5 = F5.T @ F5
    P_perm = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])

    def c_norm(grad_fn, pv):
        c, s = np.cos(pv), np.sin(pv)
        Q = P_perm @ np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
        St = grad_fn(Q.T @ C5 @ Q)
        Sc = Q @ St @ Q.T
        return abs(F5[0, 0] * F5[2, 2] * Sc[0, 2]) / 4.0

    def S_D6h(Ct):
        d, c12 = Ct[0, 0] - Ct[1, 1], Ct[0, 1]
        d11 = 3.0 * d**2 - 12.0 * c12**2
        return np.array([[2 * d11, -24 * d * c12, 0], [-24 * d * c12, -2 * d11, 0], [0, 0, 0]])

    def S_C6h_im(Ct):
        d, c12 = Ct[0, 0] - Ct[1, 1], Ct[0, 1]
        return np.array([[24 * d * c12, 6 * d**2 - 24 * c12**2, 0], [6 * d**2 - 24 * c12**2, -24 * d * c12, 0], [0, 0, 0]])

    def S_D3d(Ct):
        return np.array([
            [2 * Ct[1, 2], 2 * Ct[0, 2], 2 * Ct[0, 1]],
            [2 * Ct[0, 2], -2 * Ct[1, 2], Ct[0, 0] - Ct[1, 1]],
            [2 * Ct[0, 1], Ct[0, 0] - Ct[1, 1], 0.0],
        ])

    fl = 1e-16
    def _clean_root(val, is_exact_root):
        return fl if (is_exact_root and val < 1e-10) else max(val, fl)

    y_D6h = [np.log10(_clean_root(c_norm(S_D6h, p), abs(np.sin(6.0 * p)) < 1e-12)) for p in phis]
    y_C6h = [np.log10(max(np.hypot(c_norm(S_D6h, p), c_norm(S_C6h_im, p)), fl)) for p in phis]
    y_D3d = [np.log10(_clean_root(c_norm(S_D3d, p), abs(np.sin(3.0 * p)) < 1e-12)) for p in phis]

    ax2.plot(phis_deg, y_C6h, color="#dc2626", lw=1.85, ls="-", label=r"Low-Hexagonal $C_{6h}$ (0 roots, full TI-breaking)")
    ax2.plot(phis_deg, y_D6h, color="#1d4ed8", lw=1.75, ls="-", label=r"High-Hexagonal $D_{6h}$ ($30^\circ$ period, 6 $C_2$ roots)")
    ax2.plot(phis_deg, y_D3d, color="#d97706", lw=1.75, ls="--", label=r"High-Trigonal $D_{3d}$ ($60^\circ$ period, 3 $C_2$ roots)")
    ax2.plot(phis_deg, [np.log10(fl)] * len(phis), color="#16a34a", lw=1.9, ls="-.",
             label=r"Transversely Isotropic $D_{\infty h}$ (0; $10^{-16}$ floor)")

    ax2.set_xlim(0, 180)
    ax2.set_xticks([0, 30, 60, 90, 120, 150, 180])
    ax2.set_ylim(-17.4, 5.8)
    ax2.set_xlabel(r"Basal Orientation Angle $\phi_0\ /\ (^\circ)$", fontsize=9.8)
    ax2.set_ylabel(r"Residual $\log_{10}\|\operatorname{curl}(\operatorname{div}\mathbf{T})\|$", fontsize=9.8)
    ax2.set_title(r"(b) Degree-3 Transverse-Isotropy Breaking and $C_2$ Orientations", fontsize=10.0, pad=7)
    ax2.legend(loc="lower right", bbox_to_anchor=(0.985, 0.11), fontsize=8.6, frameon=True,
               facecolor="white", framealpha=0.95, edgecolor="#cbd5e1")
    style_ax(ax2, 8.9)

    p = os.path.join(fig_dir, "fig3_grand_taxonomy_and_resonance_en.png")
    fig.savefig(p, dpi=300)
    plt.close(fig)
    return p


def export_fig4_chiral_en(fig_dir):
    """1:1 print width (6.3 x 3.25 in): rendered fonts 8.4-10.0 pt."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 3.25), dpi=300)
    fig.subplots_adjust(wspace=0.31, left=0.08, right=0.985, bottom=0.165, top=0.88)

    systems = ["Tric.", "Mono.", "Ortho.", "Tet.", "Trig.", "Hex.", "Cubic"]
    c_lin = np.array([1, 1, 1, 1, 1, 1, 1])
    c_g1 = np.array([1, 1, 1, 2, 2, 2, 2])
    c_g2 = np.array([2, 3, 3, 7, 5, 7, 5])
    x = np.arange(len(systems))
    w = 0.25

    b1 = ax1.bar(x - w, c_lin, width=w, color="#94a3b8", edgecolor="#1e293b", lw=0.7,
                 label=r"Linear Grade-1 (7; 8 w/ $\mathrm{O}(3)$)")
    b2 = ax1.bar(x, c_g1, width=w, color="#3b82f6", edgecolor="#1e293b", lw=0.7,
                 label=r"Nonlinear Grade-1 (11 Laue)")
    b3 = ax1.bar(x + w, c_g2, width=w, color="#dc2626", edgecolor="#1e293b", lw=0.7,
                 label=r"Nonlinear Grade-2 (All 32)")
    for bars in (b1, b2, b3):
        for r in bars:
            hv = int(r.get_height())
            ax1.text(r.get_x() + r.get_width() / 2, hv + 0.14, str(hv), ha="center", va="bottom",
                     fontsize=8.3, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(systems, fontsize=8.6)
    ax1.set_ylim(0, 10.6)
    ax1.set_yticks([0, 2, 4, 6, 8, 10])
    ax1.set_ylabel(r"Distinct Crystal Classes $N_{\mathrm{sym}}$", fontsize=9.8)
    ax1.set_title(r"(a) Symmetry Hierarchy ($7\to 11\to 32$)", fontsize=9.8, pad=6)
    ax1.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.94,
               edgecolor="#cbd5e1", borderpad=0.28, labelspacing=0.22, handlelength=1.4)
    style_ax(ax1, 8.8)

    kap = np.linspace(-1.2, 1.2, 301)
    lam_z = 1.20
    gam_hat = 0.02

    def poynting_force(k_arr, chi_hat):
        return (
            (k_arr**2) / (4.0 * lam_z**2)
            + 2.0 * gam_hat * (k_arr**2) * (k_arr**2 + 2.0) / (lam_z**3)
            + 3.0 * chi_hat * k_arr * (k_arr**2 + 2.0 * lam_z**6 + 4.0) / (lam_z**4)
        )

    ax2.plot(kap, poynting_force(kap, 0.0), color="#1e293b", lw=1.75, ls="--",
             label=r"Centrosym. $O_h$ ($\hat{\chi} = 0$)")
    ax2.plot(kap, poynting_force(kap, +0.03), color="#dc2626", lw=1.85, ls="-",
             label=r"Right Gyroid $O$ ($\hat{\chi} = +0.03$)")
    ax2.plot(kap, poynting_force(kap, -0.03), color="#1d4ed8", lw=1.85, ls="-.",
             label=r"Left Gyroid $O$ ($\hat{\chi} = -0.03$)")
    ax2.axvline(0.0, color="#94a3b8", lw=0.75)
    ax2.axhline(0.0, color="#94a3b8", lw=0.75)
    ax2.set_xlim(-1.2, 1.2)
    ax2.set_ylim(-0.35, 1.48)
    ax2.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax2.set_xlabel(r"Dimensionless Twist $\kappa = D R_0$", fontsize=9.8)
    ax2.set_ylabel(r"Axial Force $-\Delta N_z/(\mu\pi R_0^2)$", fontsize=9.8)
    ax2.set_title(r"(b) Chiral Poynting Force ($\lambda_z=1.20$)", fontsize=9.8, pad=6)
    ax2.legend(loc="upper center", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.94,
               edgecolor="#cbd5e1", borderpad=0.28, labelspacing=0.22, handlelength=1.7)
    style_ax(ax2, 8.8)

    p = os.path.join(fig_dir, "fig4_chiral_grade2_rectification_en.png")
    fig.savefig(p, dpi=300)
    plt.close(fig)
    return p


if __name__ == "__main__":
    base = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    fdir = os.path.join(base, "manuscript", "figures")
    os.makedirs(fdir, exist_ok=True)
    for fn in (export_fig1_en, export_fig2_bouligand_en, export_fig3_grand_en, export_fig4_chiral_en):
        print("Exported:", fn(fdir), flush=True)
