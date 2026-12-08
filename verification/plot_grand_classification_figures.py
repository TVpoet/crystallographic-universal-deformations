"""
plot_grand_classification_figures.py
====================================
Generates publication-grade 300 dpi figures in results/ for the Grand 32-Point-Group
/ 11-Laue-Class Nonlinear Universality Classification Theorems, strictly following
all formatting rules in AGENTS.md Section 5:
  - Single-panel default figsize=(8, 6) (4:3), dpi=300; multi-panel coordinated.
  - Italic for variables, upright for non-variables/labels/numbers.
  - All 4 axis spines visible; inward ticks on bottom/left; NO ticks on top/right.
  - Chinese in Microsoft YaHei, English & digits in Times New Roman.
"""

import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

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
    for side in ["top", "bottom", "left", "right"]:
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(1.2)
    ax.tick_params(axis="both", which="both", direction="in", top=False, right=False, labelsize=10.5)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontname("Times New Roman")


def make_fig4_grand_taxonomy_and_basal_resonance(out_dir):
    """
    Fig 4 (2-panel coordinated):
      (a) Complete 11 Laue Classes (+ TI & Isotropic) Universality Phase Matrix
          showing exact universal axis counts |A_2| (Families 1,2,3,5) vs |A_{>=3}|
          (Spherical Family 4) and 3D Polycrystalline Dilation, spotlighting the
          Low-Trigonal C_3i inversion anomaly!
      (b) Basal Orientation Resonance Curve log10 ||curl(div sigma)(phi_0)|| across
          phi_0 in [0, 180 deg] in Family 5, contrasting TI (identically 0),
          High-Hexagonal D_6h (6 discrete 30-deg roots), High-Trigonal D_3d
          (3 discrete 60-deg roots), and Low-Hexagonal C_6h (no roots!).
    """
    fig = plt.figure(figsize=(6.5, 7.6), dpi=300)
    ax1 = fig.add_axes([0.25, 0.495, 0.73, 0.455])
    ax2 = fig.add_axes([0.125, 0.075, 0.855, 0.325])

    # --- Panel (a): Grand 13-Row Universality Matrix ---
    row_labels = [
        r"$\mathcal{L}_1\ (C_i)$ 三斜",
        r"$\mathcal{L}_2\ (C_{2h})$ 单斜",
        r"$\mathcal{L}_3\ (D_{2h})$ 正交",
        r"$\mathcal{L}_4\ (C_{4h})$ 低四方",
        r"$\mathcal{L}_5\ (D_{4h})$ 高四方",
        r"$\mathcal{L}_6\ (C_{3i})$ 低三方*",
        r"$\mathcal{L}_7\ (D_{3d})$ 高三方",
        r"$\mathcal{L}_8\ (C_{6h})$ 低六方",
        r"$\mathcal{L}_9\ (D_{6h})$ 高六方",
        r"$\mathcal{L}_{10}\ (T_h)$ 低立方",
        r"$\mathcal{L}_{11}\ (O_h)$ 高立方",
        r"$D_{\infty h}$ 横观同性",
        r"$O(3)$ 各向同性",
    ]
    # Columns: [3D Polycrystal Dilation, Flat/Cylindrical Fam 1-3 & 5 (#C_2), Spherical Fam 4 (#C_{>=3})]
    # Numeric color code: 0 -> 0 (Forbidden/Red-ish), 1 -> 1, 2 -> 3..5, 3 -> 7..9, 4 -> inf
    text_cells = [
        ["仅均匀 $\\mathbf{Q}_0$", "0 (无解)", "0 (无解)"],
        ["三轴+对称积无散", "1 ([001])", "0 (无解)"],
        ["三轴无展曲/弯曲", "3 ([100],[010],[001])", "0 (无解)"],
        [r"无展曲/弯曲 $c$ 轴", "1 ([001])", "1 ([001])"],
        [r"无展曲/弯曲 $c$ 轴", "5 ([001]+基面4)", "1 ([001])"],
        [r"无展曲/弯曲 $c$ 轴", "0 (无解)", "1 ([0001])"],
        [r"无展曲/弯曲 $c$ 轴", r"3 (仅基面 $C_2$)", "1 ([0001])"],
        [r"无展曲/弯曲 $c$ 轴", "1 ([0001])", "1 ([0001])"],
        [r"无展曲/弯曲 $c$ 轴", "7 ([0001]+基面6)", "1 ([0001])"],
        [r"任意 3D $\mathbf{Q}(\mathbf{X})$", r"3 ($\langle 100\rangle$)", r"4 ($\langle 111\rangle$)"],
        [r"任意 3D $\mathbf{Q}(\mathbf{X})$", r"9 ($\langle 100\rangle$+$\langle 110\rangle$)", r"7 ($\langle 100\rangle$+$\langle 111\rangle$)"],
        [r"无展曲/弯曲 $c$ 轴", r"$\infty$ (连续圆周)", "1 ([0001])"],
        [r"任意 3D $\mathbf{Q}(\mathbf{X})$", r"$\infty$ (全方向)", r"$\infty$ (全方向)"],
    ]
    score_mat = np.array([
        [0, 0, 0],
        [0, 1, 0],
        [0, 2, 0],
        [1, 1, 1],
        [1, 2.6, 1],
        [1, 0, 1],
        [1, 2, 1],
        [1, 1, 1],
        [1, 3.0, 1],
        [3.6, 2, 2.4],
        [3.6, 3.3, 3.0],
        [1, 4.0, 1],
        [4.0, 4.0, 4.0],
    ])

    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "univ_map", ["#fee2e2", "#fef3c7", "#bbf7d0", "#6ee7b7", "#3b82f6"]
    )
    ax1.imshow(score_mat, aspect="auto", cmap=cmap, vmin=0.0, vmax=4.2, origin="upper")

    for i in range(len(row_labels)):
        for j in range(3):
            val_str = text_cells[i][j]
            is_zero = val_str.startswith("0")
            fw = "bold" if (i == 5 or is_zero or "任意" in val_str) else "normal"
            col = "#991b1b" if is_zero else ("#1e3a8a" if score_mat[i, j] >= 3.0 else "#0f172a")
            ax1.text(j, i, val_str, ha="center", va="center", fontsize=8.5, fontweight=fw, color=col)

    # Grid lines between cells:
    for i in range(len(row_labels) + 1):
        ax1.axhline(i - 0.5, color="#cbd5e1", lw=0.7)
    for j in range(4):
        ax1.axvline(j - 0.5, color="#cbd5e1", lw=0.7)
    # Highlight Row 5 (Low-Trigonal C_3i inversion anomaly):
    rect = mpl.patches.Rectangle((-0.49, 5 - 0.48), 2.98, 0.96, fill=False,
                                 edgecolor="#dc2626", lw=2.0, zorder=5)
    ax1.add_patch(rect)

    ax1.set_xticks([0, 1, 2])
    ax1.set_xticklabels(["可压缩膨胀\n多晶自由度", "柱/板族 Fam 1–3,5\n二重轴数 $|\\mathcal{A}_2|$", "球壳族 Fam 4\n高次轴数 $|\\mathcal{A}_{\\geq 3}|$"],
                        fontsize=9.0)
    ax1.set_yticks(np.arange(len(row_labels)))
    ax1.set_yticklabels(row_labels, fontsize=9.0)
    ax1.set_title("(a) 全部 32 点群（11 类 Laue 群）普适变形分类相图", fontsize=10.0, pad=8, x=0.38)
    style_axes_publication(ax1)
    ax1.tick_params(labelsize=9.0)
    # Restore Chinese font on xticklabels of ax1 (since style_axes_publication set Times New Roman):
    for lbl in ax1.get_xticklabels() + ax1.get_yticklabels():
        lbl.set_fontfamily("sans-serif")

    # --- Panel (b): Basal Angle Resonance Curve in Family 5 ---
    # Exact Family 5 deformation F = [[2,0,0],[6,1,0],[0,0,0.5]] at r = 2,
    # with basal crystal vector d_perp(phi) = cos(phi)*N1 + sin(phi)*N2 aligned along Z-axis!
    # In Family 5, curl(div T) = [0, sigma_{zr}/r^2, 0] where sigma_{zr} = k*C * S_{RZ}!
    phis_deg = np.linspace(0.0, 180.0, 721)  # 0.25 deg resolution hits exact 0, 30, 60, 90, 120, 150, 180!
    phis = np.deg2rad(phis_deg)

    F5 = np.array([[2.0, 0.0, 0.0], [6.0, 1.0, 0.0], [0.0, 0.0, 0.5]])
    C5_cyl = F5.T @ F5
    P_e1_to_Z = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])  # maps local E1 -> Z? Wait:
    # In cyl frame (E_R, E_Th, E_Z), we want crystal d_perp(phi) along E_Z (row 2 of Q_cyl)!
    # Q_basal(phi) has row 0 = [cos phi, sin phi, 0], row 1 = [-sin phi, cos phi, 0], row 2 = [0, 0, 1].
    # Multiplying on left by P_perm = [[0,1,0],[0,0,1],[1,0,0]] puts row 0 into row 2 (E_Z)!
    P_perm = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])

    def curl_norm_for_invariant(grad_W_func, phi_val):
        c, s = np.cos(phi_val), np.sin(phi_val)
        Qb = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
        Q = P_perm @ Qb
        Ct = Q.T @ C5_cyl @ Q
        S_tilde = grad_W_func(Ct)
        S_cyl = Q @ S_tilde @ Q.T
        sig_zr = F5[0, 0] * F5[2, 2] * S_cyl[0, 2]
        return abs(sig_zr) / 4.0  # r = 2 => r^2 = 4

    # PK2 S_tilde = 2 dW/dC_tilde for:
    # 1. D_6h degree-3 invariant: W = (c11 - c22)^3 - 12*(c11 - c22)*c12^2
    def S_D6h(Ct):
        d = Ct[0, 0] - Ct[1, 1]
        c12 = Ct[0, 1]
        dW_dc11 = 3.0 * d**2 - 12.0 * c12**2
        dW_dc22 = -dW_dc11
        dW_dc12 = -24.0 * d * c12
        return np.array([[2 * dW_dc11, dW_dc12, 0.0], [dW_dc12, 2 * dW_dc22, 0.0], [0.0, 0.0, 0.0]])

    # 2. C_6h skew degree-3 invariant: W2 = 2*(6*(c11 - c22)^2*c12 - 8*c12^3) (same scale as Re(eta2^3) = 8*|eta2|^3/8)
    # Note: Re(eta2^3) = d^3 - 12*d*c12^2, Im(eta2^3) = 6*d^2*c12 - 8*c12^3;
    # Supremum norm sqrt(|curl_{Re}|^2 + |curl_{Im}|^2) measures exact class-wide incompatibility!
    def S_C6h_im(Ct):
        d = Ct[0, 0] - Ct[1, 1]
        c12 = Ct[0, 1]
        dW2_dc11 = 12.0 * d * c12
        dW2_dc12 = 6.0 * d**2 - 24.0 * c12**2
        return np.array([[2 * dW2_dc11, dW2_dc12, 0.0], [dW2_dc12, -2 * dW2_dc11, 0.0], [0.0, 0.0, 0.0]])

    # 3. D_3d degree-2 quartz invariant: W = c23*(c11 - c22) + 2*c31*c12
    def S_D3d(Ct):
        c11, c22 = Ct[0, 0], Ct[1, 1]
        c23, c31, c12 = Ct[1, 2], Ct[0, 2], Ct[0, 1]
        return np.array([
            [2.0 * c23, 2.0 * c31, 2.0 * c12],
            [2.0 * c31, -2.0 * c23, c11 - c22],
            [2.0 * c12, c11 - c22, 0.0],
        ])

    floor = 1e-16
    def _clean_root(val, is_exact_root):
        return floor if (is_exact_root and val < 1e-10) else max(val, floor)

    y_D6h = [np.log10(_clean_root(curl_norm_for_invariant(S_D6h, p), abs(np.sin(6.0 * p)) < 1e-12)) for p in phis]
    y_C6h = [np.log10(max(np.hypot(curl_norm_for_invariant(S_D6h, p),
                                   curl_norm_for_invariant(S_C6h_im, p)), floor)) for p in phis]
    y_D3d = [np.log10(_clean_root(curl_norm_for_invariant(S_D3d, p), abs(np.sin(3.0 * p)) < 1e-12)) for p in phis]
    y_TI = [np.log10(floor)] * len(phis)

    ax2.plot(phis_deg, y_C6h, color="#dc2626", lw=2.0, linestyle="-",
             label=r"低对称六方 $C_{6h}$（全基面破缺，0 个根）")
    ax2.plot(phis_deg, y_D6h, color="#1d4ed8", lw=1.9, linestyle="-",
             label=r"高对称六方 $D_{6h}$（$30^\circ$ 周期，6 个 $C_2$ 共振根）")
    ax2.plot(phis_deg, y_D3d, color="#d97706", lw=1.8, linestyle="--",
             label=r"高对称三方 $D_{3d}$（$60^\circ$ 周期，3 个 $C_2$ 共振根）")
    ax2.plot(phis_deg, y_TI, color="#16a34a", lw=2.1, linestyle="-.",
             label=r"横观各向同性 $D_{\infty h}$（恒零，$10^{-16}$ 底线）")

    ax2.set_xlim(0, 180)
    ax2.set_xticks([0, 30, 60, 90, 120, 150, 180])
    ax2.set_ylim(-17.4, 5.8)
    ax2.set_xlabel(r"基面晶向方位角 $\phi_0\ /\ (^\circ)$", fontsize=9.8)
    ax2.set_ylabel(r"相容残差 $\log_{10}\|\operatorname{curl}(\operatorname{div}\mathbf{T})\|$", fontsize=9.8)
    ax2.set_title(r"(b) 基面晶向旋转下的三阶横观同性破缺与 $C_2$ 共振", fontsize=10.0, pad=7)
    ax2.legend(loc="lower right", bbox_to_anchor=(0.985, 0.11), fontsize=8.6, frameon=True,
               facecolor="white", framealpha=0.95, edgecolor="#cbd5e1")
    style_axes_publication(ax2)
    ax2.tick_params(labelsize=8.9)

    out_path = os.path.join(out_dir, "fig4_grand_11_laue_universality_matrix.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def make_fig5_grand_mpmath_spectrum(out_dir, records):
    """
    Single-panel figure strictly figsize=(8, 6) (4:3 aspect ratio), dpi=300:
    125-digit mpmath residual spectrum across all 23 Tetragonal, Trigonal,
    Hexagonal, and Triclinic verification tests.
    """
    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    fig.subplots_adjust(left=0.43, right=0.96, bottom=0.12, top=0.91)

    labels = [r[0] for r in records][::-1]
    vals = [float(np.log10(float(r[1]) + 1e-118)) for r in records][::-1]
    is_univ = [r[2] for r in records][::-1]

    y_pos = np.arange(len(labels))
    colors = ["#16a34a" if u else "#dc2626" for u in is_univ]

    ax.barh(y_pos, vals, height=0.68, color=colors, edgecolor="#1e293b", linewidth=0.6, alpha=0.9)
    ax.axvline(-45.0, color="#1d4ed8", linestyle="--", linewidth=1.6)
    ax.axvline(0.0, color="#64748b", linestyle="-", linewidth=0.8)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=7.0, fontname="Times New Roman")
    ax.set_xlim(-120, 12)
    ax.set_ylim(-5.0, len(labels) - 0.1)
    ax.set_xlabel(r"独立高精度残差对数 $\log_{10}\|\mathcal{R}\|_{\infty}$", fontsize=12)
    ax.set_title("四方/三方/六方/三斜及单晶独立验真残差谱（125位精度）", fontsize=11.2, pad=10)

    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    legend_elems = [
        Patch(facecolor="#16a34a", edgecolor="#1e293b", label=r"普适分支（残差 $< 10^{-45}$）"),
        Patch(facecolor="#dc2626", edgecolor="#1e293b", label=r"非普适禁戒分支（残差 $\geq 4.0\times 10^{-5}$）"),
        Line2D([0], [0], color="#1d4ed8", lw=1.6, linestyle="--", label=r"验真判定阈值 $10^{-45}$"),
    ]
    ax.legend(handles=legend_elems, loc="lower left", fontsize=8.4, frameon=True, edgecolor="#cbd5e1")
    style_axes_publication(ax)

    out_path = os.path.join(out_dir, "fig5_grand_classes_mpmath_spectrum.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


MPMATH_GRAND_28 = [
    ("Fam 4 Sph | C_4h | [001]-rad + 3D psi", 1.24518e-67, True),
    ("Fam 4 Sph | C_3i | [0001]-rad + 3D psi", 1.24518e-67, True),
    ("Fam 4 Sph | C_6h | [0001]-rad + 3D psi", 1.24518e-67, True),
    ("Fam 4 Sph | D_4h | Basal [100]-radial", 0.0131995, False),
    ("Fam 4 Sph | D_3d | Basal [2-1-10]-radial", 0.069461, False),
    ("Fam 4 Sph | C_i  | Triclinic exclusion", 0.259093, False),
    ("Fam 1 Blk | C_4h | [001] + Bouligand", 6.89018e-61, True),
    ("Fam 1 Blk | D_4h | Basal [100] + Bouligand", 7.64712e-55, True),
    ("Fam 1 Blk | D_4h | Basal [110] + Bouligand", 1.95091e-55, True),
    ("Fam 1 Blk | C_4h | Basal [100] + Bouligand", 232.515, False),
    ("Fam 1 Blk | C_4h | Basal [110] + Bouligand", 1204.51, False),
    ("Fam 3 Tub | D_3d | [0001]-rad (Quartz c-ax)", 0.572255, False),
    ("Fam 3 Tub | D_3d | Basal C_2 (e1) + Helix", 9.45660e-63, True),
    ("Fam 3 Tub | D_3d | Non-C_2 basal (e2)", 0.718055, False),
    ("Fam 3 Tub | C_3i | Basal (e1) excluded", 5.43966, False),
    ("Fam 3 Tub | C_3i | [0001]-rad excluded", 3.61116, False),
    ("Fam 5 Wdg | C_6h | [0001]-axial + psi0", 2.57297e-66, True),
    ("Fam 5 Wdg | D_6h | Basal C_2 (phi=0)", 3.23835e-66, True),
    ("Fam 5 Wdg | D_6h | Basal C_2 (phi=pi/2)", 2.61846e-66, True),
    ("Fam 5 Wdg | D_6h | Generic phi=0.37 (TI)", 0.24968, False),
    ("Fam 5 Wdg | C_6h | Basal e1 (phi=0) fails", 0.0804449, False),
    ("Fam 1 Blk | C_i  | Triclinic exclusion", 26583.2, False),
    ("Fam 5 Wdg | C_i  | Triclinic exclusion", 0.00965999, False),
    ("Mono Q0   | D_6h | Fam 1 (E_X in A_2)", 3.01033e-55, True),
    ("Mono Q0   | O_h  | Fam 2 (generic Q0)", 0.00378603, False),
    ("Mono Q0   | D_6h | Fam 3 ([0001]||E_Z)", 4.13642, False),
    ("Mono Q0   | O_h  | Fam 4 (generic Q0)", 4.01348e-5, False),
    ("Mono Q0   | D_6h | Fam 5 ([0001]||E_Z)", 95.801, False),
]


if __name__ == "__main__":
    import sys
    out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
    os.makedirs(out_dir, exist_ok=True)
    if "--recompute" in sys.argv:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import mpmath_all_classes_verifier as mpav
        recs = [r for r in mpav.run_all_classes_verification() if not r[0].startswith("Table 4")]
    else:
        recs = MPMATH_GRAND_28
    p4 = make_fig4_grand_taxonomy_and_basal_resonance(out_dir)
    print("Saved:", p4)
    p5 = make_fig5_grand_mpmath_spectrum(out_dir, recs)
    print("Saved:", p5)
