"""
plot_chiral_and_visual_guide.py
===============================
Generates:
  1. results/fig6_chiral_gyroid_torsion_rectification.png (300 dpi formal
     publication figure strictly adhering to AGENTS.md Section 5: 3-tier
     32 -> 8 -> 11 -> 32 symmetry resolution & exact chiral Gyroid torsion
     pressure/torque rectification curves).
  2. Visual plain-language 4-panel intuition guide in the conversation artifact
     directory to make every core concept of this research crystal clear!
"""

import os
import sys
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Wedge, FancyArrowPatch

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


def make_fig6_chiral_publication(out_dir):
    """
    Formal 2-panel 300 dpi scientific figure:
      (a) 3-Tier Symmetry Splitting Bar/Hierarchy Chart (32 Point Groups ->
          8 Linear Classes -> 11 Grade-1 Laue Classes -> 32 Grade-2 Classes)
          with inset spotlight on {T, T_h, T_d, O, O_h}.
      (b) Exact Chiral Torsion Pressure & Axial Torque Rectification vs.
          dimensionless twist rate D*R_0 for Centrosymmetric O_h vs. Right/Left
          Enantiomorphic Gyroid O!
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 3.35), dpi=300)
    fig.subplots_adjust(wspace=0.31, left=0.085, right=0.985, bottom=0.165, top=0.88)

    # --- Panel (a): Number of Distinct Constitutive Symmetry Classes Across 7 Crystal Systems ---
    systems = ["三斜", "单斜", "正交", "四方", "三方", "六方", "立方"]
    c_linear = np.array([1, 1, 1, 1, 1, 1, 1])      # Note: Trigonal in linear has 2? Wait:
    # Careful! In classic 3D linear elasticity (Forte & Vianello 1996 / Chadwick et al. 2001):
    #The 8 linear symmetry classes are: Triclinic(1), Monoclinic(1), Orthotropic(1),
    # Tetragonal(1), Trigonal(1: 6-constant, since 7-constant rotates to 6!), Hexagonal=TI(1), Cubic(1), + Isotropic!
    # Wait: Wait—let's check! In linear elasticity up to rotation, ALL 7 trigonal/tetragonal merge to 1 each:
    # 1(Tric) + 1(Mono) + 1(Ortho) + 1(Tet) + 1(Trig) + 1(Hex=TI) + 1(Cubic) = 7 crystal + 1 Isotropic = 8 total!
    # In fixed crystal axes without basal rotation, C_4h/C_3i have 1 extra constant, whereas in nonlinear
    # Grade-1 they are genuinely distinct even UP TO ROTATION (11 Laue classes: 1, 1, 1, 2, 2, 2, 2)!
    # And in Grade-2 Strain-Gradient elasticity: ALL 32 point groups are distinct (2, 3, 3, 7, 5, 7, 5)!
    c_grade1 = np.array([1, 1, 1, 2, 2, 2, 2])      # Sum = 11 Laue classes!
    c_grade2 = np.array([2, 3, 3, 7, 5, 7, 5])      # Sum = 32 Point groups!

    x = np.arange(len(systems))
    w = 0.25
    b1 = ax1.bar(x - w, c_linear, width=w, color="#94a3b8", edgecolor="#1e293b", lw=0.7,
                 label=r"一阶线弹性（7 类；含 $\mathrm{O}(3)$ 共 8 类）")
    b2 = ax1.bar(x, c_grade1, width=w, color="#3b82f6", edgecolor="#1e293b", lw=0.7,
                 label="一阶非线性（11 个 Laue 类）")
    b3 = ax1.bar(x + w, c_grade2, width=w, color="#dc2626", edgecolor="#1e293b", lw=0.7,
                 label="二阶应变梯度（全部 32 点群）")

    for bars in (b1, b2, b3):
        for rect in bars:
            h_v = int(rect.get_height())
            ax1.text(rect.get_x() + rect.get_width() / 2.0, h_v + 0.14, str(h_v),
                     ha="center", va="bottom", fontsize=8.4, fontname="Times New Roman", fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(systems, fontsize=8.8)
    ax1.set_ylim(0, 10.6)
    ax1.set_ylabel("晶体对称类数目 $N_{\\mathrm{sym}}$", fontsize=9.8)
    ax1.set_title("(a) 晶系对称阶梯（$7 \\to 11 \\to 32$）", fontsize=9.8, pad=6)
    ax1.legend(loc="upper left", fontsize=8.2, frameon=True, edgecolor="#cbd5e1", borderpad=0.28, labelspacing=0.22)
    style_axes_publication(ax1)
    ax1.tick_params(labelsize=8.8)
    for lbl in ax1.get_xticklabels():
        lbl.set_fontfamily("sans-serif")

    # --- Panel (b): Exact Analytical Twist-Induced Axial Poynting Force ---
    kap = np.linspace(-1.2, 1.2, 301)
    lam_z = 1.20
    gam_hat = 0.02

    def poynting_force(k_arr, chi_hat):
        return (
            (k_arr**2) / (4.0 * lam_z**2)
            + 2.0 * gam_hat * (k_arr**2) * (k_arr**2 + 2.0) / (lam_z**3)
            + 3.0 * chi_hat * k_arr * (k_arr**2 + 2.0 * lam_z**6 + 4.0) / (lam_z**4)
        )

    ax2.plot(kap, poynting_force(kap, 0.0), color="#1e293b", lw=1.75, linestyle="--",
             label=r"中心对称 $O_h$（$\hat{\chi}=0$）")
    ax2.plot(kap, poynting_force(kap, +0.03), color="#dc2626", lw=1.85, linestyle="-",
             label=r"右手 Gyroid $O$（$\hat{\chi}=+0.03$）")
    ax2.plot(kap, poynting_force(kap, -0.03), color="#1d4ed8", lw=1.85, linestyle="-.",
             label=r"左手对映体 $O$（$\hat{\chi}=-0.03$）")

    ax2.axvline(0.0, color="#94a3b8", lw=0.75)
    ax2.axhline(0.0, color="#94a3b8", lw=0.75)
    ax2.set_xlim(-1.2, 1.2)
    ax2.set_ylim(-0.35, 1.48)
    ax2.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax2.set_xlabel(r"无量纲扭转率 $\kappa = D R_0$", fontsize=9.8)
    ax2.set_ylabel(r"轴向力 $-\Delta N_z/(\mu\pi R_0^2)$", fontsize=9.8)
    ax2.set_title(r"(b) 手性 Poynting 整流（$\lambda_z=1.20$）", fontsize=9.8, pad=6)
    ax2.legend(loc="upper center", fontsize=8.2, frameon=True, edgecolor="#cbd5e1", borderpad=0.28, labelspacing=0.22)
    style_axes_publication(ax2)
    ax2.tick_params(labelsize=8.8)

    out_path = os.path.join(out_dir, "fig6_chiral_gyroid_torsion_rectification.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def make_plain_visual_guide(artifact_dir):
    """
    Conceptual 4-panel illustrated schematic (explicitly labeled as conceptual
    diagram per user rules!) explaining the entire research in plain visual steps.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.8), dpi=300)
    fig.subplots_adjust(wspace=0.18, hspace=0.26, left=0.04, right=0.96, bottom=0.05, top=0.90)
    fig.suptitle("全晶系非线性普适变形研究：四步通俗几何图解（概念示意图）", fontsize=14.5, fontweight="bold")

    for ax in axes.flat:
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 7)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ["top", "bottom", "left", "right"]:
            ax.spines[s].set_visible(True)
            ax.spines[s].set_color("#cbd5e1")
            ax.spines[s].set_linewidth(1.2)

    # Panel 1: What is a Universal Deformation?
    ax = axes[0, 0]
    ax.set_title("① 什么是“普适变形”？（光靠表面拉推就能稳住的标准变形）", fontsize=11.2, fontweight="bold", pad=8)
    # Left box: Universal (green)
    b_ok = FancyBboxPatch((0.5, 1.55), 4.0, 4.15, boxstyle="round,pad=0.15", facecolor="#ecfdf5", edgecolor="#16a34a", lw=1.8)
    ax.add_patch(b_ok)
    ax.text(2.5, 5.25, "【成立】普适变形（管充气/板弯曲）", ha="center", fontsize=8.9, fontweight="bold", color="#15803d")
    c_out = Circle((2.5, 3.72), 0.90, facecolor="#bbf7d0", edgecolor="#15803d", lw=1.6)
    c_in = Circle((2.5, 3.72), 0.44, facecolor="white", edgecolor="#15803d", lw=1.4)
    ax.add_patch(c_out)
    ax.add_patch(c_in)
    for ang in np.linspace(0, 2*np.pi, 8, endpoint=False):
        ax.annotate("", xy=(2.5 + 0.78*np.cos(ang), 3.72 + 0.78*np.sin(ang)),
                    xytext=(2.5 + 0.46*np.cos(ang), 3.72 + 0.46*np.sin(ang)),
                    arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2))
    ax.text(2.5, 1.85, "无论软橡胶还是硬晶格\n内部自动平衡，绝不歪斜", ha="center", fontsize=8.5, color="#0f172a")

    # Right box: Non-universal (red)
    b_no = FancyBboxPatch((5.4, 1.55), 4.1, 4.15, boxstyle="round,pad=0.15", facecolor="#fef2f2", edgecolor="#dc2626", lw=1.8)
    ax.add_patch(b_no)
    ax.text(7.45, 5.25, "【失配】非普适变形（晶向不对）", ha="center", fontsize=8.9, fontweight="bold", color="#b91c1c")
    th_loop = np.linspace(0, 2*np.pi, 200)
    rx = 7.45 + (0.88 + 0.16*np.cos(3*th_loop)) * np.cos(th_loop)
    ry = 3.72 + (0.88 + 0.16*np.cos(3*th_loop)) * np.sin(th_loop)
    ax.fill(rx, ry, facecolor="#fecaca", edgecolor="#b91c1c", lw=1.6)
    ax.fill(7.45 + 0.43*np.cos(th_loop), 3.72 + 0.43*np.sin(th_loop), facecolor="white", edgecolor="#b91c1c", lw=1.3)
    ax.text(7.45, 1.85, "内部产生失衡剪应力\n不塞体力就会鼓包走样", ha="center", fontsize=8.5, color="#0f172a")
    ax.text(5.0, 0.7, "核心问题：32种晶体各自在什么方向下能维持标准大变形而不走样？",
            ha="center", fontsize=9.3, fontweight="bold", color="#1e3a8a")

    # Panel 2: Why Bending/Tube needs 180-deg C2 axis?
    ax = axes[0, 1]
    ax.set_title("② 掰弯板材 / 扭转圆管：为什么只看“转 180° 复原”的二重轴？", fontsize=11.2, fontweight="bold", pad=8)
    # Symmetric grain (180-deg C2):
    ax.add_patch(FancyBboxPatch((0.6, 1.7), 3.9, 3.9, boxstyle="round,pad=0.12", facecolor="#eff6ff", edgecolor="#2563eb", lw=1.6))
    ax.text(2.55, 5.15, "【成立】有 180° 二重轴（左右抵消）", ha="center", fontsize=9.4, fontweight="bold", color="#1d4ed8")
    for y0 in [2.6, 3.3, 4.0]:
        ax.plot([1.2, 3.9], [y0, y0], color="#1d4ed8", lw=1.8)
    ax.annotate("", xy=(2.55, 4.65), xytext=(2.55, 2.42), arrowprops=dict(arrowstyle="<->", color="#0f766e", lw=1.8))
    ax.text(2.55, 1.85, "上下翻转180°结构不变\n层间横向剪力严格归零", ha="center", fontsize=8.5)

    # Skew grain (no C2, e.g. [111] or C_3i):
    ax.add_patch(FancyBboxPatch((5.5, 1.7), 3.9, 3.9, boxstyle="round,pad=0.12", facecolor="#fff7ed", edgecolor="#ea580c", lw=1.6))
    ax.text(7.45, 5.15, "【失配】无 180° 轴（斜向晶面）", ha="center", fontsize=9.4, fontweight="bold", color="#c2410c")
    for x0 in np.linspace(6.0, 8.4, 5):
        ax.plot([x0, x0 + 0.55], [2.5, 4.2], color="#ea580c", lw=1.8)
    ax.annotate("", xy=(8.6, 3.5), xytext=(6.3, 3.5), arrowprops=dict(arrowstyle="->", color="#dc2626", lw=2.0))
    ax.text(7.45, 1.9, "像斜纹布一拉就往侧边跑偏\n产生层间滑移剪力，弯不正！", ha="center", fontsize=8.7)
    ax.text(5.0, 0.7, "推论：无二重轴的低对称三方晶体（白云石等）掰板、扭管全方向无解！",
            ha="center", fontsize=9.2, fontweight="bold", color="#b91c1c")

    # Panel 3: Why Spherical Shell Inflation needs 120/90/60-deg axis?
    ax = axes[1, 0]
    ax.set_title("③ 空心球壳充气：为什么必须有“转 120°/90°/60° 复原”的高次轴？", fontsize=11.2, fontweight="bold", pad=8)
    # Left: Orthotropic / C2 only -> football!
    ax.add_patch(FancyBboxPatch((0.6, 1.7), 3.9, 3.9, boxstyle="round,pad=0.12", facecolor="#fef2f2", edgecolor="#dc2626", lw=1.6))
    ax.text(2.55, 5.15, "【失配】只有 180° 轴（正交/黄铁矿）", ha="center", fontsize=9.2, fontweight="bold", color="#b91c1c")
    ax.add_patch(Circle((2.55, 3.45), 1.0, facecolor="#fee2e2", edgecolor="#b91c1c", lw=1.5))
    ax.annotate("", xy=(3.45, 3.45), xytext=(1.65, 3.45), arrowprops=dict(arrowstyle="<->", color="#b91c1c", lw=2.2))
    ax.annotate("", xy=(2.55, 4.1), xytext=(2.55, 2.8), arrowprops=dict(arrowstyle="<->", color="#2563eb", lw=1.2))
    ax.text(2.55, 1.9, "经向紧、纬向松（两方向力不等）\n球面曲率锁死无法平衡，必变橄榄球", ha="center", fontsize=8.5)

    # Right: C3 / C4 / C6 -> Equal tangent tension -> Perfect sphere!
    ax.add_patch(FancyBboxPatch((5.5, 1.7), 3.9, 3.9, boxstyle="round,pad=0.12", facecolor="#ecfdf5", edgecolor="#16a34a", lw=1.6))
    ax.text(7.45, 5.15, "【成立】有 120°/90°/60° 高次轴", ha="center", fontsize=9.2, fontweight="bold", color="#15803d")
    ax.add_patch(Circle((7.45, 3.45), 1.0, facecolor="#dcfce7", edgecolor="#15803d", lw=1.6))
    for k in range(3):
        ang = k * 2 * np.pi / 3 + np.pi / 6
        ax.annotate("", xy=(7.45 + 0.9*np.cos(ang), 3.45 + 0.9*np.sin(ang)),
                    xytext=(7.45, 3.45), arrowprops=dict(arrowstyle="->", color="#15803d", lw=1.8))
    ax.text(7.45, 1.9, "三个方向呈120°对称互锁\n迫使球面各切向张力完全相等！", ha="center", fontsize=8.5)
    ax.text(5.0, 0.7, "这就是白云石虽掰不弯板，却能沿着 [0001] 120°三重轴完美吹成圆球的原因！",
            ha="center", fontsize=9.2, fontweight="bold", color="#15803d")

    # Panel 4: What is Chiral Scale-Breaking (Gyroid O vs O_h)?
    ax = axes[1, 1]
    ax.set_title("④ 刚补上的“手性破缺”：普通海绵 O_h vs. 螺旋晶格 Gyroid O", fontsize=11.2, fontweight="bold", pad=8)
    ax.add_patch(FancyBboxPatch((0.6, 1.7), 3.9, 3.9, boxstyle="round,pad=0.12", facecolor="#f8fafc", edgecolor="#475569", lw=1.6))
    ax.text(2.55, 5.15, "普通对称立方格 O_h（无手性）", ha="center", fontsize=9.4, fontweight="bold", color="#334155")
    for gx in [1.7, 2.55, 3.4]:
        ax.plot([gx, gx], [2.6, 4.3], color="#475569", lw=1.5)
    for gy in [2.6, 3.45, 4.3]:
        ax.plot([1.7, 3.4], [gy, gy], color="#475569", lw=1.5)
    ax.text(2.55, 1.9, "照镜子与原来一模一样\n顺时针拧(+D) = 逆时针拧(-D)", ha="center", fontsize=8.6)

    ax.add_patch(FancyBboxPatch((5.35, 1.7), 4.2, 3.9, boxstyle="round,pad=0.12", facecolor="#fdf2f8", edgecolor="#db2777", lw=1.6))
    ax.text(7.45, 5.15, "手性晶格 Gyroid O / 石英 D_3", ha="center", fontsize=9.1, fontweight="bold", color="#be185d")
    t_sp = np.linspace(0, 4*np.pi, 200)
    ax.plot(6.6 + 0.45*np.cos(t_sp), 2.55 + 1.8*(t_sp/(4*np.pi)), color="#db2777", lw=2.0)
    ax.plot(8.3 + 0.45*np.cos(t_sp), 2.55 + 1.8*(t_sp/(4*np.pi)), color="#db2777", lw=2.0)
    ax.text(7.45, 1.9, r"像螺丝扣自带左右旋向（晶格尺度 $\ell$）" + "\n顺螺纹拧(+D) ≠ 逆螺纹拧(-D)！", ha="center", fontsize=8.6)
    ax.text(5.0, 0.7, r"结论：计入晶格尺度 $\ell$ 后，32种晶体彻底区分（32 → 32），圆管扭转出现正反整流效应！",
            ha="center", fontsize=9.1, fontweight="bold", color="#be185d")

    guide_path = os.path.join(artifact_dir, "visual_intuition_guide.png")
    fig.savefig(guide_path, dpi=300)
    plt.close(fig)
    return guide_path


if __name__ == "__main__":
    out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
    os.makedirs(out_dir, exist_ok=True)
    p6 = make_fig6_chiral_publication(out_dir)
    print("Saved:", p6)
    if len(sys.argv) > 1:
        pg = make_plain_visual_guide(sys.argv[1])
        print("Saved guide:", pg)
