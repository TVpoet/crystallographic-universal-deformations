# Universal Deformations and Inhomogeneous Microstructures Across the 32 Crystallographic Point Groups

[![DOI](https://img.shields.io/badge/DOI-10.6084%2Fm9.figshare.35259847.v1-007ec6.svg)](https://doi.org/10.6084/m9.figshare.35259847.v1)
[![Manuscript PDF](https://img.shields.io/badge/Full_Paper-37--Page_PDF-B31B1B.svg)](manuscript/main.pdf)
[![Verification](https://img.shields.io/badge/mpmath_Verification-114%2F114_Passed_(115--175_Digits)-brightgreen.svg)](verification/)
[![License: MIT](https://img.shields.io/badge/Code_License-MIT-blue.svg)](LICENSE)
[![Paper License: CC BY 4.0](https://img.shields.io/badge/Paper_License-CC_BY_4.0-green.svg)](https://creativecommons.org/licenses/by/4.0/)

**Author:** Jinchang Liu (Beihang University)  
**Preprint DOI:** [`10.6084/m9.figshare.35259847.v1`](https://doi.org/10.6084/m9.figshare.35259847.v1)  
**Full Manuscript (37 pages, open access):** [`manuscript/main.pdf`](manuscript/main.pdf) | **LaTeX Source:** [`manuscript/main.tex`](manuscript/main.tex)

---

## Overview

In finite elasticity, **universal deformations**—deformations maintainable in static equilibrium without body forces for *every* constitutive law within a symmetry class (Ericksen, 1954, 1955)—provide the primary exact analytical benchmarks and constitutive testing protocols of continuum mechanics. Prior nonlinear anisotropic classifications covered 6 of the 32 crystallographic point groups (orthotropic and monoclinic solids) under Lie-symmetric fiber framings and centrosymmetric grade-1 continua.

This open-source repository provides the **complete symbolic proofs, projective Gröbner basis eliminations over** $`\mathbb{Q}(\sqrt{3})`$, **29 exact rational/algebraic non-admissibility vectors, 114 independent 115–175-digit `mpmath` cross-checks, volume-preserving finite-strain BVP solvers, and the full 37-page manuscript** establishing necessary and sufficient universality criteria across **all 32 crystallographic point groups** ($`\mathcal{P}_{32}`$) within Ericksen's Families 0–5 for:
1. **Grade-1 hyperelasticity** $`W = \hat{W}(\tilde{\mathbf{C}})`$ and **non-conservative grade-1 Cauchy elasticity** $`\tilde{\mathbf{S}} = \hat{\mathbf{S}}(\tilde{\mathbf{C}})`$;
2. **Toupin–Mindlin grade-2 strain-gradient hyperelasticity** $`W = \hat{W}(\tilde{\mathbf{C}}, \ell\tilde{\mathbf{G}})`$ capturing crystal chirality and polarity.

![Crystallographic Symmetry Hierarchy and Chiral Poynting Rectification](manuscript/figures/fig4_chiral_grade2_rectification_en.png)

---

## Key Mathematical & Physical Findings

### 1. The `7 → 11 → 32` Crystallographic Symmetry Resolution Hierarchy
- **Linear elasticity** ($`d = 2`$): Coalesces $`\mathcal{P}_{32}`$ into **7 crystal classes** (8 including $`\mathrm{O}(3)`$).
- **Grade-1 finite hyperelasticity & Cauchy elasticity** ($`d \ge 3`$): Degree-3 strain invariants split the 7 linear classes into **11 nonlinear Laue classes** $`\mathcal{L}_1,\dots,\mathcal{L}_{11}`$ (14 with $`C_{\infty h}, D_{\infty h}, \mathrm{O}(3)`$) — detaching hexagonal $`C_{6h}, D_{6h}`$ from transverse isotropy ($`c_\eta/C_{66} \approx 0.125`$ in single-crystal hcp magnesium) and splitting pyrite-type $`T_h`$ from high-cubic $`O_h`$ via $`K_1 = (a_1-a_2)(a_2-a_3)(a_3-a_1)`$.
- **Grade-2 strain-gradient hyperelasticity** ($`\ell > 0`$): Odd-parity third-order strain gradients $`\tilde{\mathbf{G}}`$ yield a faithful representation on $`\mathrm{Sym}_3 \oplus \mathcal{G}_3 \cong \mathbb{R}^{24}`$; by Artin's Galois theorem on $`\operatorname{Frac}(\mathbb{R}[V]^\Gamma) = \mathbb{R}(V)^\Gamma`$, all **32 crystallographic point groups** generate pairwise non-conjugate invariant rings.

### 2. Compressible Polycrystals & Family 0 Microstructures
- **Equitriaxial dilation** $`\mathbf{x} = \lambda\mathbf{R}_0\mathbf{X} + \mathbf{c}`$ is universal for arbitrary smooth 3D polycrystalline textures $`\mathbf{Q}(\mathbf{X}) \in \mathrm{SO}(3)`$ **if and only if** $`G \in \{T, T_h, T_d, O, O_h\}`$ at grade 1, narrowing at grade 2 along Voigt's piezoelectric boundary to the **three non-piezoelectric cubic groups** $`\{T_h, O, O_h\}`$ (piezoelectric $`\{T, T_d\}`$ fail with exact body-force residual $`[0, 0, 36]^T`$).
- Axial crystal classes ($`\mathcal{L}_4\text{--}\mathcal{L}_9`$) require a simultaneously **splay-free and bend-free** optic-axis director ($`\operatorname{Div}_{\mathbf{X}}\mathbf{N}_3 = 0`$, $`(\mathbf{N}_3\cdot\nabla_{\mathbf{X}})\mathbf{N}_3 = \mathbf{0}`$) with arbitrary 3D basal spin $`\psi(\mathbf{X})`$, whereas triclinic $`\mathcal{L}_1\,(C_i)`$ admits only uniform $`\mathbf{Q}_0`$.

### 3. Incompressible Selection Rules, Curvature Obstructions & Monolithic Collapse
- **Grade-1 curvilinear & Bouligand microstructures:** Cylindrical/planar Families 1–3 (carrying arbitrary 1D Bouligand twist $`\psi(X)`$ or $`\psi(R)`$) and Family 5 (requiring constant $`\psi_0`$) are universal **if and only if** the alignment axis lies in the two-fold Laue set $`\mathcal{A}_2(G_{\mathrm{Laue}})`$ (`0, 1, 3, 1, 5, 0, 3, 1, 7, 3, 9` across $`\mathcal{L}_1\text{--}\mathcal{L}_{11}`$). Spherical shell inflation/eversion (Family 4, carrying arbitrary 3D tangent gauges $`\psi(R,\Theta,\Phi)`$) selects higher-order axes $`\mathcal{A}_{\ge 3}(G_{\mathrm{Laue}})`$ (`0, 0, 0, 1, 1, 1, 1, 1, 1, 4, 7`).
- **Local-gauge curvature obstructions:** Positive Gaussian curvature on $`S^2`$ ($`\psi_{\vartheta\phi} - \psi_{\phi\vartheta} = \sin\vartheta \neq 0`$ at grade 1) and Cartan moving-frame octupolar prolongation of $`\operatorname{div}_{S^2}^2\mathbf{M}(\psi) = \mathbf{0}`$ ($`K|\boldsymbol{\omega}|^2(K + 3|\boldsymbol{\omega}|^2) = 0`$ at grade 2) rigorously rule out local 3D orientation gauges on inadmissible spherical axes.
- **Monolithic Cartesian single crystals** ($`\mathbf{Q}(\mathbf{X}) \equiv \mathbf{Q}_0`$): Lose **all** curvilinear Families 2, 3, 4, and 5 across all 32 point groups (a hexagonal $`D_{6h}`$ single-crystal tube fails stretched torsion at degree 3 and unstretched pure torsion at degree 6).
- **Grade-2 narrowing & chiral Poynting rectification:** Odd-parity hyperstresses narrow Families 1–3 to proper two-fold axes $`\mathcal{A}_2^+(G)`$ and spherical Family 4 to proper four-/six-fold axes $`\mathcal{A}_{4,6}^+(G)`$ (12 point groups), while unlocking closed-form odd-in-twist radial pressure drops and axial Poynting clamping forces across chiral point groups.

![Cubic Selection Sphere and Grand 11-Laue Taxonomy](manuscript/figures/fig1_cubic_selection_and_shell_en.png)
![Grand Crystallographic Classification and Basal Resonance](manuscript/figures/fig3_grand_taxonomy_and_resonance_en.png)

### 4. Volume-Preserving Finite-Strain BVP Benchmarks & Two-Scale Saint-Venant Layers
- **Grade-1 spherical shell zone BVP** ($`\max|\det\mathbf{F}-1| \le 8.9\times 10^{-16}`$): $`\langle 111\rangle`$-radial cubic shells (including coercive pyrite $`T_h`$) relax to exact analytical spheres to $`\le 1.75\times 10^{-14}`$, whereas reorienting pyrite $`T_h`$ to $`\langle 100\rangle`$-radial triggers $`0.05105\,R_a`$ non-spherical warping.
- **Grade-2 fourth-order chiral hollow-tube torsion BVP:** Resolves the microscopic $`\mathcal{O}(\ell)`$ Toupin fast hypertraction layer under lubricated platens ($`\mathbf{m}_0^\parallel = \mathbf{0}`$) versus the macroscopic $`\mathcal{O}(R_0)`$ collar layer, demonstrating $`\mathcal{O}(1/L)`$ global convergence and exponential mid-span recovery without hypertraction grips.

![Grade-1 Spherical Shell Zone and Bouligand Block Benchmarks](manuscript/figures/fig5_3d_solid_bvp_benchmarks_en.png)
![Grade-2 Chiral Hollow-Tube Torsion and Two-Scale Boundary Layers](manuscript/figures/fig6_grade2_chiral_bvp_en.png)

---

## Repository Structure

```text
├── manuscript/
│   ├── main.pdf                       # Full 37-page open-access paper
│   ├── main.tex                       # Complete Elsevier elsarticle LaTeX source
│   ├── references.bib                 # 59 verified bibliography entries
│   ├── table1_molien.tex              # Auto-exported Molien-Hilbert table (Table 1)
│   ├── table2_grade2_32groups.tex     # Auto-exported 32-group grade-2 table (Table 3)
│   ├── table4_counterexamples.tex     # Auto-exported 29 exact counterexamples (Table 4)
│   └── figures/                       # 300 dpi publication figures (Figs. 1-6)
├── src_symbolic/                      # Exact SymPy proofs, Gröbner elimination & table exporters
│   ├── all_crystal_classes_invariants.py
│   ├── cubic_invariants_and_stress.py
│   ├── compressible_and_family0_cubic.py
│   ├── incompressible_families_1_to_5_cubic.py
│   ├── tetragonal_trigonal_hexagonal_triclinic_proofs.py
│   ├── necessity_and_table_exporter.py
│   ├── chiral_grade2_universality.py
│   ├── grade2_32groups_classification.py
│   └── monolithic_and_table4_exporter.py
├── verification/                      # Independent 115-175-digit mpmath verifiers & BVP solvers
│   ├── mpmath_independent_verifier.py
│   ├── mpmath_all_classes_verifier.py
│   ├── mpmath_chiral_grade2_verifier.py
│   ├── mpmath_grade2_32groups_verifier.py
│   ├── bvp_3d_benchmark_and_renders.py
│   ├── grade2_chiral_tube_bvp.py
│   └── export_jmps_english_figures.py
└── results/                           # Theorem summaries & Chinese 300 dpi archival figures
    ├── THEOREM_GRAND_CRYSTALLOGRAPHIC_UNIVERSALITY.md
    └── THEOREM_CUBIC_UNIVERSALITY_CLASSIFICATION.md
```

---

## Quickstart: Reproduce Every Proof & 175-Digit Check

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the exact symbolic proofs & projective Gröbner eliminations (`SymPy`)
```bash
python src_symbolic/all_crystal_classes_invariants.py
python src_symbolic/cubic_invariants_and_stress.py
python src_symbolic/compressible_and_family0_cubic.py
python src_symbolic/incompressible_families_1_to_5_cubic.py
python src_symbolic/tetragonal_trigonal_hexagonal_triclinic_proofs.py
python src_symbolic/necessity_and_table_exporter.py
python src_symbolic/chiral_grade2_universality.py
python src_symbolic/grade2_32groups_classification.py
python src_symbolic/monolithic_and_table4_exporter.py
```

### 3. Run the 114 independent global-Cartesian multiprecision verifiers (`mpmath`, 115–175 digits)
All 74 admissible/exact-identity checks evaluate strictly below $`10^{-45}`$ ($`3.95\times 10^{-177}`$ to $`5.21\times 10^{-46}`$), separated by $`> 40`$ orders of magnitude from all 40 excluded/chirality-splitting checks ($`4.01\times 10^{-5}`$ to $`2.66\times 10^4`$):
```bash
python verification/mpmath_independent_verifier.py
python verification/mpmath_all_classes_verifier.py
python verification/mpmath_chiral_grade2_verifier.py
python verification/mpmath_grade2_32groups_verifier.py
```

### 4. Run the volume-preserving finite-strain BVP solvers & figure generators
```bash
python verification/bvp_3d_benchmark_and_renders.py
python verification/grade2_chiral_tube_bvp.py
python verification/export_jmps_english_figures.py
```

---

## 中文简介

本项目完整开源了 **Ericksen 普适变形族（Families 0–5）在全部 32 个晶体点群中的精确充要分类定理、符号代数证明与超高精度数值验证体系**（完整 37 页英文论文见 [`manuscript/main.pdf`](manuscript/main.pdf)，永久预印本 DOI：[`10.6084/m9.figshare.35259847.v1`](https://doi.org/10.6084/m9.figshare.35259847.v1)，中文定理归档与配图见 [`results/`](results/)）：
- **三级晶体弹性对称阶梯（`7 → 11 → 32`）**：严格证明 32 个晶体点群在线弹性、一阶非线性超弹性/Cauchy 弹性、二阶 Toupin–Mindlin 应变梯度超弹性中依次呈现 `7 → 11 → 32` 退简并；
- **曲率阻碍与微结构选择定则**：建立柱/板变形二重轴选择律 ($`\mathcal{A}_2`$ / $`\mathcal{A}_2^+`$)、球壳变形高次轴选择律 ($`\mathcal{A}_{\ge 3}`$ / $`\mathcal{A}_{4,6}^+`$)、高斯曲率与八极 Cartan 活动标架局部三维规范角不可能定理、以及笛卡尔单晶块体在弯曲/扭转/充气族中的全面破缺推论；
- **双重独立防伪验真**：`src_symbolic/` 精确符号化简与有理数/代数数反例生成 + `verification/` 零共享代码的 114 项 115–175 位 `mpmath` 全局笛卡尔坐标独立验真（容许分支残差全部 $`< 10^{-45}`$）。

---

## Citation

If you find these theorems, counterexamples, or verification scripts useful in your research, please cite:

```bibtex
@misc{Liu2026CrystallographicUniversal,
  author       = {Liu, Jinchang},
  title        = {Universal Deformations and Inhomogeneous Microstructures Across the 32 Crystallographic Point Groups Within {Ericksen's} Families},
  year         = {2026},
  publisher    = {Figshare},
  doi          = {10.6084/m9.figshare.35259847.v1},
  url          = {https://doi.org/10.6084/m9.figshare.35259847.v1},
  note         = {Open-source proofs and verification suite: https://github.com/TVpoet/crystallographic-universal-deformations}
}
```

## License

- **Source code (`src_symbolic/`, `verification/`):** Released under the [MIT License](LICENSE).
- **Manuscript, theorem documentation, and figures (`manuscript/`, `results/`):** Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
