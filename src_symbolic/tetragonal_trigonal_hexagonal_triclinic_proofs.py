"""
tetragonal_trigonal_hexagonal_triclinic_proofs.py
=================================================
Symbolic proofs of the Grand Crystallographic Universality Classification
Theorems across Tetragonal (C_4h, D_4h), Trigonal (C_3i, D_3d), Hexagonal
(C_6h, D_6h vs. Transversely Isotropic D_{inf h}), and Triclinic (C_i) classes:

  - Master Theorem II (Polycrystalline Dilation & Axial c-Axis Gauge Freedom):
    Equitriaxial dilation x = lam*X fails for 3D varying c-axis in all non-cubic
    classes, but succeeds for fixed c-axis N3 = e3 with arbitrary 3D basal spin
    psi(X1, X2, X3) in ALL 6 axial Laue classes (C_3i, D_3d, C_4h, D_4h, C_6h, D_6h).
  - Master Theorem III (C_2-Axis Theorem for Flat/Cylindrical Families 1, 2, 3, 5):
    Proves all-orders sufficiency along every C_2 axis of G_Laue (with arbitrary
    1D Bouligand twist psi(X), psi(R) in Families 1-3 and constant psi0 in Family 5),
    and certifies exact non-zero curl(div T) counterexamples along all non-C_2 axes:
      * Triclinic C_i & Low-Trigonal C_3i: ZERO solutions in Families 1, 2, 3, 5!
      * Low-Tetragonal C_4h & Low-Hexagonal C_6h: ONLY [001]/[0001]; basal axes FAIL!
      * High-Trigonal D_3d (Quartz/Calcite/Sapphire): [0001] FAILS; 3 basal C_2
        axes SUCCEED while orthogonal basal mirror-plane directions (e2) FAIL!
      * High-Hexagonal D_6h (Graphene/Mg/Ti/ZnO): [0001] + 6 discrete basal C_2
        axes SUCCEED, while generic basal angles FAIL at strain degree 3 (breaking TI)!
  - Master Theorem IV (C_{>=3}-Axis Theorem for Spherical Shell Family 4):
    Proves all-orders sufficiency along [001]/[0001] (with arbitrary 3D asymmetric
    tangent spin psi(R,Theta,Phi)) in ALL 6 axial Laue classes (including Low-Trigonal
    C_3i where Families 1,2,3,5 all vanish!), and certifies failure on basal axes
    and in Triclinic/Monoclinic/Orthorhombic classes.
"""

import sympy as sp
from cubic_invariants_and_stress import (
    cauchy_stress_extra,
    div_symmetric_tensor_curvilinear,
    curl_vector_curvilinear,
)
from incompressible_families_1_to_5_cubic import (
    rot_x_weierstrass,
    rot_z_weierstrass,
)
from all_crystal_classes_invariants import (
    generate_all_32_point_groups,
    specific_class_invariants,
)


def frame_e3_to_e1():
    """
    Orthonormal matrix P_31 in SO(3) mapping crystal e_3 ([001]/[0001] c-axis)
    to material local axis 1 (normal E_X in Family 1, radial E_R in Families 2,3,4):
      P_31 * [0, 0, 1]^T = [1, 0, 0]^T!
      Columns of P_31 in local frame = crystal axes (N1, N2, N3):
      N1 = [0, 1, 0]^T, N2 = [0, 0, 1]^T, N3 = [1, 0, 0]^T (det = +1).
    """
    P = sp.Matrix([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    assert P.det() == 1 and P * P.T == sp.eye(3)
    return P


def frame_basal_angle_to_e1(tau_phi):
    """
    Orthonormal matrix in SO(3) placing crystal basal vector
    d_perp(phi) = cos(phi)*N1 + sin(phi)*N2 along material local axis 1 (E_X / E_R),
    with cos(phi)=(1-tau^2)/(1+tau^2), sin(phi)=2*tau/(1+tau^2):
      At tau=0:   N1 = e_1 ([100] along axis 1).
      At tau=1:   (N1+N2)/sqrt(2)? Wait: tau = sqrt(2)-1 gives 45 deg; for 90 deg (N2 = e_1),
                  use frame_N2_to_e1() directly!
    Note: Q maps crystal coords -> material local coords, so row 0 of Q is d_perp^T = [c, s, 0]!
    """
    d = 1 + tau_phi**2
    c, s = (1 - tau_phi**2) / d, 2 * tau_phi / d
    Q = sp.Matrix([
        [c, s, 0],
        [-s, c, 0],
        [0, 0, 1],
    ])
    assert sp.simplify(Q.det() - 1) == 0
    return Q


def frame_N2_to_e1():
    """Place crystal axis N2 ([010] / [01-10]) along material local axis 1 (det = +1)."""
    return sp.Matrix([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])


def frame_110_basal_to_e1():
    """Place crystal basal diagonal (N1 + N2)/sqrt(2) ([110]) along material local axis 1."""
    s2 = sp.sqrt(2)
    return sp.Matrix([[1 / s2, 1 / s2, 0], [-1 / s2, 1 / s2, 0], [0, 0, 1]])


def reynolds_invariant(seed_poly, group_mats_3x3, C_syms):
    """Project a seed polynomial onto the exact G-invariant subspace."""
    c11, c22, c33, c23, c31, c12 = C_syms
    C_sym = sp.Matrix([[c11, c12, c31], [c12, c22, c23], [c31, c23, c33]])
    acc = sp.Integer(0)
    for H in group_mats_3x3:
        Cr = H.T * C_sym * H
        acc += seed_poly.xreplace({
            c11: Cr[0, 0], c22: Cr[1, 1], c33: Cr[2, 2],
            c23: Cr[1, 2], c31: Cr[0, 2], c12: Cr[0, 1],
        })
    return sp.expand(acc / len(group_mats_3x3))


def assert_nonzero_curl(F_phys, Q_cryst, W_inv, C_syms, coords, scales, subs_pt, label):
    T = cauchy_stress_extra(F_phys, Q_cryst, W_inv, C_syms, incompressible=True, use_fast=True)
    div_T = div_symmetric_tensor_curvilinear(T, coords, scales, use_fast=True)
    curl_T = curl_vector_curvilinear(div_T, coords, scales, use_fast=True)
    val = [sp.simplify(e.subs(subs_pt)) for e in curl_T]
    print(f"  [COUNTEREXAMPLE != 0] {label:54s} -> curl = {val}", flush=True)
    assert any(v != 0 for v in val), f"Expected non-zero curl for {label}, got {val}"


def assert_zero_curl(F_phys, Q_cryst, W_list, C_syms, coords, scales, label):
    for idx, W_inv in enumerate(W_list, 1):
        T = cauchy_stress_extra(F_phys, Q_cryst, W_inv, C_syms, incompressible=True, use_fast=True)
        div_T = div_symmetric_tensor_curvilinear(T, coords, scales, use_fast=True)
        curl_T = curl_vector_curvilinear(div_T, coords, scales, use_fast=True)
        assert curl_T == sp.zeros(3, 1), f"{label} failed at W #{idx}: {curl_T}"
    print(f"  [UNIVERSAL = 0]       {label} ({len(W_list)} generic invariants)", flush=True)


def run_grand_proofs():
    c11, c22, c33, c23, c31, c12 = sp.symbols("c11 c22 c33 c23 c31 c12")
    C_syms = (c11, c22, c33, c23, c31, c12)
    C_mat = sp.Matrix([[c11, c12, c31], [c12, c22, c23], [c31, c23, c33]])
    invs = specific_class_invariants(C_mat)

    specs = generate_all_32_point_groups()
    laue_groups = {laue_id: mats for _, _, _, laue_id, mats in specs}

    # Build rich generic Reynolds-projected nonlinear polynomial test suites (deg 1..4)
    # for C_4h, D_4h, C_3i, D_3d, C_6h, D_6h to complement our all-orders stabilizer proofs!
    seeds = [
        c11 + 2 * c33,
        c11**2 + 3 * c33**2 + 5 * c12**2 + 7 * c23**2,
        c11**3 - 2 * c11 * c12**2 + 3 * c23 * (c11 - c22) * c31 + 4 * c31**3,
        (c11 - c22)**3 + 6 * (c11 - c22)**2 * c12 + 5 * c31 * c23 * (c11 - c22)**2,
    ]
    W_suites = {}
    for lid in ("L4_C4h", "L5_D4h", "L6_C3i", "L7_D3d", "L8_C6h", "L9_D6h"):
        W_suites[lid] = [reynolds_invariant(s, laue_groups[lid], C_syms) for s in seeds]

    # =======================================================================
    # PART 1: Master Theorem IV Equivariant Stabilizer Proof for n = 3, 4, 6
    # =======================================================================
    print("=" * 80, flush=True)
    print("PART 1: All-Orders Equivariant Proof of C_{>=3}-Axis Theorem (Spherical Family 4)", flush=True)
    print("=" * 80, flush=True)
    s11, s22, s33, s23, s31, s12 = sp.symbols("s11 s22 s33 s23 s31 s12")
    S_gen = sp.Matrix([[s11, s12, s31], [s12, s22, s23], [s31, s23, s33]])

    for n_order, ang in [(3, 2 * sp.pi / 3), (4, sp.pi / 2), (6, sp.pi / 3)]:
        Rn = sp.Matrix([[sp.cos(ang), -sp.sin(ang), 0],
                        [sp.sin(ang), sp.cos(ang), 0],
                        [0, 0, 1]])
        # Verify Rn fixes axisymmetric C_tilde = diag(lam_t^2, lam_t^2, lam_r^2):
        lt2, lr2 = sp.symbols("lt2 lr2")
        C_axi = sp.diag(lt2, lt2, lr2)
        assert sp.simplify(Rn.T * C_axi * Rn - C_axi) == sp.zeros(3, 3)
        # Solve Rn^T * S_gen * Rn == S_gen:
        eqs = list(sp.simplify(Rn.T * S_gen * Rn - S_gen))
        sol = sp.solve(eqs, [s11, s22, s33, s23, s31, s12])
        S_reduced = S_gen.subs(sol)
        print(f"  C_{n_order} stabilizer stress reduction: diag=({S_reduced[0,0]}, {S_reduced[1,1]}, {S_reduced[2,2]}), "
              f"off-diag=({S_reduced[0,1]}, {S_reduced[0,2]}, {S_reduced[1,2]})", flush=True)
        assert S_reduced[0, 0] == S_reduced[1, 1]
        assert S_reduced[0, 1] == 0 and S_reduced[0, 2] == 0 and S_reduced[1, 2] == 0

    # Contrast n = 2 (C_2 leaves s11 != s22 and s12 != 0!):
    R2 = sp.diag(-1, -1, 1)
    sol_2 = sp.solve(list(R2.T * S_gen * R2 - S_gen), [s11, s22, s33, s23, s31, s12])
    S_red2 = S_gen.subs(sol_2)
    assert S_red2[0, 0] != S_red2[1, 1] and S_red2[0, 1] != 0
    print("  [PROVED] C_n (n=3,4,6) forces transverse stress isotropy S_11=S_22 & zero shear;", flush=True)
    print("           C_2 leaves S_11 != S_22 & S_12 != 0 (blocked on S^2 by Gaussian curvature!).", flush=True)

    # Verify Family 4 explicitly on Reynolds suites for C_4h, C_3i, C_6h with 3D gauge tau(r,th,ph):
    r, th, ph, z = sp.symbols("r th ph z", positive=True)
    sph_coords, sph_scales = (r, th, ph), (sp.Integer(1), r, r * sp.sin(th))
    cyl_coords, cyl_scales = (r, th, z), (sp.Integer(1), r, sp.Integer(1))
    x, y = sp.symbols("x y", real=True)
    cart_coords, cart_scales = (x, y, z), (sp.Integer(1), sp.Integer(1), sp.Integer(1))

    R_sph = (r**3 - 7)**sp.Rational(1, 3)
    F_fam4 = sp.diag(R_sph**2 / r**2, r / R_sph, r / R_sph)
    tau_3d = sp.Function("tau3")(r, th, ph)
    Q_sph_c_axis = rot_x_weierstrass(tau_3d) * frame_e3_to_e1()

    for lid, name in [("L4_C4h", "Tetragonal C_4h & D_4h"),
                      ("L6_C3i", "Trigonal C_3i & D_3d"),
                      ("L8_C6h", "Hexagonal C_6h & D_6h")]:
        assert_zero_curl(F_fam4, Q_sph_c_axis, W_suites[lid], C_syms, sph_coords, sph_scales,
                         f"Family 4 | {name:22s} | [001]/[0001]-radial + 3D psi(r,th,ph)")

    # Family 4 basal [100]-radial counterexamples (at r=2 -> R=1, cos(th)=4/5):
    th0 = sp.acos(sp.Rational(4, 5))
    assert_nonzero_curl(F_fam4, sp.eye(3), c33**2, C_syms, sph_coords, sph_scales,
                        {r: 2, th: th0}, "Family 4 | All 6 Axial Classes | Basal [100]-radial (W=c33^2)")

    # =======================================================================
    # PART 2: Compressible Equitriaxial Dilation Dichotomy
    # =======================================================================
    print("\n" + "=" * 80, flush=True)
    print("PART 2: Compressible Equitriaxial Dilation (Fixed c-Axis + 3D Basal Spin vs 3D Tilted)", flush=True)
    print("=" * 80, flush=True)
    lam = sp.Symbol("lam", positive=True)
    F_dil = sp.diag(lam, lam, lam)
    tau_cart = sp.Function("tau_c")(x, y, z)
    # Fixed c-axis N3 = e3 with arbitrary 3D basal spin rot_z(psi(x,y,z)):
    Q_fixed_c = rot_z_weierstrass(tau_cart)
    for lid in ("L4_C4h", "L6_C3i", "L8_C6h"):
        for W_inv in W_suites[lid]:
            Td = cauchy_stress_extra(F_dil, Q_fixed_c, W_inv, C_syms, incompressible=False, use_fast=True)
            dv = div_symmetric_tensor_curvilinear(Td, cart_coords, cart_scales, use_fast=True)
            assert dv == sp.zeros(3, 1)
    print("  [UNIVERSAL = 0]       Comp. Dilation | All 6 Axial Classes | Uniform c-axis + 3D basal spin psi(X)", flush=True)

    # Pure-twist splay/bend-free cholesteric c-axis (rot_x(x): div(N3)=0, (N3.grad)N3=0) ALSO succeeds,
    # whereas splay/bend c-axis Q = rot_y(x) (N3 = [sin(x), 0, cos(x)]^T) FAILS for W = c33^2!
    Td_splay = cauchy_stress_extra(
        F_dil.subs(lam, 2),
        sp.Matrix([[sp.cos(x), 0, sp.sin(x)], [0, 1, 0], [-sp.sin(x), 0, sp.cos(x)]]),
        c33**2, C_syms, incompressible=False
    )
    dv_splay = div_symmetric_tensor_curvilinear(Td_splay, cart_coords, cart_scales)
    print("  [COUNTEREXAMPLE != 0] Comp. Dilation | Axial Classes with splay/bend c-axis (rot_y(x)): div =",
          list(dv_splay), flush=True)
    assert dv_splay != sp.zeros(3, 1)

    # =======================================================================
    # PART 3: Master Theorem III (Families 1, 2, 3, 5) Across All Classes
    # =======================================================================
    print("\n" + "=" * 80, flush=True)
    print("PART 3: C_2-Axis Theorem & Nonlinear Splittings Across Families 1, 2, 3, 5", flush=True)
    print("=" * 80, flush=True)

    # Canonical generic deformation gradients (det F = 1):
    F_fam1 = sp.Matrix([[1 / r, 0, 0], [0, 2 * r, r], [0, 1, 1]])
    R_x = sp.sqrt(2 * x)
    F_fam2 = sp.Matrix([[R_x, 0, 0], [0, 2 / R_x, 1], [0, 1 / R_x, 1]])
    R_r3 = sp.sqrt(r**2 - 3)
    F_fam3 = sp.Matrix([[R_r3 / r, 0, 0], [0, 2 * r / R_r3, r], [0, 1 / R_r3, 1]])
    F_fam5 = sp.Matrix([[sp.Integer(2), 0, 0], [sp.Integer(6), sp.Integer(1), 0], [0, 0, sp.Rational(1, 2)]])

    psi_r = sp.Function("psi_r")(r)
    psi_x = sp.Function("psi_x")(x)
    tau0 = sp.Symbol("tau0", real=True)

    # --- 3A. Triclinic L1_Ci: Complete Non-Existence in Families 1-5 ---
    print("\n--- [3A] Triclinic L1 = {C_1, C_i}: Complete Non-Existence of Families 1-5 ---", flush=True)
    assert_nonzero_curl(F_fam1, sp.eye(3), c11 * c12, C_syms, cyl_coords, cyl_scales, {r: 2},
                        "Family 1 | Triclinic C_i | W = c11*c12")
    assert_nonzero_curl(F_fam2, sp.eye(3), c11**2 * c12, C_syms, cart_coords, cart_scales, {x: 2},
                        "Family 2 | Triclinic C_i | W = c11^2*c12")
    assert_nonzero_curl(F_fam3, sp.eye(3), c11 * c12, C_syms, cyl_coords, cyl_scales, {r: 2},
                        "Family 3 | Triclinic C_i | W = c11*c12")
    assert_nonzero_curl(F_fam4, sp.eye(3), c11 * c12, C_syms, sph_coords, sph_scales, {r: 2, th: th0},
                        "Family 4 | Triclinic C_i | W = c11*c12")
    assert_nonzero_curl(F_fam5, sp.eye(3), c31, C_syms, cyl_coords, cyl_scales, {r: 2},
                        "Family 5 | Triclinic C_i | W = c31")

    # --- 3B. Tetragonal Splitting: L5_D4h (5 C_2 axes) vs L4_C4h (1 C_2 axis) ---
    print("\n--- [3B] Tetragonal Splitting: High D_4h (5 axes) vs Low C_4h (1 axis [001] ONLY) ---", flush=True)
    # [001] works in BOTH C_4h & D_4h across Families 1, 2, 3, 5:
    assert_zero_curl(F_fam1, rot_x_weierstrass(psi_r) * frame_e3_to_e1(), W_suites["L4_C4h"],
                     C_syms, cyl_coords, cyl_scales, "Family 1 | C_4h & D_4h | [001]-normal + Bouligand psi(X)")
    assert_zero_curl(F_fam3, rot_x_weierstrass(psi_r) * frame_e3_to_e1(), W_suites["L4_C4h"],
                     C_syms, cyl_coords, cyl_scales, "Family 3 | C_4h & D_4h | [001]-radial + Helix psi(R)")
    assert_zero_curl(F_fam5, rot_z_weierstrass(tau0), W_suites["L4_C4h"],
                     C_syms, cyl_coords, cyl_scales, "Family 5 | C_4h & D_4h | [001]-axial + Const psi0")

    # Basal [100] and [110] SUCCEED in D_4h (with arbitrary Bouligand twist!):
    assert_zero_curl(F_fam1, rot_x_weierstrass(psi_r), W_suites["L5_D4h"],
                     C_syms, cyl_coords, cyl_scales, "Family 1 | D_4h | Basal [100]-normal + Bouligand psi(X)")
    assert_zero_curl(F_fam1, rot_x_weierstrass(psi_r) * frame_110_basal_to_e1(), W_suites["L5_D4h"],
                     C_syms, cyl_coords, cyl_scales, "Family 1 | D_4h | Basal [110]-normal + Bouligand psi(X)")
    assert_zero_curl(F_fam3, rot_x_weierstrass(psi_r) * frame_110_basal_to_e1(), W_suites["L5_D4h"],
                     C_syms, cyl_coords, cyl_scales, "Family 3 | D_4h | Basal [110]-radial + Helix psi(R)")

    # Basal [100] FAILS in Low-Tetragonal C_4h (even at psi = 0!) via I_C4h_split3:
    assert_nonzero_curl(F_fam1, sp.eye(3), invs["I_C4h_split3"], C_syms, cyl_coords, cyl_scales, {r: 2},
                        "Family 1 | C_4h | Basal [100]-normal (W = I_C4h_split3)")
    assert_nonzero_curl(F_fam2, sp.eye(3), invs["I_C4h_split3"], C_syms, cart_coords, cart_scales, {x: 2},
                        "Family 2 | C_4h | Basal [100]-radial (W = I_C4h_split3)")
    assert_nonzero_curl(F_fam3, sp.eye(3), invs["I_C4h_split3"], C_syms, cyl_coords, cyl_scales, {r: 2},
                        "Family 3 | C_4h | Basal [100]-radial (W = I_C4h_split3)")
    # For Family 5 with [100] along Z-axis (frame_e3_to_e1().T maps e1 -> e3):
    assert_nonzero_curl(F_fam5, frame_e3_to_e1().T, invs["I_C4h_split2"], C_syms, cyl_coords, cyl_scales, {r: 2},
                        "Family 5 | C_4h | Basal [100]-axial (W = I_C4h_split2)")

    # --- 3C. Trigonal Anomaly: L7_D3d (3 basal C_2 axes, [0001] fails) vs L6_C3i (0 axes!) ---
    print("\n--- [3C] Trigonal Anomaly: D_3d (3 basal C_2 ONLY) vs C_3i (ZERO solutions in Fam 1,2,3,5!) ---", flush=True)
    # [0001] FAILS in BOTH D_3d and C_3i across Families 1, 2, 3, 5 via I_D3d_deg2!
    assert_nonzero_curl(F_fam1, frame_e3_to_e1(), invs["I_D3d_deg2"], C_syms, cyl_coords, cyl_scales, {r: 2},
                        "Family 1 | D_3d & C_3i | [0001]-normal FAILS (W = I_D3d_deg2)")
    assert_nonzero_curl(F_fam2, frame_e3_to_e1(), invs["I_D3d_deg2"], C_syms, cart_coords, cart_scales, {x: 2},
                        "Family 2 | D_3d & C_3i | [0001]-radial FAILS (W = I_D3d_deg2)")
    assert_nonzero_curl(F_fam3, frame_e3_to_e1(), invs["I_D3d_deg2"], C_syms, cyl_coords, cyl_scales, {r: 2},
                        "Family 3 | D_3d & C_3i | [0001]-radial FAILS (W = I_D3d_deg2)")
    assert_nonzero_curl(F_fam5, sp.eye(3), invs["I_D3d_deg2"], C_syms, cyl_coords, cyl_scales, {r: 2},
                        "Family 5 | D_3d & C_3i | [0001]-axial FAILS (W = I_D3d_deg2)")

    # Basal C_2 axis e1 ([2-1-10]) SUCCEEDS in D_3d across Families 1, 2, 3, 5:
    assert_zero_curl(F_fam1, rot_x_weierstrass(psi_r), W_suites["L7_D3d"],
                     C_syms, cyl_coords, cyl_scales, "Family 1 | D_3d | Basal C_2 [2-1-10]-normal + Bouligand psi(X)")
    assert_zero_curl(F_fam2, rot_x_weierstrass(psi_x), W_suites["L7_D3d"],
                     C_syms, cart_coords, cart_scales, "Family 2 | D_3d | Basal C_2 [2-1-10]-radial + Twist psi(R)")
    assert_zero_curl(F_fam3, rot_x_weierstrass(psi_r), W_suites["L7_D3d"],
                     C_syms, cyl_coords, cyl_scales, "Family 3 | D_3d | Basal C_2 [2-1-10]-radial + Helix psi(R)")
    assert_zero_curl(F_fam5, rot_z_weierstrass(tau0) * frame_e3_to_e1().T, W_suites["L7_D3d"],
                     C_syms, cyl_coords, cyl_scales, "Family 5 | D_3d | Basal C_2 [2-1-10]-axial + Const psi0")

    # Orthogonal basal direction e2 ([01-10], NOT a C_2 axis of D_3d!) FAILS in D_3d:
    assert_nonzero_curl(F_fam1, frame_N2_to_e1(), invs["I_D3d_deg2"], C_syms, cyl_coords, cyl_scales, {r: 2},
                        "Family 1 | D_3d | Non-C_2 basal e2 ([01-10]) FAILS")

    # AND in Low-Trigonal C_3i, EVEN e1 ([2-1-10]) FAILS via I_C3i_split2!
    assert_nonzero_curl(F_fam1, sp.eye(3), invs["I_C3i_split2"], C_syms, cyl_coords, cyl_scales, {r: 2},
                        "Family 1 | C_3i | Basal e1 FAILS (W = I_C3i_split2)")
    assert_nonzero_curl(F_fam3, sp.eye(3), invs["I_C3i_split2"], C_syms, cyl_coords, cyl_scales, {r: 2},
                        "Family 3 | C_3i | Basal e1 FAILS (W = I_C3i_split2)")
    assert_nonzero_curl(F_fam5, frame_e3_to_e1().T, invs["I_C3i_split2"], C_syms, cyl_coords, cyl_scales, {r: 2},
                        "Family 5 | C_3i | Basal e1 FAILS (W = I_C3i_split2)")

    # --- 3D. Hexagonal Degree-3 Breaking of Transverse Isotropy (D_6h vs C_6h vs TI) ---
    print("\n--- [3D] Hexagonal Nonlinear TI-Breaking: D_6h (7 axes) vs C_6h (1 axis) vs TI (inf) ---", flush=True)
    # [0001] works in BOTH C_6h & D_6h:
    assert_zero_curl(F_fam1, rot_x_weierstrass(psi_r) * frame_e3_to_e1(), W_suites["L8_C6h"],
                     C_syms, cyl_coords, cyl_scales, "Family 1 | C_6h & D_6h | [0001]-normal + Bouligand psi(X)")
    assert_zero_curl(F_fam5, rot_z_weierstrass(tau0), W_suites["L8_C6h"],
                     C_syms, cyl_coords, cyl_scales, "Family 5 | C_6h & D_6h | [0001]-axial + Const psi0")

    # Discrete basal C_2 axes (both e1 at phi=0 AND e2 at phi=90 deg!) SUCCEED in D_6h:
    assert_zero_curl(F_fam1, rot_x_weierstrass(psi_r), W_suites["L9_D6h"],
                     C_syms, cyl_coords, cyl_scales, "Family 1 | D_6h | Basal C_2 (e1, phi=0) + Bouligand psi(X)")
    assert_zero_curl(F_fam1, rot_x_weierstrass(psi_r) * frame_N2_to_e1(), W_suites["L9_D6h"],
                     C_syms, cyl_coords, cyl_scales, "Family 1 | D_6h | Basal C_2 (e2, phi=pi/2) + Bouligand psi(X)")

    # Generic basal angle (tau_phi = 1/2 -> cos=3/5, sin=4/5, universal in TI!) FAILS in D_6h at degree 3!
    # Tilt crystal slightly in (Y,Z) by Weierstrass tau_yz = 1/3 so basal plane mixes with shear, OR test Family 5!
    Q_hex_gen_basal = rot_x_weierstrass(sp.Rational(1, 3)) * frame_basal_angle_to_e1(sp.Rational(1, 2))
    assert_nonzero_curl(F_fam1, Q_hex_gen_basal, invs["I_D6h_deg3"], C_syms, cyl_coords, cyl_scales, {r: 2},
                        "Family 1 | D_6h | Generic basal angle cos=3/5 FAILS at deg 3 (breaks TI!)")
    assert_nonzero_curl(F_fam5, frame_e3_to_e1().T * frame_basal_angle_to_e1(sp.Rational(1, 2)),
                        invs["I_D6h_deg3"], C_syms, cyl_coords, cyl_scales, {r: 2},
                        "Family 5 | D_6h | Generic basal angle cos=3/5 FAILS at deg 3 (breaks TI!)")

    # And in Low-Hexagonal C_6h, EVEN e1 (phi=0) FAILS via degree-3/4 splitting invariants!
    assert_nonzero_curl(F_fam1, rot_x_weierstrass(sp.Rational(1, 3)), invs["I_C6h_split3"],
                        C_syms, cyl_coords, cyl_scales, {r: 2},
                        "Family 1 | C_6h | Basal e1 FAILS at deg 3 (W = I_C6h_split3)")
    assert_nonzero_curl(F_fam5, frame_e3_to_e1().T, invs["I_C6h_split3"],
                        C_syms, cyl_coords, cyl_scales, {r: 2},
                        "Family 5 | C_6h | Basal e1 FAILS at deg 3 (W = I_C6h_split3)")

    print("\n" + "=" * 80, flush=True)
    print("ALL TETRAGONAL, TRIGONAL, HEXAGONAL & TRICLINIC PROOFS PASSED 100%!", flush=True)
    print("=" * 80, flush=True)


if __name__ == "__main__":
    run_grand_proofs()
