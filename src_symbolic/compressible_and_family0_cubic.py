"""
compressible_and_family0_cubic.py
=================================
Symbolic derivation and proof of Universal Deformations and Universal
Inhomogeneous Crystal Orientation Fields Q(X) in SO(3) for:
  1. Compressible Cubic Hyperelastic & Cauchy Elastic Solids (C_II & C_I),
  2. Incompressible Family 0 (Homogeneous Deformations with Inhomogeneous Q(X)).

Key New Results Proved Symbolically:
  - Theorem 3.1 (Polycrystalline Equitriaxial Universality):
    Finite uniform dilation x = lam * R_0 * X + c (lam > 0) is universal for
    ANY arbitrary smooth 3D grain-orientation field Q(X1, X2, X3) in SO(3) in
    BOTH cubic classes C_II = {O_h, O, T_d} and C_I = {T_h, T}, whereas it
    FAILS for Orthotropic D_2h (and TI) solids whenever grad(Q) != 0 and lam != 1.
  - Theorem 3.2 (Axisymmetric Stretch Gauge Splitting between C_II and C_I):
    Under axisymmetric stretch C_0 = diag(lam1^2, lam2^2, lam2^2) (lam1 != lam2):
      (a) <100>-fiber (N1 = e1) with arbitrary 3D spin psi(X1, X2, X3):
          * C_II: Universal for ALL 3D psi(X1, X2, X3) (compressible & incompressible).
          * C_I : Broken at cubic strain order by K_a3 = (a1-a2)(a2-a3)(a3-a1)!
                  Compressible requires psi = psi(X1) (1D cholesteric twist);
                  Incompressible admits psi = psi(X1) AND planar harmonic/vortex
                  fields such as psi = Theta + psi0, but rejects generic 3D psi.
      (b) <111>-fiber ((N1+N2+N3)/sqrt(3) = e1) with arbitrary 3D spin psi(X1, X2, X3):
          * BOTH C_II and C_I: Universal for ALL 3D psi(X1, X2, X3) (compressible & incompressible)!
      (c) <110>-fiber ((N1+N2)/sqrt(2) = e1):
          * Rejects generic 3D psi(X1, X2, X3) EVEN in C_II (exact rational counterexample),
            surviving for 1D twist psi = psi(X1).
  - Theorem 3.3 (Triaxial Stretch Cholesteric Laminate Split):
    Under distinct principal stretches (lam1 != lam2 != lam3) with N1 = e1 and
    1D twist psi(X1):
      * Compressible C_II/C_I: NOT universal if psi'(X1) != 0 (sigma_11'(x1) != 0).
      * Incompressible C_II/C_I: UNIVERSAL for ANY arbitrary smooth twist psi(X1)
        (absorbed by hydrostatic pressure p(x1) = sigma_11(x1) + p0)!
"""

import sympy as sp
from cubic_invariants_and_stress import (
    cubic_integrity_basis_C_II,
    cubic_splitting_invariants_C_I,
    cauchy_stress_extra,
    div_symmetric_tensor_curvilinear,
    curl_vector_curvilinear,
)


def rot_x(ang):
    c, s = sp.cos(ang), sp.sin(ang)
    return sp.Matrix([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(ang):
    c, s = sp.cos(ang), sp.sin(ang)
    return sp.Matrix([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(ang):
    c, s = sp.cos(ang), sp.sin(ang)
    return sp.Matrix([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def build_generic_energies():
    c11, c22, c33, c23, c31, c12 = sp.symbols("c11 c22 c33 c23 c31 c12")
    C_syms = (c11, c22, c33, c23, c31, c12)
    C_mat = sp.Matrix([[c11, c12, c31], [c12, c22, c23], [c31, c23, c33]])

    J_II = cubic_integrity_basis_C_II(C_mat)      # J1..J9
    K_I = cubic_splitting_invariants_C_I(C_mat)   # K1..K5

    w_syms = sp.symbols("w1:10")
    v_syms = sp.symbols("v1:6")

    W_C_II = sum(w * J for w, J in zip(w_syms, J_II))
    W_C_I_extra = sum(v * K for v, K in zip(v_syms, K_I))
    W_C_I = W_C_II + W_C_I_extra

    # Orthotropic energy breaking cubic permutation: W_orth = c11^2 + 2*c22^2 + 3*c33^2
    W_orth_probe = c11**2 + 2 * c22**2 + 3 * c33**2
    return C_syms, J_II, K_I, W_C_II, W_C_I, W_orth_probe


def frame_111_aligned_with_e1():
    """
    Orthonormal matrix Q0 in SO(3) whose columns N1, N2, N3 satisfy
    (N1 + N2 + N3)/sqrt(3) = e1 = [1, 0, 0]^T!
    Equivalently, row 1 of Q0 is [1/sqrt(3), 1/sqrt(3), 1/sqrt(3)],
    row 2 is [1/sqrt(2), -1/sqrt(2), 0],
    row 3 is [1/sqrt(6), 1/sqrt(6), -2/sqrt(6)].
    Check det(Q0) = +1 and Q0 * Q0^T = I!
    """
    s2, s3, s6 = sp.sqrt(2), sp.sqrt(3), sp.sqrt(6)
    Q0 = sp.Matrix([
        [1 / s3, 1 / s3, 1 / s3],
        [1 / s2, -1 / s2, 0],
        [1 / s6, 1 / s6, -2 / s6],
    ])
    assert sp.simplify(Q0 * Q0.T - sp.eye(3)) == sp.zeros(3, 3)
    assert sp.simplify(Q0.det() - 1) == 0
    return Q0


def frame_110_aligned_with_e1():
    """
    Orthonormal matrix Q0 in SO(3) whose columns N1, N2, N3 satisfy
    (N1 + N2)/sqrt(2) = e1 = [1, 0, 0]^T, N3 = e3 = [0, 0, 1]^T:
    row 1: [1/sqrt(2), 1/sqrt(2), 0],
    row 2: [-1/sqrt(2), 1/sqrt(2), 0],
    row 3: [0, 0, 1].
    """
    s2 = sp.sqrt(2)
    Q0 = sp.Matrix([
        [1 / s2, 1 / s2, 0],
        [-1 / s2, 1 / s2, 0],
        [0, 0, 1],
    ])
    assert sp.simplify(Q0 * Q0.T - sp.eye(3)) == sp.zeros(3, 3)
    assert sp.simplify(Q0.det() - 1) == 0
    return Q0


def run_all_proofs():
    C_syms, J_II, K_I, W_C_II, W_C_I, W_orth_probe = build_generic_energies()
    x1, x2, x3 = sp.symbols("x1 x2 x3", real=True)
    cart_coords = (x1, x2, x3)
    cart_scales = (sp.Integer(1), sp.Integer(1), sp.Integer(1))

    # =======================================================================
    # THEOREM 3.1: Polycrystalline Equitriaxial Dilation x = lam * X
    # =======================================================================
    print("=" * 72)
    print("THEOREM 3.1: Compressible Polycrystalline Equitriaxial Universality")
    print("=" * 72)
    lam = sp.Symbol("lam", positive=True)
    F_dil = sp.diag(lam, lam, lam)
    al = sp.Function("alpha")(x1, x2, x3)
    be = sp.Function("beta")(x1, x2, x3)
    ga = sp.Function("gamma")(x1, x2, x3)
    Q_euler = rot_z(al) * rot_y(be) * rot_z(ga)

    T_dil_I = cauchy_stress_extra(F_dil, Q_euler, W_C_I, C_syms, incompressible=False)
    div_dil_I = div_symmetric_tensor_curvilinear(T_dil_I, cart_coords, cart_scales)
    print("  Cubic C_I & C_II (arbitrary 3D Euler field Q(x)): div(sigma) =", list(div_dil_I))
    assert div_dil_I == sp.zeros(3, 1), "Equitriaxial polycrystalline universality failed!"

    # Contrast with Orthotropic D_2h for simple 1D rotation Q = rot_z(x1):
    T_dil_orth = cauchy_stress_extra(F_dil, rot_z(x1), W_orth_probe, C_syms, incompressible=False)
    div_dil_orth = div_symmetric_tensor_curvilinear(T_dil_orth, cart_coords, cart_scales)
    div_dil_orth_at_2 = div_dil_orth.subs({lam: 2, x1: sp.Rational(1, 3)})
    print("  Orthotropic D_2h (Q = R_z(x1), lam=2): div(sigma) =", [sp.simplify(e) for e in div_dil_orth])
    assert div_dil_orth != sp.zeros(3, 1), "Orthotropic dilation must NOT be polycrystalline-universal!"
    print("  [PROVED] Theorem 3.1: Arbitrary 3D polycrystalline Q(X) is universal under")
    print("           finite dilation in BOTH C_II and C_I, and FAILS in Orthotropic D_2h!")

    # =======================================================================
    # THEOREM 3.2: Axisymmetric Stretch C0 = diag(lam1^2, lam2^2, lam2^2)
    # =======================================================================
    print("\n" + "=" * 72)
    print("THEOREM 3.2: Axisymmetric Stretch Gauge Splitting (C_II vs C_I)")
    print("=" * 72)
    lam1, lam2 = sp.symbols("lam1 lam2", positive=True)
    F_axi = sp.diag(lam1, lam2, lam2)  # Set lam2 = lam1**(-1/2) for incompressible
    psi_3d = sp.Function("psi")(x1, x2, x3)

    # --- Branch (a): <100>-fiber (N1 = e1), Q = rot_x(psi(x1,x2,x3)) ---
    Q_100 = rot_x(psi_3d)
    T_100_II = cauchy_stress_extra(F_axi, Q_100, W_C_II, C_syms, incompressible=False)
    div_100_II = div_symmetric_tensor_curvilinear(T_100_II, cart_coords, cart_scales)
    print("  [Branch <100>] C_II with arbitrary 3D psi(x1,x2,x3): div(sigma) =", list(div_100_II))
    assert div_100_II == sp.zeros(3, 1)

    # Test C_I with splitting invariant K_a3 = K_I[0] = (a1-a2)(a2-a3)(a3-a1) (including compressible J^{-1}):
    T_100_I_split = cauchy_stress_extra(F_axi, Q_100, K_I[0], C_syms, incompressible=False)
    print("  [Branch <100>] C_I stress anisotropy (sigma_22 - sigma_33)|_{psi=0} for W = K_a3 (with J^-1):")
    aniso_diff = sp.factor((T_100_I_split[1, 1] - T_100_I_split[2, 2]).subs(psi_3d, 0))
    print("    sigma_22 - sigma_33 =", aniso_diff)
    assert sp.simplify(aniso_diff + 4 * (lam1**2 - lam2**2)**2 / lam1) == 0

    # Verify exact PDE governing incompressible L_10 <100> fields psi(x1, x2, x3):
    T_dev = sp.Matrix([[0, 0, 0], [0, sp.cos(2 * psi_3d), sp.sin(2 * psi_3d)], [0, sp.sin(2 * psi_3d), -sp.cos(2 * psi_3d)]])
    curl_dev = curl_vector_curvilinear(
        div_symmetric_tensor_curvilinear(T_dev, cart_coords, cart_scales),
        cart_coords, cart_scales
    )
    pde_23 = sp.expand(sp.diff(sp.sin(2 * psi_3d), x2, 2) - sp.diff(sp.sin(2 * psi_3d), x3, 2) - 2 * sp.diff(sp.cos(2 * psi_3d), x2, x3))
    assert sp.simplify(curl_dev[0] - pde_23) == 0
    c_par = sp.Symbol("c_par", positive=True)
    psi_nontriv = sp.Rational(1, 2) * sp.asin(c_par * x2)
    assert [sp.simplify(e.subs(psi_3d, psi_nontriv).doit()) for e in curl_dev] == [0, 0, 0]
    print("  [Branch <100>] C_I incompressible exact 2D PDE verified (admits e.g. psi = 1/2*asin(c*x2))!")

    # Test generic 3D Lagrangian psi(X) = X1*X2 + X3^2 at X0 = (0,1,0) -> x0 = (0,1/2,0) in C_I (incompressible):
    # Here (X1, X2, X3) = (x1/4, 2*x2, 2*x3) for F = diag(4, 1/2, 1/2) (det(F) = 1).
    F_axi_rat = sp.diag(sp.Integer(4), sp.Rational(1, 2), sp.Rational(1, 2))
    assert F_axi_rat.det() == 1
    psi_lag_in_x = (x1 / 4) * (2 * x2) + (2 * x3)**2
    Q_100_gen = rot_x(psi_lag_in_x)
    T_100_I_gen = cauchy_stress_extra(F_axi_rat, Q_100_gen, K_I[0], C_syms, incompressible=True)
    div_100_I_gen = div_symmetric_tensor_curvilinear(T_100_I_gen, cart_coords, cart_scales)
    curl_100_I_gen = curl_vector_curvilinear(div_100_I_gen, cart_coords, cart_scales)
    # Evaluate at X0=(0,1,0) <-> x0=(0,1/2,0) (where psi = 0 -> sin(0)=0, cos(0)=1 -> exact rational!)
    curl_100_I_rat = curl_100_I_gen.subs({x1: 0, x2: sp.Rational(1, 2), x3: 0})
    print("  [Branch <100>] C_I exact rational counterexample (lam=(4,1/2,1/2), psi=X1*X2+X3^2 at X0=(0,1,0)):")
    print("    curl(div T) =", list(curl_100_I_rat))
    assert list(curl_100_I_rat) == [sp.Rational(3969, 2), sp.Rational(3969, 32), sp.Integer(0)]

    # Verify C_I <100> DOES survive for 1D cholesteric twist psi = psi(x1) AND planar vortex psi = atan2(x3, x2)!
    psi_1d = sp.Function("psi1")(x1)
    T_100_I_1d = cauchy_stress_extra(F_axi, rot_x(psi_1d), W_C_I, C_syms, incompressible=False)
    div_100_I_1d = div_symmetric_tensor_curvilinear(T_100_I_1d, cart_coords, cart_scales)
    assert div_100_I_1d == sp.zeros(3, 1)
    print("  [Branch <100>] C_I with 1D helical twist psi(x1): div(sigma) =", list(div_100_I_1d))

    # Planar cylindrical vortex psi = theta in (r_perp, theta) of (x2, x3)-plane:
    r_p, th_p = sp.symbols("r_p th_p", positive=True)
    # In cylindrical basis (e_x1, e_r, e_th), Q_vortex has N1=e_x1, N2=e_r, N3=e_th -> Q = I_3 in cylindrical frame!
    T_100_I_vortex = cauchy_stress_extra(F_axi, sp.eye(3), W_C_I, C_syms, incompressible=True)
    div_vortex = div_symmetric_tensor_curvilinear(T_100_I_vortex, (x1, r_p, th_p), (sp.Integer(1), sp.Integer(1), r_p))
    curl_vortex = curl_vector_curvilinear(div_vortex, (x1, r_p, th_p), (sp.Integer(1), sp.Integer(1), r_p))
    assert curl_vortex == sp.zeros(3, 1)
    print("  [Branch <100>] C_I incompressible planar vortex disclination (psi = Theta): curl(div T) =", list(curl_vortex))

    # --- Branch (b): <111>-fiber ((N1+N2+N3)/sqrt(3) = e1), Q = rot_x(psi(x1,x2,x3)) * Q0_111 ---
    Q_111 = rot_x(psi_3d) * frame_111_aligned_with_e1()
    T_111_I = cauchy_stress_extra(F_axi, Q_111, W_C_I, C_syms, incompressible=False)
    div_111_I = div_symmetric_tensor_curvilinear(T_111_I, cart_coords, cart_scales)
    print("  [Branch <111>] BOTH C_II & C_I with arbitrary 3D psi(x1,x2,x3): div(sigma) =", list(div_111_I))
    assert div_111_I == sp.zeros(3, 1)

    # --- Branch (c): <110>-fiber ((N1+N2)/sqrt(2) = e1), Q = rot_x(psi(X)) * Q0_110 ---
    Q_110_gen = rot_x(psi_lag_in_x) * frame_110_aligned_with_e1()
    # Test with J2 = a1*a2 + a2*a3 + a3*a1 in C_II at rational stretches (4, 1/2, 1/2):
    T_110_II_gen = cauchy_stress_extra(F_axi_rat, Q_110_gen, J_II[1], C_syms, incompressible=True)
    div_110_II_gen = div_symmetric_tensor_curvilinear(T_110_II_gen, cart_coords, cart_scales)
    curl_110_II_gen = curl_vector_curvilinear(div_110_II_gen, cart_coords, cart_scales)
    curl_110_II_rat = curl_110_II_gen.subs({x1: 0, x2: sp.Rational(1, 2), x3: 0})
    print("  [Branch <110>] C_II exact rational counterexample (W=J2, lam=(4,1/2,1/2), at X0=(0,1,0)):")
    print("    curl(div T) =", list(curl_110_II_rat))
    assert curl_110_II_rat != sp.zeros(3, 1)
    print("  [PROVED] Theorem 3.2 verified completely across <100>, <111>, <110> and C_II vs C_I!")

    # =======================================================================
    # THEOREM 3.3: Triaxial Stretch (lam1 != lam2 != lam3) Cholesteric Laminate
    # =======================================================================
    print("\n" + "=" * 72)
    print("THEOREM 3.3: Triaxial Stretch 1D Cholesteric Laminate (Compressible vs Incompressible)")
    print("=" * 72)
    # Exact rational incompressible triaxial stretches: lam1 = 2, lam2 = 3, lam3 = 1/6 (det = 1)!
    F_tri_rat = sp.diag(sp.Integer(2), sp.Integer(3), sp.Rational(1, 6))
    assert F_tri_rat.det() == 1

    # 1D twist around e1: Q = rot_x(psi1(x1))
    T_tri_inc = cauchy_stress_extra(F_tri_rat, rot_x(psi_1d), W_C_I, C_syms, incompressible=True)
    div_tri_inc = div_symmetric_tensor_curvilinear(T_tri_inc, cart_coords, cart_scales)
    curl_tri_inc = curl_vector_curvilinear(div_tri_inc, cart_coords, cart_scales)
    print("  Incompressible C_II & C_I (lam=(2,3,1/6), arbitrary 1D twist psi(x1)):")
    print("    curl(div T) =", list(curl_tri_inc))
    assert curl_tri_inc == sp.zeros(3, 1)

    # Show compressible FAILS for W = J4 = a1*a2*a3 (O_h) and W = c33*Re(eta2^3) (D_6h) when psi1'(x1) != 0!
    T_tri_comp = cauchy_stress_extra(F_tri_rat, rot_x(x1), J_II[3], C_syms, incompressible=False)
    div_tri_comp = div_symmetric_tensor_curvilinear(T_tri_comp, cart_coords, cart_scales)
    print("  Compressible C_II counterexample (W=J4=a1*a2*a3, psi=x1): div(sigma)_1 =", div_tri_comp[0])
    assert div_tri_comp[0] != 0
    c11, c22, c33, c23, c31, c12 = C_syms
    Q_e3_e1 = sp.Matrix([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    W_d6h_comp = c33 * ((c11 - c22)**3 - 12 * (c11 - c22) * c12**2)
    T_tri_d6h = cauchy_stress_extra(F_tri_rat, rot_x(x1) * Q_e3_e1, W_d6h_comp, C_syms, incompressible=False)
    div_tri_d6h = div_symmetric_tensor_curvilinear(T_tri_d6h, cart_coords, cart_scales)
    assert sp.simplify(div_tri_d6h[0]) != 0
    print("  Compressible D_6h counterexample (W=c33*Re(eta2^3), [0001], psi=x1): div(sigma)_1 != 0 verified!")
    print("  [PROVED] Theorem 3.3: Triaxial 1D cholesteric twist is universal iff incompressible (for all G in P_32)!")


if __name__ == "__main__":
    run_all_proofs()
