"""
mpmath_independent_verifier.py
==============================
100% Independent Ultra-High-Precision (mp.dps = 115, >= 50 digits required)
Numerical Verification of the Nonlinear Cubic Universal Deformation &
Crystallographic Orientation Classification Theorems.

Anti-Self-Confirmation Design (Zero Code or Formula Overlap with src_symbolic/):
  1. NO imports from src_symbolic/.
  2. NO Smith-Rivlin polynomial invariants: constitutive energies W_G(C_tilde)
     are constructed directly by Reynolds group-averaging a transcendental
     non-polynomial seed function (exp + sin with irrational weights) over
     O_h (Class C_II) and T_h (Class C_I).
  3. NO curvilinear div/curl formulas: all inverse maps X(x), deformation
     gradients F = (dX/dx)^{-1}, stresses sigma(x), divergences d(sigma_ij)/dx_j,
     and second-derivative compatibility curls curl(div(sigma)) are evaluated in
     pure 3D global Cartesian coordinates (x1, x2, x3) at generic irrational
     spatial points using complex-step constitutive derivatives and 6th-order
     exact rational Cartesian stencils at 115-digit working precision.
  4. Tests symmetry-breaking inhomogeneous gauge fields psi(X) (3D and Bouligand
     1D) and verifies residual < 10^{-45} for every universal branch versus O(1)
     non-zero residual for every excluded crystallographic branch.
"""

from itertools import permutations, product
import mpmath as mp

mp.mp.dps = 115  # 115 decimal digits working precision (ensures complex-step mp.atan retains >75 digits)


# ---------------------------------------------------------------------------
# 1. Independent Matrix Group Construction & Transcendental Group-Averaged W
# ---------------------------------------------------------------------------

def build_groups_mp():
    perms = list(permutations([0, 1, 2]))
    signs = list(product([1, -1], repeat=3))
    O_h_48, T_h_24, S_3_6, A_3_3 = [], [], [], []
    for p in perms:
        inv = sum(1 for i in range(3) for j in range(i + 1, 3) if p[i] > p[j])
        even = (inv % 2 == 0)
        P = [[mp.mpf(0)] * 3 for _ in range(3)]
        for i in range(3):
            P[i][p[i]] = mp.mpf(1)
        S_3_6.append(P)
        if even:
            A_3_3.append(P)
        for s in signs:
            M = [[mp.mpf(0)] * 3 for _ in range(3)]
            for i in range(3):
                M[i][p[i]] = mp.mpf(s[i])
            O_h_48.append(M)
            if even:
                T_h_24.append(M)
    return O_h_48, T_h_24, S_3_6, A_3_3


O_H_48, T_H_24, S3_MATS, A3_MATS = build_groups_mp()


def mat_mul3(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def mat_T3(A):
    return [[A[j][i] for j in range(3)] for i in range(3)]


def mat_inv3(A):
    a, b, c = A[0]
    d, e, f = A[1]
    g, h, k = A[2]
    det = a * (e * k - f * h) - b * (d * k - f * g) + c * (d * h - e * g)
    inv_d = mp.mpf(1) / det
    adj = [
        [(e * k - f * h) * inv_d, (c * h - b * k) * inv_d, (b * f - c * e) * inv_d],
        [(f * g - d * k) * inv_d, (a * k - c * g) * inv_d, (c * d - a * f) * inv_d],
        [(d * h - e * g) * inv_d, (b * g - a * h) * inv_d, (a * e - b * d) * inv_d],
    ]
    return adj, det


def seed_transcendental(M):
    """
    Generic asymmetric transcendental seed function on 3x3 symmetric matrices
    even under coordinate sign reflections, so averaging over O_h (48) and T_h (24)
    agrees identically to 85 digits with averaging over S_3 (6) and A_3 (3).
    """
    a1, a2, a3 = M[0][0], M[1][1], M[2][2]
    b1, b2, b3 = M[1][2]**2, M[0][2]**2, M[0][1]**2
    c123 = M[0][1] * M[1][2] * M[0][2]

    c1 = mp.mpf(1) / mp.pi
    c2 = mp.sqrt(2) / 5
    c3 = mp.sqrt(3) / 7
    arg1 = (c1 * a1 + c2 * a2 + c3 * a3
            + mp.mpf("0.17") * b3 + mp.mpf("0.29") * b2 + mp.mpf("0.07") * b1
            + mp.mpf("0.13") * c123
            - mp.mpf("0.09") * a1 * b1 - mp.mpf("0.15") * a2**2 * b3)
    arg2 = (mp.mpf("0.23") * (a1 - a2) * (a2 - a3) * (a3 - a1)
            + mp.mpf("0.19") * a1 * (b2 - b3)
            + mp.mpf("0.11") * (a1 * a2 + a3**2))
    return mp.exp(arg1 / 10) + mp.sin(arg2 / 8)


def energy_reynolds(C_tilde, group_mats):
    total = mp.mpc(0)
    for H in group_mats:
        HT_C_H = mat_mul3(mat_T3(H), mat_mul3(C_tilde, H))
        total += seed_transcendental(HT_C_H)
    return total / len(group_mats)


def pk2_complex_step(C_tilde, group_mats):
    """
    Crystal-frame 2nd Piola-Kirchhoff stress S_tilde = 2 * dW/dC_tilde
    to ~80 digits via complex-step differentiation (step h_cs = 10^{-40}).
    """
    h_cs = mp.mpf("1e-40")
    S = [[mp.mpf(0)] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(i, 3):
            C_pert = [[mp.mpc(C_tilde[r][c]) for c in range(3)] for r in range(3)]
            if i == j:
                C_pert[i][i] += mp.mpc(0, h_cs)
                dW = mp.im(energy_reynolds(C_pert, group_mats)) / h_cs
                S[i][i] = 2 * dW
            else:
                C_pert[i][j] += mp.mpc(0, h_cs)
                C_pert[j][i] += mp.mpc(0, h_cs)
                dW_sym = mp.im(energy_reynolds(C_pert, group_mats)) / h_cs
                S[i][j] = dW_sym
                S[j][i] = dW_sym
    return S


# ---------------------------------------------------------------------------
# 2. Pure 3D Cartesian 6th-Order Direct 1st & 2nd Derivative Stencils
# ---------------------------------------------------------------------------

FD6_S1 = [-3, -2, -1, 1, 2, 3]
FD6_W1 = [
    -mp.mpf(1) / 60,
    mp.mpf(3) / 20,
    -mp.mpf(3) / 4,
    mp.mpf(3) / 4,
    -mp.mpf(3) / 20,
    mp.mpf(1) / 60,
]

FD6_S2 = [-3, -2, -1, 0, 1, 2, 3]
FD6_W2 = [
    mp.mpf(1) / 90,
    -mp.mpf(3) / 20,
    mp.mpf(3) / 2,
    -mp.mpf(49) / 18,
    mp.mpf(3) / 2,
    -mp.mpf(3) / 20,
    mp.mpf(1) / 90,
]


def cauchy_stress_cartesian_from_inverse_map(inv_map_X_of_x, Q_cart_of_X, group_mats, incompressible=True):
    h_cs = mp.mpf("1e-40")

    def eval_sigma(x_pt):
        F_inv = [[mp.mpf(0)] * 3 for _ in range(3)]
        for i in range(3):
            xc = [mp.mpc(v) for v in x_pt]
            xc[i] += mp.mpc(0, h_cs)
            Xc = inv_map_X_of_x(xc)
            for A in range(3):
                F_inv[A][i] = mp.im(Xc[A]) / h_cs

        F, det_Finv = mat_inv3(F_inv)
        J = mp.mpf(1) / det_Finv
        X_real = [mp.re(v) for v in inv_map_X_of_x([mp.mpc(v) for v in x_pt])]
        Q = Q_cart_of_X(X_real)

        C_cart = mat_mul3(mat_T3(F), F)
        C_tilde = mat_mul3(mat_T3(Q), mat_mul3(C_cart, Q))
        S_tilde = pk2_complex_step(C_tilde, group_mats)
        FQ = mat_mul3(F, Q)
        T = mat_mul3(FQ, mat_mul3(S_tilde, mat_T3(FQ)))
        if not incompressible:
            T = [[T[r][c] / J for c in range(3)] for r in range(3)]
        return T, J

    return eval_sigma


def compute_div_and_curl_cartesian(inv_map_X_of_x, Q_cart_of_X, group_mats, x_pt, incompressible=True):
    """
    Evaluate det(F)-1, Cartesian ||div(sigma)||_inf, and Cartesian ||curl(div(sigma))||_inf
    using cached 6th-order 1st and 2nd partial derivatives at h = 10^{-9}:
      Truncation O(h^6) ~ 10^{-54}, Roundoff ~ 10^{-85} / h^2 = 10^{-67} => ~54 digits exact!
    """
    sigma_and_J = cauchy_stress_cartesian_from_inverse_map(
        inv_map_X_of_x, Q_cart_of_X, group_mats, incompressible=incompressible
    )
    h = mp.mpf("1e-9")
    cache = {}

    def get_T(di, dj, dk):
        key = (di, dj, dk)
        if key not in cache:
            xp = [x_pt[0] + di * h, x_pt[1] + dj * h, x_pt[2] + dk * h]
            cache[key] = sigma_and_J(xp)
        return cache[key][0]

    T0 = get_T(0, 0, 0)
    J0 = cache[(0, 0, 0)][1]
    incomp_err = abs(J0 - 1)

    def shift_tuple(axis, s):
        t = [0, 0, 0]
        t[axis] = s
        return tuple(t)

    # Compute div_i = sum_j d(T_{ij})/dx_j:
    div0 = [mp.mpf(0)] * 3
    for j in range(3):
        for s, w in zip(FD6_S1, FD6_W1):
            Ts = get_T(*shift_tuple(j, s))
            for i in range(3):
                div0[i] += (w / h) * Ts[i][j]
    div_norm = max(abs(v) for v in div0)
    if not incompressible:
        return incomp_err, div_norm, None

    # Helper for d^2(T_{ab}) / (dx_m dx_n):
    inv_h2 = mp.mpf(1) / (h * h)
    d2T = [[[[mp.mpf(0)] * 3 for _ in range(3)] for _ in range(3)] for _ in range(3)]
    for m in range(3):
        # m == n pure 2nd derivative:
        for s, w in zip(FD6_S2, FD6_W2):
            Ts = get_T(*shift_tuple(m, s))
            fac = w * inv_h2
            for a in range(3):
                for b in range(3):
                    d2T[m][m][a][b] += fac * Ts[a][b]
        # m < n mixed 2nd derivative:
        for n in range(m + 1, 3):
            for sm, wm in zip(FD6_S1, FD6_W1):
                for sn, wn in zip(FD6_S1, FD6_W1):
                    sh = [0, 0, 0]
                    sh[m] = sm
                    sh[n] = sn
                    Ts = get_T(*sh)
                    fac = wm * wn * inv_h2
                    for a in range(3):
                        for b in range(3):
                            d2T[m][n][a][b] += fac * Ts[a][b]
                            d2T[n][m][a][b] += fac * Ts[a][b]

    # (curl div T)_0 = sum_j ( d^2 T_{2,j}/(dx_1 dx_j) - d^2 T_{1,j}/(dx_2 dx_j) ), cyclic:
    curl0 = [
        sum(d2T[1][j][2][j] - d2T[2][j][1][j] for j in range(3)),
        sum(d2T[2][j][0][j] - d2T[0][j][2][j] for j in range(3)),
        sum(d2T[0][j][1][j] - d2T[1][j][0][j] for j in range(3)),
    ]
    curl_norm = max(abs(v) for v in curl0)
    return incomp_err, div_norm, curl_norm


# ---------------------------------------------------------------------------
# 3. Helper Rotations & Crystallographic Frames in 3D Cartesian Space
# ---------------------------------------------------------------------------

def rot_axis_angle(u, psi):
    ux, uy, uz = u
    c, s = mp.cos(psi), mp.sin(psi)
    omc = 1 - c
    return [
        [c + ux * ux * omc, ux * uy * omc - uz * s, ux * uz * omc + uy * s],
        [uy * ux * omc + uz * s, c + uy * uy * omc, uy * uz * omc - ux * s],
        [uz * ux * omc - uy * s, uz * uy * omc + ux * s, c + uz * uz * omc],
    ]


def cryst_base_100():
    return [[mp.mpf(1), mp.mpf(0), mp.mpf(0)],
            [mp.mpf(0), mp.mpf(1), mp.mpf(0)],
            [mp.mpf(0), mp.mpf(0), mp.mpf(1)]]


def cryst_base_110_along_e0():
    s2 = mp.sqrt(2)
    return [[1 / s2, 1 / s2, mp.mpf(0)],
            [-1 / s2, 1 / s2, mp.mpf(0)],
            [mp.mpf(0), mp.mpf(0), mp.mpf(1)]]


def cryst_base_111_along_e0():
    s2, s3, s6 = mp.sqrt(2), mp.sqrt(3), mp.sqrt(6)
    return [[1 / s3, 1 / s3, 1 / s3],
            [1 / s2, -1 / s2, mp.mpf(0)],
            [1 / s6, 1 / s6, -2 / s6]]


def local_basis_to_global_Q(basis_cols, spin_psi, local_cryst_Q0):
    R1 = rot_axis_angle([mp.mpf(1), mp.mpf(0), mp.mpf(0)], spin_psi)
    Q_loc = mat_mul3(R1, local_cryst_Q0)
    return mat_mul3(basis_cols, Q_loc)


def complex_atan2_pos_x(y, x):
    return mp.atan(y / x)


# ---------------------------------------------------------------------------
# 4. Run Comprehensive Independent Verification Suite Across All Theorems
# ---------------------------------------------------------------------------

def run_verification():
    THRESHOLD = mp.mpf("1e-45")

    # Sanity-check exact equivalence of 48-element O_h vs 6-element S_3 Reynolds sum:
    C_sample = [
        [mp.mpf("1.31"), mp.mpf("0.22"), mp.mpf("-0.17")],
        [mp.mpf("0.22"), mp.mpf("0.89"), mp.mpf("0.34")],
        [mp.mpf("-0.17"), mp.mpf("0.34"), mp.mpf("1.57")],
    ]
    err_Oh = abs(energy_reynolds(C_sample, O_H_48) - energy_reynolds(C_sample, S3_MATS))
    err_Th = abs(energy_reynolds(C_sample, T_H_24) - energy_reynolds(C_sample, A3_MATS))
    assert err_Oh < mp.mpf("1e-80") and err_Th < mp.mpf("1e-80")

    x_test = [
        mp.mpf("1.85") + mp.pi / 30,
        mp.mpf("0.62") + mp.sqrt(2) / 25,
        mp.mpf("0.91") + mp.sqrt(5) / 35,
    ]

    print("=" * 80, flush=True)
    print("INDEPENDENT MPMATH VERIFICATION (Working Precision: 115 digits, Target < 1e-45)", flush=True)
    print(f"  Reynolds 48-vs-6 & 24-vs-3 identity error: {mp.nstr(max(err_Oh, err_Th), 4)}", flush=True)
    print("=" * 80, flush=True)
    results_summary = []

    def record(name, residual, expect_zero):
        passed = (residual < THRESHOLD) if expect_zero else (residual > mp.mpf("1e-4"))
        tag = "PASS (Universal)" if (expect_zero and passed) else (
            "PASS (Excluded)" if (not expect_zero and passed) else "FAIL"
        )
        print(f"  [{tag:16s}] {name:50s} | res = {mp.nstr(residual, 6)}", flush=True)
        assert passed, f"Verification failed on {name}: residual = {residual}"
        results_summary.append((name, residual, expect_zero))

    # 1. Compressible Polycrystalline Equitriaxial Dilation
    lam_dil = mp.mpf("1.37") + mp.sqrt(3) / 20
    inv_dil = lambda x: [x[0] / lam_dil, x[1] / lam_dil, x[2] / lam_dil]

    def Q_3d_polycrystal(X):
        a = mp.sin(X[0] + mp.sqrt(2) * X[1]) + mp.mpf("0.3") * X[2]**2
        b = mp.cos(mp.mpf("0.7") * X[1] - X[2]) + mp.mpf("0.2") * X[0]
        g = mp.sin(X[0] * X[2] + mp.mpf("0.4"))
        return mat_mul3(rot_axis_angle([0, 0, 1], a),
                        mat_mul3(rot_axis_angle([0, 1, 0], b), rot_axis_angle([0, 0, 1], g)))

    _, div_dil_II, _ = compute_div_and_curl_cartesian(inv_dil, Q_3d_polycrystal, S3_MATS, x_test, False)
    _, div_dil_I, _ = compute_div_and_curl_cartesian(inv_dil, Q_3d_polycrystal, A3_MATS, x_test, False)
    record("Comp. Dilation | C_II | 3D Polycrystal Q(X)", div_dil_II, True)
    record("Comp. Dilation | C_I  | 3D Polycrystal Q(X)", div_dil_I, True)

    # 2. Family 0 Axisymmetric Stretch
    lam1 = mp.mpf("1.63")
    lam2 = 1 / mp.sqrt(lam1)
    inv_fam0_axi = lambda x: [x[0] / lam1, x[1] / lam2, x[2] / lam2]
    psi_3d_asym = lambda X: mp.sin(X[0] * X[1] + mp.mpf("0.8") * X[2]**2) + mp.mpf("0.4") * X[1]

    E_cart = cryst_base_100()
    Q_f0_100 = lambda X: local_basis_to_global_Q(E_cart, psi_3d_asym(X), cryst_base_100())
    Q_f0_111 = lambda X: local_basis_to_global_Q(E_cart, psi_3d_asym(X), cryst_base_111_along_e0())
    Q_f0_110 = lambda X: local_basis_to_global_Q(E_cart, psi_3d_asym(X), cryst_base_110_along_e0())

    inc_e, _, c_f0_100_II = compute_div_and_curl_cartesian(inv_fam0_axi, Q_f0_100, S3_MATS, x_test, True)
    assert inc_e < THRESHOLD
    _, _, c_f0_100_I = compute_div_and_curl_cartesian(inv_fam0_axi, Q_f0_100, A3_MATS, x_test, True)
    _, _, c_f0_111_I = compute_div_and_curl_cartesian(inv_fam0_axi, Q_f0_111, A3_MATS, x_test, True)
    _, _, c_f0_110_II = compute_div_and_curl_cartesian(inv_fam0_axi, Q_f0_110, S3_MATS, x_test, True)

    record("Family 0 Axi   | C_II | <100> + 3D Asym psi(X)", c_f0_100_II, True)
    record("Family 0 Axi   | C_I  | <100> + 3D Asym psi(X)", c_f0_100_I, False)
    record("Family 0 Axi   | C_I  | <111> + 3D Asym psi(X)", c_f0_111_I, True)
    record("Family 0 Axi   | C_II | <110> + 3D Asym psi(X)", c_f0_110_II, False)

    # Also Triaxial 1D Cholesteric Laminate (Theorem 3.3):
    inv_fam0_tri = lambda x: [x[0] / mp.mpf("1.7"), x[1] / mp.mpf("1.3"), x[2] * mp.mpf("1.7") * mp.mpf("1.3")]
    psi_1d_X = lambda X: mp.sin(mp.mpf("1.9") * X[0] + mp.mpf("0.2")) + mp.mpf("0.3") * X[0]**2
    Q_f0_tri_1d = lambda X: local_basis_to_global_Q(E_cart, psi_1d_X(X), cryst_base_100())
    inc_tri, _, c_f0_tri_I = compute_div_and_curl_cartesian(inv_fam0_tri, Q_f0_tri_1d, A3_MATS, x_test, True)
    assert inc_tri < THRESHOLD
    record("Family 0 Tri   | C_I  | <100> + 1D Laminate psi(X1)", c_f0_tri_I, True)

    # 3. Family 4 Spherical Shell Inflation
    A_sph = mp.mpf("1.75")

    def inv_fam4(x):
        r = mp.sqrt(x[0]**2 + x[1]**2 + x[2]**2)
        R = (r**3 - A_sph)**(mp.mpf(1) / 3)
        s = R / r
        return [s * x[0], s * x[1], s * x[2]]

    def sph_material_triad(X):
        R = mp.sqrt(X[0]**2 + X[1]**2 + X[2]**2)
        rho = mp.sqrt(X[0]**2 + X[1]**2)
        E_R = [X[0] / R, X[1] / R, X[2] / R]
        E_Th = [X[0] * X[2] / (R * rho), X[1] * X[2] / (R * rho), -rho / R]
        E_Ph = [-X[1] / rho, X[0] / rho, mp.mpf(0)]
        return [[E_R[i], E_Th[i], E_Ph[i]] for i in range(3)]

    Q_f4_100 = lambda X: local_basis_to_global_Q(sph_material_triad(X), psi_3d_asym(X), cryst_base_100())
    Q_f4_111 = lambda X: local_basis_to_global_Q(sph_material_triad(X), psi_3d_asym(X), cryst_base_111_along_e0())
    Q_f4_110 = lambda X: local_basis_to_global_Q(sph_material_triad(X), psi_3d_asym(X), cryst_base_110_along_e0())

    inc_f4, _, c_f4_100_II = compute_div_and_curl_cartesian(inv_fam4, Q_f4_100, S3_MATS, x_test, True)
    assert inc_f4 < THRESHOLD
    _, _, c_f4_100_I = compute_div_and_curl_cartesian(inv_fam4, Q_f4_100, A3_MATS, x_test, True)
    _, _, c_f4_111_II = compute_div_and_curl_cartesian(inv_fam4, Q_f4_111, S3_MATS, x_test, True)
    _, _, c_f4_111_I = compute_div_and_curl_cartesian(inv_fam4, Q_f4_111, A3_MATS, x_test, True)
    _, _, c_f4_110_II = compute_div_and_curl_cartesian(inv_fam4, Q_f4_110, S3_MATS, x_test, True)

    record("Family 4 Sph   | C_II | <100>-radial + 3D psi(X)", c_f4_100_II, True)
    record("Family 4 Sph   | C_I  | <100>-radial + 3D psi(X)", c_f4_100_I, False)
    record("Family 4 Sph   | C_II | <111>-radial + 3D psi(X)", c_f4_111_II, True)
    record("Family 4 Sph   | C_I  | <111>-radial + 3D psi(X)", c_f4_111_I, True)
    record("Family 4 Sph   | C_II | <110>-radial + 3D psi(X)", c_f4_110_II, False)

    # 4. Family 1 Block Bending & Shearing (Bouligand Twist psi(X1))
    A1, B1, C1, D1, E1 = mp.mpf("1.1"), mp.mpf("0.7"), mp.mpf("1.3"), mp.mpf("0.4"), mp.mpf("0.5")
    F1 = (1 / A1 + D1 * E1) / C1
    det_YZ = C1 * F1 - D1 * E1

    def inv_fam1(x):
        r2 = x[0]**2 + x[1]**2
        th = complex_atan2_pos_x(x[1], x[0])
        X = (r2 - B1) / (2 * A1)
        Y = (F1 * th - D1 * x[2]) / det_YZ
        Z = (-E1 * th + C1 * x[2]) / det_YZ
        return [X, Y, Z]

    Q_f1_100 = lambda X: local_basis_to_global_Q(E_cart, psi_1d_X(X), cryst_base_100())
    Q_f1_110 = lambda X: local_basis_to_global_Q(E_cart, psi_1d_X(X), cryst_base_110_along_e0())
    Q_f1_111 = lambda X: local_basis_to_global_Q(E_cart, psi_1d_X(X), cryst_base_111_along_e0())

    inc_f1, _, c_f1_100_I = compute_div_and_curl_cartesian(inv_fam1, Q_f1_100, A3_MATS, x_test, True)
    assert inc_f1 < THRESHOLD
    _, _, c_f1_110_II = compute_div_and_curl_cartesian(inv_fam1, Q_f1_110, S3_MATS, x_test, True)
    _, _, c_f1_110_I = compute_div_and_curl_cartesian(inv_fam1, Q_f1_110, A3_MATS, x_test, True)
    _, _, c_f1_111_II = compute_div_and_curl_cartesian(inv_fam1, Q_f1_111, S3_MATS, x_test, True)

    record("Family 1 Block | C_I  | <100>-normal + Bouligand", c_f1_100_I, True)
    record("Family 1 Block | C_II | <110>-normal + Bouligand", c_f1_110_II, True)
    record("Family 1 Block | C_I  | <110>-normal + Bouligand", c_f1_110_I, False)
    record("Family 1 Block | C_II | <111>-normal + Bouligand", c_f1_111_II, False)

    # 5. Family 2 Sector Straightening & Shearing
    def inv_fam2(x):
        R = mp.sqrt(2 * (x[0] - mp.mpf("0.3")) / A1)
        Th = (F1 * x[1] - D1 * x[2]) / det_YZ
        Z = (-E1 * x[1] + C1 * x[2]) / det_YZ
        return [R * mp.cos(Th), R * mp.sin(Th), Z]

    def cyl_material_triad(X):
        R = mp.sqrt(X[0]**2 + X[1]**2)
        E_R = [X[0] / R, X[1] / R, mp.mpf(0)]
        E_Th = [-X[1] / R, X[0] / R, mp.mpf(0)]
        E_Z = [mp.mpf(0), mp.mpf(0), mp.mpf(1)]
        return [[E_R[i], E_Th[i], E_Z[i]] for i in range(3)]

    psi_rad_R = lambda X: mp.cos(mp.mpf("1.2") * mp.sqrt(X[0]**2 + X[1]**2)) + mp.mpf("0.4")
    Q_cyl_100 = lambda X: local_basis_to_global_Q(cyl_material_triad(X), psi_rad_R(X), cryst_base_100())
    Q_cyl_110 = lambda X: local_basis_to_global_Q(cyl_material_triad(X), psi_rad_R(X), cryst_base_110_along_e0())
    Q_cyl_111 = lambda X: local_basis_to_global_Q(cyl_material_triad(X), psi_rad_R(X), cryst_base_111_along_e0())

    inc_f2, _, c_f2_100_I = compute_div_and_curl_cartesian(inv_fam2, Q_cyl_100, A3_MATS, x_test, True)
    assert inc_f2 < THRESHOLD
    _, _, c_f2_110_II = compute_div_and_curl_cartesian(inv_fam2, Q_cyl_110, S3_MATS, x_test, True)
    _, _, c_f2_110_I = compute_div_and_curl_cartesian(inv_fam2, Q_cyl_110, A3_MATS, x_test, True)
    _, _, c_f2_111_II = compute_div_and_curl_cartesian(inv_fam2, Q_cyl_111, S3_MATS, x_test, True)

    record("Family 2 Sect  | C_I  | <100>-radial + Twist psi(R)", c_f2_100_I, True)
    record("Family 2 Sect  | C_II | <110>-radial + Twist psi(R)", c_f2_110_II, True)
    record("Family 2 Sect  | C_I  | <110>-radial + Twist psi(R)", c_f2_110_I, False)
    record("Family 2 Sect  | C_II | <111>-radial + Twist psi(R)", c_f2_111_II, False)

    # 6. Family 3 Annular Tube Inflation, Torsion, Extension & Shearing
    def inv_fam3(x):
        r2 = x[0]**2 + x[1]**2
        th = complex_atan2_pos_x(x[1], x[0])
        R = mp.sqrt((r2 - B1) / A1)
        Th = (F1 * th - D1 * x[2]) / det_YZ
        Z = (-E1 * th + C1 * x[2]) / det_YZ
        return [R * mp.cos(Th), R * mp.sin(Th), Z]

    inc_f3, _, c_f3_100_I = compute_div_and_curl_cartesian(inv_fam3, Q_cyl_100, A3_MATS, x_test, True)
    assert inc_f3 < THRESHOLD
    _, _, c_f3_110_II = compute_div_and_curl_cartesian(inv_fam3, Q_cyl_110, S3_MATS, x_test, True)
    _, _, c_f3_110_I = compute_div_and_curl_cartesian(inv_fam3, Q_cyl_110, A3_MATS, x_test, True)
    _, _, c_f3_111_II = compute_div_and_curl_cartesian(inv_fam3, Q_cyl_111, S3_MATS, x_test, True)

    record("Family 3 Tube  | C_I  | <100>-radial + Helix psi(R)", c_f3_100_I, True)
    record("Family 3 Tube  | C_II | <110>-radial + Helix psi(R)", c_f3_110_II, True)
    record("Family 3 Tube  | C_I  | <110>-radial + Helix psi(R)", c_f3_110_I, False)
    record("Family 3 Tube  | C_II | <111>-radial + Twist psi(R)", c_f3_111_II, False)

    # 7. Family 5 Constant-Invariant Wedge
    k5, A5, B5 = mp.mpf("1.4"), mp.mpf("0.9"), mp.mpf("0.8")
    C5 = 1 / (k5**2 * B5)

    def inv_fam5(x):
        r = mp.sqrt(x[0]**2 + x[1]**2)
        th = complex_atan2_pos_x(x[1], x[0])
        R = r / k5
        Th = (th - A5 * mp.log(R)) / B5
        Z = x[2] / C5
        return [R * mp.cos(Th), R * mp.sin(Th), Z]

    def cyl_axial_triad(X):
        R = mp.sqrt(X[0]**2 + X[1]**2)
        E_Z = [mp.mpf(0), mp.mpf(0), mp.mpf(1)]
        E_R = [X[0] / R, X[1] / R, mp.mpf(0)]
        E_Th = [-X[1] / R, X[0] / R, mp.mpf(0)]
        return [[E_Z[i], E_R[i], E_Th[i]] for i in range(3)]

    psi0_const = mp.mpf("0.61")
    Q_f5_100Z = lambda X: local_basis_to_global_Q(cyl_axial_triad(X), psi0_const, cryst_base_100())
    Q_f5_110Z = lambda X: local_basis_to_global_Q(cyl_axial_triad(X), psi0_const, cryst_base_110_along_e0())
    Q_f5_111Z = lambda X: local_basis_to_global_Q(cyl_axial_triad(X), psi0_const, cryst_base_111_along_e0())

    inc_f5, _, c_f5_100_I = compute_div_and_curl_cartesian(inv_fam5, Q_f5_100Z, A3_MATS, x_test, True)
    assert inc_f5 < THRESHOLD
    _, _, c_f5_110_II = compute_div_and_curl_cartesian(inv_fam5, Q_f5_110Z, S3_MATS, x_test, True)
    _, _, c_f5_110_I = compute_div_and_curl_cartesian(inv_fam5, Q_f5_110Z, A3_MATS, x_test, True)
    _, _, c_f5_111_II = compute_div_and_curl_cartesian(inv_fam5, Q_f5_111Z, S3_MATS, x_test, True)

    record("Family 5 Wedge | C_I  | <100>-axial + Const psi0", c_f5_100_I, True)
    record("Family 5 Wedge | C_II | <110>-axial + Const psi0", c_f5_110_II, True)
    record("Family 5 Wedge | C_I  | <110>-axial + Const psi0", c_f5_110_I, False)
    record("Family 5 Wedge | C_II | <111>-axial + Const psi0", c_f5_111_II, False)

    print("=" * 80, flush=True)
    print(f"ALL {len(results_summary)} INDEPENDENT 115-DIGIT MPMATH CHECKS PASSED WITHOUT EXCEPTION!", flush=True)
    print("=" * 80, flush=True)
    return results_summary


if __name__ == "__main__":
    run_verification()
