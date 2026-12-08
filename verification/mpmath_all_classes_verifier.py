"""
mpmath_all_classes_verifier.py
==============================
100% Independent 125-Digit High-Precision Cartesian Verification of the Grand
Crystallographic Universality Classification Theorems across Tetragonal (C_4h,
D_4h), Trigonal (C_3i, D_3d), Hexagonal (C_6h, D_6h), and Triclinic (C_i) classes.

Zero Code Overlap with src_symbolic/:
  - Uses a completely asymmetric signed transcendental seed function (exp + sin
    linear/quadratic/cubic in ALL 6 signed entries M_{ij}, NO D_2h sign-squaring!)
    Reynolds-averaged directly over the exact 3x3 matrix groups in 125-digit mpmath.
  - Evaluates all inverse deformation maps X(x), F(x), Cauchy stresses sigma(x),
    divergences, and compatibility curls in pure 3D global Cartesian coordinates
    at generic irrational points with symmetry-breaking inhomogeneous gauge fields.
"""

import mpmath as mp

mp.mp.dps = 125  # 125 decimal digits working precision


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


def rot_axis_angle(u, psi):
    ux, uy, uz = u
    c, s = mp.cos(psi), mp.sin(psi)
    omc = 1 - c
    return [
        [c + ux * ux * omc, ux * uy * omc - uz * s, ux * uz * omc + uy * s],
        [uy * ux * omc + uz * s, c + uy * uy * omc, uy * uz * omc - ux * s],
        [uz * ux * omc - uy * s, uz * uy * omc + ux * s, c + uz * uz * omc],
    ]


def build_proper_laue_representatives():
    """
    Since (-I)^T C (-I) == C identically on Sym_3, every Laue group G_Laue = G_+ x {+-I}
    has identical Reynolds average to its proper rotation subgroup G_+ in SO(3):
      C_i -> C_1 (1), C_4h -> C_4 (4), D_4h -> D_4 (8),
      C_3i -> C_3 (3), D_3d -> D_3 (6), C_6h -> C_6 (6), D_6h -> D_6 (12).
    """
    z_ax = [mp.mpf(0), mp.mpf(0), mp.mpf(1)]
    Rx_pi = [[mp.mpf(1), mp.mpf(0), mp.mpf(0)],
             [mp.mpf(0), mp.mpf(-1), mp.mpf(0)],
             [mp.mpf(0), mp.mpf(0), mp.mpf(-1)]]

    C1 = [rot_axis_angle(z_ax, mp.mpf(0))]
    C4 = [rot_axis_angle(z_ax, k * mp.pi / 2) for k in range(4)]
    D4 = C4 + [mat_mul3(R, Rx_pi) for R in C4]
    C3 = [rot_axis_angle(z_ax, 2 * k * mp.pi / 3) for k in range(3)]
    D3 = C3 + [mat_mul3(R, Rx_pi) for R in C3]
    C6 = [rot_axis_angle(z_ax, k * mp.pi / 3) for k in range(6)]
    D6 = C6 + [mat_mul3(R, Rx_pi) for R in C6]

    # Proper octahedral group O (24 elements, proper Laue representative of O_h):
    P_cyc = [[mp.mpf(0), mp.mpf(0), mp.mpf(1)],
             [mp.mpf(1), mp.mpf(0), mp.mpf(0)],
             [mp.mpf(0), mp.mpf(1), mp.mpf(0)]]
    O_proper = []
    for c_pow in range(3):
        Pc = rot_axis_angle(z_ax, mp.mpf(0))
        for _ in range(c_pow):
            Pc = mat_mul3(Pc, P_cyc)
        for R_d4 in D4:
            O_proper.append(mat_mul3(Pc, R_d4))

    return {
        "C_i": C1,
        "C_4h": C4,
        "D_4h": D4,
        "C_3i": C3,
        "D_3d": D3,
        "C_6h": C6,
        "D_6h": D6,
        "O_h": O_proper,
    }


GROUPS_MP = build_proper_laue_representatives()


def seed_signed_transcendental(M):
    """
    Completely asymmetric transcendental function sensitive to ALL 6 signed entries
    (c11, c22, c33, c23, c31, c12) and all degrees (1, 2, 3, 4, ...), with ZERO
    built-in reflection symmetry!
    """
    c11, c22, c33 = M[0][0], M[1][1], M[2][2]
    c23, c31, c12 = M[1][2], M[0][2], M[0][1]

    w1 = mp.mpf(1) / mp.pi
    w2 = mp.sqrt(2) / 5
    w3 = mp.sqrt(5) / 7
    arg1 = (w1 * c11 + w2 * c22 + w3 * c33
            + mp.mpf("0.21") * c12 - mp.mpf("0.17") * c31 + mp.mpf("0.29") * c23
            + mp.mpf("0.13") * (c11 - c22) * c12
            + mp.mpf("0.19") * c31 * c23 * (c11 - c22))
    arg2 = (mp.mpf("0.23") * ((c11 - c22)**3 - 12 * (c11 - c22) * c12**2)
            + mp.mpf("0.15") * (6 * (c11 - c22)**2 * c12 - 8 * c12**3)
            + mp.mpf("0.11") * (c23 * (c11 - c22) + 2 * c31 * c12)
            - mp.mpf("0.09") * (c31 * (c11 - c22) - 2 * c23 * c12))
    return mp.exp(arg1 / 9) + mp.sin(arg2 / 7)


def energy_reynolds_signed(C_tilde, group_mats):
    total = mp.mpc(0)
    for H in group_mats:
        HT_C_H = mat_mul3(mat_T3(H), mat_mul3(C_tilde, H))
        total += seed_signed_transcendental(HT_C_H)
    return total / len(group_mats)


def pk2_complex_step(C_tilde, group_mats):
    h_cs = mp.mpf("1e-40")
    S = [[mp.mpf(0)] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(i, 3):
            C_pert = [[mp.mpc(C_tilde[r][c]) for c in range(3)] for r in range(3)]
            if i == j:
                C_pert[i][i] += mp.mpc(0, h_cs)
                S[i][i] = 2 * mp.im(energy_reynolds_signed(C_pert, group_mats)) / h_cs
            else:
                C_pert[i][j] += mp.mpc(0, h_cs)
                C_pert[j][i] += mp.mpc(0, h_cs)
                dW = mp.im(energy_reynolds_signed(C_pert, group_mats)) / h_cs
                S[i][j] = dW
                S[j][i] = dW
    return S


FD6_S1 = [-3, -2, -1, 1, 2, 3]
FD6_W1 = [-mp.mpf(1) / 60, mp.mpf(3) / 20, -mp.mpf(3) / 4,
          mp.mpf(3) / 4, -mp.mpf(3) / 20, mp.mpf(1) / 60]
FD6_S2 = [-3, -2, -1, 0, 1, 2, 3]
FD6_W2 = [mp.mpf(1) / 90, -mp.mpf(3) / 20, mp.mpf(3) / 2, -mp.mpf(49) / 18,
          mp.mpf(3) / 2, -mp.mpf(3) / 20, mp.mpf(1) / 90]


def compute_div_and_curl_cartesian(inv_map_X_of_x, Q_cart_of_X, group_mats, x_pt, incompressible=True):
    h_cs = mp.mpf("1e-40")

    def eval_sigma(xp):
        F_inv = [[mp.mpf(0)] * 3 for _ in range(3)]
        for i in range(3):
            xc = [mp.mpc(v) for v in xp]
            xc[i] += mp.mpc(0, h_cs)
            Xc = inv_map_X_of_x(xc)
            for A in range(3):
                F_inv[A][i] = mp.im(Xc[A]) / h_cs
        F, det_Finv = mat_inv3(F_inv)
        J = mp.mpf(1) / det_Finv
        X_real = [mp.re(v) for v in inv_map_X_of_x([mp.mpc(v) for v in xp])]
        Q = Q_cart_of_X(X_real)
        C_cart = mat_mul3(mat_T3(F), F)
        C_tilde = mat_mul3(mat_T3(Q), mat_mul3(C_cart, Q))
        S_tilde = pk2_complex_step(C_tilde, group_mats)
        FQ = mat_mul3(F, Q)
        T = mat_mul3(FQ, mat_mul3(S_tilde, mat_T3(FQ)))
        if not incompressible:
            T = [[T[r][c] / J for c in range(3)] for r in range(3)]
        return T, J

    h = mp.mpf("1e-11")
    cache = {}

    def get_T(di, dj, dk):
        key = (di, dj, dk)
        if key not in cache:
            xp = [x_pt[0] + di * h, x_pt[1] + dj * h, x_pt[2] + dk * h]
            cache[key] = eval_sigma(xp)
        return cache[key][0]

    get_T(0, 0, 0)
    incomp_err = abs(cache[(0, 0, 0)][1] - 1)

    def shift_tuple(axis, s):
        t = [0, 0, 0]
        t[axis] = s
        return tuple(t)

    div0 = [mp.mpf(0)] * 3
    for j in range(3):
        for s, w in zip(FD6_S1, FD6_W1):
            Ts = get_T(*shift_tuple(j, s))
            for i in range(3):
                div0[i] += (w / h) * Ts[i][j]
    div_norm = max(abs(v) for v in div0)
    if not incompressible:
        return incomp_err, div_norm, None

    inv_h2 = mp.mpf(1) / (h * h)
    d2T = [[[[mp.mpf(0)] * 3 for _ in range(3)] for _ in range(3)] for _ in range(3)]
    for m in range(3):
        for s, w in zip(FD6_S2, FD6_W2):
            Ts = get_T(*shift_tuple(m, s))
            fac = w * inv_h2
            for a in range(3):
                for b in range(3):
                    d2T[m][m][a][b] += fac * Ts[a][b]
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

    curl0 = [
        sum(d2T[1][j][2][j] - d2T[2][j][1][j] for j in range(3)),
        sum(d2T[2][j][0][j] - d2T[0][j][2][j] for j in range(3)),
        sum(d2T[0][j][1][j] - d2T[1][j][0][j] for j in range(3)),
    ]
    return incomp_err, div_norm, max(abs(v) for v in curl0)


def local_basis_to_global_Q(basis_cols, spin_psi, local_cryst_Q0):
    R1 = rot_axis_angle([mp.mpf(1), mp.mpf(0), mp.mpf(0)], spin_psi)
    return mat_mul3(basis_cols, mat_mul3(R1, local_cryst_Q0))


# Crystal base orientations mapping crystal axes -> local material triad [E1, E2, E3]:
Q0_E1 = [[mp.mpf(1), mp.mpf(0), mp.mpf(0)],
         [mp.mpf(0), mp.mpf(1), mp.mpf(0)],
         [mp.mpf(0), mp.mpf(0), mp.mpf(1)]]               # Crystal e1 ([100]/[2-1-10]) along E1

Q0_E2 = [[mp.mpf(0), mp.mpf(1), mp.mpf(0)],
         [mp.mpf(-1), mp.mpf(0), mp.mpf(0)],
         [mp.mpf(0), mp.mpf(0), mp.mpf(1)]]               # Crystal e2 ([010]/[01-10]) along E1

Q0_C_AXIS = [[mp.mpf(0), mp.mpf(0), mp.mpf(1)],
             [mp.mpf(1), mp.mpf(0), mp.mpf(0)],
             [mp.mpf(0), mp.mpf(1), mp.mpf(0)]]           # Crystal e3 ([001]/[0001] c-axis) along E1

def Q0_BASAL_ANGLE(phi):
    c, s = mp.cos(phi), mp.sin(phi)
    return [[c, s, mp.mpf(0)], [-s, c, mp.mpf(0)], [mp.mpf(0), mp.mpf(0), mp.mpf(1)]]


def eval_poly_pk2_cs(C_tilde, poly_fn):
    h_cs = mp.mpf("1e-40")
    S = [[mp.mpf(0)] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(i, 3):
            C_pert = [[mp.mpc(C_tilde[r][c]) for c in range(3)] for r in range(3)]
            if i == j:
                C_pert[i][i] += mp.mpc(0, h_cs)
                S[i][i] = 2 * mp.im(poly_fn(C_pert)) / h_cs
            else:
                C_pert[i][j] += mp.mpc(0, h_cs)
                C_pert[j][i] += mp.mpc(0, h_cs)
                dW = mp.im(poly_fn(C_pert)) / h_cs
                S[i][j] = dW
                S[j][i] = dW
    return S


def compute_exact_poly_curldiv_cartesian(inv_map_X_of_x, Q_cart_of_X, poly_fn, x_pt):
    """Standalone 125-digit Cartesian evaluation of curl_x(div_x T) for a specific polynomial W(C_tilde)."""
    h_cs = mp.mpf("1e-40")

    def eval_T(xp):
        F_inv = [[mp.mpf(0)] * 3 for _ in range(3)]
        for i in range(3):
            xc = [mp.mpc(v) for v in xp]
            xc[i] += mp.mpc(0, h_cs)
            Xc = inv_map_X_of_x(xc)
            for A in range(3):
                F_inv[A][i] = mp.im(Xc[A]) / h_cs
        F, _ = mat_inv3(F_inv)
        X_real = [mp.re(v) for v in inv_map_X_of_x([mp.mpc(v) for v in xp])]
        Q = Q_cart_of_X(X_real)
        C_cart = mat_mul3(mat_T3(F), F)
        C_tilde = mat_mul3(mat_T3(Q), mat_mul3(C_cart, Q))
        S_tilde = eval_poly_pk2_cs(C_tilde, poly_fn)
        FQ = mat_mul3(F, Q)
        return mat_mul3(FQ, mat_mul3(S_tilde, mat_T3(FQ)))

    h = mp.mpf("1e-11")
    cache = {}

    def get_T(di, dj, dk):
        key = (di, dj, dk)
        if key not in cache:
            cache[key] = eval_T([x_pt[0] + di * h, x_pt[1] + dj * h, x_pt[2] + dk * h])
        return cache[key]

    def shift_tuple(axis, s):
        t = [0, 0, 0]
        t[axis] = s
        return tuple(t)

    inv_h2 = mp.mpf(1) / (h * h)
    d2T = [[[[mp.mpf(0)] * 3 for _ in range(3)] for _ in range(3)] for _ in range(3)]
    for m in range(3):
        for s, w in zip(FD6_S2, FD6_W2):
            Ts = get_T(*shift_tuple(m, s))
            fac = w * inv_h2
            for a in range(3):
                for b in range(3):
                    d2T[m][m][a][b] += fac * Ts[a][b]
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

    return [
        sum(d2T[1][j][2][j] - d2T[2][j][1][j] for j in range(3)),
        sum(d2T[2][j][0][j] - d2T[0][j][2][j] for j in range(3)),
        sum(d2T[0][j][1][j] - d2T[1][j][0][j] for j in range(3)),
    ]


def verify_table4_grade1_rows_mpmath():
    """Independently cross-check ALL 15 Grade-1 rows of Table 4 in 125-digit Cartesian mpmath."""
    P_K1 = lambda C: (C[0][0] - C[1][1]) * (C[1][1] - C[2][2]) * (C[2][2] - C[0][0])
    P_J2 = lambda C: C[0][0] * C[1][1] + C[1][1] * C[2][2] + C[2][2] * C[0][0]
    P_C33_sq = lambda C: C[2][2]**2
    P_C12_C11 = lambda C: C[0][1] * C[0][0]
    P_Im_e1sq_e2b = lambda C: 2 * C[0][2] * C[1][2] * (C[0][0] - C[1][1]) - 2 * C[0][1] * (C[0][2]**2 - C[1][2]**2)
    P_Im_e1e2 = lambda C: C[1][2] * (C[0][0] - C[1][1]) + 2 * C[0][2] * C[0][1]
    P_Re_e1e2 = lambda C: C[0][2] * (C[0][0] - C[1][1]) - 2 * C[1][2] * C[0][1]
    P_Re_e2_3 = lambda C: (C[0][0] - C[1][1])**3 - 12 * (C[0][0] - C[1][1]) * C[0][1]**2
    P_Im_e2_3 = lambda C: 6 * (C[0][0] - C[1][1])**2 * C[0][1] - 8 * C[0][1]**3
    P_Re_e1_6 = lambda C: C[0][2]**6 - 15 * C[0][2]**4 * C[1][2]**2 + 15 * C[0][2]**2 * C[1][2]**4 - C[1][2]**6

    I3 = Q0_E1
    Q_110 = Q0_BASAL_ANGLE(mp.pi / 4)
    Q_P31 = Q0_C_AXIS
    Q_P31_T = mat_T3(Q_P31)
    c5, s5 = mp.mpf(3) / 5, mp.mpf(4) / 5
    Q_phi35 = [[c5, s5, mp.mpf(0)], [-s5, c5, mp.mpf(0)], [mp.mpf(0), mp.mpf(0), mp.mpf(1)]]

    def cyl_mat(X):
        R = mp.sqrt(X[0]**2 + X[1]**2)
        return [[X[0] / R, -X[1] / R, mp.mpf(0)],
                [X[1] / R,  X[0] / R, mp.mpf(0)],
                [mp.mpf(0), mp.mpf(0), mp.mpf(1)]]

    def sph_mat(X):
        R = mp.sqrt(X[0]**2 + X[1]**2 + X[2]**2)
        rho = mp.sqrt(X[0]**2 + X[1]**2)
        return [
            [X[0] / R, X[0] * X[2] / (R * rho), -X[1] / rho],
            [X[1] / R, X[1] * X[2] / (R * rho),  X[0] / rho],
            [X[2] / R, -rho / R,                 mp.mpf(0)],
        ]

    # Inverse maps X(x) for Table 4 canonical parameters:
    inv_t4_f0 = lambda x: [x[0] / 4, 2 * x[1], 2 * x[2]]
    def inv_t4_f1(x):
        r2 = x[0]**2 + x[1]**2
        th = mp.atan(x[1] / x[0])
        return [(r2 - 3) / 2, th - x[2], -th + 2 * x[2]]

    def inv_t4_f3(x):
        r2 = x[0]**2 + x[1]**2
        th = mp.atan(x[1] / x[0])
        R = mp.sqrt(r2 - 3)
        Th = th - x[2]
        return [R * mp.cos(Th), R * mp.sin(Th), -th + 2 * x[2]]

    def inv_t4_f4(x):
        r = mp.sqrt(x[0]**2 + x[1]**2 + x[2]**2)
        R = (r**3 - 7)**(mp.mpf(1) / 3)
        s = R / r
        return [s * x[0], s * x[1], s * x[2]]

    def inv_t4_f5(x):
        r = mp.sqrt(x[0]**2 + x[1]**2)
        th = mp.atan(x[1] / x[0])
        R = r / 2
        Th = 2 * (th - 3 * mp.log(R))
        return [R * mp.cos(Th), R * mp.sin(Th), 2 * x[2]]

    # Monolithic inverse maps X(x):
    def inv_m_f2(x):
        R = mp.sqrt(2 * x[0])
        return [R * mp.cos(x[1]), R * mp.sin(x[1]), x[2]]

    def inv_m_f3_inf(x):
        r2 = x[0]**2 + x[1]**2
        th = mp.atan(x[1] / x[0])
        R = mp.sqrt(r2 - 3)
        return [R * mp.cos(th), R * mp.sin(th), x[2]]

    def inv_m_f3_tor(x):
        r = mp.sqrt(x[0]**2 + x[1]**2)
        th = mp.atan(x[1] / x[0]) - x[2]
        return [r * mp.cos(th), r * mp.sin(th), x[2]]

    def inv_m_f5(x):
        r = mp.sqrt(x[0]**2 + x[1]**2)
        th = mp.atan(x[1] / x[0]) - mp.log(r)
        return [r * mp.cos(th), r * mp.sin(th), x[2]]

    # Spatial evaluation points x(X_0):
    x_f0 = [mp.mpf(0), mp.mpf(1) / 2, mp.mpf(0)]               # X_0 = (0, 1, 0)
    x_r2 = [mp.mpf(2), mp.mpf(0), mp.mpf(0)]                   # r = 2, theta = 0, z = 0
    x_f4 = [mp.mpf(6) / 5, mp.mpf(0), mp.mpf(8) / 5]           # r = 2, sin(th)=3/5, cos(th)=4/5, phi=0
    e_sph_f4 = [
        [mp.mpf(3) / 5, mp.mpf(4) / 5, mp.mpf(0)],
        [mp.mpf(0),     mp.mpf(0),     mp.mpf(1)],
        [mp.mpf(4) / 5, -mp.mpf(3) / 5, mp.mpf(0)],
    ]  # columns (e_r, e_theta, e_phi) at (sin th=3/5, cos th=4/5, phi=0) -> project via e_sph^T * v_cart

    th_m = mp.atan2(mp.mpf(4) / 5, mp.mpf(3) / 5)
    x_mf2 = [mp.mpf(1) / 2, th_m, mp.mpf(0)]
    x_mf3i = [mp.mpf(6) / 5, mp.mpf(8) / 5, mp.mpf(0)]
    x_mf3t = [mp.mpf(3) / 5, mp.mpf(4) / 5, mp.mpf(0)]
    x_mf4 = [mp.mpf(18) / 25, mp.mpf(24) / 25, mp.mpf(8) / 5]
    x_mf5 = [mp.mpf(3) / 5, mp.mpf(4) / 5, mp.mpf(0)]

    def proj_sph(v):
        return [sum(e_sph_f4[k][i] * v[k] for k in range(3)) for i in range(3)]

    Q_f0 = lambda X: rot_axis_angle([mp.mpf(1), mp.mpf(0), mp.mpf(0)], X[0] * X[1] + X[2]**2)

    cases = [
        ("Row  1 Fam.0 T_h <100>", inv_t4_f0, Q_f0, P_K1, x_f0, False,
         [mp.mpf(3969) / 2, mp.mpf(3969) / 32, mp.mpf(0)]),
        ("Row  2 Fam.1 T_h <110>", inv_t4_f1, lambda X: Q_110, P_K1, x_r2, False,
         [mp.mpf(0), -mp.mpf(1019) / 32, mp.mpf(2817) / 8]),
        ("Row  3 Fam.1 C_4h [110]", inv_t4_f1, lambda X: Q_110, P_Im_e1sq_e2b, x_r2, False,
         [mp.mpf(0), mp.mpf(255) / 2, mp.mpf(32)]),
        ("Row  4 Fam.1 C_i e_1", inv_t4_f1, lambda X: I3, P_C12_C11, x_r2, False,
         [mp.mpf(0), -mp.mpf(1) / 4, mp.mpf(0)]),
        ("Row  5 Fam.3 D_3d [0001]", inv_t4_f3, lambda X: mat_mul3(cyl_mat(X), Q_P31), P_Im_e1e2, x_r2, False,
         [mp.mpf(0), -mp.mpf(148), mp.mpf(304)]),
        ("Row  6 Fam.3 C_3i e_1", inv_t4_f3, lambda X: cyl_mat(X), P_Re_e1e2, x_r2, False,
         [mp.mpf(0), mp.mpf(583) / 4, -mp.mpf(325)]),
        ("Row  7 Fam.4 T_h <100>", inv_t4_f4, lambda X: sph_mat(X), P_K1, x_f4, True,
         [mp.mpf(0), mp.mpf(0), mp.mpf(28665) / 8]),
        ("Row  8 Fam.4 O_h <110>", inv_t4_f4, lambda X: mat_mul3(sph_mat(X), Q_110), P_J2, x_f4, True,
         [mp.mpf(0), mp.mpf(0), -mp.mpf(301) / 2]),
        ("Row  9 Fam.5 D_6h cos=3/5", inv_t4_f5, lambda X: mat_mul3(cyl_mat(X), mat_mul3(Q_P31_T, Q_phi35)), P_Re_e2_3, x_r2, False,
         [mp.mpf(0), mp.mpf(97609941) / 62500, mp.mpf(0)]),
        ("Row 10 Fam.5 C_6h phi=0", inv_t4_f5, lambda X: mat_mul3(cyl_mat(X), Q_P31_T), P_Im_e2_3, x_r2, False,
         [mp.mpf(0), mp.mpf(75843) / 32, mp.mpf(0)]),
        ("Row 11 Mono Fam.2 O_h", inv_m_f2, lambda X: I3, P_J2, x_mf2, False,
         [mp.mpf(0), mp.mpf(0), mp.mpf(1344) / 125]),
        ("Row 12 Mono Fam.3 inf D_6h", inv_m_f3_inf, lambda X: I3, P_Re_e2_3, x_mf3i, False,
         [mp.mpf(0), mp.mpf(0), mp.mpf(1282898331) / 125000]),
        ("Row 13 Mono Fam.3 tor D_6h", inv_m_f3_tor, lambda X: I3, P_Re_e1_6, x_mf3t, False,
         [mp.mpf(17064) / 3125, -mp.mpf(224352) / 3125, mp.mpf(0)]),
        ("Row 14 Mono Fam.4 D_6h", inv_t4_f4, lambda X: I3, P_C33_sq, x_mf4, False,
         [mp.mpf(223251) / 625, -mp.mpf(669753) / 2500, mp.mpf(0)]),
        ("Row 15 Mono Fam.5 O_h", inv_m_f5, lambda X: I3, P_J2, x_mf5, False,
         [mp.mpf(0), mp.mpf(0), -mp.mpf(2548) / 125]),
    ]

    max_err = mp.mpf(0)
    t4_recs = []
    for label, inv_m, Q_fn, p_fn, x_p, use_sph, target in cases:
        v_num = compute_exact_poly_curldiv_cartesian(inv_m, Q_fn, p_fn, x_p)
        if use_sph:
            v_num = proj_sph(v_num)
        err = max(abs(v_num[i] - target[i]) for i in range(3))
        assert err < mp.mpf("1e-45"), f"Table 4 mismatch on {label}: got {v_num}, target {target}, err={err}"
        if err > max_err:
            max_err = err
        t4_recs.append((f"Table 4 {label}", float(err), True))
    print(f"  [PASS (Exact Tbl4)] All 15/15 Grade-1 Table 4 rows verified in 125-digit mpmath | max err = {mp.nstr(max_err, 6)}", flush=True)
    return t4_recs


def run_all_classes_verification():
    THRESHOLD = mp.mpf("1e-45")
    x_test = [
        mp.mpf("1.85") + mp.pi / 30,
        mp.mpf("0.62") + mp.sqrt(2) / 25,
        mp.mpf("0.91") + mp.sqrt(5) / 35,
    ]

    print("=" * 82, flush=True)
    print("INDEPENDENT 125-DIGIT MPMATH VERIFIER: TETRAGONAL, TRIGONAL, HEXAGONAL & TRICLINIC", flush=True)
    print("=" * 82, flush=True)
    records = []

    def record(name, residual, expect_zero):
        passed = (residual < THRESHOLD) if expect_zero else (residual > mp.mpf("1e-5"))
        tag = "PASS (Universal)" if (expect_zero and passed) else (
            "PASS (Excluded)" if (not expect_zero and passed) else "FAIL"
        )
        print(f"  [{tag:16s}] {name:52s} | res = {mp.nstr(residual, 6)}", flush=True)
        assert passed, f"Failed {name}: res = {residual}"
        records.append((name, float(residual), expect_zero))

    psi_3d = lambda X: mp.sin(X[0] * X[1] + mp.mpf("0.8") * X[2]**2) + mp.mpf("0.4") * X[1]
    psi_1d = lambda X: mp.sin(mp.mpf("1.9") * X[0] + mp.mpf("0.2")) + mp.mpf("0.3") * X[0]**2
    psi_R = lambda X: mp.cos(mp.mpf("1.2") * mp.sqrt(X[0]**2 + X[1]**2)) + mp.mpf("0.4")

    # Deformation inverse maps:
    A_sph = mp.mpf("1.75")
    def inv_fam4(x):
        r = mp.sqrt(x[0]**2 + x[1]**2 + x[2]**2)
        R = (r**3 - A_sph)**(mp.mpf(1) / 3)
        s = R / r
        return [s * x[0], s * x[1], s * x[2]]

    def sph_triad(X):
        R = mp.sqrt(X[0]**2 + X[1]**2 + X[2]**2)
        rho = mp.sqrt(X[0]**2 + X[1]**2)
        E_R = [X[0] / R, X[1] / R, X[2] / R]
        E_Th = [X[0] * X[2] / (R * rho), X[1] * X[2] / (R * rho), -rho / R]
        E_Ph = [-X[1] / rho, X[0] / rho, mp.mpf(0)]
        return [[E_R[i], E_Th[i], E_Ph[i]] for i in range(3)]

    A1, B1, C1, D1, E1 = mp.mpf("1.1"), mp.mpf("0.7"), mp.mpf("1.3"), mp.mpf("0.4"), mp.mpf("0.5")
    F1 = (1 / A1 + D1 * E1) / C1
    det_YZ = C1 * F1 - D1 * E1

    def inv_fam1(x):
        r2 = x[0]**2 + x[1]**2
        th = mp.atan(x[1] / x[0])
        return [(r2 - B1) / (2 * A1), (F1 * th - D1 * x[2]) / det_YZ, (-E1 * th + C1 * x[2]) / det_YZ]

    def inv_fam3(x):
        r2 = x[0]**2 + x[1]**2
        th = mp.atan(x[1] / x[0])
        R = mp.sqrt((r2 - B1) / A1)
        Th = (F1 * th - D1 * x[2]) / det_YZ
        Z = (-E1 * th + C1 * x[2]) / det_YZ
        return [R * mp.cos(Th), R * mp.sin(Th), Z]

    def cyl_triad(X):
        R = mp.sqrt(X[0]**2 + X[1]**2)
        E_R = [X[0] / R, X[1] / R, mp.mpf(0)]
        E_Th = [-X[1] / R, X[0] / R, mp.mpf(0)]
        E_Z = [mp.mpf(0), mp.mpf(0), mp.mpf(1)]
        return [[E_R[i], E_Th[i], E_Z[i]] for i in range(3)]

    k5, A5, B5 = mp.mpf("1.4"), mp.mpf("0.9"), mp.mpf("0.8")
    C5 = 1 / (k5**2 * B5)
    def inv_fam5(x):
        r = mp.sqrt(x[0]**2 + x[1]**2)
        th = mp.atan(x[1] / x[0])
        R = r / k5
        Th = (th - A5 * mp.log(R)) / B5
        return [R * mp.cos(Th), R * mp.sin(Th), x[2] / C5]

    def cyl_axial_triad(X):
        R = mp.sqrt(X[0]**2 + X[1]**2)
        return [[mp.mpf(0), X[0] / R, -X[1] / R],
                [mp.mpf(0), X[1] / R, X[0] / R],
                [mp.mpf(1), mp.mpf(0), mp.mpf(0)]]

    # --- 1. Family 4 Spherical Shell Across C_4h, C_3i, C_6h, and C_i ---
    Q_sph_c = lambda X: local_basis_to_global_Q(sph_triad(X), psi_3d(X), Q0_C_AXIS)
    Q_sph_a = lambda X: local_basis_to_global_Q(sph_triad(X), psi_3d(X), Q0_E1)

    for grp in ("C_4h", "C_3i", "C_6h"):
        _, _, res = compute_div_and_curl_cartesian(inv_fam4, Q_sph_c, GROUPS_MP[grp], x_test, True)
        record(f"Family 4 Sph   | {grp:4s} | [001]/[0001]-rad + 3D psi(X)", res, True)
    _, _, res_f4_basal_D4h = compute_div_and_curl_cartesian(inv_fam4, Q_sph_a, GROUPS_MP["D_4h"], x_test, True)
    _, _, res_f4_basal_D3d = compute_div_and_curl_cartesian(inv_fam4, Q_sph_a, GROUPS_MP["D_3d"], x_test, True)
    _, _, res_f4_Ci = compute_div_and_curl_cartesian(inv_fam4, Q_sph_c, GROUPS_MP["C_i"], x_test, True)
    record("Family 4 Sph   | D_4h | Basal [100]-radial", res_f4_basal_D4h, False)
    record("Family 4 Sph   | D_3d | Basal [2-1-10]-radial", res_f4_basal_D3d, False)
    record("Family 4 Sph   | C_i  | Triclinic any orientation", res_f4_Ci, False)

    # --- 2. Tetragonal Splitting in Family 1 & Family 3 (D_4h vs C_4h) ---
    Q_f1_c = lambda X: local_basis_to_global_Q(Q0_E1, psi_1d(X), Q0_C_AXIS)
    Q_f1_100 = lambda X: local_basis_to_global_Q(Q0_E1, psi_1d(X), Q0_E1)
    Q_f1_110 = lambda X: local_basis_to_global_Q(Q0_E1, psi_1d(X), Q0_BASAL_ANGLE(mp.pi / 4))

    _, _, r_tet1 = compute_div_and_curl_cartesian(inv_fam1, Q_f1_c, GROUPS_MP["C_4h"], x_test, True)
    _, _, r_tet2 = compute_div_and_curl_cartesian(inv_fam1, Q_f1_100, GROUPS_MP["D_4h"], x_test, True)
    _, _, r_tet3 = compute_div_and_curl_cartesian(inv_fam1, Q_f1_110, GROUPS_MP["D_4h"], x_test, True)
    _, _, r_tet4 = compute_div_and_curl_cartesian(inv_fam1, Q_f1_100, GROUPS_MP["C_4h"], x_test, True)
    _, _, r_tet5 = compute_div_and_curl_cartesian(inv_fam1, Q_f1_110, GROUPS_MP["C_4h"], x_test, True)

    record("Family 1 Block | C_4h | [001]-normal + Bouligand", r_tet1, True)
    record("Family 1 Block | D_4h | Basal [100] + Bouligand", r_tet2, True)
    record("Family 1 Block | D_4h | Basal [110] + Bouligand", r_tet3, True)
    record("Family 1 Block | C_4h | Basal [100] + Bouligand", r_tet4, False)
    record("Family 1 Block | C_4h | Basal [110] + Bouligand", r_tet5, False)

    # --- 3. Trigonal Anomaly in Family 1 & Family 3 (D_3d vs C_3i) ---
    Q_f3_c = lambda X: local_basis_to_global_Q(cyl_triad(X), psi_R(X), Q0_C_AXIS)
    Q_f3_e1 = lambda X: local_basis_to_global_Q(cyl_triad(X), psi_R(X), Q0_E1)
    Q_f3_e2 = lambda X: local_basis_to_global_Q(cyl_triad(X), psi_R(X), Q0_E2)

    _, _, r_tri1 = compute_div_and_curl_cartesian(inv_fam3, Q_f3_c, GROUPS_MP["D_3d"], x_test, True)
    _, _, r_tri2 = compute_div_and_curl_cartesian(inv_fam3, Q_f3_e1, GROUPS_MP["D_3d"], x_test, True)
    _, _, r_tri3 = compute_div_and_curl_cartesian(inv_fam3, Q_f3_e2, GROUPS_MP["D_3d"], x_test, True)
    _, _, r_tri4 = compute_div_and_curl_cartesian(inv_fam3, Q_f3_e1, GROUPS_MP["C_3i"], x_test, True)
    _, _, r_tri5 = compute_div_and_curl_cartesian(inv_fam3, Q_f3_c, GROUPS_MP["C_3i"], x_test, True)

    record("Family 3 Tube  | D_3d | [0001]-radial (Quartz c-ax)", r_tri1, False)
    record("Family 3 Tube  | D_3d | Basal C_2 (e1) + Helix psi(R)", r_tri2, True)
    record("Family 3 Tube  | D_3d | Non-C_2 basal (e2)", r_tri3, False)
    record("Family 3 Tube  | C_3i | Basal (e1) -> 0 solutions!", r_tri4, False)
    record("Family 3 Tube  | C_3i | [0001]-radial -> 0 solutions!", r_tri5, False)

    # --- 4. Hexagonal Degree-3 Breaking of Transverse Isotropy (D_6h & C_6h) ---
    psi0 = mp.mpf("0.47")
    Q_f5_c = lambda X: local_basis_to_global_Q(cyl_axial_triad(X), psi0, Q0_C_AXIS)
    Q_f5_e1 = lambda X: local_basis_to_global_Q(cyl_axial_triad(X), psi0, Q0_E1)
    Q_f5_e2 = lambda X: local_basis_to_global_Q(cyl_axial_triad(X), psi0, Q0_E2)
    # Generic basal angle phi = 0.37 rad (not a multiple of pi/6 = 0.5236):
    Q_f5_gen = lambda X: local_basis_to_global_Q(cyl_axial_triad(X), psi0, Q0_BASAL_ANGLE(mp.mpf("0.37")))

    _, _, r_hex1 = compute_div_and_curl_cartesian(inv_fam5, Q_f5_c, GROUPS_MP["C_6h"], x_test, True)
    _, _, r_hex2 = compute_div_and_curl_cartesian(inv_fam5, Q_f5_e1, GROUPS_MP["D_6h"], x_test, True)
    _, _, r_hex3 = compute_div_and_curl_cartesian(inv_fam5, Q_f5_e2, GROUPS_MP["D_6h"], x_test, True)
    _, _, r_hex4 = compute_div_and_curl_cartesian(inv_fam5, Q_f5_gen, GROUPS_MP["D_6h"], x_test, True)
    _, _, r_hex5 = compute_div_and_curl_cartesian(inv_fam5, Q_f5_e1, GROUPS_MP["C_6h"], x_test, True)

    record("Family 5 Wedge | C_6h | [0001]-axial + Const psi0", r_hex1, True)
    record("Family 5 Wedge | D_6h | Basal C_2 (phi=0) + psi0", r_hex2, True)
    record("Family 5 Wedge | D_6h | Basal C_2 (phi=pi/2) + psi0", r_hex3, True)
    record("Family 5 Wedge | D_6h | Generic basal phi=0.37 (TI!)", r_hex4, False)
    record("Family 5 Wedge | C_6h | Basal e1 (phi=0) FAILS", r_hex5, False)

    # --- 5. Triclinic Family 1 & Family 5 Exclusion ---
    _, _, r_tric1 = compute_div_and_curl_cartesian(inv_fam1, Q_f1_100, GROUPS_MP["C_i"], x_test, True)
    _, _, r_tric5 = compute_div_and_curl_cartesian(inv_fam5, Q_f5_c, GROUPS_MP["C_i"], x_test, True)
    record("Family 1 Block | C_i  | Triclinic exclusion", r_tric1, False)
    record("Family 5 Wedge | C_i  | Triclinic exclusion", r_tric5, False)

    # --- 6. Corollary 4.4: Monolithic Cartesian Single Crystals Q(X) == Q_0 (constant) ---
    # Generic tilted SO(3) single-crystal boule orientation Q_boule for exclusion tests:
    u_tilt = [mp.mpf(1) / mp.sqrt(14), mp.mpf(2) / mp.sqrt(14), mp.mpf(3) / mp.sqrt(14)]
    Q_boule = rot_axis_angle(u_tilt, mp.mpf("0.73"))
    Q_mono_I = lambda X: Q0_E1
    Q_mono_boule = lambda X: Q_boule

    def inv_fam2(x):
        R = mp.sqrt(2 * (x[0] - B1) / A1)
        Th = (F1 * x[1] - D1 * x[2]) / det_YZ
        Z = (-E1 * x[1] + C1 * x[2]) / det_YZ
        return [R * mp.cos(Th), R * mp.sin(Th), Z]

    _, _, r_m_f1_ok = compute_div_and_curl_cartesian(inv_fam1, Q_mono_I, GROUPS_MP["D_6h"], x_test, True)
    _, _, r_m_f2_Oh = compute_div_and_curl_cartesian(inv_fam2, Q_mono_boule, GROUPS_MP["O_h"], x_test, True)
    _, _, r_m_f3_D6h = compute_div_and_curl_cartesian(inv_fam3, Q_mono_I, GROUPS_MP["D_6h"], x_test, True)
    _, _, r_m_f4_Oh = compute_div_and_curl_cartesian(inv_fam4, Q_mono_boule, GROUPS_MP["O_h"], x_test, True)
    _, _, r_m_f5_D6h = compute_div_and_curl_cartesian(inv_fam5, Q_mono_I, GROUPS_MP["D_6h"], x_test, True)

    record("Monolithic Q0  | D_6h | Family 1 (E_X in A_2) SURVIVES", r_m_f1_ok, True)
    record("Monolithic Q0  | O_h  | Family 2 (generic Q0) FAILS", r_m_f2_Oh, False)
    record("Monolithic Q0  | D_6h | Family 3 ([0001]||E_Z) FAILS", r_m_f3_D6h, False)
    record("Monolithic Q0  | O_h  | Family 4 (generic Q0) FAILS", r_m_f4_Oh, False)
    record("Monolithic Q0  | D_6h | Family 5 ([0001]||E_Z) FAILS", r_m_f5_D6h, False)

    t4_g1_recs = verify_table4_grade1_rows_mpmath()
    records.extend(t4_g1_recs)

    print("=" * 82, flush=True)
    print(f"ALL {len(records)} INDEPENDENT 125-DIGIT MPMATH GRAND-CLASSIFICATION CHECKS PASSED!", flush=True)
    print("=" * 82, flush=True)
    return records


if __name__ == "__main__":
    run_all_classes_verification()
