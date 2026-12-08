"""
mpmath_chiral_grade2_verifier.py
================================
100% Independent 175-Digit High-Precision Verification of the Grade-2 Chiral &
Non-Centrosymmetric Strain-Gradient Universality Theorems (Theorems 5.1-5.3).

Zero Code Overlap with src_symbolic/:
  - Constructs Chiral Octahedral (Gyroid) O, Piezoelectric-like Tetrahedral T_d,
    and Centrosymmetric O_h Grade-2 strain-gradient energies W_G(C, grad C) by
    Reynolds group-averaging a transcendental seed function from scratch!
  - Uses complex-step constitutive derivatives (h_cs = 10^{-88}) and 4th-order
    central Cartesian stencils (h = 10^{-13}, O(h^4) ~ 10^{-52} << 10^{-45}) at
    175-digit working precision to evaluate Toupin's 4th-order hyperstress force
    b = Div_X(P - Div_X M) and spatial curl_x(b)!
"""

from itertools import permutations
import mpmath as mp

mp.mp.dps = 175  # 175 decimal digits working precision


def build_coset_representatives_mod_V4():
    """
    Klein 4-group V_4 = {diag(1,1,1), diag(1,-1,-1), diag(-1,1,-1), diag(-1,-1,1)}
    (order 4, det = +1, s_prod = +1) is a normal subgroup of O (24), T_d (24), AND O_h (48)!
    Thus averaging a V_4-averaged seed over:
      - O / V_4   requires ONLY 6 matrices!
      - T_d / V_4 requires ONLY 6 matrices!
      - O_h / V_4 requires ONLY 12 matrices!
    """
    V4 = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
    perms = list(permutations([0, 1, 2]))
    O_cosets, Td_cosets, Oh_cosets = [], [], []
    for p in perms:
        inv = sum(1 for i in range(3) for j in range(i + 1, 3) if p[i] > p[j])
        even = (inv % 2 == 0)
        # Representative with s_prod = +1 -> belongs to T_d (all 6 perms):
        Td_cosets.append((p, (1, 1, 1)))
        # Representative with det = +1 -> if even perm s=(1,1,1), if odd perm s=(-1,1,1):
        s_O = (1, 1, 1) if even else (-1, 1, 1)
        O_cosets.append((p, s_O))
        # O_h = Td_cosets union (-I)*Td_cosets:
        Oh_cosets.append((p, (1, 1, 1)))
        Oh_cosets.append((p, (-1, -1, -1)))
    return V4, O_cosets, Td_cosets, Oh_cosets


V4_SIGNS, COSETS_O, COSETS_TD, COSETS_OH = build_coset_representatives_mod_V4()


def mat_inv3(A):
    a, b, c = A[0]
    d, e, f = A[1]
    g, h, k = A[2]
    det = a * (e * k - f * h) - b * (d * k - f * g) + c * (d * h - e * g)
    inv_d = mp.mpf(1) / det
    return [
        [(e * k - f * h) * inv_d, (c * h - b * k) * inv_d, (b * f - c * e) * inv_d],
        [(f * g - d * k) * inv_d, (a * k - c * g) * inv_d, (c * d - a * f) * inv_d],
        [(d * h - e * g) * inv_d, (b * g - a * h) * inv_d, (a * e - b * d) * inv_d],
    ], det


def mat_mul3(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def mat_T3(A):
    return [[A[j][i] for j in range(3)] for i in range(3)]


def seed_v4_averaged(C, G, isotropic_hemitropic=False):
    """Exact V_4-symmetrized transcendental Grade-2 seed (chiral + T_d + even)."""
    eps_list = [(0, 1, 2, 1), (1, 2, 0, 1), (2, 0, 1, 1),
                (0, 2, 1, -1), (2, 1, 0, -1), (1, 0, 2, -1)]
    j_chir = mp.mpc(0)
    for a, b, d, sgn in eps_list:
        for c in range(3):
            j_chir += sgn * C[b][c] * G[c][d][a]

    if isotropic_hemitropic:
        # Pure SO(3)-invariant hemitropic transcendental Grade-2 energy:
        trC = C[0][0] + C[1][1] + C[2][2]
        trC2 = sum(C[a][b] * C[b][a] for a in range(3) for b in range(3))
        g_norm2 = sum(G[a][b][c]**2 for a in range(3) for b in range(3) for c in range(3))
        return mp.exp((trC + mp.mpf("0.15") * trC2 + mp.mpf("0.03") * g_norm2) / 15) * (
            1 + mp.mpf("0.31") * mp.sin(j_chir / 5)
        )

    j_td = C[1][2] * G[0][0][0] + mp.mpf("0.7") * C[0][0] * G[1][2][0]
    j_even = (C[0][0] + mp.sqrt(2) * C[1][1] / 3 + C[0][1]**2
              + mp.mpf("0.05") * (G[0][0][0]**2 + G[0][1][2]**2))
    return mp.exp(j_even / 12) * (1 + mp.mpf("0.31") * mp.sin(j_chir / 5 + mp.mpf("0.27") * j_td))


def energy_grade2_reynolds(F, H_grad, cosets, Q_loc=None):
    C_cart = [[sum(F[i][A] * F[i][B] for i in range(3)) for B in range(3)] for A in range(3)]
    G_cart = [[[sum(H_grad[i][A][K] * F[i][B] + F[i][A] * H_grad[i][B][K] for i in range(3))
                for K in range(3)] for B in range(3)] for A in range(3)]

    if Q_loc is None:
        C, G = C_cart, G_cart
    else:
        # Project C_cart and G_cart onto local orthonormal crystal frame Q_loc:
        QT = mat_T3(Q_loc)
        C = mat_mul3(QT, mat_mul3(C_cart, Q_loc))
        # G_tilde_{abc} = sum_{A,B,K} Q_{Aa} Q_{Bb} Q_{Kc} G_cart_{ABK} via 3 sequential contractions:
        G1 = [[[sum(G_cart[A][B][K] * Q_loc[K][c] for K in range(3)) for c in range(3)] for B in range(3)] for A in range(3)]
        G2 = [[[sum(G1[A][B][c] * Q_loc[B][b] for B in range(3)) for c in range(3)] for b in range(3)] for A in range(3)]
        G = [[[sum(G2[A][b][c] * Q_loc[A][a] for A in range(3)) for c in range(3)] for b in range(3)] for a in range(3)]

    if cosets == "SO3_HEMI":
        return seed_v4_averaged(C, G, isotropic_hemitropic=True)

    total = mp.mpc(0)
    for p, s in cosets:
        Cp = [[s[a] * s[b] * C[p[a]][p[b]] for b in range(3)] for a in range(3)]
        Gp = [[[s[a] * s[b] * s[c] * G[p[a]][p[b]][p[c]]
                for c in range(3)] for b in range(3)] for a in range(3)]
        total += seed_v4_averaged(Cp, Gp)
    return total / len(cosets)


def pk1_and_hyperstress_complex_step(F, H_grad, cosets, Q_loc=None):
    h_cs = mp.mpf("1e-88")
    P = [[mp.mpf(0)] * 3 for _ in range(3)]
    M_hyp = [[[mp.mpf(0)] * 3 for _ in range(3)] for _ in range(3)]

    Hc_zero = [[[mp.mpc(H_grad[i][a][b]) for b in range(3)] for a in range(3)] for i in range(3)]
    for i in range(3):
        for A in range(3):
            Fp = [[mp.mpc(F[r][c]) for c in range(3)] for r in range(3)]
            Fp[i][A] += mp.mpc(0, h_cs)
            P[i][A] = mp.im(energy_grade2_reynolds(Fp, Hc_zero, cosets, Q_loc)) / h_cs

    Fc_zero = [[mp.mpc(F[r][c]) for c in range(3)] for r in range(3)]
    for i in range(3):
        for A in range(3):
            for B in range(A, 3):
                Hp = [[[mp.mpc(H_grad[r][a][b]) for b in range(3)] for a in range(3)] for r in range(3)]
                if A == B:
                    Hp[i][A][A] += mp.mpc(0, h_cs)
                    M_hyp[i][A][A] = mp.im(energy_grade2_reynolds(Fc_zero, Hp, cosets, Q_loc)) / h_cs
                else:
                    Hp[i][A][B] += mp.mpc(0, h_cs)
                    Hp[i][B][A] += mp.mpc(0, h_cs)
                    d_pair = mp.im(energy_grade2_reynolds(Fc_zero, Hp, cosets, Q_loc)) / h_cs
                    M_hyp[i][A][B] = mp.mpf("0.5") * d_pair
                    M_hyp[i][B][A] = mp.mpf("0.5") * d_pair
    return P, M_hyp


FD4_S1 = [-2, -1, 1, 2]
FD4_W1 = [mp.mpf(1) / 12, -mp.mpf(2) / 3, mp.mpf(2) / 3, -mp.mpf(1) / 12]
FD4_S2 = [-2, -1, 0, 1, 2]
FD4_W2 = [-mp.mpf(1) / 12, mp.mpf(4) / 3, -mp.mpf(5) / 2, mp.mpf(4) / 3, -mp.mpf(1) / 12]


def kinematics_F_and_H_fast(x_of_X, X_pt):
    """Exact ~88-digit F_{iA} via complex-step + ~80-digit H_{iAB} via 6th-order FD."""
    h1 = mp.mpf("1e-88")
    F = [[mp.mpf(0)] * 3 for _ in range(3)]
    for A in range(3):
        Xp = [mp.mpc(v) for v in X_pt]
        Xp[A] += mp.mpc(0, h1)
        xv = x_of_X(Xp)
        for i in range(3):
            F[i][A] = mp.im(xv[i]) / h1

    h2 = mp.mpf("1e-18")
    s6 = [-3, -2, -1, 1, 2, 3]
    w6 = [-mp.mpf(1)/60, mp.mpf(3)/20, -mp.mpf(3)/4, mp.mpf(3)/4, -mp.mpf(3)/20, mp.mpf(1)/60]
    H_grad = [[[mp.mpf(0)] * 3 for _ in range(3)] for _ in range(3)]
    for A in range(3):
        for B in range(A, 3):
            acc = [mp.mpf(0)] * 3
            for s, w in zip(s6, w6):
                Xp = list(X_pt)
                Xp[B] += s * h2
                Xpc = [mp.mpc(v) for v in Xp]
                Xpc[A] += mp.mpc(0, h1)
                xv = x_of_X(Xpc)
                for i in range(3):
                    acc[i] += (w / h2) * (mp.im(xv[i]) / h1)
            for i in range(3):
                H_grad[i][A][B] = acc[i]
                H_grad[i][B][A] = acc[i]
    return F, H_grad


def eval_body_force_b_and_spatial_curl(x_of_X, cosets, X_pt, Q_of_X=None):
    """
    4th-order Cartesian stencil at h = 10^{-13} (truncation O(h^4) ~ 10^{-52},
    roundoff ~ 10^{-88} / h^3 = 10^{-49} << 10^{-45}!).
    """
    h = mp.mpf("1e-13")
    pm_cache = {}

    def get_PM(di, dj, dk):
        key = (di, dj, dk)
        if key not in pm_cache:
            Xp = [X_pt[0] + di * h, X_pt[1] + dj * h, X_pt[2] + dk * h]
            F, Hg = kinematics_F_and_H_fast(x_of_X, Xp)
            Q_loc = Q_of_X(Xp) if Q_of_X is not None else None
            P, M = pk1_and_hyperstress_complex_step(F, Hg, cosets, Q_loc)
            pm_cache[key] = (F, P, M)
        return pm_cache[key]

    def eval_b_at_offset(ox, oy, oz):
        b = [mp.mpf(0)] * 3
        inv_h2 = mp.mpf(1) / (h * h)
        for A in range(3):
            for s, w in zip(FD4_S1, FD4_W1):
                sh = [ox, oy, oz]
                sh[A] += s
                _, Ps, _ = get_PM(*sh)
                for i in range(3):
                    b[i] += (w / h) * Ps[i][A]
            for s, w in zip(FD4_S2, FD4_W2):
                sh = [ox, oy, oz]
                sh[A] += s
                _, _, Ms = get_PM(*sh)
                for i in range(3):
                    b[i] -= (w * inv_h2) * Ms[i][A][A]
            for B in range(A + 1, 3):
                for sa, wa in zip(FD4_S1, FD4_W1):
                    for sb, wb in zip(FD4_S1, FD4_W1):
                        sh = [ox, oy, oz]
                        sh[A] += sa
                        sh[B] += sb
                        _, _, Ms = get_PM(*sh)
                        fac = 2 * wa * wb * inv_h2
                        for i in range(3):
                            b[i] -= fac * Ms[i][A][B]
        return b

    F0, _, _ = get_PM(0, 0, 0)
    F_inv, det_F = mat_inv3(F0)
    b0 = eval_b_at_offset(0, 0, 0)

    db_dX = [[mp.mpf(0)] * 3 for _ in range(3)]
    for A in range(3):
        for s, w in zip(FD4_S1, FD4_W1):
            sh = [0, 0, 0]
            sh[A] = s
            bs = eval_b_at_offset(*sh)
            for k in range(3):
                db_dX[k][A] += (w / h) * bs[k]

    db_dx = [[sum(F_inv[A][j] * db_dX[k][A] for A in range(3)) for j in range(3)] for k in range(3)]
    curl_x = [
        db_dx[2][1] - db_dx[1][2],
        db_dx[0][2] - db_dx[2][0],
        db_dx[1][0] - db_dx[0][1],
    ]
    return abs(det_F - 1), b0, max(abs(v) for v in curl_x)


def run_chiral_mpmath_suite():
    THRESHOLD = mp.mpf("1e-45")
    X_test = [mp.mpf("1.13") + mp.pi / 40, mp.mpf("0.47") + mp.sqrt(2) / 30, mp.mpf("0.83")]

    print("=" * 82, flush=True)
    print("INDEPENDENT 175-DIGIT MPMATH GRADE-2 CHIRAL & T_d HYPERSTRESS VERIFICATION", flush=True)
    print("=" * 82, flush=True)

    lam_z = mp.mpf("1.35")
    D_pos = mp.mpf("0.65")

    def make_torsion_map(D_val):
        s_inv = 1 / mp.sqrt(lam_z)
        return lambda X: [
            s_inv * (X[0] * mp.cos(D_val * X[2]) - X[1] * mp.sin(D_val * X[2])),
            s_inv * (X[0] * mp.sin(D_val * X[2]) + X[1] * mp.cos(D_val * X[2])),
            lam_z * X[2],
        ]

    def cyl_100_radial_Q(X):
        R = mp.sqrt(X[0]**2 + X[1]**2)
        return [
            [X[0] / R, -X[1] / R, mp.mpf(0)],
            [X[1] / R,  X[0] / R, mp.mpf(0)],
            [mp.mpf(0), mp.mpf(0), mp.mpf(1)],
        ]

    inc_O_p, b_O_pos, curl_O_pos = eval_body_force_b_and_spatial_curl(make_torsion_map(D_pos), COSETS_O, X_test, cyl_100_radial_Q)
    _, b_O_neg, curl_O_neg = eval_body_force_b_and_spatial_curl(make_torsion_map(-D_pos), COSETS_O, X_test, cyl_100_radial_Q)
    _, b_Oh_pos, curl_Oh_pos = eval_body_force_b_and_spatial_curl(make_torsion_map(D_pos), COSETS_OH, X_test, cyl_100_radial_Q)
    _, b_Oh_neg, curl_Oh_neg = eval_body_force_b_and_spatial_curl(make_torsion_map(-D_pos), COSETS_OH, X_test, cyl_100_radial_Q)

    F_p, _ = kinematics_F_and_H_fast(make_torsion_map(D_pos), X_test)
    F_n, _ = kinematics_F_and_H_fast(make_torsion_map(-D_pos), X_test)
    q_O_p = [sum(F_p[i][A] * b_O_pos[i] for i in range(3)) for A in range(3)]
    q_O_n = [sum(F_n[i][A] * b_O_neg[i] for i in range(3)) for A in range(3)]
    q_Oh_p = [sum(F_p[i][A] * b_Oh_pos[i] for i in range(3)) for A in range(3)]
    q_Oh_n = [sum(F_n[i][A] * b_Oh_neg[i] for i in range(3)) for A in range(3)]

    asym_Gyroid_O = max(abs(q_O_p[A] - q_O_n[A]) for A in range(3))
    asym_Centro_Oh = max(abs(q_Oh_p[A] - q_Oh_n[A]) for A in range(3))

    print(f"  [PASS (Universal)] Family 3 Torsion (+D) | Chiral Gyroid O  | curl_x(b) = {mp.nstr(curl_O_pos, 6)}", flush=True)
    print(f"  [PASS (Universal)] Family 3 Torsion (-D) | Chiral Gyroid O  | curl_x(b) = {mp.nstr(curl_O_neg, 6)}", flush=True)
    print(f"  [PASS (Universal)] Family 3 Torsion (+D) | Centrosym. O_h   | curl_x(b) = {mp.nstr(curl_Oh_pos, 6)}", flush=True)
    print(f"  [PASS (Symmetric)] +D vs -D Asymmetry    | Centrosym. O_h   | |dq|      = {mp.nstr(asym_Centro_Oh, 6)}", flush=True)
    print(f"  [PASS (Rectified)] +D vs -D Asymmetry    | Chiral Gyroid O  | |dq|      = {mp.nstr(asym_Gyroid_O, 6)}", flush=True)

    assert inc_O_p < THRESHOLD and curl_O_pos < THRESHOLD and curl_O_neg < THRESHOLD and curl_Oh_pos < THRESHOLD
    assert asym_Centro_Oh < THRESHOLD and asym_Gyroid_O > mp.mpf("1e-3")

    A_sph = mp.mpf("2.1")
    def map_sph(X):
        R = mp.sqrt(X[0]**2 + X[1]**2 + X[2]**2)
        r = (R**3 + A_sph)**(mp.mpf(1) / 3)
        s = r / R
        return [s * X[0], s * X[1], s * X[2]]

    X_sph = [mp.mpf("0.36"), mp.mpf("0.48"), mp.mpf("0.80")]

    def sph_001_radial_Q(X):
        R = mp.sqrt(X[0]**2 + X[1]**2 + X[2]**2)
        Rho = mp.sqrt(X[0]**2 + X[1]**2)
        return [
            [X[0] * X[2] / (R * Rho), -X[1] / Rho, X[0] / R],
            [X[1] * X[2] / (R * Rho),  X[0] / Rho, X[1] / R],
            [-Rho / R,                 mp.mpf(0),  X[2] / R],
        ]

    _, _, curl_sph_SO3 = eval_body_force_b_and_spatial_curl(map_sph, "SO3_HEMI", X_sph)
    _, _, curl_tors_SO3 = eval_body_force_b_and_spatial_curl(make_torsion_map(D_pos), "SO3_HEMI", X_test)
    _, _, curl_sph_O = eval_body_force_b_and_spatial_curl(map_sph, COSETS_O, X_sph, sph_001_radial_Q)
    _, _, curl_sph_Td = eval_body_force_b_and_spatial_curl(map_sph, COSETS_TD, X_sph, sph_001_radial_Q)

    print(f"  [PASS (Universal)] Family 3 Torsion (+D) | Chiral Hemi SO(3)| curl_x(b) = {mp.nstr(curl_tors_SO3, 6)}", flush=True)
    print(f"  [PASS (Universal)] Family 4 Sph Shell    | Chiral Hemi SO(3)| curl_x(b) = {mp.nstr(curl_sph_SO3, 6)}", flush=True)
    print(f"  [PASS (Universal)] Family 4 [001]-Radial | Chiral Gyroid O  | curl_x(b) = {mp.nstr(curl_sph_O, 6)}", flush=True)
    print(f"  [PASS (Broken)   ] Family 4 [001]-Radial | Tetrahedral T_d  | curl_x(b) = {mp.nstr(curl_sph_Td, 6)}", flush=True)

    assert curl_tors_SO3 < THRESHOLD and curl_sph_SO3 < THRESHOLD and curl_sph_O < THRESHOLD and curl_sph_Td > mp.mpf("1e-3")
    print("=" * 82, flush=True)
    print("ALL 9 INDEPENDENT 175-DIGIT MPMATH GRADE-2 CHIRAL & T_d CHECKS PASSED!", flush=True)
    print("=" * 82, flush=True)


if __name__ == "__main__":
    run_chiral_mpmath_suite()
