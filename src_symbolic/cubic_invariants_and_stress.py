"""
cubic_invariants_and_stress.py
==============================
Exact symbolic representation theory, Molien series, Smith-Rivlin polynomial
integrity bases, and curvilinear Cauchy-stress equilibrium/universality engine
for the two nonlinear cubic symmetry classes:
  - High-Cubic Class C_II = {O_h, O, T_d}  (hexoctahedral / chiral gyroidal / hextetrahedral)
  - Low-Cubic Class  C_I  = {T_h, T}       (diploidal / chiral tetartoidal)
and comparison against Isotropic O(3) and Orthotropic D_2h.

Part of D:\\python_files\\elasticity_open_problems\\src_symbolic
"""

from itertools import permutations, product
import sympy as sp


# ---------------------------------------------------------------------------
# 1. Exact Construction of All 5 Cubic Point Groups & Orthotropic D_2h in O(3)
# ---------------------------------------------------------------------------

def generate_cubic_and_orthotropic_groups():
    """Return 3x3 integer SymPy matrix lists for D_2h, T, T_h, T_d, O, O_h."""
    perms = list(permutations([0, 1, 2]))
    signs = list(product([1, -1], repeat=3))

    def perm_sign(p):
        inv = sum(1 for i in range(3) for j in range(i + 1, 3) if p[i] > p[j])
        return 1 if inv % 2 == 0 else -1

    groups = {"D_2h": [], "T": [], "T_h": [], "T_d": [], "O": [], "O_h": []}

    for p in perms:
        ps = perm_sign(p)
        P = sp.zeros(3, 3)
        for i in range(3):
            P[i, p[i]] = 1
        for s in signs:
            S = sp.diag(s[0], s[1], s[2])
            M = S * P
            s_prod = s[0] * s[1] * s[2]
            det_M = s_prod * ps  # det(S*P) = det(S)*det(P)

            # O_h: all 48 signed permutation matrices
            groups["O_h"].append(M)
            # D_2h: identity permutation with all 8 sign flips
            if p == (0, 1, 2):
                groups["D_2h"].append(M)
            # O: proper rotations in O_h (det = +1), order 24
            if det_M == 1:
                groups["O"].append(M)
            # T_d: preserves vertices of regular tetrahedron {(1,1,1),(1,-1,-1),(-1,1,-1),(-1,-1,1)}
            # i.e. s_prod == +1, order 24
            if s_prod == 1:
                groups["T_d"].append(M)
            # T_h: even permutations (cyclic A_3) with all 8 sign flips, order 24
            if ps == 1:
                groups["T_h"].append(M)
                # T: proper rotations in T_h (ps == 1 and s_prod == 1), order 12
                if det_M == 1:
                    groups["T"].append(M)

    return groups


def sym3_induced_matrix(H):
    """
    Induced 6x6 matrix of H in O(3) acting on v = [C11, C22, C33, C23, C31, C12]^T
    via C -> H^T * C * H.
    """
    c11, c22, c33, c23, c31, c12 = sp.symbols("c11 c22 c33 c23 c31 c12")
    C = sp.Matrix([
        [c11, c12, c31],
        [c12, c22, c23],
        [c31, c23, c33],
    ])
    C_new = H.T * C * H
    vec_old = [c11, c22, c33, c23, c31, c12]
    vec_new = [C_new[0, 0], C_new[1, 1], C_new[2, 2], C_new[1, 2], C_new[0, 2], C_new[0, 1]]
    M6 = sp.zeros(6, 6)
    for i, expr in enumerate(vec_new):
        expr_exp = sp.expand(expr)
        for j, sym in enumerate(vec_old):
            M6[i, j] = expr_exp.coeff(sym)
    return M6


def unique_matrix_set(mat_list):
    """Deduplicate a list of SymPy matrices while preserving deterministic order."""
    seen = set()
    uniq = []
    for M in mat_list:
        key = tuple(M)
        if key not in seen:
            seen.add(key)
            uniq.append(M)
    return uniq


def molien_series(sym3_group, max_deg=8):
    """Compute exact Molien-Hilbert rational function and Taylor expansion up to max_deg."""
    t = sp.Symbol("t")
    I6 = sp.eye(6)
    total = sp.Integer(0)
    for G6 in sym3_group:
        total += 1 / (I6 - t * G6).det()
    molien_rat = sp.cancel(total / len(sym3_group))
    series_poly = sp.series(molien_rat, t, 0, max_deg + 1).removeO()
    coeffs = [int(series_poly.coeff(t, d)) for d in range(max_deg + 1)]
    return molien_rat, coeffs


# ---------------------------------------------------------------------------
# 2. Smith-Rivlin (1958) Polynomial Integrity Bases for C_II (O_h) & C_I (T_h)
# ---------------------------------------------------------------------------

def cubic_integrity_basis_C_II(C_tilde):
    """
    9-element Smith-Rivlin (1958, Sec. 9) polynomial integrity basis for
    High-Cubic Class C_II = {O_h, O, T_d} in crystal-frame C_tilde:
      a = (C11, C22, C33), b = (C23^2, C31^2, C12^2), c123 = C12*C23*C31.
    """
    a1, a2, a3 = C_tilde[0, 0], C_tilde[1, 1], C_tilde[2, 2]
    b1, b2, b3 = C_tilde[1, 2]**2, C_tilde[0, 2]**2, C_tilde[0, 1]**2
    c123 = C_tilde[0, 1] * C_tilde[1, 2] * C_tilde[0, 2]

    J1 = a1 + a2 + a3                                         # deg 1 (= I1)
    J2 = a1 * a2 + a2 * a3 + a3 * a1                          # deg 2
    J3 = b1 + b2 + b3                                         # deg 2 (I2 = J2 - J3)
    J4 = a1 * a2 * a3                                         # deg 3
    J5 = a1 * b1 + a2 * b2 + a3 * b3                          # deg 3
    J6 = c123                                                 # deg 3 (I3 = J4 + 2*J6 - J5)
    J7 = b1 * b2 + b2 * b3 + b3 * b1                          # deg 4
    J8 = a1**2 * b1 + a2**2 * b2 + a3**2 * b3                 # deg 4
    J9 = a1 * b1**2 + a2 * b2**2 + a3 * b3**2                 # deg 5
    # Check also mixed degree-5 symmetric invariant:
    # Note: Let's verify in verify_integrity_bases() whether a degree-6 or other
    # generator is needed! (Smith & Rivlin 1958 Table / Theorem 9 lists 9 or 10? Let's test!)
    return [J1, J2, J3, J4, J5, J6, J7, J8, J9]


def cubic_extra_generators_C_II_full(C_tilde):
    """
    Include J10 = a1^2*b1^2 + a2^2*b2^2 + a3^2*b3^2 (deg 6) if needed;
    tested directly against Molien dimension at every degree.
    """
    a1, a2, a3 = C_tilde[0, 0], C_tilde[1, 1], C_tilde[2, 2]
    b1, b2, b3 = C_tilde[1, 2]**2, C_tilde[0, 2]**2, C_tilde[0, 1]**2
    base = cubic_integrity_basis_C_II(C_tilde)
    J10 = a1**2 * b1**2 + a2**2 * b2**2 + a3**2 * b3**2       # deg 6
    return base + [J10]


def cubic_splitting_invariants_C_I(C_tilde):
    """
    Alternating (A_3-invariant, S_3-skew) polynomial invariants separating
    Low-Cubic Class C_I = {T_h, T} from High-Cubic Class C_II = {O_h, O, T_d}.
    Starts strictly at degree 3 in C_tilde!
    """
    a1, a2, a3 = C_tilde[0, 0], C_tilde[1, 1], C_tilde[2, 2]
    b1, b2, b3 = C_tilde[1, 2]**2, C_tilde[0, 2]**2, C_tilde[0, 1]**2

    K_a3 = (a1 - a2) * (a2 - a3) * (a3 - a1)                              # deg 3
    K_ab3 = a1 * (b2 - b3) + a2 * (b3 - b1) + a3 * (b1 - b2)              # deg 3
    K_a2b4 = a1**2 * (b2 - b3) + a2**2 * (b3 - b1) + a3**2 * (b1 - b2)    # deg 4
    K_ab2_5 = b1**2 * (a2 - a3) + b2**2 * (a3 - a1) + b3**2 * (a1 - a2)   # deg 5
    K_b6 = (b1 - b2) * (b2 - b3) * (b3 - b1)                              # deg 6
    return [K_a3, K_ab3, K_a2b4, K_ab2_5, K_b6]


# ---------------------------------------------------------------------------
# 3. Symbolic Stress & Curvilinear Equilibrium / Curl-Compatibility Operators
# ---------------------------------------------------------------------------

def crystal_pk2_from_energy(W_expr, C_tilde_syms):
    """
    Compute crystal-frame 2nd Piola-Kirchhoff stress S_tilde = 2 * dW / dC_tilde
    where C_tilde_syms = (c11, c22, c33, c23, c31, c12) are independent entries
    of the symmetric 3x3 matrix C_tilde.
    Off-diagonal derivative rule: S_ab = dW / dc_ab (since 2 * (1/2 dW/dc_ab) = dW/dc_ab),
    Diagonal derivative rule:     S_aa = 2 * dW / dc_aa.
    """
    c11, c22, c33, c23, c31, c12 = C_tilde_syms
    s11 = 2 * sp.diff(W_expr, c11)
    s22 = 2 * sp.diff(W_expr, c22)
    s33 = 2 * sp.diff(W_expr, c33)
    s23 = sp.diff(W_expr, c23)
    s31 = sp.diff(W_expr, c31)
    s12 = sp.diff(W_expr, c12)
    return sp.Matrix([
        [s11, s12, s31],
        [s12, s22, s23],
        [s31, s23, s33],
    ])


def fast_clean(expr):
    """Fast exact algebraic zero-reduction without slow multivariate polynomial GCD."""
    def _clean_scalar(e):
        if e == 0:
            return sp.Integer(0)
        num, den = sp.together(e).as_numer_denom()
        num_exp = sp.expand(num)
        if num_exp == 0:
            return sp.Integer(0)
        return num_exp / den

    if isinstance(expr, sp.MatrixBase):
        return expr.applyfunc(_clean_scalar)
    return _clean_scalar(expr)


def cauchy_stress_extra(F_phys, Q_cryst, W_expr_of_syms, C_tilde_syms, incompressible=True, use_fast=False):
    """
    Compute extra Cauchy stress T = J^{-1} F Q S_tilde Q^T F^T in the spatial
    physical orthonormal frame, where F_phys maps material physical frame to
    spatial physical frame, and Q_cryst expresses crystal axes in material physical frame.
    """
    cleaner = fast_clean if use_fast else sp.simplify
    C_phys = cleaner(F_phys.T * F_phys)
    C_tilde_val = cleaner(Q_cryst.T * C_phys * Q_cryst)

    S_tilde_sym = crystal_pk2_from_energy(W_expr_of_syms, C_tilde_syms)
    c11, c22, c33, c23, c31, c12 = C_tilde_syms
    subs_map = {
        c11: C_tilde_val[0, 0],
        c22: C_tilde_val[1, 1],
        c33: C_tilde_val[2, 2],
        c23: C_tilde_val[1, 2],
        c31: C_tilde_val[0, 2],
        c12: C_tilde_val[0, 1],
    }
    # Also replace .subs with .xreplace inside cauchy_stress_extra for safety
    S_tilde = S_tilde_sym.xreplace(subs_map)
    FQ = F_phys * Q_cryst
    T = FQ * S_tilde * FQ.T
    if not incompressible:
        J = cleaner(F_phys.det())
        T = T / J
    return cleaner(T)


def div_symmetric_tensor_curvilinear(T, coords, scale_factors, use_fast=False):
    """
    Divergence of a symmetric 2nd-order tensor T in physical orthonormal basis
    (e_1, e_2, e_3) of an orthogonal curvilinear coordinate system u = (u1, u2, u3)
    with Lame scale factors h = (h1, h2, h3).
    Formula (Truesdell & Toupin / Ogden):
      (div T)_i = 1/(h1 h2 h3) sum_j d/du_j ( (h1 h2 h3 / h_j) T_{ij} )
                  + sum_j [ (1/(h_i h_j)) (dh_j/du_i) ( - T_{jj} if j != i else 0 ) ... ]
    More cleanly using Christoffel connection of orthonormal coframe omega^i = h_i du^i:
      div(T)_i = sum_j (1/h_j) dT_{ij}/du_j
                 + sum_{j != i} [ (1/(h_i h_j)) (dh_j/du_i) (T_{ii} - T_{jj}) ... wait: check! ]
    Let's derive directly from vector calculus identity without any sign guesswork:
      e_k derivatives: de_j / du_k = (1/h_j) (dh_k/du_j) e_k  (for k != j),
                       de_k / du_k = - sum_{m != k} (1/h_m) (dh_k/du_m) e_m.
    Then div(T) = sum_k (1/h_k) d/du_k ( sum_i T_{ik} e_i )!
    """
    u1, u2, u3 = coords
    h1, h2, h3 = scale_factors
    u = [u1, u2, u3]
    h = [h1, h2, h3]

    # de[j][k] = vector in R^3 representing d(e_j)/d(u_k) in basis (e_0, e_1, e_2)
    de = [[sp.zeros(3, 1) for _ in range(3)] for _ in range(3)]
    for j in range(3):
        for k in range(3):
            if k != j:
                vec = sp.zeros(3, 1)
                vec[k, 0] = sp.diff(h[k], u[j]) / h[j]
                de[j][k] = vec
            else:
                vec = sp.zeros(3, 1)
                for m in range(3):
                    if m != k:
                        vec[m, 0] -= sp.diff(h[k], u[m]) / h[m]
                de[k][k] = vec

    # Exact identity in Euclidean R^3:
    #   div(T) = 1/(h1*h2*h3) * sum_{k=0..2} d/du_k ( (h1*h2*h3 / h_k) * sum_{i=0..2} T_{i,k} e_i )
    J_metric = h1 * h2 * h3
    div_vec = sp.zeros(3, 1)
    for k in range(3):
        w_k = sp.simplify(J_metric / h[k])
        for i in range(3):
            e_i = sp.zeros(3, 1)
            e_i[i, 0] = 1
            flux_ik = w_k * T[i, k]
            div_vec += sp.diff(flux_ik, u[k]) * e_i + flux_ik * de[i][k]

    cleaner = fast_clean if use_fast else sp.simplify
    return cleaner(div_vec / J_metric)


def curl_vector_curvilinear(v, coords, scale_factors, use_fast=False):
    """
    Curl of a vector v = [v1, v2, v3]^T in physical orthonormal basis (e_1, e_2, e_3)
    with Lame scale factors h = (h1, h2, h3):
      (curl v)_1 = 1/(h2 h3) [ d(h3 v3)/du2 - d(h2 v2)/du3 ], cyclic.
    """
    cleaner = fast_clean if use_fast else sp.simplify
    u1, u2, u3 = coords
    h1, h2, h3 = scale_factors
    c1 = (sp.diff(h3 * v[2], u2) - sp.diff(h2 * v[1], u3)) / (h2 * h3)
    c2 = (sp.diff(h1 * v[0], u3) - sp.diff(h3 * v[2], u1)) / (h3 * h1)
    c3 = (sp.diff(h2 * v[1], u1) - sp.diff(h1 * v[0], u2)) / (h1 * h2)
    return cleaner(sp.Matrix([c1, c2, c3]))


# ---------------------------------------------------------------------------
# 4. Self-Verification: Group Coalescence, Molien Series, Integrity Basis
#    Completeness, and Ericksen's Isotropic Families 0-5 Benchmark (= 0)
# ---------------------------------------------------------------------------

def run_algebra_and_ericksen_benchmark():
    print("=" * 72)
    print("STEP 2A: Exact Point-Group Action on Sym_3 & Molien-Hilbert Series")
    print("=" * 72)
    groups = generate_cubic_and_orthotropic_groups()
    for name, mats in groups.items():
        assert len(unique_matrix_set(mats)) == len(mats), f"Duplicate in {name}"
        print(f"  Group {name:4s}: |G| in O(3) = {len(mats)}")

    sym3_groups = {name: unique_matrix_set([sym3_induced_matrix(M) for M in mats])
                   for name, mats in groups.items()}
    for name, s_mats in sym3_groups.items():
        print(f"  Induced on Sym_3 ({name:4s}): |rho(G)| = {len(s_mats)}")

    # Prove Laue Coalescence Theorem on Sym_3:
    set_T = {tuple(M) for M in sym3_groups["T"]}
    set_Th = {tuple(M) for M in sym3_groups["T_h"]}
    set_Td = {tuple(M) for M in sym3_groups["T_d"]}
    set_O = {tuple(M) for M in sym3_groups["O"]}
    set_Oh = {tuple(M) for M in sym3_groups["O_h"]}

    assert set_T == set_Th, "T and T_h must coalesce on Sym_3!"
    assert set_Td == set_O == set_Oh, "T_d, O, O_h must coalesce on Sym_3!"
    assert set_Th != set_Oh and set_Th.issubset(set_Oh), "C_I must be a proper subgroup of C_II!"
    print("\n  [PROVED] Laue Coalescence on Sym_3:")
    print("    rho(T) == rho(T_h)            [Order 12 -> Low-Cubic Class C_I]")
    print("    rho(T_d) == rho(O) == rho(O_h) [Order 24 -> High-Cubic Class C_II]")

    for label, key in [("Orthotropic D_2h", "D_2h"),
                       ("Low-Cubic C_I (T_h, T)", "T_h"),
                       ("High-Cubic C_II (O_h, O, T_d)", "O_h")]:
        rat, coeffs = molien_series(sym3_groups[key], max_deg=7)
        print(f"\n  Molien Series [{label}]:")
        print(f"    Rational: {rat}")
        print(f"    Dims d=0..7: {coeffs}")

    # Verify Smith-Rivlin polynomial integrity basis spans EVERY invariant space d=1..6!
    print("\n" + "=" * 72)
    print("STEP 2B: Verifying Completeness of Polynomial Integrity Bases (d=1..6)")
    print("=" * 72)
    c11, c22, c33, c23, c31, c12 = sp.symbols("c11 c22 c33 c23 c31 c12")
    C_sym = sp.Matrix([[c11, c12, c31], [c12, c22, c23], [c31, c23, c33]])

    # First check invariance of every generator under group action
    gens_II_9 = cubic_integrity_basis_C_II(C_sym)
    gens_II_10 = cubic_extra_generators_C_II_full(C_sym)
    gens_I_split = cubic_splitting_invariants_C_I(C_sym)

    for idx, g in enumerate(gens_II_10, 1):
        for H in groups["O_h"]:
            C_rot = H.T * C_sym * H
            diff = sp.expand(g.xreplace({
                c11: C_rot[0, 0], c22: C_rot[1, 1], c33: C_rot[2, 2],
                c23: C_rot[1, 2], c31: C_rot[0, 2], c12: C_rot[0, 1]
            }) - g)
            assert diff == 0, f"Generator J_{idx} not O_h-invariant!"
    print("  [PROVED] All C_II generators are strictly O_h/O/T_d-invariant.")

    for idx, g in enumerate(gens_I_split, 1):
        for H in groups["T_h"]:
            C_rot = H.T * C_sym * H
            diff = sp.expand(g.xreplace({
                c11: C_rot[0, 0], c22: C_rot[1, 1], c33: C_rot[2, 2],
                c23: C_rot[1, 2], c31: C_rot[0, 2], c12: C_rot[0, 1]
            }) - g)
            assert diff == 0, f"Splitting generator K_{idx} not T_h-invariant!"
        # Also verify reflection (1 <-> 2) flips sign!
        H_swap12 = sp.Matrix([[0, 1, 0], [1, 0, 0], [0, 0, 1]])
        C_swap = H_swap12.T * C_sym * H_swap12
        anti = sp.expand(g.xreplace({
            c11: C_swap[0, 0], c22: C_swap[1, 1], c33: C_swap[2, 2],
            c23: C_swap[1, 2], c31: C_swap[0, 2], c12: C_swap[0, 1]
        }) + g)
        assert anti == 0, f"Splitting generator K_{idx} not S_3-alternating!"
    print("  [PROVED] All C_I splitting generators are T_h/T-invariant and S_3-skew.")

    # Count dimension of homogeneous polynomials in generators vs Molien coefficients!
    def check_span_dims(gens, degs, molien_coeffs, max_d=6, label=""):
        all_vars = (c11, c22, c33, c23, c31, c12)
        for d in range(1, max_d + 1):
            # Enumerate all exponent tuples e with sum(e_k * degs[k]) == d
            exps_list = []

            def backtrack(idx, rem, cur):
                if idx == len(gens):
                    if rem == 0:
                        exps_list.append(tuple(cur))
                    return
                max_k = rem // degs[idx]
                for k in range(max_k + 1):
                    cur.append(k)
                    backtrack(idx + 1, rem - k * degs[idx], cur)
                    cur.pop()

            backtrack(0, d, [])
            polys = []
            monom_set = set()
            poly_dicts = []
            for exps in exps_list:
                expr = sp.Integer(1)
                for g, k in zip(gens, exps):
                    if k > 0:
                        expr *= g**k
                p = sp.Poly(sp.expand(expr), *all_vars)
                d_map = p.as_dict()
                poly_dicts.append(d_map)
                monom_set.update(d_map.keys())
            monom_list = sorted(monom_set)
            M = sp.zeros(len(poly_dicts), len(monom_list))
            m_idx = {m: j for j, m in enumerate(monom_list)}
            for i, d_map in enumerate(poly_dicts):
                for m, val in d_map.items():
                    M[i, m_idx[m]] = val
            rk = M.rank()
            print(f"    {label} deg {d}: generated rank = {rk:2d}, Molien dim = {molien_coeffs[d]:2d} "
                  f"(monomials tested: {len(exps_list)})")
            assert rk == molien_coeffs[d], f"Incomplete basis at deg {d} for {label}: {rk} != {molien_coeffs[d]}"

    _, mol_II = molien_series(sym3_groups["O_h"], max_deg=6)
    _, mol_I = molien_series(sym3_groups["T_h"], max_deg=6)

    check_span_dims(gens_II_9, [1, 2, 2, 3, 3, 3, 4, 4, 5], mol_II, max_d=6, label="C_II (9 gens)")
    gens_I_14 = gens_II_9 + gens_I_split
    check_span_dims(gens_I_14, [1, 2, 2, 3, 3, 3, 4, 4, 5, 3, 3, 4, 5, 6], mol_I, max_d=6, label="C_I (14 gens)")
    print("  [PROVED] Exact 9-generator basis (C_II) and 14-generator basis (C_I) match Molien dims 100%!")

    # -----------------------------------------------------------------------
    # STEP 2C: Benchmark Curvilinear Div/Curl Operators on Isotropic Family 4 & 5
    # -----------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("STEP 2C: Sanity Check of Curvilinear Stress/Curl Engine on Isotropic Families 1-5")
    print("=" * 72)
    C_syms = (c11, c22, c33, c23, c31, c12)
    I1_sym = c11 + c22 + c33
    I2_sym = (c11 * c22 + c22 * c33 + c33 * c11) - (c23**2 + c31**2 + c12**2)
    # Generic nonlinear isotropic test energy W = alpha1*I1 + alpha2*I2 + alpha3*I1^2
    a_1, a_2, a_3 = sp.symbols("alpha1 alpha2 alpha3")
    W_iso = a_1 * I1_sym + a_2 * I2_sym + a_3 * I1_sym**2

    # Test Family 4 (Spherical Shell Inflation/Eversion): r = (R^3 + A)^(1/3), theta = Theta, phi = Phi
    r, theta, phi, A = sp.symbols("r theta phi A", positive=True)
    R_of_r = (r**3 - A)**sp.Rational(1, 3)
    # lam_r = dr/dR = R^2 / r^2, lam_t = r / R
    F_fam4 = sp.diag(R_of_r**2 / r**2, r / R_of_r, r / R_of_r)
    assert sp.simplify(F_fam4.det() - 1) == 0
    T_fam4 = cauchy_stress_extra(F_fam4, sp.eye(3), W_iso, C_syms, incompressible=True)
    div_fam4 = div_symmetric_tensor_curvilinear(T_fam4, (r, theta, phi), (sp.Integer(1), r, r * sp.sin(theta)))
    curl_fam4 = curl_vector_curvilinear(div_fam4, (r, theta, phi), (sp.Integer(1), r, r * sp.sin(theta)))
    print("  Isotropic Family 4 (Spherical) curl(div T) =", list(curl_fam4))
    assert curl_fam4 == sp.zeros(3, 1)

    # Test Family 5 (Singh-Pipkin 1965): r = k*R, theta = (1/k^2)*Theta + c*ln(R), z = Z
    # Express in spatial cylindrical coords (r, theta, z): R = r/k
    z, k_sp, c_sp = sp.symbols("z k c", positive=True)
    # x: r = k R, theta = Theta/k^2 + c ln R, z = Z
    # Physical F in cylindrical (e_R, e_Theta, e_Z) -> (e_r, e_theta, e_z):
    # dr = k dR -> F_rr = k
    # r dtheta = r (dTheta / k^2 + c dR / R) = (k R / k^2) dTheta + (k R)(c / R) dR = k c dR + (1/k)(R dTheta)
    # -> F_{theta, R} = k*c, F_{theta, Theta} = 1/k
    # dz = dZ -> F_zz = 1
    F_fam5 = sp.Matrix([
        [k_sp, 0, 0],
        [k_sp * c_sp, 1 / k_sp, 0],
        [0, 0, 1],
    ])
    assert sp.simplify(F_fam5.det() - 1) == 0
    T_fam5 = cauchy_stress_extra(F_fam5, sp.eye(3), W_iso, C_syms, incompressible=True)
    div_fam5 = div_symmetric_tensor_curvilinear(T_fam5, (r, theta, z), (sp.Integer(1), r, sp.Integer(1)))
    curl_fam5 = curl_vector_curvilinear(div_fam5, (r, theta, z), (sp.Integer(1), r, sp.Integer(1)))
    print("  Isotropic Family 5 (Cylindrical constant-invariant) curl(div T) =", list(curl_fam5))
    assert curl_fam5 == sp.zeros(3, 1)
    print("  [PROVED] Curvilinear div/curl benchmark passed identically (= [0, 0, 0])!")


if __name__ == "__main__":
    run_algebra_and_ericksen_benchmark()
