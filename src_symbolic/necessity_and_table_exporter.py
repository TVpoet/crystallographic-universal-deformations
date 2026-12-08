"""
necessity_and_table_exporter.py
===============================
1. Exact Symbolic Proof of Continuous-Sphere Necessity (S^2 Algebraic Locus):
   - Verifies the f(I_1(r)) multiplier lemma for Families 1-4 and the exact
     cylindrical curl-div identity curl(div T_const) = (T_rz / r^2) e_theta for Family 5.
   - For EVERY ONE of the 11 Crystallographic Laue Classes L_1..L_11, constructs
     the exact space of G_Laue-invariant polynomials of degree d <= 3 on Sym_3 via
     Reynolds projection, forms the polynomial ideal of vanishing transverse shear
     (for Families 1,2,3,5) and vanishing shear + hoop-stress anisotropy (for Family 4)
     on the continuous unit sphere S^2 = {d1^2 + d2^2 + d3^2 = 1}, and proves by exact
     symbolic polynomial solving that the real algebraic zero loci on S^2 coincide
     EXACTLY with A_2(G_Laue) and A_{>=3}(G_Laue) (zero extra directions!).
2. Verifies trivial generic stabilizer on Sym_3 (+) G_3 so Artin-Noether Galois theory
   guarantees 32 pairwise non-isomorphic / non-conjugate invariant rings in Grade-2.
3. Auto-exports manuscript/table1_molien.tex directly from exact symbolic Molien series
   (zero manual transcription!).
"""

import os
import itertools
import sympy as sp

from cubic_invariants_and_stress import (
    div_symmetric_tensor_curvilinear,
    curl_vector_curvilinear,
    molien_series,
)
from all_crystal_classes_invariants import (
    generate_all_32_point_groups,
    unique_sym3_mats,
    count_rotation_axes_in_laue_group,
)


def canon_undirected_axis(vec3):
    v = [sp.simplify(c) for c in vec3]
    norm = sp.sqrt(sum(c**2 for c in v))
    if sp.simplify(norm) == 0:
        return None
    v = [sp.simplify(c / norm) for c in v]
    for c in v:
        if c != 0:
            val = complex(sp.N(c))
            if abs(val.imag) > 1e-9:
                return None
            if val.real < 0:
                v = [sp.simplify(-x) for x in v]
            break
    # Ensure all components are real:
    for c in v:
        if abs(complex(sp.N(c)).imag) > 1e-9:
            return None
    return tuple(v)


def build_reynolds_invariants_up_to_deg3(mats_3x3):
    """Construct linearly independent exact polynomial invariants of degree 1, 2, 3 on Sym_3."""
    c11, c22, c33, c23, c31, c12 = sp.symbols("c11 c22 c33 c23 c31 c12")
    vars6 = [c11, c22, c33, c23, c31, c12]
    C_mat = sp.Matrix([[c11, c12, c31], [c12, c22, c23], [c31, c23, c33]])

    # Precompute transformed entries for each H in G_Laue:
    subs_list = []
    for H in mats_3x3:
        C_rot = (H.T * C_mat * H).applyfunc(sp.expand)
        subs_list.append({
            c11: C_rot[0, 0], c22: C_rot[1, 1], c33: C_rot[2, 2],
            c23: C_rot[1, 2], c31: C_rot[0, 2], c12: C_rot[0, 1],
        })

    basis_polys = []
    nG = len(mats_3x3)
    for deg in (1, 2, 3):
        monoms = [sp.Mul(*comb) for comb in itertools.combinations_with_replacement(vars6, deg)]
        inv_deg = []
        rows = []
        for m in monoms:
            avg = sp.expand(sum(m.xreplace(sm) for sm in subs_list) / sp.Integer(nG))
            if avg == 0:
                continue
            p = sp.Poly(avg, *vars6)
            vec = [p.coeff_monomial(mm) for mm in monoms]
            test_mat = sp.Matrix(rows + [vec])
            if test_mat.rank() > len(rows):
                rows.append(vec)
                inv_deg.append(avg)
        basis_polys.extend(inv_deg)
    return vars6, basis_polys


def verify_pde_reduction_lemmas():
    print("=" * 78, flush=True)
    print("PART 1: EXACT PDE NECESSITY LEMMAS (f(I_1) MULTIPLIER & FAMILY 5 CURL-DIV)", flush=True)
    print("=" * 78, flush=True)

    # 1. Family 5 constant-stress curl-div identity in cylindrical coordinates (r, th, z):
    r, th, z = sp.symbols("r th z", positive=True, real=True)
    Trr, Ttt, Tzz, Trt, Trz, Ttz = sp.symbols("Trr Ttt Tzz Trt Trz Ttz", real=True)
    T_const = sp.Matrix([
        [Trr, Trt, Trz],
        [Trt, Ttt, Ttz],
        [Trz, Ttz, Tzz],
    ])
    cyl_coords = (r, th, z)
    cyl_scales = (sp.Integer(1), r, sp.Integer(1))
    div_5 = div_symmetric_tensor_curvilinear(T_const, cyl_coords, cyl_scales)
    curl_5 = curl_vector_curvilinear(div_5, cyl_coords, cyl_scales)
    assert sp.simplify(curl_5 - sp.Matrix([0, Trz / r**2, 0])) == sp.zeros(3, 1)
    print("  [PROVED] Family 5 exact identity: curl(div T_const) == [0, T_rz / r^2, 0]^T", flush=True)

    # 1b. Family 5 full-parameter surjectivity onto open dense subset {c_12 != 0} of unimodular d-preserving strains:
    c11_p, c22_p, d_det = sp.symbols("c11_p c22_p d_det", positive=True, real=True)
    c12_p = sp.Symbol("c12_p", nonzero=True, real=True)
    # Represent det(C_perp) = c11*c22 - c12^2 = d_det > 0 => c11 = (d_det + c12^2)/c22:
    c11_sub = (d_det + c12_p**2) / c22_p
    k_inv = sp.sqrt(d_det / c22_p)
    B_inv = sp.sqrt(c22_p) / k_inv
    A_inv = c12_p / (k_inv**2 * B_inv)
    C_inv = 1 / (k_inv**2 * B_inv)
    assert sp.simplify(k_inv**2 * (1 + A_inv**2) - c11_sub) == 0
    assert sp.simplify(k_inv**2 * A_inv * B_inv - c12_p) == 0
    assert sp.simplify(k_inv**2 * B_inv**2 - c22_p) == 0
    assert sp.simplify(k_inv**2 * B_inv * C_inv - 1) == 0
    print("  [PROVED] Family 5 (k, A, B, C) surjects onto ALL unimodular d-preserving strains with C_{R Theta} != 0!", flush=True)

    # 1c. Family 5 exclusion of general 3D smooth angle psi(R, Theta, Z):
    k_s, A_s, B_s, pR, pT, w_z = sp.symbols("k_s A_s B_s pR pT w_z", real=True)
    u_5 = pR - (A_s / B_s) * pT
    v_5 = pT / B_s
    poly_5 = sp.expand(B_s**2 * (A_s * u_5**2 + (A_s**2 + B_s**2 - 1) * u_5 * v_5 - A_s * v_5**2))
    assert sp.simplify(poly_5.coeff(A_s, 2) + B_s * pR * pT) == 0
    assert sp.simplify(poly_5.coeff(A_s, 1) - B_s**2 * (pR**2 - pT**2)) == 0
    # Axial Z-dependence exclusion via W = (W_0 - w_0)*(I_1 - I_{1,0}) => T = 2*(w(z) - w_0)*B_5:
    w_zfn = sp.Function("w_zfn")(z)
    w0_s = sp.Symbol("w0_s", real=True)
    F5_m = sp.Matrix([[k_s, 0, 0], [k_s * A_s, k_s * B_s, 0], [0, 0, 1 / (k_s**2 * B_s)]])
    cd_z5 = curl_vector_curvilinear(
        div_symmetric_tensor_curvilinear(2 * (w_zfn - w0_s) * (F5_m * F5_m.T), cyl_coords, cyl_scales),
        cyl_coords, cyl_scales
    )
    cd_z5_ev = [sp.simplify(e.subs(w0_s, w_zfn)) for e in cd_z5]
    assert sp.simplify(cd_z5_ev[0] + 4 * A_s * k_s**2 * sp.diff(w_zfn, z) / r) == 0
    assert sp.simplify(cd_z5_ev[1] - 2 * (1 - A_s**2 - B_s**2) * k_s**2 * sp.diff(w_zfn, z) / r) == 0
    assert cd_z5_ev[2] == 0
    print("  [PROVED] Family 5 general 3D smooth angle psi(R, Theta, Z) ruled out (psi_R = psi_Theta = psi_Z = 0)!", flush=True)

    # 2. Cylindrical f(r) multiplier f''(r) coefficient in Families 1 & 3:
    f_r = sp.Function("f")(r)
    t_rr = sp.Function("t_rr")(r, th, z)
    t_tt = sp.Function("t_tt")(r, th, z)
    t_zz = sp.Function("t_zz")(r, th, z)
    t_rt = sp.Function("t_rt")(r, th, z)
    t_rz = sp.Function("t_rz")(r, th, z)
    t_tz = sp.Function("t_tz")(r, th, z)
    T_gen_cyl = sp.Matrix([
        [t_rr, t_rt, t_rz],
        [t_rt, t_tt, t_tz],
        [t_rz, t_tz, t_zz],
    ])
    curl_f_cyl = curl_vector_curvilinear(
        div_symmetric_tensor_curvilinear(f_r * T_gen_cyl, cyl_coords, cyl_scales),
        cyl_coords, cyl_scales
    )
    f2 = sp.diff(f_r, r, 2)
    c_cyl = [sp.simplify(sp.expand(e).coeff(f2)) for e in curl_f_cyl]
    assert c_cyl == [0, -t_rz, t_rt], f"Got {c_cyl}"
    print("  [PROVED] Cylindrical f''(r) coefficient in curl(div(f(r)*T_0)) == [0, -T_{0,rz}, T_{0,r theta}]^T", flush=True)

    # 3. Spherical f(r) multiplier f''(r) coefficient in Family 4:
    ph = sp.Symbol("ph", real=True)
    sph_coords = (r, th, ph)
    sph_scales = (sp.Integer(1), r, r * sp.sin(th))
    s_rr = sp.Function("s_rr")(r, th, ph)
    s_tt = sp.Function("s_tt")(r, th, ph)
    s_pp = sp.Function("s_pp")(r, th, ph)
    s_rt = sp.Function("s_rt")(r, th, ph)
    s_rp = sp.Function("s_rp")(r, th, ph)
    s_tp = sp.Function("s_tp")(r, th, ph)
    T_gen_sph = sp.Matrix([
        [s_rr, s_rt, s_rp],
        [s_rt, s_tt, s_tp],
        [s_rp, s_tp, s_pp],
    ])
    curl_f_sph = curl_vector_curvilinear(
        div_symmetric_tensor_curvilinear(f_r * T_gen_sph, sph_coords, sph_scales),
        sph_coords, sph_scales
    )
    c_sph = [sp.simplify(sp.expand(e).coeff(f2)) for e in curl_f_sph]
    assert c_sph == [0, -s_rp, s_rt], f"Got {c_sph}"
    print("  [PROVED] Spherical   f''(r) coefficient in curl(div(f(r)*T_0)) == [0, -T_{0,r phi}, T_{0,r vartheta}]^T", flush=True)


def solve_real_unit_directions(poly_eqs, d_syms):
    """
    Solve homogeneous polynomial equations poly_eqs(d1, d2, d3) = 0 on RP^2
    exactly by splitting into standard affine charts:
      Chart 1: d3 = 1          (covers d3 != 0)
      Chart 2: d3 = 0, d2 = 1  (covers d3 = 0, d2 != 0)
      Chart 3: d3 = 0, d2 = 0, d1 = 1
    Returns set of canonical undirected unit vectors in S^2 / {+-1}.
    """
    d1, d2, d3 = d_syms
    roots = set()

    # Chart 3: (1, 0, 0)
    if all(sp.simplify(eq.subs({d1: 1, d2: 0, d3: 0})) == 0 for eq in poly_eqs):
        roots.add((sp.Integer(1), sp.Integer(0), sp.Integer(0)))

    # Chart 2: (d1, 1, 0)
    eqs_c2 = [sp.expand(eq.subs({d2: 1, d3: 0})) for eq in poly_eqs]
    eqs_c2 = [e for e in eqs_c2 if e != 0]
    if len(eqs_c2) == 0:
        raise RuntimeError("Infinite 1D curve of roots in Chart 2 (unexpected for crystallographic group)!")
    g2 = eqs_c2[0]
    for e in eqs_c2[1:]:
        g2 = sp.gcd(g2, e, d1)
    for sol_d1 in sp.solve(g2, d1):
        ax = canon_undirected_axis([sol_d1, sp.Integer(1), sp.Integer(0)])
        if ax is not None:
            roots.add(ax)

    # Chart 1: (d1, d2, 1)
    eqs_c1 = [sp.expand(eq.subs({d3: 1})) for eq in poly_eqs]
    eqs_c1 = [e for e in eqs_c1 if e != 0]
    if len(eqs_c1) == 0:
        raise RuntimeError("Infinite 2D surface of roots in Chart 1!")
    # Compute Groebner basis over QQ(sqrt(3)) -> extension=[sp.sqrt(3)] handles all 32 point groups!
    gb = sp.groebner(eqs_c1, d1, d2, order="lex", extension=[sp.sqrt(3)])
    if list(gb) != [1]:
        sols = sp.solve(list(gb), [d1, d2], dict=True)
        for s in sols:
            if d1 in s and d2 in s:
                ax = canon_undirected_axis([s[d1], s[d2], sp.Integer(1)])
                if ax is not None:
                    roots.add(ax)
            else:
                raise RuntimeError(f"Positive-dimensional component in Chart 1: {s}")
    return roots


def verify_continuous_sphere_necessity_and_export_table(out_tex_path):
    print("\n" + "=" * 78, flush=True)
    print("PART 2: EXACT CONTINUOUS-SPHERE S^2 ZERO-LOCUS PROOF ACROSS ALL 11 LAUE CLASSES", flush=True)
    print("=" * 78, flush=True)

    specs = generate_all_32_point_groups()
    laue_data = {}
    for sys_name, grp_name, exp_ord, laue_id, mats in specs:
        sym3_map = unique_sym3_mats(mats)
        if laue_id not in laue_data:
            laue_data[laue_id] = {
                "sys": sys_name,
                "groups": [grp_name],
                "sym3_mats": list(sym3_map.values()),
                "laue_3x3": mats,
            }
        else:
            laue_data[laue_id]["groups"].append(grp_name)
            laue_data[laue_id]["laue_3x3"] = mats  # last in each block is centrosymmetric Laue group!

    d1, d2, d3 = sp.symbols("d1 d2 d3")
    d_vec = sp.Matrix([d1, d2, d3])
    norm2 = d1**2 + d2**2 + d3**2

    # Note: Let's formulate BOTH conditions purely in crystal coordinates without needing an orthonormal frame!
    # 1) Spherical Family 4 condition at uniaxial strain C_tilde = I + beta * (d (x) d) / ||d||^2:
    #    Let G_S(d) = dW/dC_tilde evaluated at C_tilde = norm2 * I + beta * (d * d^T) (homogeneous in d1,d2,d3!).
    #    (a) Vanishing radial-tangential shear: G_S * d parallel to d  <=>  (G_S * d) x d == 0!
    #    (b) Vanishing tangential spin-2 anisotropy (given G_S * d = lam * d):
    #        On d^perp, P_perp * G_S * P_perp must be proportional to P_perp = norm2*I - d*d^T!
    #        That is: M_dev := norm2^2 * G_S - ... wait: even simpler!
    #        Let P = norm2 * I - d * d^T (projection * norm2).
    #        Then P * G_S * P is proportional to P  <=>  2 * norm2 * (P * G_S * P) - tr(P * G_S) * P == 0!!
    #        CHECK THAT HOMOGENEOUS POLYNOMIAL TENSOR IDENTITY!
    #        On d^perp (dim 2), P|_{d^perp} = norm2 * I_2, and tr(P * G_S) = norm2 * tr_{d^perp}(G_S)!
    #        So 2*norm2*(P*G_S*P) - tr(P*G_S)*P restricted to d^perp is:
    #          2*norm2^3 * G_S|_{d^perp} - norm2^3 * tr_{d^perp}(G_S) * I_2 == 0  <=>  tau_2 == tau_3 AND T_{th,ph} == 0!!
    #        ZERO square roots, ZERO frame singularities on S^2 (bypasses Hairy Ball theorem completely!!)!
    #
    # 2) Cylindrical/Planar Families 1,2,3,5 condition:
    #    For EVERY symmetric tensor C_tilde preserving the normal d (i.e. (C_tilde * d) x d == 0, which means
    #    C_tilde = alpha * (d * d^T) + C_perp where C_perp * d = 0!), the stress S_tilde = dW/dC_tilde must
    #    satisfy (S_tilde * d) x d == 0!
    #    Pick ANY vector v != 0: its projection onto d^perp is u = P * v = (norm2 * v - (d.v) * d), which
    #    satisfies u . d == 0 identically as a polynomial in d!
    #    Then C_tilde(v) = norm2^2 * I + (P * v) * (P * v)^T is a purely tangential stretch along u in d^perp
    #    with ZERO normal-tangential shear (since C_tilde(v) * d = norm2^2 * d || d)!
    #    Therefore, for ±d to be universal in Families 1,2,3,5, (S_tilde(C_tilde(v)) * d) x d MUST VANISH
    #    for ALL v in R^3 (in particular for v = e_1, e_2, e_3, e_1+2*e_2+3*e_3)!

    I3 = sp.eye(3)
    P_hom = norm2 * I3 - d_vec * d_vec.T

    molien_rows = []

    for laue_id, info in laue_data.items():
        laue_mats = info["laue_3x3"]
        sym3_mats = info["sym3_mats"]
        _, c2_true, c3_true = count_rotation_axes_in_laue_group(laue_mats)
        set_c2_true = set(c2_true)
        set_c3_true = set(c3_true)

        _, coeffs = molien_series(sym3_mats, max_deg=6)
        molien_rows.append((laue_id, info["sys"], info["groups"], len(sym3_mats), coeffs, len(c2_true), len(c3_true)))

        vars6, inv_polys = build_reynolds_invariants_up_to_deg3(laue_mats)
        c11, c22, c33, c23, c31, c12 = vars6

        def grad_sym_matrix(W_poly):
            return sp.Matrix([
                [2 * sp.diff(W_poly, c11), sp.diff(W_poly, c12),     sp.diff(W_poly, c31)],
                [sp.diff(W_poly, c12),     2 * sp.diff(W_poly, c22), sp.diff(W_poly, c23)],
                [sp.diff(W_poly, c31),     sp.diff(W_poly, c23),     2 * sp.diff(W_poly, c33)],
            ])

        grad_mats = [grad_sym_matrix(Wp) for Wp in inv_polys]

        # --- Check Spherical Family 4 algebraic zero locus on S^2 ---
        C_sph = norm2 * I3 + 2 * (d_vec * d_vec.T)  # homogeneous degree 2 in d!
        subs_sph = {
            c11: C_sph[0, 0], c22: C_sph[1, 1], c33: C_sph[2, 2],
            c23: C_sph[1, 2], c31: C_sph[0, 2], c12: C_sph[0, 1],
        }
        sph_eqs = []
        for Gm in grad_mats:
            Gs = Gm.xreplace(subs_sph)
            # (a) (Gs * d) x d == 0:
            cross_d = (Gs * d_vec).cross(d_vec)
            for comp in cross_d:
                e = sp.expand(comp)
                if e != 0:
                    sph_eqs.append(e)
            # (b) 2 * norm2 * PGP - tr(PGP) * P_hom == 0:
            PGP = P_hom * Gs * P_hom
            tr_PGP = PGP[0, 0] + PGP[1, 1] + PGP[2, 2]
            dev_2d = 2 * norm2 * PGP - tr_PGP * P_hom
            for i in range(3):
                for j in range(i, 3):
                    e = sp.expand(dev_2d[i, j])
                    if e != 0:
                        sph_eqs.append(e)

        sph_roots = solve_real_unit_directions(sph_eqs, (d1, d2, d3))
        assert sph_roots == set_c3_true, f"{laue_id} Family 4 mismatch: got {sph_roots} vs {set_c3_true}"

        # --- Check Cylindrical/Planar Families 1,2,3,5 algebraic zero locus on S^2 ---
        cyl_eqs = []
        test_vs = [
            sp.Matrix([1, 0, 0]),
            sp.Matrix([0, 1, 0]),
            sp.Matrix([0, 0, 1]),
            sp.Matrix([1, 2, -1]),
        ]
        # Also include pure normal stretch C_sph (which already catches non-principal shears):
        for comp in sph_eqs[:len(grad_mats) * 3]:
            pass
        for Gm in grad_mats:
            Gs0 = Gm.xreplace(subs_sph)
            for comp in (Gs0 * d_vec).cross(d_vec):
                e = sp.expand(comp)
                if e != 0:
                    cyl_eqs.append(e)

        for v_test in test_vs:
            u_perp = P_hom * v_test  # deg 2 in d, strictly orthogonal to d!
            # Homogeneous degree 4 symmetric strain preserving d:
            C_cyl = norm2**2 * I3 + u_perp * u_perp.T
            subs_cyl = {
                c11: C_cyl[0, 0], c22: C_cyl[1, 1], c33: C_cyl[2, 2],
                c23: C_cyl[1, 2], c31: C_cyl[0, 2], c12: C_cyl[0, 1],
            }
            for Gm in grad_mats:
                Gc = Gm.xreplace(subs_cyl)
                for comp in (Gc * d_vec).cross(d_vec):
                    e = sp.expand(comp)
                    if e != 0:
                        cyl_eqs.append(e)

        cyl_roots = solve_real_unit_directions(cyl_eqs, (d1, d2, d3))
        assert cyl_roots == set_c2_true, f"{laue_id} Families 1-3,5 mismatch: got {cyl_roots} vs {set_c2_true}"

        print(f"  [EXACT S^2 VARIETY PROVED] {laue_id:8s}: V_real(cyl) == A_2 ({len(cyl_roots)} axes), "
              f"V_real(sph) == A_>=3 ({len(sph_roots)} axes) | Molien={coeffs[1:]}", flush=True)

    # Part 3: Verify trivial generic stabilizer on Sym_3 (+) G_3 for Artin-Noether theorem!
    print("\n" + "=" * 78, flush=True)
    print("PART 3: GENERIC STABILIZER CHECK ON Sym_3 (+) G_3 FOR 32 -> 32 INVARIANT RINGS", flush=True)
    print("=" * 78, flush=True)
    C0 = sp.Matrix([[2, 3, 5], [3, 7, 11], [5, 11, 13]])
    # G0[a][b][c] symmetric in a, b:
    primes = [17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89]
    idx_pairs = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
    G0 = [[[sp.Integer(0) for _ in range(3)] for _ in range(3)] for _ in range(3)]
    p_idx = 0
    for a, b in idx_pairs:
        for c in range(3):
            val = sp.Integer(primes[p_idx])
            p_idx += 1
            G0[a][b][c] = val
            G0[b][a][c] = val

    # Check across union of all 32 crystallographic group matrices that ONLY H = I_3 fixes (C0, G0)!
    all_mats = {}
    for _, _, _, _, mats in specs:
        for H in mats:
            all_mats[tuple(H)] = H
    fixing_H = []
    for H in all_mats.values():
        if (H.T * C0 * H).applyfunc(sp.simplify) != C0:
            continue
        ok_G = True
        for a in range(3):
            for b in range(a, 3):
                for c in range(3):
                    s = sum(
                        H[p, a] * H[q, b] * H[r, c] * G0[p][q][r]
                        for p in range(3) for q in range(3) for r in range(3)
                    )
                    if sp.simplify(s - G0[a][b][c]) != 0:
                        ok_G = False
                        break
                if not ok_G:
                    break
            if not ok_G:
                break
        if ok_G:
            fixing_H.append(H)
    assert fixing_H == [sp.eye(3)]
    print(f"  [PROVED] Explicit integer point (C_0, G_0) in Sym_3 (+) G_3 has trivial stabilizer {{I_3}} "
          f"across all {len(all_mats)} crystallographic orthogonal matrices => all 32 invariant rings distinct!", flush=True)

    # Part 4: Auto-export Table 1 LaTeX file directly from exact symbolic computation!
    t = sp.Symbol("t")
    mol_TI = [int(sp.series(1 / ((1 - t)**2 * (1 - t**2)**2 * (1 - t**3)), t, 0, 7).removeO().coeff(t, d))
              for d in range(7)]
    mol_Iso = [int(sp.series(1 / ((1 - t) * (1 - t**2) * (1 - t**3)), t, 0, 7).removeO().coeff(t, d))
               for d in range(7)]

    laue_tex_labels = {
        "L1_Ci":   (r"$\mathcal{L}_1\,(C_i)$",    "Triclinic",       r"$C_1,\,C_i$"),
        "L2_C2h":  (r"$\mathcal{L}_2\,(C_{2h})$", "Monoclinic",      r"$C_2,\,C_s,\,C_{2h}$"),
        "L3_D2h":  (r"$\mathcal{L}_3\,(D_{2h})$", "Orthorhombic",    r"$D_2,\,C_{2v},\,D_{2h}$"),
        "L4_C4h":  (r"$\mathcal{L}_4\,(C_{4h})$", "Low-tetragonal",  r"$C_4,\,S_4,\,C_{4h}$"),
        "L5_D4h":  (r"$\mathcal{L}_5\,(D_{4h})$", "High-tetragonal", r"$D_4,\,C_{4v},\,D_{2d},\,D_{4h}$"),
        "L6_C3i":  (r"$\mathcal{L}_6\,(C_{3i})$", "Low-trigonal",    r"$C_3,\,C_{3i}$"),
        "L7_D3d":  (r"$\mathcal{L}_7\,(D_{3d})$", "High-trigonal",   r"$D_3,\,C_{3v},\,D_{3d}$"),
        "L8_C6h":  (r"$\mathcal{L}_8\,(C_{6h})$", "Low-hexagonal",   r"$C_6,\,C_{3h},\,C_{6h}$"),
        "L9_D6h":  (r"$\mathcal{L}_9\,(D_{6h})$", "High-hexagonal",  r"$D_6,\,C_{6v},\,D_{3h},\,D_{6h}$"),
        "L10_Th":  (r"$\mathcal{L}_{10}\,(T_h)$", "Low-cubic",       r"$T,\,T_h$"),
        "L11_Oh":  (r"$\mathcal{L}_{11}\,(O_h)$", "High-cubic",      r"$T_d,\,O,\,O_h$"),
    }

    lines = [
        "% Auto-generated directly by src_symbolic/necessity_and_table_exporter.py -- DO NOT EDIT MANUALLY",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Representation-theoretic partition of the 32 crystallographic point groups on $\Sym$ into the 11 Laue classes $\mathcal{L}_1$--$\mathcal{L}_{11}$, compared with transverse isotropy $D_{\infty h}$ and isotropy $\OO$. Listed are the induced group order $|\rho_{\Sym}(G)|$, exact Molien--Hilbert invariant dimensions $\dim(\mathbb{R}[\Sym]_d^G)$ for degrees $d=1,\dots,6$, and the cardinalities $|\mathcal{A}_2|$ and $|\mathcal{A}_{\ge 3}|$ of undirected two-fold and higher-order rotation axes in $\mathbb{RP}^2$.}",
        r"\label{tab:molien}",
        r"{\footnotesize",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\begin{tabularx}{\textwidth}{@{}llYcccc@{}}",
        r"\toprule",
        r"Laue class & Crystal system & Point groups ($32$) & $|\rho_{\Sym}|$ & $\dim(\mathbb{R}[\Sym]_d^G)$ ($d=1,\dots,6$) & $|\mathcal{A}_2|$ & $|\mathcal{A}_{\ge 3}|$ \\",
        r"\midrule",
    ]
    for laue_id, _, _, ord_rho, coeffs, nc2, nc3 in molien_rows:
        lbl, csys, pgrps = laue_tex_labels[laue_id]
        dim_str = ",\\,".join(str(coeffs[d]) for d in range(1, 7))
        lines.append(f"{lbl} & {csys} & {pgrps} & ${ord_rho}$ & $({dim_str})$ & ${nc2}$ & ${nc3}$ \\\\")

    ti_str = ",\\,".join(str(mol_TI[d]) for d in range(1, 7))
    iso_str = ",\\,".join(str(mol_Iso[d]) for d in range(1, 7))
    lines.extend([
        r"\midrule",
        f"$D_{{\\infty h}}$ (ref.) & Trans.\\ isotropic & $\\mathrm{{O}}(2)\\times\\mathbb{{Z}}_2$ & $\\infty$ & $({ti_str})$ & $\\infty$ & $1$ \\\\",
        f"$\\OO$ (ref.) & Isotropic & $\\SO,\\,\\OO$ & $\\infty$ & $({iso_str})$ & $\\infty$ & $\\infty$ \\\\",
        r"\bottomrule",
        r"\end{tabularx}}",
        r"\end{table}",
    ])

    os.makedirs(os.path.dirname(out_tex_path), exist_ok=True)
    with open(out_tex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n  [AUTO-EXPORTED] Exact LaTeX Table 1 written to: {out_tex_path}", flush=True)


if __name__ == "__main__":
    base = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    verify_pde_reduction_lemmas()
    verify_continuous_sphere_necessity_and_export_table(
        os.path.join(base, "manuscript", "table1_molien.tex")
    )
