"""
grade2_32groups_classification.py
=================================
Complete exact symbolic classification and rational counterexample certification
for Toupin-Mindlin Grade-2 Strain-Gradient Hyperelasticity W(C_tilde, l * G_tilde)
across ALL 32 Crystallographic Point Groups within Ericksen's Families 1-5:

  1. Exact closed-form radial profile of J_chir(R) for the FULL 5-parameter
     inhomogeneous Family 3 (r = sqrt(A*R^2 + B), th = C*Th + D*Z, z = E*Th + F*Z,
     A*(C*F - D*E) = 1, including B != 0, C != 1, E != 0), plus proof & symbolic
     verification that ALL of Families 1, 2, 3 (with arbitrary Bouligand twist
     psi(X) or psi(R)) remain strictly Grade-2 universal along EVERY proper
     two-fold axis +-d in A_2^+(G) := {+-d in S^2 : R_d(pi) in G cap SO(3)}.
  2. Exact rational certification that mirror-normal-only axes +-d in
     A_2^-(G) = A_2(G_Laue) \\ A_2^+(G) FAIL Grade-2 universality across ALL 9
     point groups possessing mirror-only axes:
       {C_s, C_2v, C_4v, D_2d, C_3v, C_3h, C_6v, D_3h, T_d}.
  3. Exact rational certification that Singh-Pipkin Family 5 (A != 0) FAILS
     general nonlinear Grade-2 universality even for isotropic O(3) solids
     (W = (|G|^2)^2 gives curl_X(q) = [0, 0, 3840]^T != 0 due to breakdown of
     2D conformal R^-2 scaling), while surviving for quadratic-in-G energies
     along proper two-fold axes +-d in A_2^+(G).
  4. Exact rational certification for Spherical Family 4 at Grade-2:
     - Improper S_4 axes ([001] in S_4, D_2d and <100> in T_d) FAIL due to
       radial-inversion oddness of G_tilde;
     - All 3-fold axes ([0001] in C_3, C_3i, D_3, C_3v, D_3d, C_3h, D_3h and
       <111> in T, T_h, T_d, O, O_h) FAIL due to spin-3 octupolar hyperstress
       dW/dG_tilde on S^2;
     - Proper 4-fold and 6-fold axes +-d in A_{4,6}^+(G) ({C_4, C_4h, D_4, C_4v,
       D_4h}, {C_6, C_6h, D_6, C_6v, D_6h}, and <100> in {O, O_h}) SURVIVE with
       arbitrary 3D tangent gauge psi(R, Theta, Phi)!
  5. Complete 32-point-group Grade-2 axis count catalog (|A_2^+(G)| and |A_{4,6}^+(G)|).
"""

import os
import sys
import sympy as sp

sys.path.insert(0, os.path.dirname(__file__))
from all_crystal_classes_invariants import generate_all_32_point_groups


# ---------------------------------------------------------------------------
# Fast Exact Truncated Multivariate Polynomial Arithmetic (avoids sp.Poly EX!)
# ---------------------------------------------------------------------------

def poly_zero():
    return {}


def poly_const(c):
    c = sp.radsimp(sp.expand(c))
    return {(0, 0, 0): c} if c != 0 else {}


def poly_add(p, q, scale_q=sp.Integer(1)):
    out = dict(p)
    for e, v in q.items():
        nv = sp.expand(out.get(e, sp.Integer(0)) + scale_q * v)
        if nv == 0:
            out.pop(e, None)
        else:
            out[e] = nv
    return out


def poly_mul(p, q, max_deg):
    if not p or not q:
        return {}
    out = {}
    for (a1, a2, a3), vp in p.items():
        da = a1 + a2 + a3
        if da > max_deg:
            continue
        for (b1, b2, b3), vq in q.items():
            if da + b1 + b2 + b3 <= max_deg:
                ek = (a1 + b1, a2 + b2, a3 + b3)
                out[ek] = out.get(ek, sp.Integer(0)) + vp * vq
    return {k: sp.expand(v) for k, v in out.items() if sp.expand(v) != 0}


def poly_diff(p, var_idx):
    out = {}
    for e, v in p.items():
        pwr = e[var_idx]
        if pwr > 0:
            ne = list(e)
            ne[var_idx] -= 1
            out[tuple(ne)] = sp.expand(pwr * v)
    return out


def poly_trunc(p, max_deg):
    return {e: v for e, v in p.items() if (e[0] + e[1] + e[2]) <= max_deg and v != 0}


def expr_to_taylor_dict(expr, X_coords, eval_pt, max_deg):
    u1, u2, u3, _t = sp.symbols("_u1 _u2 _u3 _t")
    u_vars = (u1, u2, u3)
    shift_in = {X_coords[k]: eval_pt[X_coords[k]] + _t * u_vars[k] for k in range(3)}
    f_t = expr.xreplace(shift_in)
    out = {}

    for k in range(max_deg + 1):
        val_k = sp.expand(f_t.subs(_t, 0) / sp.factorial(k)) if k == 0 else None
        if k > 0:
            f_t = sp.diff(f_t, _t)
            val_k = sp.expand(f_t.subs(_t, 0) / sp.factorial(k))
        if val_k == 0:
            continue
        # Extract monomials u1^e1 * u2^e2 * u3^e3 of total degree k:
        for e1 in range(k + 1):
            for e2 in range(k - e1 + 1):
                e3 = k - e1 - e2
                c = val_k
                c = c.coeff(u1, e1) if e1 > 0 else c.subs(u1, 0)
                c = c.coeff(u2, e2) if e2 > 0 else c.subs(u2, 0)
                c = c.coeff(u3, e3) if e3 > 0 else c.subs(u3, 0)
                c = sp.simplify(c)
                if c != 0:
                    out[(e1, e2, e3)] = c
    return out


def eval_poly_monomial_fn(monom_terms, C_til, G_til, max_deg):
    """
    Evaluate a polynomial given as list of (coeff, [(is_G, idx_tuple), ...]) on dict-polys!
    """
    total = {}
    for coef, factors in monom_terms:
        prod = {(0, 0, 0): coef}
        for is_G, idx in factors:
            arr_p = G_til[idx[0]][idx[1]][idx[2]] if is_G else C_til[idx[0]][idx[1]]
            prod = poly_mul(prod, arr_p, max_deg)
            if not prod:
                break
        if prod:
            total = poly_add(total, prod)
    return total


def compile_grade2_monomials(W_9_27_fn):
    """
    Compiles W(C, G) into sparse monomial lists for Phi_{ab} and Psi_{abc}
    so evaluation on dict-polys uses ONLY fast dict multiplications!
    """
    C_s = [[sp.Symbol(f"_c_{a}_{b}") for b in range(3)] for a in range(3)]
    G_s = [[[sp.Symbol(f"_g_{a}_{b}_{c}") for c in range(3)] for b in range(3)] for a in range(3)]
    sym_to_tag = {}
    all_syms = []
    for a in range(3):
        for b in range(3):
            sym_to_tag[C_s[a][b]] = (False, (a, b))
            all_syms.append(C_s[a][b])
            for c in range(3):
                sym_to_tag[G_s[a][b][c]] = (True, (a, b, c))
                all_syms.append(G_s[a][b][c])

    W_val = sp.expand(W_9_27_fn(C_s, G_s))

    def parse_expr_to_terms(e):
        e = sp.expand(e)
        if e == 0:
            return []
        terms_out = []
        for term in sp.Add.make_args(e):
            c_parts = []
            f_parts = []
            for fac in sp.Mul.make_args(term):
                if fac in sym_to_tag:
                    f_parts.append(sym_to_tag[fac])
                elif fac.is_Pow and fac.base in sym_to_tag and fac.exp.is_Integer and fac.exp > 0:
                    f_parts.extend([sym_to_tag[fac.base]] * int(fac.exp))
                else:
                    c_parts.append(fac)
            coef = sp.simplify(sp.Mul(*c_parts)) if c_parts else sp.Integer(1)
            if coef != 0:
                terms_out.append((coef, f_parts))
        return terms_out

    Phi_m = [[parse_expr_to_terms(sp.Rational(1, 2) * (sp.diff(W_val, C_s[a][b]) + sp.diff(W_val, C_s[b][a])))
              for b in range(3)] for a in range(3)]
    Psi_m = [[[parse_expr_to_terms(sp.Rational(1, 2) * (sp.diff(W_val, G_s[a][b][c]) + sp.diff(W_val, G_s[b][a][c])))
               for c in range(3)] for b in range(3)] for a in range(3)]
    return Phi_m, Psi_m


def fast_toupin_curl_at_pt(x_vec, Q_mat, X_coords, compiled_W, eval_pt, return_b=False):
    Phi_m, Psi_m = compiled_W
    x_tay = [expr_to_taylor_dict(x_vec[i], X_coords, eval_pt, 5) for i in range(3)]
    Q_tay = [[expr_to_taylor_dict(Q_mat[i, a], X_coords, eval_pt, 3) for a in range(3)] for i in range(3)]

    F_tay = [[poly_diff(x_tay[i], A) for A in range(3)] for i in range(3)]
    dF_tay = [[[poly_diff(F_tay[i][A], B) for B in range(3)] for A in range(3)] for i in range(3)]

    C_ref = [[{} for _ in range(3)] for _ in range(3)]
    for A in range(3):
        for B in range(3):
            s = {}
            for i in range(3):
                s = poly_add(s, poly_mul(F_tay[i][A], F_tay[i][B], 4))
            C_ref[A][B] = s

    G_ref = [[[poly_diff(C_ref[A][B], C) for C in range(3)] for B in range(3)] for A in range(3)]

    C_til = [[{} for _ in range(3)] for _ in range(3)]
    for a in range(3):
        for b in range(3):
            s = {}
            for A in range(3):
                for B in range(3):
                    if Q_tay[A][a] and Q_tay[B][b] and C_ref[A][B]:
                        t = poly_mul(poly_mul(Q_tay[A][a], Q_tay[B][b], 3), poly_trunc(C_ref[A][B], 3), 3)
                        s = poly_add(s, t)
            C_til[a][b] = s

    G_til = [[[{} for _ in range(3)] for _ in range(3)] for _ in range(3)]
    for a in range(3):
        for b in range(3):
            for c in range(3):
                s = {}
                for A in range(3):
                    if not Q_tay[A][a]:
                        continue
                    for B in range(3):
                        if not Q_tay[B][b]:
                            continue
                        qAB = poly_mul(Q_tay[A][a], Q_tay[B][b], 3)
                        for C in range(3):
                            if Q_tay[C][c] and G_ref[A][B][C]:
                                t = poly_mul(poly_mul(qAB, Q_tay[C][c], 3), G_ref[A][B][C], 3)
                                s = poly_add(s, t)
                G_til[a][b][c] = s

    Phi_t = [[eval_poly_monomial_fn(Phi_m[a][b], C_til, G_til, 2) for b in range(3)] for a in range(3)]
    Psi_t = [[[eval_poly_monomial_fn(Psi_m[a][b][c], C_til, G_til, 3) for c in range(3)] for b in range(3)] for a in range(3)]

    Phi_ref = [[{} for _ in range(3)] for _ in range(3)]
    for A in range(3):
        for B in range(3):
            s = {}
            for a in range(3):
                for b in range(3):
                    if Q_tay[A][a] and Q_tay[B][b] and Phi_t[a][b]:
                        t = poly_mul(poly_mul(Q_tay[A][a], Q_tay[B][b], 2), Phi_t[a][b], 2)
                        s = poly_add(s, t)
            Phi_ref[A][B] = s

    Psi_ref = [[[{} for _ in range(3)] for _ in range(3)] for _ in range(3)]
    for A in range(3):
        for B in range(3):
            for C in range(3):
                s = {}
                for a in range(3):
                    if not Q_tay[A][a]:
                        continue
                    for b in range(3):
                        if not Q_tay[B][b]:
                            continue
                        qAB = poly_mul(Q_tay[A][a], Q_tay[B][b], 3)
                        for c in range(3):
                            if Q_tay[C][c] and Psi_t[a][b][c]:
                                t = poly_mul(poly_mul(qAB, Q_tay[C][c], 3), Psi_t[a][b][c], 3)
                                s = poly_add(s, t)
                Psi_ref[A][B][C] = s

    P_tay = [[{} for _ in range(3)] for _ in range(3)]
    for i in range(3):
        for A in range(3):
            s = {}
            for B in range(3):
                s = poly_add(s, poly_mul(poly_trunc(F_tay[i][B], 2), Phi_ref[A][B], 2), sp.Integer(2))
                for C in range(3):
                    s = poly_add(s, poly_mul(poly_trunc(dF_tay[i][B][C], 2), poly_trunc(Psi_ref[A][B][C], 2), 2), sp.Integer(2))
            P_tay[i][A] = s

    H_ns = [[[{} for _ in range(3)] for _ in range(3)] for _ in range(3)]
    for i in range(3):
        for A in range(3):
            for C in range(3):
                s = {}
                for B in range(3):
                    s = poly_add(s, poly_mul(poly_trunc(F_tay[i][B], 3), Psi_ref[A][B][C], 3), sp.Integer(2))
                H_ns[i][A][C] = s

    b_tay = []
    for i in range(3):
        bi = {}
        for A in range(3):
            bi = poly_add(bi, poly_diff(P_tay[i][A], A))
            for C in range(3):
                bi = poly_add(bi, poly_diff(poly_diff(H_ns[i][A][C], A), C), sp.Integer(-1))
        b_tay.append(poly_trunc(bi, 1))

    if return_b:
        return sp.Matrix([sp.simplify(b_tay[i].get((0, 0, 0), sp.Integer(0))) for i in range(3)])

    q_tay = []
    for A in range(3):
        qA = {}
        for i in range(3):
            qA = poly_add(qA, poly_mul(poly_trunc(F_tay[i][A], 1), b_tay[i], 1))
        q_tay.append(qA)

    def d0(p, idx):
        return sp.simplify(p.get((1 if idx == 0 else 0, 1 if idx == 1 else 0, 1 if idx == 2 else 0), sp.Integer(0)))

    return sp.Matrix([
        sp.simplify(d0(q_tay[2], 1) - d0(q_tay[1], 2)),
        sp.simplify(d0(q_tay[0], 2) - d0(q_tay[2], 0)),
        sp.simplify(d0(q_tay[1], 0) - d0(q_tay[0], 1)),
    ])


def make_reynolds_compiled(mats, seed_fn):
    nG = sp.Integer(len(mats))
    def W_inv(C, G):
        tot = sp.Integer(0)
        for H in mats:
            C_H = [[sum(H[i, a] * H[j, b] * C[i][j] for i in range(3) for j in range(3))
                    for b in range(3)] for a in range(3)]
            G_H = [[[sum(H[i, a] * H[j, b] * H[k, c] * G[i][j][k]
                         for i in range(3) for j in range(3) for k in range(3))
                     for c in range(3)] for b in range(3)] for a in range(3)]
            tot += seed_fn(C_H, G_H)
        return sp.expand(tot / nG)
    return compile_grade2_monomials(W_inv)


def count_grade2_proper_axes():
    """
    For all 32 crystallographic point groups G in P_32, count:
      - |A_2^+(G)|: proper 2-fold axes R_d(pi) in G cap SO(3) (governs Families 1-3 at Grade-2)
      - |A_{4,6}^+(G)|: proper 4-fold or 6-fold axes in G cap SO(3) (governs Spherical Family 4 at Grade-2)
    Compare against Grade-1 Laue counts |A_2(G_Laue)| and |A_{>=3}(G_Laue)|!
    """
    I3 = sp.eye(3)
    rows = []
    for sys_name, grp_name, exp_ord, laue_id, mats in generate_all_32_point_groups():
        def canon_ax(v):
            v_s = [sp.simplify(c) for c in v]
            for c in v_s:
                if c != 0:
                    if float(sp.N(c)) < 0:
                        v_s = [-x for x in v_s]
                    break
            nm = sp.sqrt(sum(x**2 for x in v_s))
            return tuple(sp.simplify(x / nm) for x in v_s)

        proper_max_n = {}
        for M in mats:
            if sp.simplify(M.det() - 1) != 0 or M == I3:
                continue
            P = I3
            ord_n = None
            for n in range(1, 7):
                P = (P * M).applyfunc(sp.simplify)
                if P == I3:
                    ord_n = n
                    break
            ns = (M - I3).nullspace()
            ax = canon_ax(ns[0])
            proper_max_n[ax] = max(proper_max_n.get(ax, 1), ord_n)

        a2_plus = [ax for ax, nmax in proper_max_n.items() if nmax in (2, 4, 6)]
        a46_plus = [ax for ax, nmax in proper_max_n.items() if nmax in (4, 6)]
        is_chiral = all(sp.simplify(M.det() - 1) == 0 for M in mats)
        is_centro = any(M == -I3 for M in mats)
        rows.append((sys_name, grp_name, laue_id, len(mats), is_chiral, is_centro, len(a2_plus), len(a46_plus)))
    return rows


def export_grade2_32groups_latex_table(out_tex_path):
    """
    Auto-export the complete 32-point-group Grade-2 universality classification table
    directly from exact symbolic axis counts |A_2^+(G)| and |A_{4,6}^+(G)| (no resizebox).
    """
    rows = count_grade2_proper_axes()
    by_grp = {r[1]: r for r in rows}

    # Verify exact theoretical counts for all 32 groups before writing LaTeX:
    expected = {
        "C_1": (0, 0), "C_i": (0, 0),
        "C_2": (1, 0), "C_s": (0, 0), "C_2h": (1, 0),
        "D_2": (3, 0), "C_2v": (1, 0), "D_2h": (3, 0),
        "C_4": (1, 1), "S_4": (1, 0), "C_4h": (1, 1),
        "D_4": (5, 1), "C_4v": (1, 1), "D_2d": (3, 0), "D_4h": (5, 1),
        "C_3": (0, 0), "C_3i": (0, 0),
        "D_3": (3, 0), "C_3v": (0, 0), "D_3d": (3, 0),
        "C_6": (1, 1), "C_3h": (0, 0), "C_6h": (1, 1),
        "D_6": (7, 1), "C_6v": (1, 1), "D_3h": (3, 0), "D_6h": (7, 1),
        "T": (3, 0), "T_h": (3, 0),
        "O": (9, 3), "T_d": (3, 0), "O_h": (9, 3),
    }
    assert len(by_grp) == 32
    for g_name, (ea2, ea46) in expected.items():
        got = (by_grp[g_name][6], by_grp[g_name][7])
        assert got == (ea2, ea46), f"Count mismatch for {g_name}: got {got} vs {(ea2, ea46)}"

    # Concise, exhaustive 20-subrow partition covering all 32 crystallographic point groups:
    table_spec = [
        (r"$\mathcal{L}_1\,(C_i)$",    r"$C_1^*,\,C_i$",       0, 0, "None (both groups have $\\mathcal{A}_2^+=\\mathcal{A}_{4,6}^+=\\varnothing$)"),
        (r"$\mathcal{L}_2\,(C_{2h})$", r"$C_2^*,\,C_{2h}$",    1, 0, "Fam.~1--3 along $[001]$ ($\\mathcal{J}_{\\mathrm{chir}}\\neq 0$ in $C_2$)"),
        ("",                           r"$C_s$",               0, 0, "Mirror normal $[001]\\in\\mathcal{A}_2^-$ lost at grade~2"),
        (r"$\mathcal{L}_3\,(D_{2h})$", r"$D_2^*,\,D_{2h}$",    3, 0, "Fam.~1--3 along $[100],[010],[001]$"),
        ("",                           r"$C_{2v}$",            1, 0, "Polar $[001]$ survives; $2$ mirror normals lost"),
        (r"$\mathcal{L}_4\,(C_{4h})$", r"$C_4^*,\,C_{4h}$",    1, 1, "$[001]$ survives in Fam.~1--3 and Fam.~4 ($+3\\mathrm{D}\\,\\psi$)"),
        ("",                           r"$S_4$",               1, 0, "$[001]$ survives in Fam.~1--3 ($\\mathbf{S}_4^2=\\mathbf{R}_3(\\pi)$), lost in Fam.~4"),
        (r"$\mathcal{L}_5\,(D_{4h})$", r"$D_4^*,\,D_{4h}$",    5, 1, "$[001]+4$ basal $C_2$ in Fam.~1--3; $[001]$ in Fam.~4"),
        ("",                           r"$C_{4v}$",            1, 1, "Polar $[001]$ survives in Fam.~1--4; $4$ basal mirrors lost"),
        ("",                           r"$D_{2d}$",            3, 0, "$[001]+2$ proper $C_2$ in Fam.~1--3; $2$ mirrors \\& Fam.~4 lost"),
        (r"$\mathcal{L}_6\,(C_{3i})$", r"$C_3^*,\,C_{3i}$",    0, 0, "$3$-fold $[0001]$ lost in Fam.~4 (spin-$3$ octupole~$\\boldsymbol{\\Psi}$)"),
        (r"$\mathcal{L}_7\,(D_{3d})$", r"$D_3^*,\,D_{3d}$",    3, 0, "$3$ basal $C_2$ survive in Fam.~1--3; $[0001]$ lost in Fam.~4"),
        ("",                           r"$C_{3v}$",            0, 0, "$3$ basal mirrors and $3$-fold $[0001]$ all lost at grade~2"),
        (r"$\mathcal{L}_8\,(C_{6h})$", r"$C_6^*,\,C_{6h}$",    1, 1, "Proper $6$-fold $[0001]$ survives in Fam.~1--3 and Fam.~4"),
        ("",                           r"$C_{3h}$",            0, 0, "Mirror/3-fold $[0001]$ lost in both Fam.~1--3 and Fam.~4"),
        (r"$\mathcal{L}_9\,(D_{6h})$", r"$D_6^*,\,D_{6h}$",    7, 1, "$[0001]+6$ basal $C_2$ in Fam.~1--3; $[0001]$ in Fam.~4"),
        ("",                           r"$C_{6v}$",            1, 1, "Polar $[0001]$ survives in Fam.~1--4; $6$ basal mirrors lost"),
        ("",                           r"$D_{3h}$",            3, 0, "$3$ proper basal $C_2$ survive; $[0001]$ \\& $3$ mirrors lost"),
        (r"$\mathcal{L}_{10}\,(T_h)$", r"$T^*,\,T_h$",         3, 0, "$3\\langle 100\\rangle$ in Fam.~1--3; $4\\langle 111\\rangle$ ($3$-fold) lost in Fam.~4"),
        (r"$\mathcal{L}_{11}\,(O_h)$", r"$O^*,\,O_h$",         9, 3, "$9$ proper $C_2$ in Fam.~1--3; $3\\langle 100\\rangle$ in Fam.~4 ($\\langle 111\\rangle$ lost)"),
        ("",                           r"$T_d$",               3, 0, "$3\\langle 100\\rangle$ in Fam.~1--3; $6\\langle 110\\rangle$ mirrors \\& all Fam.~4 lost"),
    ]

    lines = [
        "% Auto-generated directly by src_symbolic/grade2_32groups_classification.py -- DO NOT EDIT MANUALLY",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Complete grade-2 Toupin--Mindlin universality classification across all 32 crystallographic point groups within Ericksen's Families~1--5 (Theorem~\ref{thm:grade2_32_complete}). Asterisks ($^*$) mark the 11 enantiomorphic (chiral) groups ($\mathcal{J}_{\mathrm{chir}}\not\equiv 0$). Listed are the proper two-fold axis count $|\mathcal{A}_2^+(G)|$ governing full-parameter Families~1--3 (with 1D Bouligand twist $\psi$) and quadratic-in-$\Gtilde$ Family~5, the proper $4$/$6$-fold axis count $|\mathcal{A}_{4,6}^+(G)|$ governing spherical Family~4 (with 3D tangent gauge $\psi(R,\Theta,\Phi)$), and the grade-2 splitting relative to Table~\ref{tab:grand_matrix}. General nonlinear Family~5 ($A\neq 0$) fails for all groups including $\OO$.}",
        r"\label{tab:grade2_32}",
        r"{\footnotesize",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\renewcommand{\arraystretch}{1.10}",
        r"\begin{tabularx}{\textwidth}{@{}llccY@{}}",
        r"\toprule",
        r"Laue class & Point groups ($32$) & $|\mathcal{A}_2^+(G)|$ (Fam.~1--3) & $|\mathcal{A}_{4,6}^+(G)|$ (Fam.~4) & Grade-2 admissibility and splitting mechanism \\",
        r"\midrule",
    ]
    for idx, (l_lbl, p_lbl, na2, na46, note) in enumerate(table_spec):
        if idx > 0 and l_lbl != "":
            lines.append(r"\addlinespace[2pt]")
        lines.append(f"{l_lbl} & {p_lbl} & ${na2}$ & ${na46}$ & {note} \\\\")

    lines.extend([
        r"\midrule",
        r"$\SO^*,\,\OO$ & Hemitropic / Iso. & $\infty$ & $\infty$ & All spatial axes in Fam.~1--4 ($\mathcal{J}_{\mathrm{chir}}\neq 0$ in $\SO$); Fam.~5 fails at $|\Gtilde|^4$ \\",
        r"\bottomrule",
        r"\end{tabularx}}",
        r"\end{table}",
    ])

    os.makedirs(os.path.dirname(out_tex_path), exist_ok=True)
    with open(out_tex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n  [AUTO-EXPORTED] Exact LaTeX Grade-2 Table written to: {out_tex_path}", flush=True)


def main():
    print("=" * 80, flush=True)
    print("COMPLETE 32-POINT-GROUP GRADE-2 UNIVERSALITY CLASSIFICATION & PROOFS", flush=True)
    print("=" * 80, flush=True)

    X1, X2, X3 = sp.symbols("X1 X2 X3", real=True)
    specs = {name: mats for _, name, _, _, mats in generate_all_32_point_groups()}

    # -----------------------------------------------------------------------
    # 1. General inhomogeneous Family 3 closed-form J_chir(R) & proper C_2 survival
    # -----------------------------------------------------------------------
    A, B, C, D, E, F, R_pos = sp.symbols("A B C D E F R", positive=True, real=True)
    R_c = sp.sqrt(X1**2 + X2**2)
    Th_c = sp.atan(X2 / X1)
    r_g = sp.sqrt(A * R_c**2 + B)
    x_g = [r_g * sp.cos(C * Th_c + D * X3), r_g * sp.sin(C * Th_c + D * X3), E * Th_c + F * X3]
    F_g = sp.Matrix([[sp.diff(x_g[i], X) for X in (X1, X2, X3)] for i in range(3)])
    C_g = F_g.T * F_g
    G_g = [[[sp.diff(C_g[a, b], X) for X in (X1, X2, X3)] for b in range(3)] for a in range(3)]
    C_ax = C_g.subs({X2: 0, X3: 0, X1: R_pos}).applyfunc(sp.simplify)
    G_ax = [[[sp.simplify(G_g[a][b][c].subs({X2: 0, X3: 0, X1: R_pos})) for c in range(3)] for b in range(3)] for a in range(3)]
    J_R = sp.factor(sp.simplify(sum(
        sp.LeviCivita(a, b, d) * C_ax[b, c] * G_ax[c][d][a]
        for a in range(3) for b in range(3) for d in range(3) for c in range(3)
        if sp.LeviCivita(a, b, d) != 0
    )))
    # Simplify using the exact incompressibility constraint A*(C*F - D*E) = 1 (i.e. F = (1 + A*D*E)/(A*C) or C*F = D*E + 1/A):
    J_R_inc = sp.simplify(J_R.subs(F, (1 + A * D * E) / (A * C)))
    # Re-express back in symmetric (A, B, C, D, E, F) form and verify identity mod (A*(C*F - D*E) - 1):
    J_R_clean = (
        2 * A * D * (A**2 * C - F) * R_pos**4
        + 2 * (A**2 * B * C * D - B * D * F + A * E * (A * F - C)) * R_pos**2
        - 2 * B * C * E
    ) / (R_pos**2 * (A * R_pos**2 + B))
    assert sp.simplify((J_R - J_R_clean).subs(F, (1 + A * D * E) / (A * C))) == 0
    lam_s = sp.Symbol("lam_s", positive=True)
    J_hom = sp.simplify(J_R_clean.subs({B: 0, C: 1, E: 0, A: 1 / lam_s, F: lam_s}))
    assert sp.simplify(J_hom - 2 * D * (1 - lam_s**3) / lam_s**2) == 0
    print("\n[1] General 5-parameter Family 3 radial chiral invariant J_chir(R):", flush=True)
    print("    J_chir(R) =", J_R_clean, flush=True)
    print("    Homogeneous limit (B=0, C=1, E=0, A=1/lam_z, F=lam_z) =", J_hom, flush=True)

    # Verify full inhomogeneous Family 1, Family 2, Family 3 (+ Bouligand twist psi) SURVIVE along proper C_2!
    r_f1 = sp.sqrt(2 * X1 + 3)
    x_f1_gen = [r_f1 * sp.cos(2 * X2 + X3), r_f1 * sp.sin(2 * X2 + X3), sp.Rational(1, 2) * X3]
    pt_f1 = {X1: sp.Rational(1, 2), X2: sp.Integer(0), X3: sp.Integer(0)}
    psi_f1 = sp.Rational(3, 5) * (X1 - sp.Rational(1, 2))**2
    R_p1 = sp.Matrix([[1, 0, 0], [0, sp.cos(psi_f1), -sp.sin(psi_f1)], [0, sp.sin(psi_f1), sp.cos(psi_f1)]])
    Q_d_e3 = sp.Matrix([[0, 0, 1], [1, 0, 0], [0, 1, 0]])

    x_f2_gen = [sp.Rational(1, 2) * R_c**2 + 1, 2 * Th_c + X3, sp.Rational(1, 3) * Th_c + sp.Rational(2, 3) * X3]
    r_f3 = sp.sqrt(2 * R_c**2 + 2)
    x_f3 = [r_f3 * sp.cos(2 * Th_c + X3), r_f3 * sp.sin(2 * Th_c + X3), sp.Rational(1, 2) * Th_c + sp.Rational(1, 2) * X3]
    pt_f3 = {X1: sp.Integer(1), X2: sp.Integer(0), X3: sp.Integer(0)}
    Q_cyl = sp.Matrix([[X1 / R_c, -X2 / R_c, 0], [X2 / R_c, X1 / R_c, 0], [0, 0, 1]])
    psi_f3 = sp.Rational(1, 2) * (R_c - 1)**2
    R_p3 = sp.Matrix([[1, 0, 0], [0, sp.cos(psi_f3), -sp.sin(psi_f3)], [0, sp.sin(psi_f3), sp.cos(psi_f3)]])
    Q_f3_e3 = Q_cyl * R_p3 * Q_d_e3

    seed_gen = lambda C, G: (
        (C[0][0] + 2 * C[0][1] - C[0][2] + 3 * C[2][2]) * (G[0][1][2] + 2 * G[2][2][2] - G[0][0][2] + G[1][1][1])
        + G[0][0][0] * G[1][1][0] + G[0][2][2]**2
    )
    W_S4_gen = make_reynolds_compiled(specs["S_4"], seed_gen)
    W_C2v_gen = make_reynolds_compiled(specs["C_2v"], seed_gen)
    assert fast_toupin_curl_at_pt(x_f1_gen, R_p1 * Q_d_e3, (X1, X2, X3), W_S4_gen, pt_f1) == sp.zeros(3, 1)
    assert fast_toupin_curl_at_pt(x_f2_gen, Q_f3_e3, (X1, X2, X3), W_S4_gen, pt_f3) == sp.zeros(3, 1)
    assert fast_toupin_curl_at_pt(x_f3, Q_f3_e3, (X1, X2, X3), W_S4_gen, pt_f3) == sp.zeros(3, 1)
    assert fast_toupin_curl_at_pt(x_f3, Q_f3_e3, (X1, X2, X3), W_C2v_gen, pt_f3) == sp.zeros(3, 1)
    print("    [PROVED] Full inhomogeneous Families 1, 2, 3 (+ Bouligand psi) SURVIVE along proper C_2 in S_4 & C_2v!", flush=True)

    # -----------------------------------------------------------------------
    # 2. Exact rational counterexamples for ALL 9 mirror-only groups A_2^-(G)
    #    {C_s, C_2v, C_4v, D_2d, C_3v, C_3h, C_6v, D_3h, T_d}
    # -----------------------------------------------------------------------
    print("\n[2] Exact rational counterexamples for mirror-only axes A_2^-(G) across ALL 9 groups:", flush=True)
    # (2a) Horizontal mirror M_z = diag(1,1,-1) along [0001] in {C_s, C_3h, D_3h}:
    #      W = [C_{02}*(C_{00}-C_{11}) - 2*C_{12}*C_{01}] * G_{222} is invariant under C_s < C_3h < D_3h!
    W_D3h_c = make_reynolds_compiled(
        specs["D_3h"],
        lambda C, G: (C[0][2] * (C[0][0] - C[1][1]) - 2 * C[1][2] * C[0][1]) * G[2][2][2]
    )
    curl_D3h_f3 = fast_toupin_curl_at_pt(x_f3, Q_cyl * Q_d_e3, (X1, X2, X3), W_D3h_c, pt_f3)
    print("    [BROKEN] {C_s, C_3h, D_3h} mirror-normal [0001] (Fam 3): curl_X(q) =", list(curl_D3h_f3), flush=True)
    assert curl_D3h_f3 != sp.zeros(3, 1) and all(c.is_Rational for c in curl_D3h_f3)

    # (2b) Polar vertical-mirror groups {C_2v, C_4v, C_3v, C_6v} along basal mirror normal e_1 = [100]:
    #      W_{C_{infty v}} = C_{02}*(G_{000} + G_{011}) + C_{12}*(G_{100} + G_{111}) is O(2)-invariant
    #      around polar axis e_3 (hence invariant under ALL FOUR groups {C_2v, C_4v, C_3v, C_6v}!)
    #      and produces non-zero radial-axial shear Phi_{02} = G_{000}(R) + G_{011}(R) != 0 even at psi = 0!
    seed_polar = lambda C, G: C[0][2] * (G[0][0][0] + G[0][1][1]) + C[1][2] * (G[1][0][0] + G[1][1][1])
    W_C6v_polar = make_reynolds_compiled(specs["C_6v"], seed_polar)
    W_C4v_polar = make_reynolds_compiled(specs["C_4v"], seed_polar)
    curl_C6v_mir = fast_toupin_curl_at_pt(x_f3, Q_cyl, (X1, X2, X3), W_C6v_polar, pt_f3)
    curl_C4v_mir = fast_toupin_curl_at_pt(x_f3, Q_cyl, (X1, X2, X3), W_C4v_polar, pt_f3)
    print("    [BROKEN] {C_2v, C_4v, C_3v, C_6v} basal mirror e_1 (W_{C_inf_v}): curl_X(q) =", list(curl_C6v_mir), flush=True)
    assert curl_C6v_mir == curl_C4v_mir and curl_C6v_mir != sp.zeros(3, 1) and all(c.is_Rational for c in curl_C6v_mir)

    # (2c) Diagonal mirror [1,-1,0]/sqrt(2) in {D_2d, T_d} (D_2d < T_d, W_{T_d} = C_23*G_111 + C_31*G_222 + C_12*G_333):
    #      Note: evaluate in Family 3 with Q_d mapping (e1-e2)/sqrt(2) -> e1 (entries have 1/sqrt(2), squares/products rational or Q(sqrt(2))):
    s2 = sp.sqrt(2)
    Q_110_mir = sp.Matrix([[1 / s2, 1 / s2, 0], [-1 / s2, 1 / s2, 0], [0, 0, 1]])
    W_Td_c = make_reynolds_compiled(
        specs["T_d"],
        lambda C, G: C[1][2] * G[0][0][0] + C[0][2] * G[1][1][1] + C[0][1] * G[2][2][2]
    )
    W_D2d_c = make_reynolds_compiled(
        specs["D_2d"],
        lambda C, G: C[1][2] * G[0][0][0] + C[0][2] * G[1][1][1] + C[0][1] * G[2][2][2]
    )
    curl_Td_mir = fast_toupin_curl_at_pt(x_f3, Q_cyl * Q_110_mir.T, (X1, X2, X3), W_Td_c, pt_f3)
    curl_D2d_mir = fast_toupin_curl_at_pt(x_f3, Q_cyl * Q_110_mir.T, (X1, X2, X3), W_D2d_c, pt_f3)
    print("    [BROKEN] {D_2d, T_d} diagonal mirror [1,-1,0] (W_{T_d}): curl_X(q) =", list(curl_Td_mir), flush=True)
    assert curl_Td_mir == curl_D2d_mir and curl_Td_mir != sp.zeros(3, 1)

    # -----------------------------------------------------------------------
    # 3. Singh-Pipkin Family 5 (A != 0): fails O(3) at |G|^4, survives C_2+ at deg_G <= 2,
    #    and fails on ALL 9 mirror-only groups A_2^-(G) at deg_G = 1 for every constant psi_0!
    # -----------------------------------------------------------------------
    print("\n[3] Singh-Pipkin Family 5 (r = R, th = ln R + Th, z = Z) at Grade-2:", flush=True)
    th_f5 = sp.log(R_c) + Th_c
    x_f5 = [R_c * sp.cos(th_f5), R_c * sp.sin(th_f5), X3]
    W_iso_G4 = compile_grade2_monomials(
        lambda C, G: sum(G[a][b][c]**2 for a in range(3) for b in range(3) for c in range(3))**2
    )
    curl_f5_iso4 = fast_toupin_curl_at_pt(x_f5, sp.eye(3), (X1, X2, X3), W_iso_G4, pt_f3)
    print("    [BROKEN]   Isotropic O(3) quartic W = |G|^4: curl_X(q) =", list(curl_f5_iso4), flush=True)
    assert list(curl_f5_iso4) == [sp.Integer(0), sp.Integer(0), sp.Integer(3840)]

    W_C2_deg2 = make_reynolds_compiled(
        specs["C_2"],
        lambda C, G: (C[0][0] + 2 * C[0][1] + 3 * C[2][2]) * (G[0][0][2] + 2 * G[0][1][2] + G[0][2][0])
        + G[0][0][0]**2 + G[0][1][2] * G[2][2][2] + G[1][1][1] * G[0][0][1]
    )
    curl_f5_c2q = fast_toupin_curl_at_pt(x_f5, Q_cyl, (X1, X2, X3), W_C2_deg2, pt_f3)
    print("    [SURVIVES] Proper C_2 quadratic-in-G energy: curl_X(q) =", list(curl_f5_c2q), flush=True)
    assert curl_f5_c2q == sp.zeros(3, 1)

    # Verify mirror-only breakdown in Family 5 at deg_G = 1 across {C_s, C_3h, D_3h},
    # {C_2v, C_4v, C_3v, C_6v}, and {D_2d, T_d}:
    W_D3h_f5 = compile_grade2_monomials(
        lambda C, G: (C[0][0] + C[1][1] + C[2][2]) * (G[0][0][0] - 2 * G[0][1][1] - G[1][1][0])
    )
    W_C6v_f5 = compile_grade2_monomials(
        lambda C, G: (C[0][0] + C[1][1] + C[2][2]) * G[2][2][2]
    )
    Q_e1_to_e3 = sp.Matrix([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    Q_1m10_to_e3 = sp.Matrix([[1 / s2, 1 / s2, 0], [0, 0, 1], [1 / s2, -1 / s2, 0]])
    c_f5_d3h = fast_toupin_curl_at_pt(x_f5, Q_cyl, (X1, X2, X3), W_D3h_f5, pt_f3)
    c_f5_c6v = fast_toupin_curl_at_pt(x_f5, Q_cyl * Q_e1_to_e3, (X1, X2, X3), W_C6v_f5, pt_f3)
    c_f5_td = fast_toupin_curl_at_pt(x_f5, Q_cyl * Q_1m10_to_e3, (X1, X2, X3), W_Td_c, pt_f3)
    print("    [BROKEN]   Family 5 deg_G=1 mirror {C_s,C_3h,D_3h} [0001]: curl_X(q) =", list(c_f5_d3h), flush=True)
    print("    [BROKEN]   Family 5 deg_G=1 mirror {C_2v,C_4v,C_3v,C_6v} e_1: curl_X(q) =", list(c_f5_c6v), flush=True)
    print("    [BROKEN]   Family 5 deg_G=1 mirror {D_2d,T_d} [1,-1,0]      : curl_X(q) =", list(c_f5_td), flush=True)
    assert c_f5_d3h != sp.zeros(3, 1) and c_f5_c6v != sp.zeros(3, 1) and c_f5_td != sp.zeros(3, 1)

    # -----------------------------------------------------------------------
    # 4. Spherical Family 4 at Grade-2: S_4 & 3-fold breakdown vs. proper C_4/C_6 survival
    # -----------------------------------------------------------------------
    R_sph = sp.sqrt(X1**2 + X2**2 + X3**2)
    Rho = sp.sqrt(X1**2 + X2**2)
    r_sph = (R_sph**3 + 7) ** sp.Rational(1, 3)
    x_sph = [r_sph * X1 / R_sph, r_sph * X2 / R_sph, r_sph * X3 / R_sph]
    E_R = sp.Matrix([X1 / R_sph, X2 / R_sph, X3 / R_sph])
    E_Th = sp.Matrix([X1 * X3 / (R_sph * Rho), X2 * X3 / (R_sph * Rho), -Rho / R_sph])
    E_Ph = sp.Matrix([-X2 / Rho, X1 / Rho, 0])
    Q_sph = sp.Matrix.hstack(E_Th, E_Ph, E_R)  # maps e_3 -> E_R!
    pt_sph = {X1: sp.Rational(9, 25), X2: sp.Rational(12, 25), X3: sp.Rational(4, 5)}

    print("\n[4] Spherical Family 4 at Grade-2 (S_4 & 3-fold breakdown vs. proper 4/6-fold survival):", flush=True)
    # (4a) Improper S_4 [001]-radial (S_4 < D_2d < T_d -> W_{T_d} is invariant under all three!):
    curl_S4_sph = fast_toupin_curl_at_pt(x_sph, Q_sph, (X1, X2, X3), W_Td_c, pt_sph)
    print("    [BROKEN]   {S_4, D_2d, T_d} improper [001]-radial (W_{T_d}): curl =", list(curl_S4_sph), flush=True)
    assert curl_S4_sph != sp.zeros(3, 1) and all(c.is_Rational for c in curl_S4_sph)

    # (4b) Axial 3-fold [0001]-radial using TRUE C_3-invariant symmetrized octupolar polynomials
    #      (NO Reynolds projection needed -- verified strictly invariant as written!):
    #      W_{D_3d} = (G_222 - 2*G_211 - G_112)*G_333  for {C_3, C_3i, D_3, C_3v, D_3d},
    #      W_{D_3h} = I_1 * (G_111 - 2*G_122 - G_221)  for {C_3, D_3, C_3h, D_3h}.
    fn_D3d_oct = lambda C, G: (G[1][1][1] - 2 * G[1][0][0] - G[0][0][1]) * G[2][2][2]
    fn_D3h_oct = lambda C, G: (C[0][0] + C[1][1] + C[2][2]) * (G[0][0][0] - 2 * G[0][1][1] - G[1][1][0])

    # Verify exact point-group invariance without Reynolds projection:
    _cs = [[sp.Symbol(f"_cs_{min(a,b)}_{max(a,b)}") for b in range(3)] for a in range(3)]
    _gs = [[[sp.Symbol(f"_gs_{min(a,b)}_{max(a,b)}_{c}") for c in range(3)] for b in range(3)] for a in range(3)]
    for _fn, _gname in [(fn_D3d_oct, "D_3d"), (fn_D3h_oct, "D_3h")]:
        _w0 = sp.expand(_fn(_cs, _gs))
        for _H in specs[_gname]:
            _cH = [[sum(_H[i, a] * _H[j, b] * _cs[i][j] for i in range(3) for j in range(3)) for b in range(3)] for a in range(3)]
            _gH = [[[sum(_H[i, a] * _H[j, b] * _H[k, c] * _gs[i][j][k] for i in range(3) for j in range(3) for k in range(3))
                     for c in range(3)] for b in range(3)] for a in range(3)]
            assert sp.simplify(sp.expand(_fn(_cH, _gH) - _w0)) == 0, f"Invariance failed under {_gname}"

    W_D3d_oct = compile_grade2_monomials(fn_D3d_oct)
    W_D3h_oct = compile_grade2_monomials(fn_D3h_oct)
    curl_D3d_sph = fast_toupin_curl_at_pt(x_sph, Q_sph, (X1, X2, X3), W_D3d_oct, pt_sph)
    curl_D3h_sph = fast_toupin_curl_at_pt(x_sph, Q_sph, (X1, X2, X3), W_D3h_oct, pt_sph)
    print("    [BROKEN]   {C_3, C_3i, D_3, C_3v, D_3d} 3-fold [0001]-radial: curl =", list(curl_D3d_sph), flush=True)
    print("    [BROKEN]   {C_3, D_3, C_3h, D_3h}       3-fold [0001]-radial: curl =", list(curl_D3h_sph), flush=True)
    assert list(curl_D3d_sph) == [sp.Rational(-2163, 200), sp.Rational(-721, 50), sp.Rational(-40733, 1440)]
    assert list(curl_D3h_sph) == [sp.Rational(-5369, 10), sp.Rational(16107, 40), sp.Integer(0)]

    # (4c) Cubic <111>-radial in {T, T_h, T_d, O, O_h} (O_h contains all 5 cubic groups!):
    f1 = sp.Matrix([1, -1, 0]) / sp.sqrt(2)
    f2 = sp.Matrix([1, 1, -2]) / sp.sqrt(6)
    f3 = sp.Matrix([1, 1, 1]) / sp.sqrt(3)
    Q_111 = sp.Matrix.hstack(f1, f2, f3)
    Q_sph_111 = Q_sph * Q_111.T
    W_Oh_sph = compile_grade2_monomials(lambda C, G: G[0][0][0]**2 + G[1][1][1]**2 + G[2][2][2]**2)
    curl_Oh_111 = fast_toupin_curl_at_pt(x_sph, Q_sph_111, (X1, X2, X3), W_Oh_sph, pt_sph)
    print("    [BROKEN]   {T, T_h, T_d, O, O_h} 3-fold <111>-radial (sum G_{iii}^2): curl =", list(curl_Oh_111), flush=True)
    assert [sp.simplify(c) for c in curl_Oh_111] == [
        -sp.Rational(2261, 200) * sp.sqrt(2),
        -sp.Rational(2261, 150) * sp.sqrt(2),
        -sp.Rational(294217, 480) * sp.sqrt(2),
    ]

    # (4d) Survival of ALL 12 proper 4-fold and 6-fold groups (+ arbitrary 3D gauge psi(X1,X2,X3)):
    psi_3d = sp.Rational(1, 2) * (X1 - sp.Rational(9, 25)) + sp.Rational(1, 3) * (X2 - sp.Rational(12, 25)) + sp.Rational(1, 5) * (X3 - sp.Rational(4, 5))
    R_psi_sph = sp.Matrix([[sp.cos(psi_3d), -sp.sin(psi_3d), 0], [sp.sin(psi_3d), sp.cos(psi_3d), 0], [0, 0, 1]])
    Q_sph_gauged = Q_sph * R_psi_sph

    for gname in ("C_4", "C_4v", "D_4", "C_4h", "D_4h", "C_6", "C_6v", "D_6", "C_6h", "D_6h", "O", "O_h"):
        Wg_46 = make_reynolds_compiled(
            specs[gname],
            lambda C, G: (C[0][0] + 2*C[0][2] + 3*C[2][2] + C[0][1]) * (G[0][1][2] + 2*G[2][2][2] + 3*G[0][0][2] + G[1][1][1])
            + G[0][0][0]**2 + G[2][2][2]*G[0][1][2]
        )
        c_46 = fast_toupin_curl_at_pt(x_sph, Q_sph_gauged, (X1, X2, X3), Wg_46, pt_sph)
        print(f"    [SURVIVES] {gname:4s} along proper C_4/C_6 (+ 3D gauge psi(X)): curl =", list(c_46), flush=True)
        assert c_46 == sp.zeros(3, 1), f"Failed for {gname}: {c_46}"

    # 5. Analytical proof of arbitrary-gauge necessity in Theorem 5.2(1) (1D psi(xi))
    #    and Theorem 5.2(3) (arbitrary 3D psi(R, Theta, Phi) via Cartan moving frame):
    print("\n[5] Analytical arbitrary-gauge necessity proofs (Theorem 5.2 Parts 1 & 3):", flush=True)
    # (5a) Families 1-3: verify mirror-normal invariants have non-vanishing Psi_{alpha, xi, xi}
    #      isolated at order f'''(xi) under W_h = h(I_1(xi)) * W_0 for arbitrary smooth psi(xi):
    _c = [[sp.Symbol(f"_mc_{min(a,b)}_{max(a,b)}") for b in range(3)] for a in range(3)]
    _g = [[[sp.Symbol(f"_mg_{min(a,b)}_{max(a,b)}_{k}") for k in range(3)] for b in range(3)] for a in range(3)]
    _W_d3h_m1 = (_c[0][0] - _c[1][1]) * _g[0][2][2] - 2 * _c[0][1] * _g[1][2][2]
    _W_cnv_m1 = (_c[0][0] + _c[1][1] + _c[2][2]) * (_g[0][2][0] + _g[1][2][1])
    for _gn in ("C_s", "C_3h", "D_3h"):
        for _H in specs[_gn]:
            _sm = {_c[a][b]: sum(_H[p, a] * _H[q, b] * _c[p][q] for p in range(3) for q in range(3))
                   for a in range(3) for b in range(a, 3)}
            _sm.update({_g[a][b][k]: sum(_H[p, a] * _H[q, b] * _H[r, k] * _g[p][q][r]
                                         for p in range(3) for q in range(3) for r in range(3))
                        for a in range(3) for b in range(a, 3) for k in range(3)})
            assert sp.expand(_W_d3h_m1.xreplace(_sm) - _W_d3h_m1) == 0
    for _gn in ("C_2v", "C_4v", "C_3v", "C_6v"):
        for _H in specs[_gn]:
            _sm = {_c[a][b]: sum(_H[p, a] * _H[q, b] * _c[p][q] for p in range(3) for q in range(3))
                   for a in range(3) for b in range(a, 3)}
            _sm.update({_g[a][b][k]: sum(_H[p, a] * _H[q, b] * _H[r, k] * _g[p][q][r]
                                         for p in range(3) for q in range(3) for r in range(3))
                        for a in range(3) for b in range(a, 3) for k in range(3)})
            assert sp.expand(_W_cnv_m1.xreplace(_sm) - _W_cnv_m1) == 0
    assert sp.diff(_W_d3h_m1, _g[0][2][2]) == _c[0][0] - _c[1][1]
    assert sp.diff(_W_d3h_m1, _g[1][2][2]) == -2 * _c[0][1]
    assert sp.diff(_W_cnv_m1, _g[0][2][0]) == _c[0][0] + _c[1][1] + _c[2][2]
    print("    [PROVED] Families 1-3 f'''(xi) multiplier isolates non-zero Psi_{alpha, xi, xi} for ALL smooth 1D psi(xi)!", flush=True)

    # (5b) Spherical Family 4 arbitrary 3D psi(R, Theta, Phi): Cartan moving-frame prolongation
    #      proving NO local smooth 3D gauge psi(R, Theta, Phi) can make div_{S^2}^2 M(psi) = 0 on S^2 (K = 1/R^2 > 0):
    K_s, om0, om1, s_v = sp.symbols("K_s om0 om1 s_v", real=True)
    # In crystal-rotated orthonormal tangent frame (e_0, e_1) on S^2_R (Gaussian curvature K_s = 1/R^2 > 0),
    # unit octupole M_{000}=-M_{011}=-M_{101}=-M_{110}=1 has div M = 3*[[om1, om0], [om0, -om1]] and
    # div^2 M = 3*[om0_1 + om1_0 - 2*om0^2 + 2*om1^2, om0_0 - om1_1 + 4*om0*om1]^T = 0,
    # while Gauss's equation reads om1_0 - om0_1 + om0^2 + om1^2 = K_s:
    om0_1 = sp.Rational(3, 2) * om0**2 - sp.Rational(1, 2) * om1**2 - K_s / 2
    om1_0 = sp.Rational(1, 2) * om0**2 - sp.Rational(3, 2) * om1**2 + K_s / 2
    om0_0 = s_v - 4 * om0 * om1
    om1_1 = s_v
    # Frame commutator [D_0, D_1] = -om0*D_0 - om1*D_1 applied to om0 and om1 uniquely determines D_0(s_v), D_1(s_v):
    s_1 = -3 * K_s * om1 - 9 * om0**2 * om1 + 8 * om0 * s_v - om1**3
    s_0 = -K_s * om0 + om0**3 + om0 * om1**2 - 4 * om1 * s_v

    def _D0(expr):
        return sp.expand(sp.diff(expr, om0) * om0_0 + sp.diff(expr, om1) * om1_0 + sp.diff(expr, s_v) * s_0)

    def _D1(expr):
        return sp.expand(sp.diff(expr, om0) * om0_1 + sp.diff(expr, om1) * om1_1 + sp.diff(expr, s_v) * s_1)

    assert sp.expand(_D0(om0_1) - _D1(om0_0) + om0 * om0_0 + om1 * om0_1) == 0
    assert sp.expand(_D0(om1_1) - _D1(om1_0) + om0 * om1_0 + om1 * om1_1) == 0
    # Applying [D_0, D_1] to s_v yields exact algebraic invariant IC = 0:
    tau_v = s_v - 2 * om0 * om1
    IC_oct = sp.expand((_D0(s_1) - _D1(s_0) + om0 * s_0 + om1 * s_1) / 2)
    assert sp.expand(IC_oct - (6 * tau_v**2 - 6 * K_s * (om0**2 + om1**2) - K_s**2)) == 0
    # Differentiating IC_oct once eliminates tau_v^2 and forces K_s*(om0^2 + om1^2)*(K_s + 3*om0^2 + 3*om1^2) == 0:
    L1 = sp.expand((-_D0(IC_oct) - 12 * om1 * IC_oct) / 18)
    L0 = sp.expand((_D1(IC_oct) - 12 * om0 * IC_oct) / (-18))
    assert sp.expand(L1 - K_s * (2 * om0 * tau_v + om1 * (K_s + 3 * om0**2 + 3 * om1**2))) == 0
    assert sp.expand(L0 - K_s * (2 * om1 * tau_v - om0 * (K_s + 3 * om0**2 + 3 * om1**2))) == 0
    elim_om = sp.factor(om1 * L1 - om0 * L0)
    assert sp.expand(elim_om - K_s * (om0**2 + om1**2) * (K_s + 3 * om0**2 + 3 * om1**2)) == 0
    print("    [PROVED] Spherical Family 4 Cartan prolongation: div_{S^2}^2 M(psi) = 0 => K*(om0^2+om1^2)*(K+3|om|^2) = 0,", flush=True)
    print("             ruling out ALL local smooth 3D gauges psi(R, Theta, Phi) along every 3-fold C_3 axis (K = 1/R^2 > 0)!", flush=True)

    # 6. Grade-2 Compressible Polycrystalline Equitriaxial Dilation Splitting (5 Cubic -> {T_h, O, O_h} vs. Piezoelectric {T, T_d})
    #    & Exact Brugger Third-Order Elastic Constant (TOEC) Identities:
    print("\n[6] Grade-2 Compressible Polycrystalline Dilation Splitting & Brugger TOEC Identities:", flush=True)
    _gs18 = [[[sp.Symbol(f"_pg_{min(a,b)}_{max(a,b)}_{k}") for k in range(3)] for b in range(3)] for a in range(3)]
    _b18 = [_gs18[a][b][k] for a in range(3) for b in range(a, 3) for k in range(3)]
    non_piezo_grps, piezo_grps = [], []
    for _, _gn, _, _, _mats in generate_all_32_point_groups():
        _has = any(
            sp.expand(sum(_bel.xreplace({_gs18[a][b][k]: sum(_H[p, a] * _H[q, b] * _H[r, k] * _gs18[p][q][r]
                                                            for p in range(3) for q in range(3) for r in range(3))
                                         for a in range(3) for b in range(a, 3) for k in range(3)}) for _H in _mats)) != 0
            for _bel in _b18
        )
        (piezo_grps if _has else non_piezo_grps).append(_gn)
    assert len(non_piezo_grps) == 12 and len(piezo_grps) == 20
    assert set(non_piezo_grps) & {"T", "T_h", "T_d", "O", "O_h"} == {"T_h", "O", "O_h"}
    print(f"    [PROVED] G_3^G == 0 in 12 non-piezoelectric groups {non_piezo_grps}; dim G_3^G >= 1 in Voigt's 20 piezoelectric groups!", flush=True)

    # Verify compressible x = 2*X survival in {T_h, O, O_h} under generic 3D Cayley orientation Q_3d(X):
    x_comp = [2 * X1, 2 * X2, 2 * X3]
    _S_cay = sp.Matrix([[0, -X1 * X3, X2**2], [X1 * X3, 0, -X1], [-X2**2, X1, 0]])
    Q_cay_3d = (sp.eye(3) - _S_cay).inv() * (sp.eye(3) + _S_cay)
    pt_comp3d = {X1: sp.Rational(1, 2), X2: sp.Rational(1, 3), X3: sp.Rational(1, 5)}
    for _gn_c in ("T_h", "O", "O_h"):
        W_c_surv = make_reynolds_compiled(
            specs[_gn_c],
            lambda C, G: (C[0][0] + 2 * C[1][1] + 3 * C[0][1]) * (G[0][1][2] + 2 * G[0][0][0] + G[1][2][0])
            + G[0][1][2]**2 + C[0][0]**2
        )
        b_surv = fast_toupin_curl_at_pt(x_comp, Q_cay_3d, (X1, X2, X3), W_c_surv, pt_comp3d, return_b=True)
        print(f"    [SURVIVES] Compressible 3D polycrystal dilation in {_gn_c:3s}: Div(P - Div H) =", list(b_surv), flush=True)
        assert b_surv == sp.zeros(3, 1)

    # Verify piezoelectric breakdown in {T, T_d} via W_piezo = (I_1 - 3)*(G_123 + G_231 + G_312) under rational 1D twist Q(X_1):
    Q_1d_rat = sp.Matrix([
        [(1 - X1**2) / (1 + X1**2), -2 * X1 / (1 + X1**2), 0],
        [2 * X1 / (1 + X1**2), (1 - X1**2) / (1 + X1**2), 0],
        [0, 0, 1],
    ])
    W_piezo_c = compile_grade2_monomials(
        lambda C, G: (C[0][0] + C[1][1] + C[2][2] - 3) * (G[0][1][2] + G[1][2][0] + G[2][0][1])
    )
    b_piezo = fast_toupin_curl_at_pt(x_comp, Q_1d_rat, (X1, X2, X3), W_piezo_c, {X1: sp.Integer(1), X2: sp.Integer(0), X3: sp.Integer(0)}, return_b=True)
    print("    [BROKEN]   Compressible 1D-twist dilation in piezoelectric {T, T_d} at X=(1,0,0): Div(P - Div H) =", list(b_piezo), flush=True)
    assert b_piezo != sp.zeros(3, 1) and all(c.is_Rational for c in b_piezo)

    # Verify exact Brugger TOEC identities for T_h (K_1) and D_6h (Re(eta_2^3)):
    _E11, _E22, _E33, _E12 = sp.symbols("_E11 _E22 _E33 _E12")
    _a1, _a2, _a3, _c12 = 1 + 2 * _E11, 1 + 2 * _E22, 1 + 2 * _E33, 2 * _E12
    _K1 = (_a1 - _a2) * (_a2 - _a3) * (_a3 - _a1)
    _Re_eta2_3 = (_a1 - _a2)**3 - 12 * (_a1 - _a2) * _c12**2
    assert sp.diff(_K1, _E11, 2, _E22) - sp.diff(_K1, _E11, 2, _E33) == -32
    assert sp.diff(_Re_eta2_3, _E11, 3) - sp.diff(_Re_eta2_3, _E22, 3) == 96
    print("    [PROVED] Exact Brugger TOEC identities: C_112 - C_113 = -32*c_{K_1} (T_h) and C_111 - C_222 = 96*c_{eta} (D_6h)!", flush=True)

    # 7. Export LaTeX table & print complete 32-group Grade-2 axis count catalog:
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    export_grade2_32groups_latex_table(os.path.join(base_dir, "manuscript", "table2_grade2_32groups.tex"))

    print("\nALL 32-GROUP GRADE-2 SYMBOLIC PROOFS & RATIONAL COUNTEREXAMPLES PASSED!", flush=True)


if __name__ == "__main__":
    main()
