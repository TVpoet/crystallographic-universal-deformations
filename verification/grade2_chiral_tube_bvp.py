"""
grade2_chiral_tube_bvp.py
=========================
One-dimensional enriched-rod (cross-sectionally reduced) fourth-order
Toupin-Mindlin strain-gradient hyperelastic BVP benchmark for a finite-length
incompressible thick-walled hollow circular tube (R in [R_i, R_0], R_i = 0.4 R_0,
eliminating the R = 0 frame singularity of Q_cyl(Theta)) comparing chiral Gyroid
point group O against centrosymmetric O_h under finite torsion +-D_0*L without
prescribed end-cap Toupin hypertractions (lubricated zero-hypertraction platens
m_0 = 0 vs. rigidly potted collars u = u' = phi'_0 = phi_2 = phi'_2 = 0 at
Z = +-L/2).
"""

import os
import sympy as sp
import numpy as np
from scipy.optimize import minimize
import matplotlib as mpl
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def build_exact_cylindrical_grade2_evaluator():
    """
    Use SymPy at startup to derive exact closed-form expressions for C_tilde_{ab},
    G_tilde_{abc}, W, and dW/d(jet) at (X1 = R > 0, X2 = 0, X3 = Z) where Q_cyl(0) = I_3,
    including all 1/R cylindrical Christoffel terms from Theta = atan(X2 / X1).
    """
    X1, X2, X3 = sp.symbols("X1 X2 X3", real=True)
    R_s = sp.sqrt(X1**2 + X2**2)
    Th_s = sp.atan(X2 / X1)

    u_fn = sp.Function("u")(X3)
    p0_fn = sp.Function("p0")(X3)
    p2_fn = sp.Function("p2")(X3)
    p4_fn = sp.Function("p4")(X3)
    z_fn = sp.Function("z")(X3)
    R0_s = sp.Symbol("R0", positive=True)

    r_expr = R_s * sp.exp(-u_fn / sp.Integer(2))
    Phi_expr = p0_fn + (R_s / R0_s)**2 * p2_fn + (R_s / R0_s)**4 * p4_fn
    th_expr = Th_s + Phi_expr

    x_vec = [r_expr * sp.cos(th_expr), r_expr * sp.sin(th_expr), z_fn]
    F_mat = sp.Matrix([[sp.diff(x_vec[i], X) for X in (X1, X2, X3)] for i in range(3)])
    C_mat = F_mat.T * F_mat
    G_ten = [[[sp.diff(C_mat[a, b], X) for X in (X1, X2, X3)] for b in range(3)] for a in range(3)]

    R_v = sp.Symbol("R_v", positive=True)
    u0, u1, u2 = sp.symbols("u0 u1 u2", real=True)
    q0_1, q0_2 = sp.symbols("q0_1 q0_2", real=True)
    q2_0, q2_1, q2_2 = sp.symbols("q2_0 q2_1 q2_2", real=True)
    q4_0, q4_1, q4_2 = sp.symbols("q4_0 q4_1 q4_2", real=True)
    p0_0 = sp.Symbol("p0_0", real=True)

    rep_derivs = {
        sp.Derivative(z_fn, (X3, 2)): u1 * sp.exp(u0),
        sp.Derivative(z_fn, X3): sp.exp(u0),
        sp.Derivative(u_fn, (X3, 2)): u2,
        sp.Derivative(u_fn, X3): u1,
        u_fn: u0,
        sp.Derivative(p0_fn, (X3, 2)): q0_2,
        sp.Derivative(p0_fn, X3): q0_1,
        p0_fn: p0_0,
        sp.Derivative(p2_fn, (X3, 2)): q2_2,
        sp.Derivative(p2_fn, X3): q2_1,
        p2_fn: q2_0,
        sp.Derivative(p4_fn, (X3, 2)): q4_2,
        sp.Derivative(p4_fn, X3): q4_1,
        p4_fn: q4_0,
    }

    C_clean = [[None] * 3 for _ in range(3)]
    G_clean = [[[None] * 3 for _ in range(3)] for _ in range(3)]
    for a in range(3):
        for b in range(3):
            ce = C_mat[a, b].subs({X2: 0, X1: R_v}).xreplace(rep_derivs)
            ce = sp.trigsimp(sp.simplify(ce))
            assert p0_0 not in ce.free_symbols, f"Unexpected p0_0 in C[{a},{b}]: {ce}"
            C_clean[a][b] = ce
            for c in range(3):
                ge = G_ten[a][b][c].subs({X2: 0, X1: R_v}).xreplace(rep_derivs)
                ge = sp.trigsimp(sp.simplify(ge))
                assert p0_0 not in ge.free_symbols, f"Unexpected p0_0 in G[{a},{b},{c}]: {ge}"
                G_clean[a][b][c] = ge

    I1_sym = sp.simplify(C_clean[0][0] + C_clean[1][1] + C_clean[2][2])
    J2_sym = sp.simplify(C_clean[0][0]*C_clean[1][1] + C_clean[1][1]*C_clean[2][2] + C_clean[2][2]*C_clean[0][0])
    G2_sym = sp.simplify(sum(G_clean[a][b][c]**2 for a in range(3) for b in range(3) for c in range(3)))
    Jchir_sym = sp.simplify(sum(
        sp.LeviCivita(a, b, d) * C_clean[b][c] * G_clean[c][d][a]
        for a in range(3) for b in range(3) for d in range(3) for c in range(3)
        if sp.LeviCivita(a, b, d) != 0
    ))

    F_clean = F_mat.subs({X2: 0, X1: R_v}).xreplace(rep_derivs).subs({p0_0: 0})
    detF_sym = sp.trigsimp(sp.simplify(F_clean.det()))
    assert detF_sym == 1, f"det F = {detF_sym} != 1!"

    mu_s, mu4_s, gam_s, chi_s, ell_s = sp.symbols("mu_s mu4_s gam_s chi_s ell_s", real=True)
    W_sym = (
        sp.Rational(1, 2) * mu_s * (I1_sym - 3)
        + sp.Rational(1, 4) * mu4_s * ((I1_sym - 3)**2 + (J2_sym - 3)**2)
        + sp.Rational(1, 2) * gam_s * (ell_s**2) * G2_sym
        + chi_s * ell_s * I1_sym * Jchir_sym
    )
    field_vars = (u0, u1, u2, q0_1, q0_2, q2_0, q2_1, q2_2, q4_0, q4_1, q4_2)
    dW_syms = [sp.diff(W_sym, v) for v in field_vars]

    all_args = (R_v, R0_s, mu_s, mu4_s, gam_s, chi_s, ell_s) + field_vars
    fn_W = sp.lambdify(all_args, W_sym, "numpy")
    fn_dW = sp.lambdify(all_args, dW_syms, "numpy")
    return fn_W, fn_dW, Jchir_sym


def cheb_basis_up_to_d2(xi, N_max):
    """Evaluate T_n(xi), T'_n(xi), T''_n(xi) on xi in [-1, 1] for n = 0..N_max-1."""
    xi = np.asarray(xi, dtype=float)
    M = len(xi)
    T = np.zeros((N_max, M))
    dT = np.zeros((N_max, M))
    d2T = np.zeros((N_max, M))
    T[0] = 1.0
    if N_max > 1:
        T[1] = xi
        dT[1] = 1.0
    for n in range(2, N_max):
        T[n] = 2.0 * xi * T[n - 1] - T[n - 2]
        dT[n] = 2.0 * T[n - 1] + 2.0 * xi * dT[n - 1] - dT[n - 2]
        d2T[n] = 4.0 * dT[n - 1] + 2.0 * xi * d2T[n - 1] - d2T[n - 2]
    return T, dT, d2T


def solve_bulk_universal_stretch(D_val, Ri, R0, ell, mu, mu4, gamma, chi, evaluators):
    """
    Exact Family 3 infinite thick-walled hollow tube (R in [R_i, R_0]) universal
    bulk equilibrium stretch lambda_bulk(D_val) under zero net axial force (N_z = 0):
      u(Z) == u_b (const), phi_0'(Z) == D_val, phi_2 == 0.
    """
    fn_W, fn_dW, _ = evaluators
    r_q, r_w = np.polynomial.legendre.leggauss(28)
    R_pts = 0.5 * (R0 - Ri) * r_q + 0.5 * (R0 + Ri)
    w_R = 0.5 * (R0 - Ri) * r_w * (2.0 * np.pi * R_pts)

    def obj_and_grad(u_arr):
        ub = float(u_arr[0])
        z0 = np.zeros_like(R_pts)
        W = fn_W(R_pts, R0, mu, mu4, gamma, chi, ell, ub, z0, z0, D_val, z0, z0, z0, z0, z0, z0, z0)
        dWs = fn_dW(R_pts, R0, mu, mu4, gamma, chi, ell, ub, z0, z0, D_val, z0, z0, z0, z0, z0, z0, z0)
        return float(np.sum(w_R * W)), np.array([float(np.sum(w_R * np.broadcast_to(dWs[0], R_pts.shape)))])

    res = minimize(obj_and_grad, [0.0], method="L-BFGS-B", jac=True, bounds=[(-0.6, 0.6)],
                   options={"ftol": 1e-16, "gtol": 1e-15})
    return float(np.exp(res.x[0])), float(res.fun)


def solve_finite_grade2_cylinder_bvp(
    D_0, L, Ri, R0, ell, mu, mu4, gamma, chi, evaluators, bc_mode="free_hypertraction", K_modes=30, include_p4=False
):
    """
    Solve the coupled 4th-order Toupin-Mindlin enriched-rod BVP on the thick-walled
    hollow circular tube R in [R_i, R_0], Z in [-L/2, L/2] (eliminating the R = 0
    coordinate singularity of Q_cyl(Theta)) under prescribed end-cap rotation
    phi_0(+-L/2) = +-0.5*D_0*L and zero axial force N_z = 0.
    """
    fn_W, fn_dW, _ = evaluators
    Nr_q = 18
    Nz_q = max(180, 4 * K_modes + 40)
    rq, rw = np.polynomial.legendre.leggauss(Nr_q)
    zq, zw = np.polynomial.legendre.leggauss(Nz_q)

    R_pts = 0.5 * (R0 - Ri) * rq + 0.5 * (R0 + Ri)
    w_R = 0.5 * (R0 - Ri) * rw * (2.0 * np.pi * R_pts)
    zeta_pts = zq
    w_Z = 0.5 * L * zw
    s_zeta = 2.0 / L

    def build_basis_mats(z_arr, scales_in=None):
        Tz, dTz, d2Tz = cheb_basis_up_to_d2(z_arr, 2 * K_modes + 6)
        M_z = len(z_arr)
        Bu = np.zeros((K_modes, M_z))
        dBu = np.zeros((K_modes, M_z))
        d2Bu = np.zeros((K_modes, M_z))

        Bp0 = np.zeros((K_modes, M_z))
        dBp0 = np.zeros((K_modes, M_z))
        d2Bp0 = np.zeros((K_modes, M_z))

        Bp2 = np.zeros((K_modes, M_z))
        dBp2 = np.zeros((K_modes, M_z))
        d2Bp2 = np.zeros((K_modes, M_z))

        fo = (1.0 - z_arr**2) * z_arr
        dfo = 1.0 - 3.0 * z_arr**2
        d2fo = -6.0 * z_arr

        fc = (1.0 - z_arr**2)**2
        dfc = -4.0 * z_arr * (1.0 - z_arr**2)
        d2fc = -4.0 + 12.0 * z_arr**2

        foc = (1.0 - z_arr**2)**2 * z_arr
        dfoc = 1.0 - 6.0 * z_arr**2 + 5.0 * z_arr**4
        d2foc = -12.0 * z_arr + 20.0 * z_arr**3

        for k in range(K_modes):
            Tk, dTk, d2Tk = Tz[2 * k], dTz[2 * k], d2Tz[2 * k]
            if bc_mode == "free_hypertraction":
                Bu[k] = Tk
                dBu[k] = s_zeta * dTk
                d2Bu[k] = (s_zeta**2) * d2Tk

                Bp0[k] = fo * Tk
                dBp0[k] = s_zeta * (dfo * Tk + fo * dTk)
                d2Bp0[k] = (s_zeta**2) * (d2fo * Tk + 2.0 * dfo * dTk + fo * d2Tk)

                Bp2[k] = fo * Tk
                dBp2[k] = dBp0[k]
                d2Bp2[k] = d2Bp0[k]
            elif bc_mode == "clamped_collar":
                Bu[k] = fc * Tk
                dBu[k] = s_zeta * (dfc * Tk + fc * dTk)
                d2Bu[k] = (s_zeta**2) * (d2fc * Tk + 2.0 * dfc * dTk + fc * d2Tk)

                Bp0[k] = foc * Tk
                dBp0[k] = s_zeta * (dfoc * Tk + foc * dTk)
                d2Bp0[k] = (s_zeta**2) * (d2foc * Tk + 2.0 * dfoc * dTk + foc * d2Tk)

                Bp2[k] = foc * Tk
                dBp2[k] = dBp0[k]
                d2Bp2[k] = d2Bp0[k]
            else:
                raise ValueError(bc_mode)

        if scales_in is None:
            su = np.sqrt(np.sum(w_Z[None, :] * (Bu**2 + (0.25 * R0**2 + ell**2) * dBu**2 + (R0 * ell)**2 * d2Bu**2), axis=1))
            sp0 = np.sqrt(np.sum(w_Z[None, :] * (R0**2 * dBp0**2 + (R0 * ell)**2 * d2Bp0**2), axis=1))
            sp2 = np.sqrt(np.sum(w_Z[None, :] * (Bp2**2 + R0**2 * dBp2**2 + (R0 * ell)**2 * d2Bp2**2), axis=1))
            scales_out = (su, sp0, sp2)
        else:
            scales_out = scales_in

        su, sp0, sp2 = scales_out
        Bu /= su[:, None]; dBu /= su[:, None]; d2Bu /= su[:, None]
        Bp0 /= sp0[:, None]; dBp0 /= sp0[:, None]; d2Bp0 /= sp0[:, None]
        Bp2 /= sp2[:, None]; dBp2 /= sp2[:, None]; d2Bp2 /= sp2[:, None]

        if bc_mode == "free_hypertraction":
            q0_1_base = np.full(M_z, D_0)
            q0_2_base = np.zeros(M_z)
        else:
            q0_1_base = 1.5 * D_0 * (1.0 - z_arr**2)
            q0_2_base = -6.0 * (D_0 / L) * z_arr
        return (Bu, dBu, d2Bu, Bp0, dBp0, d2Bp0, Bp2, dBp2, d2Bp2, q0_1_base, q0_2_base), scales_out

    basis_q, h2_scales = build_basis_mats(zeta_pts)
    Bu, dBu, d2Bu, Bp0, dBp0, d2Bp0, Bp2, dBp2, d2Bp2, _, _ = basis_q

    R_grid = R_pts[:, None]
    w_2d = w_R[:, None] * w_Z[None, :]

    def unpack_fields(dof, mats_pack):
        Bu_m, dBu_m, d2Bu_m, Bp0_m, dBp0_m, d2Bp0_m, Bp2_m, dBp2_m, d2Bp2_m, q1b, q2b = mats_pack
        ca = dof[:K_modes]
        cb = dof[K_modes:2 * K_modes]
        cc = dof[2 * K_modes:3 * K_modes]
        u0 = ca @ Bu_m
        u1 = ca @ dBu_m
        u2 = ca @ d2Bu_m
        q0_1 = q1b + cb @ dBp0_m
        q0_2 = q2b + cb @ d2Bp0_m
        q2_0 = cc @ Bp2_m
        q2_1 = cc @ dBp2_m
        q2_2 = cc @ d2Bp2_m
        if include_p4:
            cd = dof[3 * K_modes:]
            q4_0 = cd @ Bp2_m
            q4_1 = cd @ dBp2_m
            q4_2 = cd @ d2Bp2_m
        else:
            z_f = np.zeros_like(u0)
            q4_0, q4_1, q4_2 = z_f, z_f, z_f
        return u0, u1, u2, q0_1, q0_2, q2_0, q2_1, q2_2, q4_0, q4_1, q4_2

    def energy_and_grad(dof):
        u0, u1, u2, q0_1, q0_2, q2_0, q2_1, q2_2, q4_0, q4_1, q4_2 = unpack_fields(dof, basis_q)
        if np.any(np.abs(u0) > 2.5):
            return 1e12 * (1.0 + float(np.dot(dof, dof))), 2e12 * dof
        f_args = (u0[None, :], u1[None, :], u2[None, :],
                  q0_1[None, :], q0_2[None, :], q2_0[None, :], q2_1[None, :], q2_2[None, :],
                  q4_0[None, :], q4_1[None, :], q4_2[None, :])
        W = fn_W(R_grid, R0, mu, mu4, gamma, chi, ell, *f_args)
        dWs = fn_dW(R_grid, R0, mu, mu4, gamma, chi, ell, *f_args)

        n_f = 11 if include_p4 else 8
        g_list = []
        for idx in range(n_f):
            arr_i = np.broadcast_to(dWs[idx], (Nr_q, Nz_q))
            g_list.append(np.sum(w_2d * arr_i, axis=0))

        grad_ca = Bu @ g_list[0] + dBu @ g_list[1] + d2Bu @ g_list[2]
        grad_cb = dBp0 @ g_list[3] + d2Bp0 @ g_list[4]
        grad_cc = Bp2 @ g_list[5] + dBp2 @ g_list[6] + d2Bp2 @ g_list[7]
        if include_p4:
            grad_cd = Bp2 @ g_list[8] + dBp2 @ g_list[9] + d2Bp2 @ g_list[10]
            return float(np.sum(w_2d * W)), np.concatenate([grad_ca, grad_cb, grad_cc, grad_cd])
        return float(np.sum(w_2d * W)), np.concatenate([grad_ca, grad_cb, grad_cc])

    n_fields = 4 if include_p4 else 3
    dof0 = np.zeros(n_fields * K_modes)
    if bc_mode == "free_hypertraction":
        lam_init, _ = solve_bulk_universal_stretch(D_0, Ri, R0, ell, mu, mu4, gamma, chi, evaluators)
        dof0[0] = np.log(lam_init) * h2_scales[0][0]

    res = minimize(energy_and_grad, dof0, method="BFGS", jac=True,
                   options={"gtol": 1e-12, "maxiter": 2500})
    x_opt = res.x.copy()
    _, g_opt = energy_and_grad(x_opt)
    # Exact-gradient Newton-Raphson polish steps + local-minimizer Hessian positivity check:
    n_dof = len(x_opt)
    eps_fd = 1e-7
    min_eig_H = None
    for _ in range(5):
        H_mat = np.zeros((n_dof, n_dof))
        for j in range(n_dof):
            xp = x_opt.copy(); xp[j] += eps_fd
            xm = x_opt.copy(); xm[j] -= eps_fd
            _, gp = energy_and_grad(xp)
            _, gm = energy_and_grad(xm)
            H_mat[:, j] = (gp - gm) / (2.0 * eps_fd)
        H_mat = 0.5 * (H_mat + H_mat.T)
        min_eig_H = float(np.min(np.linalg.eigvalsh(H_mat)))
        if np.linalg.norm(g_opt) < 1e-13:
            break
        x_opt = x_opt - np.linalg.solve(H_mat, g_opt)
        _, g_opt = energy_and_grad(x_opt)
    assert min_eig_H > 0.0, f"Equilibrium is not a strict local minimizer: min_eig_H={min_eig_H}"

    zeta_plot = np.linspace(-1.0, 1.0, 801)
    Z_plot = 0.5 * L * zeta_plot
    basis_p, _ = build_basis_mats(zeta_plot, scales_in=h2_scales)
    u0_p, _, _, q0_1_p, _, q2_0_p, _, _, q4_0_p, _, _ = unpack_fields(x_opt, basis_p)
    lam_Z = np.exp(u0_p)

    u0_q = x_opt[:K_modes] @ Bu
    lam_mean = float(np.sum(w_Z * np.exp(u0_q)) / L)
    mid_idx = len(zeta_plot) // 2
    lam_mid = float(lam_Z[mid_idx])
    dphi_mid = float(q0_1_p[mid_idx])
    lam_bulk_at_dphi_mid, _ = solve_bulk_universal_stretch(dphi_mid, Ri, R0, ell, mu, mu4, gamma, chi, evaluators)
    return {
        "Z": Z_plot,
        "zeta": zeta_plot,
        "lam_Z": lam_Z,
        "dphi_Z": q0_1_p,
        "phi2_Z": q2_0_p,
        "phi4_Z": q4_0_p,
        "lam_mean": lam_mean,
        "lam_mid": lam_mid,
        "dphi_mid": dphi_mid,
        "lam_bulk_local": lam_bulk_at_dphi_mid,
        "grad_norm": float(np.linalg.norm(g_opt)),
        "min_eig_H": min_eig_H,
    }


def render_3d_chiral_tube(ax, sol, D_0, L, Ri, R0, title_str, vmin_pct, vmax_pct, cmap_name="coolwarm"):
    """
    Renders the deformed thick-walled hollow circular tube (R in [R_i, R_0])
    with clean front-only helical material lines (strictly masking back-facing
    segments via camera-normal visibility so zero back lines bleed through!)
    and visible hollow annular top cap.
    """
    Z_v = sol["Z"][::10]
    lam_v = sol["lam_Z"][::10]
    z_v = np.zeros_like(Z_v)
    phi_v = np.zeros_like(Z_v)
    dphi_v = sol["dphi_Z"][::10]
    for i in range(1, len(Z_v)):
        dz = Z_v[i] - Z_v[i - 1]
        z_v[i] = z_v[i - 1] + 0.5 * (lam_v[i] + lam_v[i - 1]) * dz
        phi_v[i] = phi_v[i - 1] + 0.5 * (dphi_v[i] + dphi_v[i - 1]) * dz
    z_v -= 0.5 * (z_v[0] + z_v[-1])
    phi_v -= 0.5 * (phi_v[0] + phi_v[-1])

    elev_deg, azim_deg = 22.0, -38.0
    az_r = np.deg2rad(azim_deg)

    Nth = 49
    ths = np.linspace(0.0, 2.0 * np.pi, Nth)
    r_outer = R0 / np.sqrt(lam_v)
    r_inner = Ri / np.sqrt(lam_v)

    RR = r_outer[:, None] * np.ones((1, Nth))
    TT = phi_v[:, None] + ths[None, :]
    ZZ = (z_v / L)[:, None] * np.ones((1, Nth))
    XX = RR * np.cos(TT)
    YY = RR * np.sin(TT)

    strain_pct = 100.0 * (lam_v[:, None] * np.ones((1, Nth)) - 1.0)
    norm = mpl.colors.Normalize(vmin=vmin_pct, vmax=vmax_pct)
    cmap = plt.get_cmap(cmap_name)

    # Unified Poly3DCollection for outer wall + hollow top annular end-cap + dark inner bore disk:
    ldir = np.array([0.55, -0.55, 0.63]); ldir /= np.linalg.norm(ldir)
    verts, fcols, ecols = [], [], []
    # Outer lateral wall:
    Xs, Ys, Zs, Cs = XX[::2, ::2], YY[::2, ::2], ZZ[::2, ::2], strain_pct[::2, ::2]
    for i in range(Xs.shape[0] - 1):
        for j in range(Xs.shape[1] - 1):
            p0 = np.array([Xs[i, j], Ys[i, j], Zs[i, j]])
            p1 = np.array([Xs[i + 1, j], Ys[i + 1, j], Zs[i + 1, j]])
            p2 = np.array([Xs[i + 1, j + 1], Ys[i + 1, j + 1], Zs[i + 1, j + 1]])
            p3 = np.array([Xs[i, j + 1], Ys[i, j + 1], Zs[i, j + 1]])
            c_m = 0.25 * (Cs[i, j] + Cs[i + 1, j] + Cs[i + 1, j + 1] + Cs[i, j + 1])
            rgba = np.array(cmap(norm(c_m)), dtype=float)
            nrm = np.cross(p1 - p0, p3 - p0)
            nm = np.linalg.norm(nrm)
            if nm > 1e-12:
                nrm /= nm
                shade = 0.72 + 0.28 * abs(float(np.dot(nrm, ldir)))
                rgba[:3] = np.clip(rgba[:3] * shade, 0.0, 1.0)
            verts.append([p0, p1, p2, p3])
            fcols.append(tuple(rgba))
            ecols.append((0.18, 0.24, 0.32, 0.20))

    # Top hollow annular cap (at z_v[-1]/L) clearly showing R_i = 0.4 R_0 bore:
    z_top = z_v[-1] / L
    ro_top, ri_top = r_outer[-1], r_inner[-1]
    c_top = np.array(cmap(norm(100.0 * (lam_v[-1] - 1.0))), dtype=float)
    c_top[:3] = np.clip(c_top[:3] * 0.92, 0.0, 1.0)
    th_cap = np.linspace(0.0, 2.0 * np.pi, 37)
    for j in range(len(th_cap) - 1):
        t0, t1 = th_cap[j], th_cap[j + 1]
        q0 = np.array([ri_top * np.cos(t0), ri_top * np.sin(t0), z_top])
        q1 = np.array([ro_top * np.cos(t0), ro_top * np.sin(t0), z_top])
        q2 = np.array([ro_top * np.cos(t1), ro_top * np.sin(t1), z_top])
        q3 = np.array([ri_top * np.cos(t1), ri_top * np.sin(t1), z_top])
        verts.append([q0, q1, q2, q3])
        fcols.append(tuple(c_top))
        ecols.append((0.10, 0.14, 0.20, 0.32))

    # Recessed dark inner-bore cavity floor slightly below top cap:
    bore_pts = [np.array([ri_top * np.cos(t), ri_top * np.sin(t), z_top - 0.015]) for t in th_cap[:-1]]
    verts.append(bore_pts)
    fcols.append((0.10, 0.12, 0.18, 0.96))
    ecols.append((0.05, 0.07, 0.12, 0.9))

    ax.add_collection3d(Poly3DCollection(verts, facecolors=fcols, edgecolors=ecols, linewidths=0.20))

    # Crisp front-visible-only helical reference lines: plot each contiguous visible arc
    # separately because mplot3d's Line3D bridges across np.nan gaps with straight chords!
    for th0 in np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False):
        ang = th0 + phi_v
        vis = np.cos(ang - az_r) > 0.08  # strictly front-facing outward normal!
        xh = 1.015 * r_outer * np.cos(ang)
        yh = 1.015 * r_outer * np.sin(ang)
        zh = z_v / L
        padded = np.concatenate([[False], vis, [False]])
        starts = np.where(padded[1:] & ~padded[:-1])[0]
        ends = np.where(~padded[1:] & padded[:-1])[0]
        for s_i, e_i in zip(starts, ends):
            if e_i - s_i >= 2:
                ax.plot(xh[s_i:e_i], yh[s_i:e_i], zh[s_i:e_i], color="#0f172a", lw=1.35, zorder=20)

    # Crisp dark rim circles at top inner/outer bore:
    ax.plot(ro_top * np.cos(th_cap), ro_top * np.sin(th_cap), np.full_like(th_cap, z_top), color="#0f172a", lw=1.1, zorder=21)
    ax.plot(ri_top * np.cos(th_cap), ri_top * np.sin(th_cap), np.full_like(th_cap, z_top), color="#0f172a", lw=1.1, zorder=21)

    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.35, 1.35)
    ax.set_zlim(-0.62, 0.62)
    ax.set_box_aspect((1.0, 1.0, 1.30))
    ax.view_init(elev=elev_deg, azim=azim_deg)
    ax.set_xticks([-1.0, 0.0, 1.0])
    ax.set_yticks([-1.0, 0.0, 1.0])
    ax.set_zticks([-0.5, 0.0, 0.5])
    ax.tick_params(labelsize=8.2, pad=-1)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels() + ax.get_zticklabels():
        lbl.set_fontname("Times New Roman")
    ax.set_xlabel(r"$x_1/R_0$", fontsize=9.2, labelpad=-4)
    ax.set_ylabel(r"$x_2/R_0$", fontsize=9.2, labelpad=-4)
    ax.set_zlabel(r"$x_3/L$", fontsize=9.2, labelpad=-4)
    ax.set_title(title_str, fontsize=9.6, pad=3)
    return mpl.cm.ScalarMappable(norm=norm, cmap=cmap)


def run_grade2_bvp_suite(results_dir, manuscript_fig_dir):
    print("=" * 84, flush=True)
    print("FOURTH-ORDER TOUPIN-MINDLIN HOLLOW CHIRAL TUBE BVP (R in [0.4 R_0, R_0])", flush=True)
    print("=" * 84, flush=True)

    evaluators = build_exact_cylindrical_grade2_evaluator()
    print("  [VERIFIED] Exact cylindrical C_tilde & G_tilde + analytical gradient built; det(F) == 1!", flush=True)

    R0 = 1.0
    Ri = 0.40 * R0    # Thick-walled hollow tube R in [0.4 R_0, R_0] (globally smooth Q_cyl!)
    mu = 1.0
    mu4 = 0.50
    gamma = 1.00
    ell_ref = 0.25
    chi_O = 0.12      # Material chiral modulus chi = 0.12 * mu (dimensionless chi*ell_ref/(mu*R0) = +0.03)
    D_mag = 0.60      # Dimensionless nominal twist rate D_0 * R_0 = +-0.60

    lam_bulk_pos, _ = solve_bulk_universal_stretch(+D_mag, Ri, R0, ell_ref, mu, mu4, gamma, chi_O, evaluators)
    lam_bulk_neg, _ = solve_bulk_universal_stretch(-D_mag, Ri, R0, ell_ref, mu, mu4, gamma, chi_O, evaluators)
    lam_bulk_Oh, _ = solve_bulk_universal_stretch(+D_mag, Ri, R0, ell_ref, mu, mu4, gamma, 0.0, evaluators)
    print(f"  [BULK UNIVERSAL, ell/R0=0.25, Ri/R0=0.40] Gyroid O (+D = +{D_mag}): lambda_bulk = {lam_bulk_pos:.10f}", flush=True)
    print(f"  [BULK UNIVERSAL, ell/R0=0.25, Ri/R0=0.40] Gyroid O (-D = -{D_mag}): lambda_bulk = {lam_bulk_neg:.10f}", flush=True)
    print(f"  [BULK UNIVERSAL, ell/R0=0.25, Ri/R0=0.40] Centrosym. O_h (+-D)  : lambda_bulk = {lam_bulk_Oh:.10f}", flush=True)

    # -----------------------------------------------------------------------
    # Scan I: Aspect-ratio convergence L/R0 in [2, 16] at ell/R0 = 0.25
    # -----------------------------------------------------------------------
    print("\n--- [Scan I] Aspect-Ratio Convergence L/R0 in [2, 16] (ell/R0 = 0.25, Ri/R0 = 0.40) ---", flush=True)
    L_list = [2.0, 3.0, 5.0, 8.0, 12.0, 16.0]
    R0_over_L = [R0 / Lv for Lv in L_list]
    err_global_free = []
    err_global_clamp = []
    err_gauge_free = []
    err_gauge_clamp = []
    max_grad_all = 0.0
    min_eig_all = 1e9

    sol_pos_L5 = None
    sol_neg_L5 = None
    sol_Oh_L5 = None
    sol_clamp_L5 = None

    for Lv in L_list:
        K_m = 28 if Lv <= 8.0 else 36
        s_free = solve_finite_grade2_cylinder_bvp(
            +D_mag, Lv, Ri, R0, ell_ref, mu, mu4, gamma, chi_O, evaluators, bc_mode="free_hypertraction", K_modes=K_m
        )
        s_clamp = solve_finite_grade2_cylinder_bvp(
            +D_mag, Lv, Ri, R0, ell_ref, mu, mu4, gamma, chi_O, evaluators, bc_mode="clamped_collar", K_modes=K_m
        )
        assert s_free["grad_norm"] < 1e-11 and s_clamp["grad_norm"] < 1e-11
        max_grad_all = max(max_grad_all, s_free["grad_norm"], s_clamp["grad_norm"])
        min_eig_all = min(min_eig_all, s_free["min_eig_H"], s_clamp["min_eig_H"])
        eg_f = abs(s_free["lam_mean"] - lam_bulk_pos)
        el_f = max(abs(s_free["lam_mid"] - s_free["lam_bulk_local"]), 1e-14)
        eg_c = abs(s_clamp["lam_mean"] - lam_bulk_pos)
        el_c = max(abs(s_clamp["lam_mid"] - s_clamp["lam_bulk_local"]), 1e-14)
        err_global_free.append(eg_f)
        err_gauge_free.append(el_f)
        err_global_clamp.append(eg_c)
        err_gauge_clamp.append(el_c)
        print(
            f"  L/R0={Lv:4.1f} (R0/L={R0/Lv:.4f}) | "
            f"Free m0=0: global={eg_f:.3e}, mid-gauge={el_f:.3e} (|g|={s_free['grad_norm']:.1e}, eMin={s_free['min_eig_H']:.1e}) | "
            f"Collar: global={eg_c:.3e}, mid-gauge={el_c:.3e} (|g|={s_clamp['grad_norm']:.1e}, eMin={s_clamp['min_eig_H']:.1e})",
            flush=True,
        )
        if abs(Lv - 5.0) < 1e-9:
            sol_pos_L5 = s_free
            sol_clamp_L5 = s_clamp
            sol_neg_L5 = solve_finite_grade2_cylinder_bvp(
                -D_mag, Lv, Ri, R0, ell_ref, mu, mu4, gamma, chi_O, evaluators, bc_mode="free_hypertraction", K_modes=K_m
            )
            sol_Oh_L5 = solve_finite_grade2_cylinder_bvp(
                +D_mag, Lv, Ri, R0, ell_ref, mu, mu4, gamma, 0.0, evaluators, bc_mode="free_hypertraction", K_modes=K_m
            )
            max_grad_all = max(max_grad_all, sol_neg_L5["grad_norm"], sol_Oh_L5["grad_norm"])
            min_eig_all = min(min_eig_all, sol_neg_L5["min_eig_H"], sol_Oh_L5["min_eig_H"])
            oh_bl_dev = float(np.max(np.abs(sol_Oh_L5["lam_Z"] - sol_Oh_L5["lam_bulk_local"])))
            print(f"  [VERIFIED] Centrosymmetric O_h (chi=0, m_0=0) max BL deviation = {oh_bl_dev:.2e} (exact zero BL!)", flush=True)
            assert oh_bl_dev < 1e-13

    assert err_gauge_free[-1] < 1e-8 and err_gauge_clamp[-1] < 1e-7
    assert abs(sol_pos_L5["lam_mid"] - sol_neg_L5["lam_mid"]) > 0.05

    # -----------------------------------------------------------------------
    # Scan II: Genuine Variable-ell/R0 Scan at Fixed L/R0 = 8
    # -----------------------------------------------------------------------
    print("\n--- [Scan II] Variable ell/R0 Scan at Fixed L/R0 = 8.0 (chi/mu = 0.12, Ri/R0 = 0.40) ---", flush=True)
    L_fixed = 8.0
    ell_scan = [0.015, 0.03, 0.06, 0.12, 0.24]
    delta_int_free = []
    delta_int_clamp = []
    rel_tail_1R0_free = []
    tail_1R0_free = []
    tail_1R0_clamp = []
    sols_free_by_ell = {}
    sols_clamp_by_ell = {}

    for ev in ell_scan:
        Km = 36 if ev >= 0.06 else (52 if ev >= 0.03 else 68)
        sf = solve_finite_grade2_cylinder_bvp(
            +D_mag, L_fixed, Ri, R0, ev, mu, mu4, gamma, chi_O, evaluators, bc_mode="free_hypertraction", K_modes=Km
        )
        sc = solve_finite_grade2_cylinder_bvp(
            +D_mag, L_fixed, Ri, R0, ev, mu, mu4, gamma, chi_O, evaluators, bc_mode="clamped_collar", K_modes=Km
        )
        assert sf["grad_norm"] < 1e-11 and sc["grad_norm"] < 1e-11, (
            f"Gradient norm at ell={ev}: free={sf['grad_norm']}, clamp={sc['grad_norm']}"
        )
        max_grad_all = max(max_grad_all, sf["grad_norm"], sc["grad_norm"])
        min_eig_all = min(min_eig_all, sf["min_eig_H"], sc["min_eig_H"])
        sols_free_by_ell[ev] = sf
        sols_clamp_by_ell[ev] = sc

        mask_pos = sf["Z"] >= 0.0
        d_from_grip = (0.5 * L_fixed - sf["Z"][mask_pos])[::-1]
        dev_f = np.abs(sf["lam_Z"][mask_pos][::-1] - sf["lam_bulk_local"])
        dev_c = np.abs(sc["lam_Z"][mask_pos][::-1] - sc["lam_bulk_local"])

        _trapz = getattr(np, "trapezoid", np.trapz)
        dint_f = float(_trapz(dev_f, d_from_grip) / dev_f[0])
        dint_c = float(_trapz(dev_c, d_from_grip) / dev_c[0])
        t1_f = float(np.interp(1.0 * R0, d_from_grip, dev_f))
        rt1_f = float(t1_f / dev_f[0])
        t1_c = float(np.interp(1.0 * R0, d_from_grip, dev_c))

        delta_int_free.append(dint_f)
        delta_int_clamp.append(dint_c)
        rel_tail_1R0_free.append(rt1_f)
        tail_1R0_free.append(t1_f)
        tail_1R0_clamp.append(t1_c)

        print(
            f"  ell/R0={ev:5.3f} | "
            f"Free m0=0: delta_int/R0={dint_f:.4f} (={dint_f/ev:.2f}*ell), rel_tail(1R0)={rt1_f:.2e}, dev(1R0)={t1_f:.2e} (|g|={sf['grad_norm']:.1e}) | "
            f"Collar: delta_int/R0={dint_c:.4f} (={dint_c/R0:.2f}*R0), dev(1R0)={t1_c:.2e} (|g|={sc['grad_norm']:.1e})",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # Scan III: 4-Field Quartic Radial-Warping Enrichment Check (phi_4*(R/R0)^4)
    # -----------------------------------------------------------------------
    print("\n--- [Scan III] Quartic Radial-Warping Enrichment Check (+phi_4*(R/R0)^4, L/R0=8.0) ---", flush=True)
    for ev_q, Km_q in [(0.24, 36), (0.03, 52)]:
        sf4 = solve_finite_grade2_cylinder_bvp(
            +D_mag, L_fixed, Ri, R0, ev_q, mu, mu4, gamma, chi_O, evaluators,
            bc_mode="free_hypertraction", K_modes=Km_q, include_p4=True,
        )
        sc4 = solve_finite_grade2_cylinder_bvp(
            +D_mag, L_fixed, Ri, R0, ev_q, mu, mu4, gamma, chi_O, evaluators,
            bc_mode="clamped_collar", K_modes=Km_q, include_p4=True,
        )
        assert sf4["grad_norm"] < 1e-11 and sc4["grad_norm"] < 1e-11
        max_grad_all = max(max_grad_all, sf4["grad_norm"], sc4["grad_norm"])
        min_eig_all = min(min_eig_all, sf4["min_eig_H"], sc4["min_eig_H"])
        sf3 = sols_free_by_ell[ev_q]
        sc3 = sols_clamp_by_ell[ev_q]
        dlam_f = float(np.max(np.abs(sf4["lam_Z"] - sf3["lam_Z"])))
        dlam_c = float(np.max(np.abs(sc4["lam_Z"] - sc3["lam_Z"])))
        mask_p = sf4["Z"] >= 0.0
        d_g = (0.5 * L_fixed - sf4["Z"][mask_p])[::-1]
        _trapz = getattr(np, "trapezoid", np.trapz)
        dv4_f = np.abs(sf4["lam_Z"][mask_p][::-1] - sf4["lam_bulk_local"])
        dv3_f = np.abs(sf3["lam_Z"][mask_p][::-1] - sf3["lam_bulk_local"])
        dint4_f = float(_trapz(dv4_f, d_g) / dv4_f[0])
        dint3_f = float(_trapz(dv3_f, d_g) / dv3_f[0])
        rel_dint_f = abs(dint4_f - dint3_f) / dint3_f
        p4_max_f = float(np.max(np.abs(sf4["phi4_Z"])))
        p4_max_c = float(np.max(np.abs(sc4["phi4_Z"])))
        assert dlam_f < 2e-4 and dlam_c < 1e-3
        print(
            f"  ell/R0={ev_q:5.3f} | Free m0=0: max|dlam|={dlam_f:.2e}, rel|ddelta_int|={rel_dint_f:.2e}, max|phi4|={p4_max_f:.2e} "
            f"| Collar: max|dlam|={dlam_c:.2e}, max|phi4|={p4_max_c:.2e}",
            flush=True,
        )

    print(f"\n  [SUMMARY] Across ALL runs: max ||grad E||_2 = {max_grad_all:.2e} | min eig(H) = {min_eig_all:.2e} > 0 (strict local minima!)", flush=True)
    assert delta_int_free[0] < 0.20 * delta_int_free[-1]
    assert rel_tail_1R0_free[0] < 0.20 * rel_tail_1R0_free[-1]
    assert tail_1R0_free[0] < 0.01 * tail_1R0_free[-1]
    assert delta_int_clamp[0] > 0.18 * R0

    def export_plot(is_english, out_path):
        if is_english:
            mpl.rcParams["font.family"] = "serif"
            mpl.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
        else:
            mpl.rcParams["font.family"] = "sans-serif"
            mpl.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        mpl.rcParams["mathtext.fontset"] = "stix"
        mpl.rcParams["axes.unicode_minus"] = False

        fig = plt.figure(figsize=(6.3, 8.35), dpi=300)
        gs_outer = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 1.05], wspace=0.33, hspace=0.37,
                                    left=0.11, right=0.985, bottom=0.096, top=0.956)

        ax_a = fig.add_subplot(gs_outer[0, 0])
        ax_b = fig.add_subplot(gs_outer[0, 1])
        ax_c = fig.add_subplot(gs_outer[1, 0])
        ax_d = fig.add_subplot(gs_outer[1, 1])
        ax_e1 = fig.add_subplot(gs_outer[2, 0], projection="3d")
        ax_e2 = fig.add_subplot(gs_outer[2, 1], projection="3d")

        def style_2d(ax, fs=8.6):
            for s in ["top", "bottom", "left", "right"]:
                ax.spines[s].set_visible(True)
                ax.spines[s].set_linewidth(1.05)
            ax.tick_params(axis="both", which="both", direction="in", top=False, right=False,
                           labelsize=fs, length=3.2, width=0.9)
            for lbl in ax.get_xticklabels() + ax.get_yticklabels():
                lbl.set_fontname("Times New Roman")

        # --- Panel (a): Axial stretch profile lambda(Z) at L/R0 = 5, ell/R0 = 0.25 ---
        z_norm = 0.5 * sol_pos_L5["zeta"]
        ax_a.axhline(lam_bulk_pos, color="#dc2626", lw=0.9, ls=":", alpha=0.8)
        ax_a.axhline(lam_bulk_Oh, color="#334155", lw=0.9, ls=":", alpha=0.7)
        ax_a.axhline(lam_bulk_neg, color="#1d4ed8", lw=0.9, ls=":", alpha=0.8)
        ax_a.plot(z_norm, sol_pos_L5["lam_Z"], color="#dc2626", lw=1.8, ls="-",
                  label=(r"$O$ ($+D_0,\;\mathbf{m}_0^\parallel=\mathbf{0}$)" if is_english
                         else r"手性 $O$（$+D_0,\,\mathbf{m}_0^\parallel=\mathbf{0}$）"))
        ax_a.plot(z_norm, sol_clamp_L5["lam_Z"], color="#ea580c", lw=1.65, ls="--",
                  label=(r"$O$ ($+D_0$, collar)" if is_english
                         else r"手性 $O$（$+D_0$，夹头）"))
        ax_a.plot(z_norm, sol_Oh_L5["lam_Z"], color="#1e293b", lw=1.65, ls="-.",
                  label=(r"$O_h$ ($\pm D_0,\;\mathbf{m}_0^\parallel=\mathbf{0}$)" if is_english
                         else r"对称 $O_h$（$\pm D_0,\,\mathbf{m}_0^\parallel=\mathbf{0}$）"))
        ax_a.plot(z_norm, sol_neg_L5["lam_Z"], color="#1d4ed8", lw=1.8, ls="-",
                  label=(r"$O$ ($-D_0,\;\mathbf{m}_0^\parallel=\mathbf{0}$)" if is_english
                         else r"手性 $O$（$-D_0,\,\mathbf{m}_0^\parallel=\mathbf{0}$）"))
        all_y = np.concatenate([sol_pos_L5["lam_Z"], sol_clamp_L5["lam_Z"], sol_Oh_L5["lam_Z"], sol_neg_L5["lam_Z"]])
        ylo, yhi = float(np.min(all_y)), float(np.max(all_y))
        ax_a.set_xlim(-0.5, 0.5)
        ax_a.set_ylim(ylo - 0.12 * (yhi - ylo), yhi + 0.16 * (yhi - ylo))
        ax_a.set_xlabel(r"Axial Coordinate $Z/L$" if is_english else r"归一化轴向坐标 $Z/L$", fontsize=9.5)
        ax_a.set_ylabel(r"Axial Stretch $\lambda(Z)$" if is_english else r"轴向伸长比 $\lambda(Z)$", fontsize=9.5)
        ax_a.set_title(r"(a) Stretch Profiles ($L/R_0=5$)" if is_english
                       else r"(a) 扭转伸长分布（$L/R_0=5$）", fontsize=9.6, pad=5)
        ax_a.legend(loc="center", bbox_to_anchor=(0.50, 0.25), ncol=1, fontsize=8.0,
                    frameon=True, facecolor="white", framealpha=0.93, edgecolor="#cbd5e1",
                    borderpad=0.22, labelspacing=0.16, handlelength=1.5)
        style_2d(ax_a)

        # --- Panel (b): Grip-Normalized Spatial Decay vs Macroscopic Distance (L/2 - |Z|)/R0 ---
        for ev, col, lbl_s in [
            (0.24, "#7c3aed", r"$\mathbf{m}_0^\parallel=\mathbf{0},\;\ell/R_0=0.24$"),
            (0.12, "#dc2626", r"$\mathbf{m}_0^\parallel=\mathbf{0},\;\ell/R_0=0.12$"),
            (0.06, "#0284c7", r"$\mathbf{m}_0^\parallel=\mathbf{0},\;\ell/R_0=0.06$"),
            (0.03, "#16a34a", r"$\mathbf{m}_0^\parallel=\mathbf{0},\;\ell/R_0=0.03$"),
        ]:
            sf_i = sols_free_by_ell[ev]
            m_pos = sf_i["Z"] >= 0.0
            d_R0 = (0.5 * L_fixed - sf_i["Z"][m_pos])[::-1] / R0
            raw_i = np.abs(sf_i["lam_Z"][m_pos][::-1] - sf_i["lam_bulk_local"])
            dev_i = np.maximum(raw_i / raw_i[0], 1e-12)
            ax_b.semilogy(d_R0, dev_i, color=col, lw=1.7, ls="-", label=lbl_s)

        for ev, col, ls, lbl_e, lbl_c in [
            (0.24, "#ea580c", "--", r"Collar, $0.24$", r"夹头，$0.24$"),
            (0.03, "#9a3412", ":",  r"Collar, $0.03$", r"夹头，$0.03$"),
        ]:
            sc_i = sols_clamp_by_ell[ev]
            m_pos = sc_i["Z"] >= 0.0
            d_R0 = (0.5 * L_fixed - sc_i["Z"][m_pos])[::-1] / R0
            raw_i = np.abs(sc_i["lam_Z"][m_pos][::-1] - sc_i["lam_bulk_local"])
            dev_i = np.maximum(raw_i / raw_i[0], 1e-12)
            ax_b.semilogy(d_R0, dev_i, color=col, lw=1.65, ls=ls, label=(lbl_e if is_english else lbl_c))

        ax_b.set_xlim(0.0, 2.2)
        ax_b.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
        ax_b.set_ylim(1e-6, 4.5)
        ax_b.set_xlabel(r"Grip Distance $(L/2 - |Z|)/R_0$" if is_english
                        else r"距夹头距离 $(L/2 - |Z|)/R_0$", fontsize=9.5)
        ax_b.set_ylabel(r"Decay $|\Delta\lambda(Z)| / |\Delta\lambda_{\mathrm{grip}}|$" if is_english
                        else r"衰减 $|\Delta\lambda(Z)| / |\Delta\lambda_{\mathrm{grip}}|$", fontsize=9.5)
        ax_b.set_title(r"(b) Two-Scale Decay ($L/R_0=8$)" if is_english
                       else r"(b) 双尺度衰减（$L/R_0=8$）", fontsize=9.6, pad=5)
        ax_b.legend(loc="upper right", fontsize=7.9, frameon=True, facecolor="white", framealpha=0.93,
                    edgecolor="#cbd5e1", borderpad=0.22, labelspacing=0.14, handlelength=1.4)
        style_2d(ax_b)

        # --- Panel (c): Integral Boundary-Layer Thickness & Slow-Tail Scaling vs ell/R0 ---
        ev_arr = np.array(ell_scan)
        ax_c.loglog(ev_arr, delta_int_free, "o-", color="#dc2626", lw=1.75, ms=4.2,
                    label=(r"$\delta_{\mathrm{int}}/R_0$ ($\mathbf{m}_0^\parallel=\mathbf{0}$)" if is_english
                           else r"$\delta_{\mathrm{int}}/R_0$（$\mathbf{m}_0^\parallel=\mathbf{0}$）"))
        ax_c.loglog(ev_arr, delta_int_clamp, "s--", color="#ea580c", lw=1.7, ms=4.0,
                    label=(r"$\delta_{\mathrm{int}}/R_0$ (collar)" if is_english
                           else r"$\delta_{\mathrm{int}}/R_0$（刚性夹头）"))
        ax_c.loglog(ev_arr, rel_tail_1R0_free, "d-", color="#0f766e", lw=1.65, ms=4.2,
                    label=r"$|\Delta\lambda(1R_0)|\,/\,|\Delta\lambda_{\mathrm{grip}}|$")
        ax_c.loglog(ev_arr, tail_1R0_free, "^-.", color="#1d4ed8", lw=1.65, ms=4.2,
                    label=(r"$|\Delta\lambda(1R_0)|$ ($\mathbf{m}_0^\parallel=\mathbf{0}$)" if is_english
                           else r"$|\Delta\lambda(1R_0)|$（$\mathbf{m}_0^\parallel=\mathbf{0}$）"))
        ref_l1 = delta_int_free[0] * (ev_arr / ev_arr[0])
        ref_l1_rel = rel_tail_1R0_free[0] * (ev_arr / ev_arr[0])
        ref_l2 = tail_1R0_free[0] * (ev_arr / ev_arr[0])**2
        ax_c.loglog(ev_arr, ref_l1, ":", color="#475569", lw=1.2,
                    label=(r"$\mathcal{O}(\ell/R_0),\,\mathcal{O}(\ell^2/R_0^2)$" if is_english
                           else r"$\mathcal{O}(\ell/R_0),\,\mathcal{O}(\ell^2/R_0^2)$"))
        ax_c.loglog(ev_arr, ref_l1_rel, ":", color="#475569", lw=1.2)
        ax_c.loglog(ev_arr, ref_l2, ":", color="#475569", lw=1.2)
        ax_c.set_ylim(1e-9, 3.5)
        ax_c.set_xticks([0.02, 0.05, 0.10, 0.20])
        ax_c.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
        ax_c.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
        ax_c.set_xlabel(r"Length-Scale Ratio $\ell/R_0$" if is_english else r"特征尺度比 $\ell/R_0$", fontsize=9.5)
        ax_c.set_ylabel(r"Layer $\delta_{\mathrm{int}}/R_0$ or Tail" if is_english
                        else r"层厚 $\delta_{\mathrm{int}}/R_0$ 与尾幅", fontsize=9.5)
        ax_c.set_title(r"(c) Fast Layer & Tail Scaling" if is_english
                       else r"(c) 超牵引层与尾幅标度", fontsize=9.6, pad=5)
        ax_c.legend(loc="lower right", fontsize=7.9, frameon=True, facecolor="white", framealpha=0.93,
                    edgecolor="#cbd5e1", borderpad=0.22, labelspacing=0.14, handlelength=1.4)
        style_2d(ax_c)

        # --- Panel (d): Aspect-Ratio Convergence vs R0/L across L/R0 in [2, 16] ---
        x_rl = np.array(R0_over_L)
        ax_d.loglog(x_rl, err_global_free, "o-", color="#dc2626", lw=1.75, ms=4.4,
                    label=(r"Global ($\mathbf{m}_0^\parallel=\mathbf{0}$)" if is_english
                           else r"全局误差（$\mathbf{m}_0^\parallel=\mathbf{0}$）"))
        ax_d.loglog(x_rl, err_global_clamp, "s--", color="#ea580c", lw=1.7, ms=4.1,
                    label=(r"Global (collar)" if is_english
                           else r"全局误差（刚性夹头）"))
        ax_d.loglog(x_rl, err_gauge_free, "^-", color="#1d4ed8", lw=1.75, ms=4.4,
                    label=(r"Mid-span ($\mathbf{m}_0^\parallel=\mathbf{0}$)" if is_english
                           else r"中段误差（$\mathbf{m}_0^\parallel=\mathbf{0}$）"))
        ax_d.loglog(x_rl, err_gauge_clamp, "v:", color="#0f766e", lw=1.65, ms=4.1,
                    label=(r"Mid-span (collar)" if is_english
                           else r"中段误差（刚性夹头）"))
        ref_line = err_global_free[0] * (x_rl / x_rl[0])
        ax_d.loglog(x_rl, ref_line, ":", color="#475569", lw=1.35,
                    label=(r"$\mathcal{O}(1/L)$ slope" if is_english else r"$\mathcal{O}(1/L)$ 参考斜率"))
        ax_d.set_ylim(2e-14, 1.2)
        ax_d.set_xticks([0.0625, 0.125, 0.25, 0.50])
        ax_d.set_xticklabels(["1/16", "1/8", "1/4", "1/2"])
        ax_d.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
        ax_d.set_xlabel(r"Inverse Aspect Ratio $R_0/L$" if is_english
                        else r"长径比倒数 $R_0/L$", fontsize=9.5)
        ax_d.set_ylabel(r"Error vs. Bulk Family 3" if is_english else r"相对普适解误差", fontsize=9.5)
        ax_d.set_title(r"(d) $\mathcal{O}(1/L)$ vs. Exponential Decay" if is_english
                       else r"(d) 全局与中段收敛率", fontsize=9.6, pad=5)
        ax_d.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.93,
                    edgecolor="#cbd5e1", borderpad=0.22, labelspacing=0.14, handlelength=1.5)
        style_2d(ax_d)

        vmin_p = 100.0 * (min(float(np.min(sol_neg_L5["lam_Z"])), 0.96) - 1.0)
        vmax_p = 100.0 * (max(float(np.max(sol_pos_L5["lam_Z"])), 1.08) - 1.0)
        sm_d = render_3d_chiral_tube(
            ax_e1, sol_pos_L5, +D_mag, 5.0, Ri, R0,
            (r"(e1) Hollow Tube $O$ ($+D_0$)" if is_english else r"(e1) 手性 $O$ 空心管（$+D_0$）"),
            vmin_p, vmax_p,
        )
        render_3d_chiral_tube(
            ax_e2, sol_neg_L5, -D_mag, 5.0, Ri, R0,
            (r"(e2) Hollow Tube $O$ ($-D_0$)" if is_english else r"(e2) 手性 $O$ 空心管（$-D_0$）"),
            vmin_p, vmax_p,
        )
        sm_d.set_array([])
        cax = fig.add_axes([0.22, 0.036, 0.60, 0.013])
        cb = fig.colorbar(sm_d, cax=cax, orientation="horizontal")
        cb.ax.tick_params(labelsize=8.5, direction="in", length=2.8)
        for lbl in cb.ax.get_xticklabels():
            lbl.set_fontname("Times New Roman")
        cb.set_label(r"Local Axial Strain $(\lambda(Z) - 1)$ [%]" if is_english
                     else r"局部轴向工程应变 $(\lambda(Z) - 1)$ [%]", fontsize=9.2, labelpad=2)

        fig.savefig(out_path, dpi=300)
        plt.close(fig)
        print("  Saved:", out_path, flush=True)

    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(manuscript_fig_dir, exist_ok=True)
    export_plot(False, os.path.join(results_dir, "fig8_grade2_chiral_bvp.png"))
    export_plot(True, os.path.join(manuscript_fig_dir, "fig6_grade2_chiral_bvp_en.png"))


if __name__ == "__main__":
    base = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    run_grade2_bvp_suite(
        os.path.join(base, "results"),
        os.path.join(base, "manuscript", "figures"),
    )
