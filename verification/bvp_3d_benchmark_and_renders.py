"""
bvp_3d_benchmark_and_renders.py
===============================
Exact Pointwise-Incompressible (det(F) == 1 to machine precision ~10^{-16} via
Type-2 mixed canonical generating function G(tau, v), ZERO penalty locking!)
Axisymmetric Nonlinear Hyperelastic Spectral-Galerkin Boundary-Value Problem
(BVP) Solver with Exact Analytical Gradients, Spectral Convergence Verification
(M = L = 4, 6, 8, 10), and Multi-View 3D Cutaway Solid Renderer.

Solves on the globally smooth polar-capped hollow spherical shell zone
  R in [R_a, R_b],  Theta in [theta_0, pi - theta_0]  (theta_0 = 20 deg)
with frictionless conical sliding end-walls (v = +-cos(theta_0)), prescribed
cavity volume V_cav = (4*pi/3)*cos(theta_0)*(R_a^3 + A), and traction-free
outer surface R = R_b.
"""

import os
import numpy as np
from scipy.optimize import minimize
from numpy.polynomial.legendre import leggauss
import matplotlib as mpl
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


# ---------------------------------------------------------------------------
# 1. Constitutive Potentials W(C_tilde) and Exact Analytical Gradients dW/dC_tilde
#    (Here dW/dCt_{ab} is symmetric so dW = sum_{a,b} dW_dCt_{ab} dCt_{ab}.)
# ---------------------------------------------------------------------------

def W_dW_cubic_M1(Ct):
    """High-cubic O_h Model M1: W = 1/2*(I_1 - 3) + 0.45*(J_2 - 3)."""
    a1, a2, a3 = Ct[..., 0, 0], Ct[..., 1, 1], Ct[..., 2, 2]
    W = 0.5 * (a1 + a2 + a3 - 3.0) + 0.45 * (a1 * a2 + a2 * a3 + a3 * a1 - 3.0)
    dW = np.zeros_like(Ct)
    dW[..., 0, 0] = 0.5 + 0.45 * (a2 + a3)
    dW[..., 1, 1] = 0.5 + 0.45 * (a1 + a3)
    dW[..., 2, 2] = 0.5 + 0.45 * (a1 + a2)
    return W, dW


def W_dW_cubic_M2(Ct):
    """High-cubic O_h Model M2: W = 1/2*(I_1 - 3) + 0.65*J_3 + 0.30*(J_4 - 1)^2."""
    a1, a2, a3 = Ct[..., 0, 0], Ct[..., 1, 1], Ct[..., 2, 2]
    b1, b2, b3 = Ct[..., 1, 2]**2, Ct[..., 0, 2]**2, Ct[..., 0, 1]**2
    J4 = a1 * a2 * a3
    W = 0.5 * (a1 + a2 + a3 - 3.0) + 0.65 * (b1 + b2 + b3) + 0.30 * (J4 - 1.0)**2
    dW = np.zeros_like(Ct)
    f4 = 0.60 * (J4 - 1.0)
    dW[..., 0, 0] = 0.5 + f4 * a2 * a3
    dW[..., 1, 1] = 0.5 + f4 * a1 * a3
    dW[..., 2, 2] = 0.5 + f4 * a1 * a2
    dW[..., 1, 2] = 0.65 * Ct[..., 1, 2]
    dW[..., 2, 1] = dW[..., 1, 2]
    dW[..., 0, 2] = 0.65 * Ct[..., 0, 2]
    dW[..., 2, 0] = dW[..., 0, 2]
    dW[..., 0, 1] = 0.65 * Ct[..., 0, 1]
    dW[..., 1, 0] = dW[..., 0, 1]
    return W, dW


def W_dW_pyrite_Th_M3(Ct):
    """
    Strictly coercive Pyrite low-cubic T_h Model M3:
      W = 1/2*(I_1 - 3) + 0.35*sum_k (a_k - 1)^2 + 0.12*sum_k (a_k - 1)^4
          + 0.30*J_3 + 0.18*K_1,
    where K_1 = (a_1 - a_2)*(a_2 - a_3)*(a_3 - a_1) splits T_h from O_h.
    Quartic sum_k (a_k - 1)^4 dominates |K_1| at all strains, ensuring strict
    coercivity and unique regular minimizers.
    """
    a1, a2, a3 = Ct[..., 0, 0], Ct[..., 1, 1], Ct[..., 2, 2]
    b1, b2, b3 = Ct[..., 1, 2]**2, Ct[..., 0, 2]**2, Ct[..., 0, 1]**2
    K1 = (a1 - a2) * (a2 - a3) * (a3 - a1)
    W = (
        0.5 * (a1 + a2 + a3 - 3.0)
        + 0.35 * ((a1 - 1.0)**2 + (a2 - 1.0)**2 + (a3 - 1.0)**2)
        + 0.12 * ((a1 - 1.0)**4 + (a2 - 1.0)**4 + (a3 - 1.0)**4)
        + 0.30 * (b1 + b2 + b3)
        + 0.18 * K1
    )
    dW = np.zeros_like(Ct)
    dW[..., 0, 0] = 0.5 + 0.70 * (a1 - 1.0) + 0.48 * (a1 - 1.0)**3 + 0.18 * (a2 - a3) * (a2 + a3 - 2.0 * a1)
    dW[..., 1, 1] = 0.5 + 0.70 * (a2 - 1.0) + 0.48 * (a2 - 1.0)**3 + 0.18 * (a3 - a1) * (a3 + a1 - 2.0 * a2)
    dW[..., 2, 2] = 0.5 + 0.70 * (a3 - 1.0) + 0.48 * (a3 - 1.0)**3 + 0.18 * (a1 - a2) * (a1 + a2 - 2.0 * a3)
    dW[..., 1, 2] = 0.30 * Ct[..., 1, 2]
    dW[..., 2, 1] = dW[..., 1, 2]
    dW[..., 0, 2] = 0.30 * Ct[..., 0, 2]
    dW[..., 2, 0] = dW[..., 0, 2]
    dW[..., 0, 1] = 0.30 * Ct[..., 0, 1]
    dW[..., 1, 0] = dW[..., 0, 1]
    return W, dW


def W_dW_trans_iso_Z(Ct):
    """
    Monolithic transversely isotropic Z-axis single-crystal shell (c = E_3):
      W = 1/2*(I_1 - 3) + 1.45*(C_{33} - 1)^2 + 0.25*|eta_2|^2,
    where |eta_2|^2 = (C_{11} - C_{22})^2 + 4*C_{12}^2 is strictly O(2)-invariant
    around E_3, making the 3D axisymmetric reduction exact.
    """
    a1, a2, a3 = Ct[..., 0, 0], Ct[..., 1, 1], Ct[..., 2, 2]
    c12 = Ct[..., 0, 1]
    d12 = a1 - a2
    W = 0.5 * (a1 + a2 + a3 - 3.0) + 1.45 * (a3 - 1.0)**2 + 0.25 * (d12**2 + 4.0 * c12**2)
    dW = np.zeros_like(Ct)
    dW[..., 0, 0] = 0.5 + 0.5 * d12
    dW[..., 1, 1] = 0.5 - 0.5 * d12
    dW[..., 2, 2] = 0.5 + 2.90 * (a3 - 1.0)
    dW[..., 0, 1] = 1.0 * c12
    dW[..., 1, 0] = 1.0 * c12
    return W, dW


# ---------------------------------------------------------------------------
# 2. Exact-Gradient Type-2 Symplectic Volume-Preserving Spectral-Galerkin Solver
# ---------------------------------------------------------------------------

def solve_inflated_shell_bvp_exact_incomp(
    W_and_dW_fn,
    cryst_Q_mode="111_radial",
    Ra=1.0,
    Rb=1.65,
    A_vol=1.6,
    M_rad=8,
    L_ang=8,
    theta_cut_deg=20.0,
    check_grad=True,
):
    """
    Type-2 mixed canonical generating map (tau = R^3, U = -cos(Theta)) -> (g = r^3, v = -cos(vartheta)):
      dG = U dtau + g dv  ==>  dg/dtau|_v == dU/dv|_tau  ==>  det(F) == 1 identically!
    Solved on the polar-capped spherical zone Theta in [theta_cut, pi - theta_cut]
    (v in [-v0, v0], v0 = cos(theta_cut)) with frictionless conical walls v = +-v0.
    """
    tau_a, tau_b = Ra**3, Rb**3
    half_dtau = 0.5 * (tau_b - tau_a)
    v0 = float(np.cos(np.deg2rad(theta_cut_deg)))

    n_xi = max(28, 3 * M_rad + 6)
    n_v = max(36, 4 * L_ang + 8)
    xi_q, w_xi = leggauss(n_xi)
    vt_q, w_vt = leggauss(n_v)  # tilde_v = v / v0 in [-1, 1]
    tau_q = half_dtau * (xi_q + 1.0) + tau_a
    v_q = v0 * vt_q
    sin_vth_q = np.sqrt(np.maximum(1.0 - v_q**2, 1e-15))

    def eval_cheb_and_int(xi_arr):
        T_mat = np.zeros((M_rad, len(xi_arr)))
        dT_dtau = np.zeros((M_rad, len(xi_arr)))
        I_mat = np.zeros((M_rad, len(xi_arr)))
        for m in range(M_rad):
            cm = np.zeros(m + 1)
            cm[m] = 1.0
            T_mat[m] = np.polynomial.chebyshev.chebval(xi_arr, cm)
            dcm = np.polynomial.chebyshev.chebder(cm)
            dT_dtau[m] = np.polynomial.chebyshev.chebval(xi_arr, dcm) / half_dtau
            im_c = np.polynomial.chebyshev.chebint(cm, m=1, k=[0.0], lbnd=-1.0)
            I_mat[m] = half_dtau * np.polynomial.chebyshev.chebval(xi_arr, im_c)
        return T_mat, dT_dtau, I_mat

    def eval_leg_bases(vt_arr):
        P_mat = np.zeros((L_ang, len(vt_arr)))
        dP_mat = np.zeros((L_ang, len(vt_arr)))   # d/dv [P_{2l}(v/v0)] = P'_{2l}(vt) / v0
        phi_mat = np.zeros((L_ang, len(vt_arr)))  # v0 * (1 - vt^2) * P'_{2l}(vt)
        eig_vec = np.zeros(L_ang)                 # 2l*(2l+1)
        for idx, l in enumerate(range(1, L_ang + 1)):
            n = 2 * l
            c = np.zeros(n + 1)
            c[n] = 1.0
            Pn = np.polynomial.legendre.legval(vt_arr, c)
            dPn = np.polynomial.legendre.legval(vt_arr, np.polynomial.legendre.legder(c))
            P_mat[idx] = Pn
            dP_mat[idx] = dPn / v0
            phi_mat[idx] = v0 * (1.0 - vt_arr**2) * dPn
            eig_vec[idx] = float(n * (n + 1))
        return P_mat, dP_mat, phi_mat, eig_vec

    T_q, dT_q, I_q = eval_cheb_and_int(xi_q)
    P_q, dP_q, phi_q, eig_l = eval_leg_bases(vt_q)

    # Diagonal H^1 mode scaling for well-conditioned BFGS & Newton polishing:
    scale_a = np.array([1.0 / (2.0 * l + 1.0) for l in range(1, L_ang + 1)])
    scale_c = np.array([[1.0 / ((m + 1.0) * eig_l[j]) for j in range(L_ang)] for m in range(M_rad)])
    scales = np.concatenate([scale_a, scale_c.ravel()])

    s2, s3, s6 = np.sqrt(2.0), np.sqrt(3.0), np.sqrt(6.0)
    Q_111 = np.array([
        [1.0 / s3,  1.0 / s3,  1.0 / s3],
        [1.0 / s2, -1.0 / s2,  0.0],
        [1.0 / s6,  1.0 / s6, -2.0 / s6],
    ])

    n_a = L_ang
    n_c = M_rad * L_ang
    n_dof = n_a + n_c
    base_w = (2.0 * np.pi / 3.0) * half_dtau * v0 * (w_xi[:, None] * w_vt[None, :])
    R_q = tau_q[:, None]**(1.0 / 3.0)
    sv_q = sin_vth_q[None, :]

    def eval_kinematics(dof, tau_arr, T_arr, dT_arr, I_arr, v_arr, sv_arr, P_arr, dP_arr, phi_arr):
        a = dof[:n_a]
        c = dof[n_a:].reshape(M_rad, L_ang)
        ce = c * eig_l[None, :]

        U = v_arr[None, :] + (T_arr.T @ c @ phi_arr)
        U_tau = dT_arr.T @ c @ phi_arr
        U_v = 1.0 - (T_arr.T @ ce @ P_arr)
        g = tau_arr[:, None] + A_vol + (a @ P_arr)[None, :] - (I_arr.T @ ce @ P_arr)
        g_v = (a @ dP_arr)[None, :] - (I_arr.T @ ce @ dP_arr)

        if np.any(np.abs(U) >= 1.0 - 1e-11) or np.any(U_v <= 0.02) or np.any(g <= 0.02):
            return None

        R = tau_arr[:, None]**(1.0 / 3.0)
        r = g**(1.0 / 3.0)
        sin_Th = np.sqrt(1.0 - U**2)
        Th = np.arccos(-U)
        inv_Uv = 1.0 / U_v
        dv_dU = inv_Uv
        dv_dtau = -U_tau * inv_Uv
        dg_dtau = U_v + g_v * dv_dtau
        dg_dU = g_v * dv_dU

        F00 = (R / r)**2 * dg_dtau
        F01 = (sin_Th / (3.0 * R * r**2)) * dg_dU
        F10 = (3.0 * R**2 * r / sv_arr[None, :]) * dv_dtau
        F11 = (r * sin_Th / (R * sv_arr[None, :])) * dv_dU
        F22 = (r * sv_arr[None, :]) / (R * sin_Th)
        return R, Th, r, F00, F01, F10, F11, F22, U_v

    def energy_only_complex(dof):
        a = dof[:n_a]
        c = dof[n_a:].reshape(M_rad, L_ang)
        ce = c * eig_l[None, :]
        U = v_q[None, :] + (T_q.T @ c @ phi_q)
        U_tau = dT_q.T @ c @ phi_q
        U_v = 1.0 - (T_q.T @ ce @ P_q)
        g = tau_q[:, None] + A_vol + (a @ P_q)[None, :] - (I_q.T @ ce @ P_q)
        g_v = (a @ dP_q)[None, :] - (I_q.T @ ce @ dP_q)
        r = g**(1.0 / 3.0)
        sin_Th = np.sqrt(1.0 - U**2)
        cos_Th = -U
        inv_Uv = 1.0 / U_v
        dv_dU = inv_Uv
        dv_dtau = -U_tau * inv_Uv
        dg_dtau = U_v + g_v * dv_dtau
        dg_dU = g_v * dv_dU
        F00 = (R_q / r)**2 * dg_dtau
        F01 = (sin_Th / (3.0 * R_q * r**2)) * dg_dU
        F10 = (3.0 * R_q**2 * r / sv_q) * dv_dtau
        F11 = (r * sin_Th / (R_q * sv_q)) * dv_dU
        F22 = (r * sv_q) / (R_q * sin_Th)
        C00 = F00**2 + F10**2
        C01 = F00 * F01 + F10 * F11
        C11 = F01**2 + F11**2
        C22 = F22**2
        z0 = np.zeros_like(C00)
        Cm = np.stack([
            np.stack([C00, C01, z0], axis=-1),
            np.stack([C01, C11, z0], axis=-1),
            np.stack([z0,  z0,  C22], axis=-1),
        ], axis=-2)
        if cryst_Q_mode == "111_radial":
            Ct = np.einsum("ia,...ij,jb->...ab", Q_111, Cm, Q_111)
        elif cryst_Q_mode == "100_radial":
            Ct = Cm
        else:
            o1 = np.ones_like(cos_Th)
            Q_arr = np.stack([
                np.stack([sin_Th, z0, cos_Th], axis=-1),
                np.stack([cos_Th, z0, -sin_Th], axis=-1),
                np.stack([z0, o1, z0], axis=-1),
            ], axis=-2)
            Ct = np.einsum("...ia,...ij,...jb->...ab", Q_arr, Cm, Q_arr)
        W, _ = W_and_dW_fn(Ct)
        return np.sum(base_w * U_v * W)

    def energy_and_grad_raw(dof):
        a = dof[:n_a]
        c = dof[n_a:].reshape(M_rad, L_ang)
        ce = c * eig_l[None, :]

        U = v_q[None, :] + (T_q.T @ c @ phi_q)
        U_tau = dT_q.T @ c @ phi_q
        U_v = 1.0 - (T_q.T @ ce @ P_q)
        g = tau_q[:, None] + A_vol + (a @ P_q)[None, :] - (I_q.T @ ce @ P_q)
        g_v = (a @ dP_q)[None, :] - (I_q.T @ ce @ dP_q)

        if np.any(np.abs(U) >= 1.0 - 1e-11) or np.any(U_v <= 0.02) or np.any(g <= 0.02):
            return 1e8 * (1.0 + float(np.dot(dof, dof))), 2e8 * dof

        r = g**(1.0 / 3.0)
        sin_Th = np.sqrt(1.0 - U**2)
        cos_Th = -U

        inv_Uv = 1.0 / U_v
        dv_dU = inv_Uv
        dv_dtau = -U_tau * inv_Uv
        dg_dtau = U_v + g_v * dv_dtau
        dg_dU = g_v * dv_dU

        F00 = (R_q / r)**2 * dg_dtau
        F01 = (sin_Th / (3.0 * R_q * r**2)) * dg_dU
        F10 = (3.0 * R_q**2 * r / sv_q) * dv_dtau
        F11 = (r * sin_Th / (R_q * sv_q)) * dv_dU
        F22 = (r * sv_q) / (R_q * sin_Th)

        C00 = F00**2 + F10**2
        C01 = F00 * F01 + F10 * F11
        C11 = F01**2 + F11**2
        C22 = F22**2

        z0 = np.zeros_like(C00)
        Cm = np.stack([
            np.stack([C00, C01, z0], axis=-1),
            np.stack([C01, C11, z0], axis=-1),
            np.stack([z0,  z0,  C22], axis=-1),
        ], axis=-2)

        if cryst_Q_mode == "111_radial":
            Ct = np.einsum("ia,...ij,jb->...ab", Q_111, Cm, Q_111)
        elif cryst_Q_mode == "100_radial":
            Ct = Cm
        else:
            o1 = np.ones_like(cos_Th)
            Q_arr = np.stack([
                np.stack([sin_Th, z0, cos_Th], axis=-1),
                np.stack([cos_Th, z0, -sin_Th], axis=-1),
                np.stack([z0, o1, z0], axis=-1),
            ], axis=-2)
            Ct = np.einsum("...ia,...ij,...jb->...ab", Q_arr, Cm, Q_arr)

        W, dW_dCt = W_and_dW_fn(Ct)
        E = float(np.sum(base_w * U_v * W))

        w_eff = base_w * U_v
        dE_dCt = w_eff[..., None, None] * dW_dCt

        dE_dU_Q = np.zeros_like(U)
        if cryst_Q_mode == "111_radial":
            dE_dCm = np.einsum("ia,...ab,jb->...ij", Q_111, dE_dCt, Q_111)
        elif cryst_Q_mode == "100_radial":
            dE_dCm = dE_dCt
        else:
            dE_dCm = np.einsum("...ia,...ab,...jb->...ij", Q_arr, dE_dCt, Q_arr)
            dcos = -o1
            dsin = -U / sin_Th
            dQ_dU = np.stack([
                np.stack([dsin, z0, dcos], axis=-1),
                np.stack([dcos, z0, -dsin], axis=-1),
                np.stack([z0, z0, z0], axis=-1),
            ], axis=-2)
            CmQ = np.einsum("...ij,...jb->...ib", Cm, Q_arr)
            dE_dU_Q = 2.0 * np.einsum("...ab,...ia,...ib->...", dE_dCt, dQ_dU, CmQ)

        gC00 = dE_dCm[..., 0, 0]
        gC01 = dE_dCm[..., 0, 1] + dE_dCm[..., 1, 0]
        gC11 = dE_dCm[..., 1, 1]
        gC22 = dE_dCm[..., 2, 2]

        gF00 = 2.0 * F00 * gC00 + F01 * gC01
        gF01 = 2.0 * F01 * gC11 + F00 * gC01
        gF10 = 2.0 * F10 * gC00 + F11 * gC01
        gF11 = 2.0 * F11 * gC11 + F10 * gC01
        gF22 = 2.0 * F22 * gC22

        g_r = (
            (-2.0 * F00 / r) * gF00
            + (-2.0 * F01 / r) * gF01
            + (F10 / r) * gF10
            + (F11 / r) * gF11
            + (F22 / r) * gF22
        )
        g_sinTh = (F01 / sin_Th) * gF01 + (F11 / sin_Th) * gF11 + (-F22 / sin_Th) * gF22
        g_dgdtau = (R_q / r)**2 * gF00
        g_dgdU = (sin_Th / (3.0 * R_q * r**2)) * gF01
        g_dvdtau = (3.0 * R_q**2 * r / sv_q) * gF10
        g_dvdU = (r * sin_Th / (R_q * sv_q)) * gF11

        g_g = g_r / (3.0 * r**2)
        g_U = dE_dU_Q + g_sinTh * (-U / sin_Th)
        g_gv = g_dgdtau * dv_dtau + g_dgdU * dv_dU

        g_dvdtau_tot = g_dvdtau + g_dgdtau * g_v
        g_dvdU_tot = g_dvdU + g_dgdU * g_v

        g_Utau = g_dvdtau_tot * (-inv_Uv)
        g_Uv = (
            base_w * W
            + g_dgdtau
            + g_dvdtau_tot * (U_tau * inv_Uv**2)
            + g_dvdU_tot * (-inv_Uv**2)
        )

        grad_a = np.sum(g_g, axis=0) @ P_q.T + np.sum(g_gv, axis=0) @ dP_q.T
        grad_c = (
            (T_q @ g_U @ phi_q.T)
            + (dT_q @ g_Utau @ phi_q.T)
            + (-T_q @ g_Uv @ P_q.T) * eig_l[None, :]
            + (-I_q @ g_g @ P_q.T) * eig_l[None, :]
            + (-I_q @ g_gv @ dP_q.T) * eig_l[None, :]
        )
        return E, np.concatenate([grad_a, grad_c.ravel()])

    def energy_and_grad_scaled(z):
        E, g = energy_and_grad_raw(z * scales)
        return E, g * scales

    rng = np.random.default_rng(42)
    z_init = 0.015 * rng.standard_normal(n_dof)

    if check_grad:
        _, g_an = energy_and_grad_scaled(z_init)
        g_cs = np.zeros_like(z_init)
        h_cs = 1e-30
        for k in range(n_dof):
            zc = z_init.astype(np.complex128)
            zc[k] += 1j * h_cs
            g_cs[k] = np.imag(energy_only_complex(zc * scales)) / h_cs
        g_rel = float(np.max(np.abs(g_an - g_cs)) / max(1.0, np.max(np.abs(g_an))))
        assert g_rel < 1e-13, f"Analytical gradient mismatch vs complex-step: {g_rel}"

    # Preconditioned BFGS to genuine convergence (res.success == True) + Newton-Raphson polish:
    res = minimize(
        energy_and_grad_scaled,
        z_init,
        method="BFGS",
        jac=True,
        options={"gtol": 1e-6, "maxiter": 2000},
    )
    assert res.success, f"BFGS failed to converge: {res.message}"

    z_opt = res.x.copy()
    E_opt, g_opt = energy_and_grad_scaled(z_opt)
    min_eig_H = None
    for _ in range(5):
        H = np.zeros((n_dof, n_dof))
        eh = 1e-7
        for j in range(n_dof):
            zp = z_opt.copy()
            zp[j] += eh
            zm = z_opt.copy()
            zm[j] -= eh
            H[:, j] = (energy_and_grad_scaled(zp)[1] - energy_and_grad_scaled(zm)[1]) / (2.0 * eh)
        H = 0.5 * (H + H.T)
        min_eig_H = float(np.min(np.linalg.eigvalsh(H)))
        if np.linalg.norm(g_opt, ord=np.inf) < 1e-13:
            break
        z_opt = z_opt - np.linalg.solve(H, g_opt)
        E_opt, g_opt = energy_and_grad_scaled(z_opt)

    assert min_eig_H > 0.0, f"Hessian not positive-definite: min_eig={min_eig_H}"
    dof_opt = z_opt * scales
    grad_inf_sc = float(np.linalg.norm(g_opt, ord=np.inf))
    grad_inf_raw = float(np.linalg.norm(energy_and_grad_raw(dof_opt)[1], ord=np.inf))
    assert grad_inf_sc < 1e-12, f"Polished gradient too large: {grad_inf_sc}"

    # Evaluate on fine plotting grid (Nr=35, Nv=97) across Theta in [theta_cut, pi - theta_cut]:
    Nr_p, Nv_p = 35, 97
    R_p = np.linspace(Ra, Rb, Nr_p)
    tau_p = R_p**3
    xi_p = 2.0 * (tau_p - tau_a) / (tau_b - tau_a) - 1.0
    vth_p = np.linspace(np.deg2rad(theta_cut_deg), np.pi - np.deg2rad(theta_cut_deg), Nv_p)
    v_p = -np.cos(vth_p)
    vt_p = v_p / v0
    sin_vth_p = np.sin(vth_p)

    Tp, dTp, Ip = eval_cheb_and_int(xi_p)
    Pp, dPp, phip, _ = eval_leg_bases(vt_p)
    _, Th_sol, r_sol, F00, F01, F10, F11, F22, _ = eval_kinematics(
        dof_opt, tau_p, Tp, dTp, Ip, v_p, sin_vth_p, Pp, dPp, phip
    )
    J_check = (F00 * F11 - F01 * F10) * F22
    max_J_err = float(np.max(np.abs(J_check - 1.0)))
    assert max_J_err < 1e-14, f"Incompressibility drift {max_J_err}!"

    r_exact = (tau_p[:, None] + A_vol)**(1.0 / 3.0)
    nonsph_err = float(np.max(np.abs(r_sol - r_exact)))
    outer_err = float(np.max(np.abs(r_sol[-1] - r_exact[-1])))
    vth_grid = np.ones((Nr_p, 1)) * vth_p[None, :]
    return {
        "R": R_p,
        "Th": Th_sol,
        "r": r_sol,
        "vth": vth_grid,
        "F22": F22,
        "nonsph_err": nonsph_err,
        "outer_err": outer_err,
        "max_J_err": max_J_err,
        "E": E_opt,
        "bfgs_success": bool(res.success),
        "grad_inf_sc": grad_inf_sc,
        "grad_inf_raw": grad_inf_raw,
        "min_eig_H": min_eig_H,
    }


# ---------------------------------------------------------------------------
# 3. Multi-View 3D Solid Cutaway Renderers (Unified Poly3DCollection z-sort!)
# ---------------------------------------------------------------------------

def _add_surface_quads(verts_list, cols_list, edge_list, X, Y, Z, C_vals, cmap, norm,
                       rstep=1, cstep=1, light_dir=None, edgecolor="#1e293b"):
    Xs = X[::rstep, ::cstep]
    Ys = Y[::rstep, ::cstep]
    Zs = Z[::rstep, ::cstep]
    Cs = C_vals[::rstep, ::cstep]
    nr, nc = Xs.shape
    for i in range(nr - 1):
        for j in range(nc - 1):
            p0 = np.array([Xs[i, j], Ys[i, j], Zs[i, j]])
            p1 = np.array([Xs[i + 1, j], Ys[i + 1, j], Zs[i + 1, j]])
            p2 = np.array([Xs[i + 1, j + 1], Ys[i + 1, j + 1], Zs[i + 1, j + 1]])
            p3 = np.array([Xs[i, j + 1], Ys[i, j + 1], Zs[i, j + 1]])
            c_mid = 0.25 * (Cs[i, j] + Cs[i + 1, j] + Cs[i + 1, j + 1] + Cs[i, j + 1])
            rgba = np.array(cmap(norm(c_mid)), dtype=float)
            if light_dir is not None:
                nrm = np.cross(p1 - p0, p3 - p0)
                nm = np.linalg.norm(nrm)
                if nm > 1e-12:
                    nrm /= nm
                    shade = 0.72 + 0.28 * abs(float(np.dot(nrm, light_dir)))
                    rgba[:3] = np.clip(rgba[:3] * shade, 0.0, 1.0)
            verts_list.append([p0, p1, p2, p3])
            cols_list.append(tuple(rgba))
            edge_list.append(edgecolor)


def render_3d_cutaway_shell(ax, r_rt, vth_rt, color_field, cmap_name, vmin, vmax, title_str):
    """
    Unified Poly3DCollection 3D renderer (true per-quad depth sorting!) of a
    240-deg thick polar-capped hollow spherical shell cut wide open toward the
    camera (phi in [32 deg, 268 deg], viewed from azim = -30 deg, elev = 22 deg),
    unmistakably revealing the bright high-stretch inner cavity and thick cutaway walls.
    """
    Nr, Nth = r_rt.shape
    Nphi = 49
    phis = np.linspace(np.deg2rad(32.0), np.deg2rad(268.0), Nphi)
    norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap(cmap_name)
    ldir = np.array([0.55, -0.55, 0.63])
    ldir /= np.linalg.norm(ldir)

    verts, fcols, ecols = [], [], []

    # 1. Outer & inner spherical walls:
    for ir in (0, -1):
        rr = r_rt[ir][:, None] * np.ones((1, Nphi))
        vv = vth_rt[ir][:, None] * np.ones((1, Nphi))
        pp = np.ones((Nth, 1)) * phis[None, :]
        X = rr * np.sin(vv) * np.cos(pp)
        Y = rr * np.sin(vv) * np.sin(pp)
        Z = rr * np.cos(vv)
        C = color_field[ir][:, None] * np.ones((1, Nphi))
        _add_surface_quads(verts, fcols, ecols, X, Y, Z, C, cmap, norm,
                           rstep=3, cstep=2, light_dir=ldir, edgecolor=(0.18, 0.24, 0.32, 0.22))

    # 2. Top & bottom polar-cap conical annular rims:
    for it in (0, -1):
        rr = r_rt[:, it][:, None] * np.ones((1, Nphi))
        vv = vth_rt[:, it][:, None] * np.ones((1, Nphi))
        pp = np.ones((Nr, 1)) * phis[None, :]
        X = rr * np.sin(vv) * np.cos(pp)
        Y = rr * np.sin(vv) * np.sin(pp)
        Z = rr * np.cos(vv)
        C = color_field[:, it][:, None] * np.ones((1, Nphi))
        _add_surface_quads(verts, fcols, ecols, X, Y, Z, C, cmap, norm,
                           rstep=4, cstep=2, light_dir=None, edgecolor=(0.12, 0.16, 0.24, 0.25))

    # 3. Two front-facing meridian cutaway cross-section walls:
    for phi_cut in (phis[0], phis[-1]):
        X_c = r_rt * np.sin(vth_rt) * np.cos(phi_cut)
        Y_c = r_rt * np.sin(vth_rt) * np.sin(phi_cut)
        Z_c = r_rt * np.cos(vth_rt)
        _add_surface_quads(verts, fcols, ecols, X_c, Y_c, Z_c, color_field, cmap, norm,
                           rstep=4, cstep=3, light_dir=None, edgecolor=(0.06, 0.09, 0.16, 0.38))

    poly = Poly3DCollection(verts, facecolors=fcols, edgecolors=ecols, linewidths=0.22)
    ax.add_collection3d(poly)

    # Crisp dark outline edges along the cutaway cross-sections for textbook clarity:
    for phi_cut in (phis[0], phis[-1]):
        cp, sp_v = np.cos(phi_cut), np.sin(phi_cut)
        for ir in (0, -1):
            ax.plot(r_rt[ir] * np.sin(vth_rt[ir]) * cp, r_rt[ir] * np.sin(vth_rt[ir]) * sp_v,
                    r_rt[ir] * np.cos(vth_rt[ir]), color="#0f172a", lw=1.15, zorder=20)
        for it in (0, -1):
            ax.plot(r_rt[:, it] * np.sin(vth_rt[:, it]) * cp, r_rt[:, it] * np.sin(vth_rt[:, it]) * sp_v,
                    r_rt[:, it] * np.cos(vth_rt[:, it]), color="#0f172a", lw=1.15, zorder=20)

    lim = 2.02
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=22, azim=-30)
    ax.set_xticks([-1.5, 0.0, 1.5])
    ax.set_yticks([-1.5, 0.0, 1.5])
    ax.set_zticks([-1.5, 0.0, 1.5])
    ax.tick_params(labelsize=8.2, pad=-1)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels() + ax.get_zticklabels():
        lbl.set_fontname("Times New Roman")
    ax.set_xlabel(r"$x_1/R_a$", fontsize=9.2, labelpad=-4)
    ax.set_ylabel(r"$x_2/R_a$", fontsize=9.2, labelpad=-4)
    ax.set_zlabel(r"$x_3/R_a$", fontsize=9.2, labelpad=-5)
    ax.set_title(title_str, fontsize=9.6, pad=2)


def render_3d_bouligand_bent_block(ax, title_str, is_english=True):
    """
    Renders the deformed 3D Bouligand cubic block under analytical Family 1 bending
    and shearing via unified Poly3DCollection z-sorting, with 7 cleanly spaced,
    unobstructed thickness-graded crystal director rods rotating through 180 deg
    across the visible top cross-section face.
    """
    A, B = 1.0, 1.35
    C, D, E = 0.95, 0.22, 0.18
    F = (1.0 / A + D * E) / C
    Xv = np.linspace(0.0, 0.65, 13)
    Yv = np.linspace(-0.95, 0.95, 29)
    Zv = np.linspace(-0.75, 0.75, 19)

    def map_f1(X, Y, Z):
        Xb, Yb, Zb = np.broadcast_arrays(X, Y, Z)
        r = np.sqrt(2.0 * A * Xb + B)
        th = C * Yb + D * Zb
        z = E * Yb + F * Zb
        return r * np.cos(th), r * np.sin(th), z, r

    cmap = plt.get_cmap("YlOrRd")
    norm = mpl.colors.Normalize(vmin=1.12, vmax=1.68)
    ldir = np.array([0.5, -0.5, 0.7])
    ldir /= np.linalg.norm(ldir)
    verts, fcols, ecols = [], [], []

    YY, ZZ = np.meshgrid(Yv, Zv, indexing="ij")
    for X0 in (0.0, 0.65):
        x, y, z, r = map_f1(X0, YY, ZZ)
        _add_surface_quads(verts, fcols, ecols, x, y, z, r, cmap, norm,
                           rstep=2, cstep=2, light_dir=ldir, edgecolor=(0.25, 0.30, 0.38, 0.28))

    XX, YY2 = np.meshgrid(Xv, Yv, indexing="ij")
    for Z0 in (-0.75, 0.75):
        x, y, z, r = map_f1(XX, YY2, Z0)
        _add_surface_quads(verts, fcols, ecols, x, y, z, r, cmap, norm,
                           rstep=2, cstep=2, light_dir=None, edgecolor=(0.18, 0.24, 0.32, 0.32))

    XX3, ZZ3 = np.meshgrid(Xv, Zv, indexing="ij")
    for Y0 in (-0.95, 0.95):
        x, y, z, r = map_f1(XX3, Y0, ZZ3)
        _add_surface_quads(verts, fcols, ecols, x, y, z, r, cmap, norm,
                           rstep=2, cstep=2, light_dir=None, edgecolor=(0.12, 0.16, 0.24, 0.35))

    poly = Poly3DCollection(verts, facecolors=fcols, edgecolors=ecols, linewidths=0.22)
    ax.add_collection3d(poly)

    # 7 cleanly spaced, unobstructed crystal director bars lifted slightly above the top face (Z = 0.75)
    # progressing diagonally across Y in [-0.66, +0.66] as thickness X goes from 0.08 -> 0.58 (psi: 0 -> pi):
    n_dir = 7
    dir_cmap = plt.get_cmap("winter")
    for xf, yf in zip(np.linspace(0.08, 0.58, n_dir), np.linspace(-0.66, 0.66, n_dir)):
        frac = (xf - 0.08) / 0.50
        psi = np.pi * frac
        x0, y0, z0, _ = map_f1(xf, yf, 0.75)
        z0 = z0 + 0.05  # float cleanly just above top face so zero clipping!
        th0 = C * yf + D * 0.75
        e_th = np.array([-np.sin(th0), np.cos(th0), 0.0])
        e_z = np.array([0.0, 0.0, 1.0])
        # Tangent-plane director (in e_th - e_z plane, clearly displaying 0 -> pi helicoidal rotation):
        vd = 0.17 * (np.cos(psi) * e_th + np.sin(psi) * e_z)
        col = dir_cmap(0.08 + 0.84 * frac)
        ax.plot([x0 - vd[0], x0 + vd[0]], [y0 - vd[1], y0 + vd[1]], [z0 - vd[2], z0 + vd[2]],
                color="white", lw=4.2, zorder=19)
        ax.plot([x0 - vd[0], x0 + vd[0]], [y0 - vd[1], y0 + vd[1]], [z0 - vd[2], z0 + vd[2]],
                color=col, lw=2.3, zorder=20)
        ax.scatter([x0], [y0], [z0], color="#0f172a", edgecolor="white", linewidth=0.5, s=22, zorder=21)

    ax.set_xlim(-1.38, 1.56)
    ax.set_ylim(-1.46, 1.46)
    ax.set_zlim(-1.02, 1.18)
    ax.set_box_aspect((1.08, 1.08, 0.88))
    ax.view_init(elev=30, azim=-34)
    ax.text2D(
        0.50, 0.89,
        (r"Lattice director ($\Delta\psi = \pi$)" if is_english else r"顶面晶轴取向（$\Delta\psi = \pi$）"),
        transform=ax.transAxes, ha="center", va="center", fontsize=8.3, color="#0f766e",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#cbd5e1", alpha=0.93),
    )
    ax.set_xticks([-1.0, 0.0, 1.0])
    ax.set_yticks([-1.0, 0.0, 1.0])
    ax.set_zticks([-1.0, 0.0, 1.0])
    ax.tick_params(labelsize=8.2, pad=-1)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels() + ax.get_zticklabels():
        lbl.set_fontname("Times New Roman")
    ax.set_xlabel(r"$x_1/H$", fontsize=9.2, labelpad=-4)
    ax.set_ylabel(r"$x_2/H$", fontsize=9.2, labelpad=-4)
    ax.set_zlabel(r"$x_3/H$", fontsize=9.2, labelpad=-5)
    ax.set_title(title_str, fontsize=9.6, pad=2)


def run_bvp_and_generate_figures(results_dir, manuscript_fig_dir):
    print("=" * 84, flush=True)
    print("EXACT-GRADIENT TYPE-2 SYMPLECTIC INCOMPRESSIBLE (det F == 1) SHELL BVP BENCHMARKS", flush=True)
    print("Domain: Polar-Capped Thick Spherical Zone Theta in [20 deg, 160 deg], Ra=1, Rb=1.65", flush=True)
    print("=" * 84, flush=True)

    # 1. Spectral Convergence Verification across M = L in {4, 6, 8, 10} for the two non-universal cases:
    print("\n--- Spectral-Order Convergence Audit (M = L = 4, 6, 8, 10) ---", flush=True)
    for label, fn, mode in [
        ("Pyrite T_h M3 <100>-radial", W_dW_pyrite_Th_M3, "100_radial"),
        ("Monolithic Z-Axis TI Shell", W_dW_trans_iso_Z, "monocrystal_Z"),
    ]:
        for ML in (4, 6, 8, 10):
            s = solve_inflated_shell_bvp_exact_incomp(fn, mode, M_rad=ML, L_ang=ML, check_grad=(ML == 8))
            print(
                f"  {label:28s} M=L={ML:2d} ({ML + ML*ML:3d} DOF) | "
                f"BFGS_ok={s['bfgs_success']} |g|_inf={s['grad_inf_sc']:.1e} (raw {s['grad_inf_raw']:.1e}) | "
                f"E={s['E']:.9f} | max|r-r_sph|={s['nonsph_err']:.6f} | minEig(H)={s['min_eig_H']:.2e}",
                flush=True,
            )

    # 2. Production M = L = 8 (72 DOF) Runs Across All Five Constitutive/Orientation Cases:
    print("\n--- Production M = L = 8 (72 DOF) Runs Across All 5 Cases ---", flush=True)
    s_M1 = solve_inflated_shell_bvp_exact_incomp(W_dW_cubic_M1, "111_radial", M_rad=8, L_ang=8, check_grad=True)
    s_M2 = solve_inflated_shell_bvp_exact_incomp(W_dW_cubic_M2, "111_radial", M_rad=8, L_ang=8, check_grad=True)
    s_M3 = solve_inflated_shell_bvp_exact_incomp(W_dW_pyrite_Th_M3, "111_radial", M_rad=8, L_ang=8, check_grad=True)
    s_Th100 = solve_inflated_shell_bvp_exact_incomp(W_dW_pyrite_Th_M3, "100_radial", M_rad=8, L_ang=8, check_grad=True)
    s_TI = solve_inflated_shell_bvp_exact_incomp(W_dW_trans_iso_Z, "monocrystal_Z", M_rad=8, L_ang=8, check_grad=True)

    for tag, name, sol in [
        ("UNIVERSAL    ", "<111>-radial Cubic Model M1 (J2)      ", s_M1),
        ("UNIVERSAL    ", "<111>-radial Cubic Model M2 (J3+J4)   ", s_M2),
        ("UNIVERSAL    ", "<111>-radial Pyrite T_h Model M3 (K1) ", s_M3),
        ("NON-UNIVERSAL", "<100>-radial Pyrite T_h Model M3 (K1) ", s_Th100),
        ("NON-UNIVERSAL", "Monolithic Z-Axis TI Single-Crystal   ", s_TI),
    ]:
        print(
            f"  [{tag}] {name}: max|r-r_sph| = {sol['nonsph_err']:.6e} (outer {sol['outer_err']:.6e}) | "
            f"max|det F-1| = {sol['max_J_err']:.2e} | BFGS={sol['bfgs_success']} | "
            f"|g|_inf={sol['grad_inf_sc']:.1e} | minEig(H)={sol['min_eig_H']:.2e}",
            flush=True,
        )

    assert s_M1["nonsph_err"] < 1e-13 and s_M2["nonsph_err"] < 1e-13 and s_M3["nonsph_err"] < 1e-13
    assert s_Th100["nonsph_err"] > 0.04 and s_TI["nonsph_err"] > 0.14

    def build_figure(is_english, out_path):
        if is_english:
            mpl.rcParams["font.family"] = "serif"
            mpl.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
        else:
            mpl.rcParams["font.family"] = "sans-serif"
            mpl.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        mpl.rcParams["mathtext.fontset"] = "stix"

        fig = plt.figure(figsize=(6.3, 6.25), dpi=300)
        gs = fig.add_gridspec(
            2, 2, height_ratios=[1.05, 0.96], wspace=0.25, hspace=0.44,
            left=0.095, right=0.935, bottom=0.088, top=0.945,
        )

        ax_3d_u = fig.add_subplot(gs[0, 0], projection="3d")
        ax_3d_n = fig.add_subplot(gs[0, 1], projection="3d")
        ax_merid = fig.add_subplot(gs[1, 0])
        ax_3d_b = fig.add_subplot(gs[1, 1], projection="3d")

        if is_english:
            t1 = r"(a) $\langle 111\rangle$ Pyrite $T_h$ (Sphere)"
            t2 = r"(b) Monolithic $Z$-TI (Warped)"
            t3 = r"(c) Outer Wall $r(R_b,\vartheta)/R_a$ ($M=L=8$)"
            t4 = r"(d) Bouligand Block (Family 1)"
            l1 = r"$\langle 111\rangle$ $O_h$ M1 ($J_2$, univ.)"
            l2 = r"$\langle 111\rangle$ $O_h$ M2 ($J_{3,4}$, univ.)"
            l3 = r"$\langle 111\rangle$ $T_h$ M3 ($K_1$, univ.)"
            l4 = r"$\langle 100\rangle$ $T_h$ M3 (broken)"
            l5 = r"Monolithic $Z$-TI (broken)"
            xl_m = r"Polar Angle $\vartheta\ /\ (^\circ)$"
            yl_m = r"Outer Radius $r(R_b,\vartheta)/R_a$"
            cb_lbl = r"Stretch $\lambda_\phi$"
        else:
            t1 = r"(a) $\langle 111\rangle$ 黄铁矿 $T_h$（精确球面）"
            t2 = r"(b) 单晶 $Z$ 轴横观同性（两极畸变）"
            t3 = r"(c) 外壁半径 $r(R_b,\vartheta)/R_a$（$M=L=8$）"
            t4 = r"(d) Bouligand 弯曲块体（Family 1）"
            l1 = r"$\langle 111\rangle$ $O_h$ M1（$J_2$，普适）"
            l2 = r"$\langle 111\rangle$ $O_h$ M2（$J_{3,4}$，普适）"
            l3 = r"$\langle 111\rangle$ $T_h$ M3（$K_1$，普适）"
            l4 = r"$\langle 100\rangle$ $T_h$ M3（$K_1$ 破缺）"
            l5 = r"单晶 $Z$ 轴横观同性（畸变）"
            xl_m = r"变形极角 $\vartheta\ /\ (^\circ)$"
            yl_m = r"外壁半径 $r(R_b,\vartheta)/R_a$"
            cb_lbl = r"纬向伸长 $\lambda_\phi$"

        vmin_c, vmax_c = 1.06, 1.44
        render_3d_cutaway_shell(ax_3d_u, s_M3["r"], s_M3["vth"], s_M3["F22"], "viridis", vmin_c, vmax_c, t1)
        render_3d_cutaway_shell(ax_3d_n, s_TI["r"], s_TI["vth"], s_TI["F22"], "viridis", vmin_c, vmax_c, t2)

        sm = mpl.cm.ScalarMappable(cmap="viridis", norm=mpl.colors.Normalize(vmin=vmin_c, vmax=vmax_c))
        sm.set_array([])
        cax = fig.add_axes([0.24, 0.522, 0.54, 0.015])
        cbar = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[1.1, 1.2, 1.3, 1.4])
        cbar.set_label(cb_lbl, fontsize=9.2, labelpad=2)
        cbar.ax.tick_params(direction="in", labelsize=8.5, length=2.6)
        for l in cbar.ax.get_xticklabels():
            l.set_fontname("Times New Roman")

        vth_deg = np.rad2deg(s_M1["vth"][0])
        ax_merid.plot(vth_deg, s_M1["r"][-1], color="#16a34a", lw=2.1, ls="-", label=l1)
        ax_merid.plot(vth_deg, s_M2["r"][-1], color="#1d4ed8", lw=1.75, ls="--", label=l2)
        ax_merid.plot(vth_deg[::5], s_M3["r"][-1, ::5], color="#dc2626", marker="o", ms=3.5, ls="none", label=l3)
        ax_merid.plot(vth_deg, s_Th100["r"][-1], color="#9333ea", lw=1.75, ls=":", label=l4)
        ax_merid.plot(vth_deg, s_TI["r"][-1], color="#d97706", lw=1.85, ls="-.", label=l5)

        ax_merid.set_xlim(18, 162)
        ax_merid.set_xticks([20, 55, 90, 125, 160])
        ax_merid.set_ylim(1.74, 2.20)
        ax_merid.set_xlabel(xl_m, fontsize=9.6)
        ax_merid.set_ylabel(yl_m, fontsize=9.6)
        ax_merid.set_title(t3, fontsize=9.6, pad=5)
        ax_merid.legend(loc="upper center", fontsize=8.0, ncol=1, frameon=True, facecolor="white",
                        framealpha=0.94, edgecolor="#cbd5e1", borderpad=0.24, labelspacing=0.18, handlelength=1.6)
        for s in ["top", "bottom", "left", "right"]:
            ax_merid.spines[s].set_visible(True)
            ax_merid.spines[s].set_linewidth(1.05)
        ax_merid.tick_params(axis="both", which="both", direction="in", top=False, right=False, labelsize=8.6, length=3.2)
        for lbl in ax_merid.get_xticklabels() + ax_merid.get_yticklabels():
            lbl.set_fontname("Times New Roman")

        render_3d_bouligand_bent_block(ax_3d_b, t4, is_english=is_english)

        fig.savefig(out_path, dpi=300)
        plt.close(fig)
        print("  Saved:", out_path, flush=True)

    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(manuscript_fig_dir, exist_ok=True)
    build_figure(False, os.path.join(results_dir, "fig7_3d_solid_bvp_benchmarks.png"))
    build_figure(True, os.path.join(manuscript_fig_dir, "fig5_3d_solid_bvp_benchmarks_en.png"))


if __name__ == "__main__":
    base = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    run_bvp_and_generate_figures(
        os.path.join(base, "results"),
        os.path.join(base, "manuscript", "figures"),
    )
