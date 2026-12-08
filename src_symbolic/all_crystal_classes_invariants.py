"""
all_crystal_classes_invariants.py
=================================
Exact symbolic group-closure construction of ALL 32 Crystallographic Point Groups
in O(3), proving their exact coalescence on Sym_3(R) into the 11 Crystallographic
Laue Classes, computing all 11 exact Molien-Hilbert series (compared against
Transversely Isotropic D_{infty h} and Isotropic O(3)), and constructing exact
invariant generators & C_2 / C_{>=3} symmetry-axis catalogs for every class.

Part of D:\\python_files\\elasticity_open_problems\\src_symbolic
"""

import sympy as sp
from cubic_invariants_and_stress import (
    generate_cubic_and_orthotropic_groups,
    sym3_induced_matrix,
    molien_series,
)


def close_matrix_group(generators, max_size=64):
    """Generate finite matrix group in O(3) from generator matrices by exact BFS closure."""
    I3 = sp.eye(3)
    canon = lambda M: tuple(sp.simplify(e) for e in M)
    seen = {canon(I3): I3}
    queue = [I3]
    clean_gens = [M.applyfunc(sp.simplify) for M in generators]

    while queue:
        cur = queue.pop(0)
        for g in clean_gens:
            for prod_M in (cur * g, g * cur):
                prod_s = prod_M.applyfunc(sp.simplify)
                key = canon(prod_s)
                if key not in seen:
                    seen[key] = prod_s
                    queue.append(prod_s)
                    assert len(seen) <= max_size, f"Group exceeded max_size={max_size}!"
    return list(seen.values())


def generate_all_32_point_groups():
    """
    Construct all 32 crystallographic point groups in standard orthonormal frames:
      Triclinic (2), Monoclinic (3), Orthorhombic (3), Tetragonal (7),
      Trigonal (5), Hexagonal (7), Cubic (5).
    Returns ordered list of (system, group_name, expected_order, laue_class, matrices).
    """
    I3 = sp.eye(3)
    mI = -I3
    Rz_pi = sp.diag(-1, -1, 1)
    Rx_pi = sp.diag(1, -1, -1)
    Mx = sp.diag(-1, 1, 1)      # = -Rx_pi
    Mz = sp.diag(1, 1, -1)      # = -Rz_pi

    Rz_pi2 = sp.Matrix([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    S4_gen = -Rz_pi2

    s3 = sp.sqrt(3)
    R3 = sp.Matrix([[-sp.Rational(1, 2), -s3 / 2, 0],
                    [s3 / 2, -sp.Rational(1, 2), 0],
                    [0, 0, 1]])
    R6 = sp.Matrix([[sp.Rational(1, 2), -s3 / 2, 0],
                    [s3 / 2, sp.Rational(1, 2), 0],
                    [0, 0, 1]])

    cub = generate_cubic_and_orthotropic_groups()

    specs = [
        # 1. Triclinic (2 -> L1: C_i)
        ("Triclinic",    "C_1",  1,  "L1_Ci",   close_matrix_group([I3])),
        ("Triclinic",    "C_i",  2,  "L1_Ci",   close_matrix_group([mI])),
        # 2. Monoclinic (3 -> L2: C_2h)
        ("Monoclinic",   "C_2",  2,  "L2_C2h",  close_matrix_group([Rz_pi])),
        ("Monoclinic",   "C_s",  2,  "L2_C2h",  close_matrix_group([Mz])),
        ("Monoclinic",   "C_2h", 4,  "L2_C2h",  close_matrix_group([Rz_pi, mI])),
        # 3. Orthorhombic (3 -> L3: D_2h)
        ("Orthorhombic", "D_2",  4,  "L3_D2h",  close_matrix_group([Rz_pi, Rx_pi])),
        ("Orthorhombic", "C_2v", 4,  "L3_D2h",  close_matrix_group([Rz_pi, Mx])),
        ("Orthorhombic", "D_2h", 8,  "L3_D2h",  close_matrix_group([Rz_pi, Rx_pi, mI])),
        # 4. Tetragonal (7 -> T_I: C_4h, T_II: D_4h)
        ("Tetragonal",   "C_4",  4,  "L4_C4h",  close_matrix_group([Rz_pi2])),
        ("Tetragonal",   "S_4",  4,  "L4_C4h",  close_matrix_group([S4_gen])),
        ("Tetragonal",   "C_4h", 8,  "L4_C4h",  close_matrix_group([Rz_pi2, mI])),
        ("Tetragonal",   "D_4",  8,  "L5_D4h",  close_matrix_group([Rz_pi2, Rx_pi])),
        ("Tetragonal",   "C_4v", 8,  "L5_D4h",  close_matrix_group([Rz_pi2, Mx])),
        ("Tetragonal",   "D_2d", 8,  "L5_D4h",  close_matrix_group([S4_gen, Rx_pi])),
        ("Tetragonal",   "D_4h", 16, "L5_D4h",  close_matrix_group([Rz_pi2, Rx_pi, mI])),
        # 5. Trigonal (5 -> R_I: C_3i, R_II: D_3d)
        ("Trigonal",     "C_3",  3,  "L6_C3i",  close_matrix_group([R3])),
        ("Trigonal",     "C_3i", 6,  "L6_C3i",  close_matrix_group([R3, mI])),
        ("Trigonal",     "D_3",  6,  "L7_D3d",  close_matrix_group([R3, Rx_pi])),
        ("Trigonal",     "C_3v", 6,  "L7_D3d",  close_matrix_group([R3, Mx])),
        ("Trigonal",     "D_3d", 12, "L7_D3d",  close_matrix_group([R3, Rx_pi, mI])),
        # 6. Hexagonal (7 -> H_I: C_6h, H_II: D_6h)
        ("Hexagonal",    "C_6",  6,  "L8_C6h",  close_matrix_group([R6])),
        ("Hexagonal",    "C_3h", 6,  "L8_C6h",  close_matrix_group([R3, Mz])),
        ("Hexagonal",    "C_6h", 12, "L8_C6h",  close_matrix_group([R6, mI])),
        ("Hexagonal",    "D_6",  12, "L9_D6h",  close_matrix_group([R6, Rx_pi])),
        ("Hexagonal",    "C_6v", 12, "L9_D6h",  close_matrix_group([R6, Mx])),
        ("Hexagonal",    "D_3h", 12, "L9_D6h",  close_matrix_group([R3, Rx_pi, Mz])),
        ("Hexagonal",    "D_6h", 24, "L9_D6h",  close_matrix_group([R6, Rx_pi, mI])),
        # 7. Cubic (5 -> C_I: T_h, C_II: O_h)
        ("Cubic",        "T",    12, "L10_Th",  cub["T"]),
        ("Cubic",        "T_h",  24, "L10_Th",  cub["T_h"]),
        ("Cubic",        "T_d",  24, "L11_Oh",  cub["T_d"]),
        ("Cubic",        "O",    24, "L11_Oh",  cub["O"]),
        ("Cubic",        "O_h",  48, "L11_Oh",  cub["O_h"]),
    ]
    assert len(specs) == 32
    return specs


def unique_sym3_mats(mats_3x3):
    seen = {}
    for H in mats_3x3:
        M6 = sym3_induced_matrix(H).applyfunc(sp.simplify)
        key = tuple(M6)
        if key not in seen:
            seen[key] = M6
    return seen


def count_rotation_axes_in_laue_group(laue_mats_3x3):
    """
    Given the centrosymmetric Laue group G_Laue in O(3) (order 2*|G_SO3|),
    classify all proper rotations R != I in G_Laue cap SO(3) by rotation order n
    (where R^n = I, minimal n >= 2) and count distinct undirected axes in RP^2!
    """
    I3 = sp.eye(3)
    axes_by_max_n = {}

    def canon_axis(v):
        # Normalize first non-zero component to be positive, unit length
        v_s = [sp.simplify(c) for c in v]
        for c in v_s:
            if c != 0:
                if sp.N(c) < 0:
                    v_s = [-x for x in v_s]
                break
        norm = sp.sqrt(sum(x**2 for x in v_s))
        return tuple(sp.simplify(x / norm) for x in v_s)

    for M in laue_mats_3x3:
        if sp.simplify(M.det() - 1) != 0:
            continue
        if M == I3:
            continue
        # Find minimal order n in {2, 3, 4, 6}:
        order_n = None
        P = I3
        for n in range(1, 7):
            P = (P * M).applyfunc(sp.simplify)
            if P == I3:
                order_n = n
                break
        assert order_n in (2, 3, 4, 6), f"Unexpected crystallographic order: {order_n}"
        # Nullspace of (M - I3) gives rotation axis!
        ns = (M - I3).nullspace()
        assert len(ns) == 1
        ax_key = canon_axis(ns[0])
        axes_by_max_n[ax_key] = max(axes_by_max_n.get(ax_key, 1), order_n)

    # Note: Every axis of max order 4 or 6 ALSO contains R^{n/2} of order 2!
    c2_axes = [ax for ax, nmax in axes_by_max_n.items() if nmax in (2, 4, 6)]
    c_ge3_axes = [ax for ax, nmax in axes_by_max_n.items() if nmax in (3, 4, 6)]
    return axes_by_max_n, c2_axes, c_ge3_axes


# ---------------------------------------------------------------------------
# Explicit Nonlinear Splitting Invariants for Tetragonal, Trigonal, Hexagonal
# ---------------------------------------------------------------------------

def specific_class_invariants(C_tilde):
    """
    Return key harmonic polynomial invariants used for exact universality &
    non-universality proofs across Tetragonal, Trigonal, Hexagonal, and Triclinic.
      eta1 = C13 + i*C23  (spin m=1 around e3)
      eta2 = (C11 - C22) + 2*i*C12  (spin m=2 around e3)
    """
    c11, c22, c33 = C_tilde[0, 0], C_tilde[1, 1], C_tilde[2, 2]
    c23, c31, c12 = C_tilde[1, 2], C_tilde[0, 2], C_tilde[0, 1]

    d12 = c11 - c22
    # Tetragonal:
    # D_4h (even): Re(eta2^2) = (c11-c22)^2 - 4*c12^2 (deg 2), c31^2 + c23^2 (deg 2),
    #              Re(eta1^2 * conj(eta2)) = (c31^2 - c23^2)*(c11 - c22) + 4*c31*c23*c12 (deg 3)
    I_D4h_deg2 = d12**2 - 4 * c12**2
    I_D4h_deg3 = (c31**2 - c23**2) * d12 + 4 * c31 * c23 * c12
    # C_4h splitting (odd under x1 -> -x1, invariant under 90-deg Rz(pi/2)):
    #   Im(eta2^2)/4 = (c11 - c22)*c12 (deg 2),
    #   Im(eta1^2 * conj(eta2)) = 2*c31*c23*(c11 - c22) - 2*c12*(c31^2 - c23^2) (deg 3)
    I_C4h_split2 = d12 * c12
    I_C4h_split3 = c31 * c23 * d12 - c12 * (c31**2 - c23**2)

    # Trigonal (with Rx(pi) = diag(1,-1,-1), Mx = diag(-1,1,1) in D_3d):
    # Under Mx (1 -> -1, 2 -> 2, 3 -> 3): c31 -> -c31, c23 -> +c23, c12 -> -c12, d12 -> +d12!
    # Check eta1 * eta2 = (c31 + i*c23)*(d12 + 2*i*c12)
    #                   = [c31*d12 - 2*c23*c12] + i * [c23*d12 + 2*c31*c12]!
    # Under Mx: Re(eta1*eta2) -> -Re(eta1*eta2) (skew!), Im(eta1*eta2) -> +Im(eta1*eta2) (D_3d-INVARIANT!)!
    # Also check eta2^3: Re(eta2^3) = d12^3 - 12*d12*c12^2 (Mx-invariant -> D_3d & D_6h invariant!),
    #                    Im(eta2^3) = 6*d12^2*c12 - 8*c12^3 (Mx-skew -> C_3i & C_6h splitting!)!
    # Also check eta1^3 = (c31^3 - 3*c31*c23^2) + i*(3*c31^2*c23 - c23^3):
    #   Under Mx: Im(eta1^3) = 3*c31^2*c23 - c23^3 is Mx-invariant, wait: under -I it's invariant,
    #   what about Rx(pi) (2->-2, 3->-3)? c23 -> +c23, c31 -> -c31 => Im(eta1^3) -> +Im(eta1^3) (D_3d-invariant!),
    #   whereas Re(eta1^3) = c31^3 - 3*c31*c23^2 -> -Re(eta1^3) (C_3i splitting!)!
    I_D3d_deg2 = c23 * d12 + 2 * c31 * c12
    I_C3i_split2 = c31 * d12 - 2 * c23 * c12
    I_D3d_deg3_eta1 = 3 * c31**2 * c23 - c23**3
    I_C3i_split3_eta1 = c31**3 - 3 * c31 * c23**2

    # Hexagonal (breaks Transverse Isotropy starting at degree 3!):
    # D_6h (Mx-even AND Mz-even): Re(eta2^3) = d12^3 - 12*d12*c12^2 (deg 3!),
    #   and deg 4 out-of-plane coupling Re(eta1^2 * eta2^2):
    #   eta1^2 = (c31^2 - c23^2) + 2*i*c31*c23; eta2^2 = (d12^2 - 4*c12^2) + 4*i*d12*c12
    #   Re(eta1^2 * eta2^2) = (c31^2 - c23^2)*(d12^2 - 4*c12^2) - 8*c31*c23*d12*c12 (deg 4, D_6h-invariant!)
    #   Im(eta1^2 * eta2^2) = 2*c31*c23*(d12^2 - 4*c12^2) + 4*(c31^2 - c23^2)*d12*c12 (deg 4, C_6h-splitting!)
    I_D6h_deg3 = d12**3 - 12 * d12 * c12**2
    I_C6h_split3 = 6 * d12**2 * c12 - 8 * c12**3
    I_D6h_deg4 = (c31**2 - c23**2) * (d12**2 - 4 * c12**2) - 8 * c31 * c23 * d12 * c12
    I_C6h_split4 = 2 * c31 * c23 * (d12**2 - 4 * c12**2) + 4 * (c31**2 - c23**2) * d12 * c12

    return {
        "I_D4h_deg2": I_D4h_deg2,
        "I_D4h_deg3": I_D4h_deg3,
        "I_C4h_split2": I_C4h_split2,
        "I_C4h_split3": I_C4h_split3,
        "I_D3d_deg2": I_D3d_deg2,
        "I_C3i_split2": I_C3i_split2,
        "I_D3d_deg3_eta1": I_D3d_deg3_eta1,
        "I_C3i_split3_eta1": I_C3i_split3_eta1,
        "I_D6h_deg3": I_D6h_deg3,
        "I_C6h_split3": I_C6h_split3,
        "I_D6h_deg4": I_D6h_deg4,
        "I_C6h_split4": I_C6h_split4,
    }


def run_all_32_groups_verification():
    print("=" * 78, flush=True)
    print("GRAND TAXONOMY: All 32 Crystallographic Point Groups -> 11 Laue Classes on Sym_3", flush=True)
    print("=" * 78, flush=True)

    specs = generate_all_32_point_groups()
    laue_sym3_sets = {}
    laue_rep_3x3 = {}

    for sys_name, grp_name, exp_ord, laue_id, mats in specs:
        assert len(mats) == exp_ord, f"{grp_name}: got order {len(mats)}, expected {exp_ord}"
        sym3_map = unique_sym3_mats(mats)
        sym3_keys = frozenset(sym3_map.keys())
        if laue_id not in laue_sym3_sets:
            laue_sym3_sets[laue_id] = (sym3_keys, list(sym3_map.values()), sys_name, [grp_name])
        else:
            prev_keys, _, _, grp_list = laue_sym3_sets[laue_id]
            assert sym3_keys == prev_keys, f"Laue mismatch for {grp_name} in {laue_id}!"
            grp_list.append(grp_name)
        # Store centrosymmetric Laue closure 3x3 group (last group in each Laue block is the Laue group itself!)
        laue_rep_3x3[laue_id] = mats

    assert len(laue_sym3_sets) == 11
    # Verify all 11 Laue induced matrix sets are pairwise distinct!
    all_key_sets = [v[0] for v in laue_sym3_sets.values()]
    assert len(set(all_key_sets)) == 11, "The 11 Laue classes on Sym_3 must be pairwise distinct!"
    print(f"  [PROVED] All 32 point groups verified; exact 32 -> 11 Laue coalescence confirmed!\n", flush=True)

    print(f"  {'Laue Class':10s} | {'Crystal Sys':12s} | {'Point Groups':22s} | {'|rho|':5s} | {'#C2':3s} | {'#C>=3':5s} | Molien Dims d=0..6", flush=True)
    print("  " + "-" * 96, flush=True)

    molien_table = {}
    for laue_id, (_, sym3_list, sys_name, grp_list) in laue_sym3_sets.items():
        _, coeffs = molien_series(sym3_list, max_deg=6)
        molien_table[laue_id] = coeffs
        _, c2_ax, c3_ax = count_rotation_axes_in_laue_group(laue_rep_3x3[laue_id])
        print(f"  {laue_id:10s} | {sys_name:12s} | {','.join(grp_list):22s} | {len(sym3_list):5d} | {len(c2_ax):3d} | {len(c3_ax):5d} | {coeffs}", flush=True)

    # Compare against Transversely Isotropic D_{infty h} (5 generators: deg 1, 1, 2, 2, 3 -> 1/((1-t)^2*(1-t^2)^2*(1-t^3))):
    t = sp.Symbol("t")
    mol_TI = [int(sp.series(1 / ((1 - t)**2 * (1 - t**2)**2 * (1 - t**3)), t, 0, 7).removeO().coeff(t, d))
              for d in range(7)]
    mol_Iso = [int(sp.series(1 / ((1 - t) * (1 - t**2) * (1 - t**3)), t, 0, 7).removeO().coeff(t, d))
               for d in range(7)]
    print("  " + "-" * 96, flush=True)
    print(f"  {'D_inf_h':10s} | {'Trans. Iso.':12s} | {'Continuous O(2)xZ2':22s} | {'inf':>5s} | {'inf':>3s} | {'1':>5s} | {mol_TI}", flush=True)
    print(f"  {'O(3)':10s} | {'Isotropic':12s} | {'Continuous SO(3),O(3)':22s} | {'inf':>5s} | {'inf':>3s} | {'inf':>5s} | {mol_Iso}", flush=True)

    # Highlight the Hexagonal vs Transversely Isotropic degree-2 coincidence & degree-3 split!
    assert molien_table["L8_C6h"][:3] == molien_table["L9_D6h"][:3] == mol_TI[:3] == [1, 2, 5]
    assert molien_table["L9_D6h"][3] == mol_TI[3] + 1       # +1 from Re(eta2^3)!
    assert molien_table["L8_C6h"][3] == mol_TI[3] + 3       # +3 from Re(eta2^3), Im(eta2^3), and m=0 chiral Im(eta1^2*conj(eta2))!
    print("\n  [PROVED] Hexagonal C_6h, D_6h & TI share identical d=1,2 dims [2, 5] (5 linear moduli),")
    print(f"           and split strictly at d=3: TI={mol_TI[3]}, D_6h={molien_table['L9_D6h'][3]}, C_6h={molien_table['L8_C6h'][3]}!", flush=True)

    # Verify exact group invariance of every specific invariant in specific_class_invariants():
    c11, c22, c33, c23, c31, c12 = sp.symbols("c11 c22 c33 c23 c31 c12")
    C_sym = sp.Matrix([[c11, c12, c31], [c12, c22, c23], [c31, c23, c33]])
    invs = specific_class_invariants(C_sym)

    checks = [
        ("I_D4h_deg2",        "L5_D4h"),
        ("I_D4h_deg3",        "L5_D4h"),
        ("I_C4h_split2",      "L4_C4h"),
        ("I_C4h_split3",      "L4_C4h"),
        ("I_D3d_deg2",        "L7_D3d"),
        ("I_C3i_split2",      "L6_C3i"),
        ("I_D3d_deg3_eta1",   "L7_D3d"),
        ("I_C3i_split3_eta1", "L6_C3i"),
        ("I_D6h_deg3",        "L9_D6h"),
        ("I_C6h_split3",      "L8_C6h"),
        ("I_D6h_deg4",        "L9_D6h"),
        ("I_C6h_split4",      "L8_C6h"),
    ]
    for inv_name, laue_id in checks:
        g = invs[inv_name]
        for H in laue_rep_3x3[laue_id]:
            C_rot = H.T * C_sym * H
            diff = sp.expand(g.xreplace({
                c11: C_rot[0, 0], c22: C_rot[1, 1], c33: C_rot[2, 2],
                c23: C_rot[1, 2], c31: C_rot[0, 2], c12: C_rot[0, 1],
            }) - g)
            assert diff == 0, f"{inv_name} failed invariance under {laue_id}: {diff}"
    print("  [PROVED] All 12 Tetragonal, Trigonal, and Hexagonal nonlinear invariants verified exact!", flush=True)


if __name__ == "__main__":
    run_all_32_groups_verification()
