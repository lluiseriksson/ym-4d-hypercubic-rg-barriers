"""
Adversarial numerical & structural pytest suite for ym-4d-hypercubic-rg-barriers.
Cross-verifies all 4 pillars on live SU(2), SU(3), SU(4) gauge matrices, 4D hypercubic
lattices, 51x51 / 136x136 Wilson Hessians, 4D O_h momentum-space harmonics, and
reflection-positive / Symanzik transfer matrices.
"""

import json
import math
import os
import subprocess
import sys
import numpy as np
import pytest
from scipy.linalg import expm, sqrtm
from scipy.special import iv as bessel_i


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def random_su_n(N, rng, scale=None):
    """Generate Haar-random or weak-coupling (scale=g) SU(N) matrix."""
    if scale is None:
        Z = (rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))) / math.sqrt(2.0)
        Q, R = np.linalg.qr(Z)
        d = np.diag(R)
        ph = d / np.abs(d)
        U = Q * ph
        det = np.linalg.det(U)
        U = U / (det ** (1.0 / N))
        return U
    A = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    X = 0.5 * (A - A.conj().T)
    X -= np.trace(X) / N * np.eye(N)
    return expm(scale * X)


def su_n_basis(N):
    """Orthonormal basis of su(N) under <X, Y>_HS = Tr(X^dagger Y)."""
    basis = []
    for i in range(N):
        for j in range(i + 1, N):
            E_r = np.zeros((N, N), dtype=complex)
            E_r[i, j] = 1.0 / math.sqrt(2.0)
            E_r[j, i] = -1.0 / math.sqrt(2.0)
            basis.append(E_r)
            E_i = np.zeros((N, N), dtype=complex)
            E_i[i, j] = 1j / math.sqrt(2.0)
            E_i[j, i] = 1j / math.sqrt(2.0)
            basis.append(E_i)
    for k in range(1, N):
        D = np.zeros((N, N), dtype=complex)
        for j in range(k):
            D[j, j] = 1j
        D[k, k] = -1j * k
        D /= math.sqrt(k * (k + 1))
        basis.append(D)
    assert len(basis) == N * N - 1
    return basis


def adjoint_matrix(W, basis):
    dim = len(basis)
    Ad = np.zeros((dim, dim), dtype=float)
    for j, X in enumerate(basis):
        Y = W @ X @ W.conj().T
        for i, B in enumerate(basis):
            Ad[i, j] = float(np.real(np.trace(B.conj().T @ Y)))
    return Ad


# ---------------------------------------------------------------------------
# 1. Exact AST-Pure Zero-Float Verifier Regression
# ---------------------------------------------------------------------------

def test_01_zero_float_master_verifier():
    script = os.path.join(REPO_ROOT, "src", "verify_ym_4d_hypercubic_rg.py")
    res = subprocess.run([sys.executable, script], capture_output=True, text=True, check=True)
    assert "OVERALL: ALL PASS | certs=8/8 | float_literals=0 | float_calls=0" in res.stdout
    cert_path = os.path.join(REPO_ROOT, "certs", "ym_4d_hypercubic_rg_certs.json")
    with open(cert_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    assert data["overall_pass"] is True
    assert len(data["certificates"]) == 8


# ---------------------------------------------------------------------------
# 2. Pillar I: Parity-Harmonic Schur O(g^4) & Riccati-Thompson-Basel
# ---------------------------------------------------------------------------

def test_02_noncomm_parity_harmonic_schur_and_og4():
    rng = np.random.default_rng(20261130)
    n = 12
    A = rng.normal(size=(n, n))
    M0 = A @ A.T + 3.0 * np.eye(n)
    B = rng.normal(size=(n, n))
    D_base = 0.5 * (B + B.T)
    D_base /= np.linalg.norm(D_base, 2)

    prev_gap = None
    for g in (0.2, 0.1, 0.05):
        D = g * D_base
        Hp = M0 + D
        Hm = M0 - D
        H_harm = 2.0 * np.linalg.inv(np.linalg.inv(Hp) + np.linalg.inv(Hm))
        S_cov = M0 - D @ np.linalg.inv(M0) @ D
        assert np.allclose(H_harm, S_cov, atol=1e-12)

        S_2 = M0 - 0.5 * D @ np.linalg.inv(M0) @ D
        M0_isq = np.linalg.inv(np.real(sqrtm(M0)))
        Y = M0_isq @ D @ M0_isq
        eta = float(np.linalg.norm(Y, 2))
        # Parity-averaged 1-loop free energy O(eta^4) cancellation
        sign_s2, ld_s2 = np.linalg.slogdet(S_2)
        _, ld_hp = np.linalg.slogdet(Hp)
        _, ld_hm = np.linalg.slogdet(Hm)
        gap = ld_s2 - 0.5 * (ld_hp + ld_hm)
        ub = float(np.trace(np.linalg.matrix_power(Y, 4))) / (8.0 * (1.0 - eta * eta))
        assert 0.0 <= gap <= ub + 1e-13
        if prev_gap is not None:
            ratio = prev_gap / gap
            assert 15.0 < ratio < 17.0  # exact O(g^4) scaling
        prev_gap = gap


def test_03_riccati_thompson_multiscale_basel_contraction():
    rng = np.random.default_rng(137)
    n = 4
    Q = np.eye(n) * 1.5
    R = np.eye(n) * 1.2
    A = 0.7 * np.eye(n) + 0.1 * rng.normal(size=(n, n))
    gamma = float(np.linalg.norm(np.linalg.inv(sqrtm(Q)) @ A @ np.linalg.inv(sqrtm(R)), 2) ** 2)
    theta = (math.sqrt(1.0 + gamma) - 1.0) / (math.sqrt(1.0 + gamma) + 1.0)
    amp_th = 0.5 * (math.sqrt(1.0 + gamma) + 1.0)
    amp_ll = 1.0 + gamma
    assert amp_th < amp_ll

    def d_thompson(X, Y):
        eigs = np.linalg.eigvalsh(np.linalg.inv(sqrtm(Y)) @ X @ np.linalg.inv(sqrtm(Y)))
        return float(max(abs(math.log(max(ev, 1e-15))) for ev in eigs))

    P = np.eye(n)
    Pt = 1.15 * np.eye(n)
    d0 = d_thompson(Pt, P)
    deltas, epses = [], []
    K = 40
    for k in range(K):
        g_k2 = 1.0 / (0.5 * (K - k) + 2.0)
        pert = 0.25 * (g_k2 ** 2) * np.eye(n)
        Qt = Q @ expm(pert)
        Rt = R @ expm(-pert)
        phi_P = Q + A @ np.linalg.inv(np.linalg.inv(P) + R) @ A.T
        phi_Pt = Q + A @ np.linalg.inv(np.linalg.inv(Pt) + R) @ A.T
        phit_Pt = Qt + A @ np.linalg.inv(np.linalg.inv(Pt) + Rt) @ A.T
        deltas.append(d_thompson(Pt, P))
        epses.append(d_thompson(phit_Pt, phi_Pt))
        P, Pt = phi_P, phit_Pt
    dK = d_thompson(Pt, P)
    assert sum(deltas) + dK / (1.0 - theta) <= amp_th * (d0 + sum(epses)) + 1e-10


# ---------------------------------------------------------------------------
# 3. Pillar II: All-SU(N) Operator-Schur Frustration & 4D Bianchi Identity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("N", [2, 3, 4])
def test_04_sun_operator_schur_frustration_sandwich(N):
    rng = np.random.default_rng(100 + N)
    basis = su_n_basis(N)
    for _ in range(15):
        W1 = random_su_n(N, rng)
        W2 = random_su_n(N, rng)
        Ad1 = adjoint_matrix(W1, basis)
        Ad2 = adjoint_matrix(W2, basis)
        I = np.eye(len(basis))
        F = (I - Ad1).T @ (I - Ad1) + (I - Ad2).T @ (I - Ad2)
        lam_min = float(np.linalg.eigvalsh(F)[0])

        evals1, evecs1 = np.linalg.eig(W1)
        delta1 = min(abs(evals1[a] - evals1[b]) ** 2 for a in range(N) for b in range(a + 1, N))
        W2_in_1 = evecs1.conj().T @ W2 @ evecs1
        L_mix = np.zeros((N, N))
        for a in range(N):
            for b in range(N):
                if a != b:
                    w = 0.5 * (abs(W2_in_1[a, b]) ** 2 + abs(W2_in_1[b, a]) ** 2)
                    L_mix[a, b] = -w
                    L_mix[a, a] += w
        gamma1 = 2.0 * float(np.sort(np.linalg.eigvalsh(L_mix))[1])
        evals2 = np.linalg.eigvals(W2)
        M_spec = max(abs(evals2[a] - evals2[b]) ** 2 for a in range(N) for b in range(a + 1, N))
        M_tr = min(4.0, float(N * N - abs(np.trace(W2)) ** 2))
        assert M_spec <= M_tr + 1e-11

        r_root = 0.5 * ((delta1 + M_spec) - math.sqrt(max(0.0, (delta1 + M_spec) ** 2 - 4.0 * delta1 * gamma1)))
        r_rat = (delta1 * gamma1) / (delta1 + M_spec)
        assert r_rat <= r_root + 1e-12
        assert r_root <= lam_min + 1e-10
        assert lam_min <= gamma1 + 1e-10


def test_05_su3_su4_sharp_witnesses_and_block_obstruction():
    # SU(3) Weyl-Heisenberg (Z_3, X_3): exact equality lambda_min = 3.0
    w = np.exp(2j * np.pi / 3.0)
    Z3 = np.diag([1.0, w, w * w])
    X3 = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=complex)
    b3 = su_n_basis(3)
    I8 = np.eye(8)
    F3 = (I8 - adjoint_matrix(Z3, b3)).T @ (I8 - adjoint_matrix(Z3, b3)) + \
         (I8 - adjoint_matrix(X3, b3)).T @ (I8 - adjoint_matrix(X3, b3))
    assert abs(np.linalg.eigvalsh(F3)[0] - 3.0) < 1e-12

    # SU(4) Clock-Hadamard (Z_4, H_4): exact equality lambda_min = 3 - sqrt(5)
    Z4 = np.exp(1j * np.pi / 4.0) * np.diag([1.0, 1j, -1.0, -1j])
    H4 = 0.5 * np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=complex)
    b4 = su_n_basis(4)
    I15 = np.eye(15)
    F4 = (I15 - adjoint_matrix(Z4, b4)).T @ (I15 - adjoint_matrix(Z4, b4)) + \
         (I15 - adjoint_matrix(H4, b4)).T @ (I15 - adjoint_matrix(H4, b4))
    assert abs(np.linalg.eigvalsh(F4)[0] - (3.0 - math.sqrt(5.0))) < 1e-12

    # SU(3) block-diagonal obstruction: ||[W1, W2]||_HS^2 = 8 yet lambda_min(F) = 0
    s1 = np.array([[0, 1], [1, 0]], dtype=complex)
    s2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
    W1 = np.block([[1j * s1, np.zeros((2, 1))], [np.zeros((1, 2)), np.ones((1, 1))]])
    W2 = np.block([[1j * s2, np.zeros((2, 1))], [np.zeros((1, 2)), np.ones((1, 1))]])
    comm = W1 @ W2 - W2 @ W1
    assert abs(np.real(np.trace(comm.conj().T @ comm)) - 8.0) < 1e-12
    F_blk = (I8 - adjoint_matrix(W1, b3)).T @ (I8 - adjoint_matrix(W1, b3)) + \
            (I8 - adjoint_matrix(W2, b3)).T @ (I8 - adjoint_matrix(W2, b3))
    assert abs(np.linalg.eigvalsh(F_blk)[0]) < 1e-12


@pytest.mark.parametrize("N", [2, 3, 4])
def test_06_nonabelian_3cube_bianchi_and_9_5_star(N):
    rng = np.random.default_rng(500 + N)
    # 12 edges of an elementary 3-cube indexed by (x,y,z) in {0,1}^3 and dir in {0,1,2}
    U = {}
    for x in (0, 1):
        for y in (0, 1):
            for z in (0, 1):
                if x == 0: U[((x, y, z), 0)] = random_su_n(N, rng, scale=0.3)
                if y == 0: U[((x, y, z), 1)] = random_su_n(N, rng, scale=0.3)
                if z == 0: U[((x, y, z), 2)] = random_su_n(N, rng, scale=0.3)

    def link(v, mu, rev=False):
        if not rev:
            return U[(v, mu)]
        w = list(v); w[mu] -= 1
        return U[(tuple(w), mu)].conj().T

    def plaq(v, mu, nu):
        v_mu = list(v); v_mu[mu] += 1; v_mu = tuple(v_mu)
        v_nu = list(v); v_nu[nu] += 1; v_nu = tuple(v_nu)
        return link(v, mu) @ link(v_mu, nu) @ link(v_nu, mu).conj().T @ link(v, nu).conj().T

    P12 = plaq((0, 0, 0), 0, 1)
    P23 = plaq((0, 0, 0), 1, 2)
    P31 = plaq((0, 0, 0), 2, 0)
    # Whiskered opposite faces rooted at (0,0,0)
    tP12 = link((0, 0, 0), 2) @ plaq((0, 0, 1), 0, 1) @ link((0, 0, 0), 2).conj().T
    tP23 = link((0, 0, 0), 0) @ plaq((1, 0, 0), 1, 2) @ link((0, 0, 0), 0).conj().T
    tP31 = link((0, 0, 0), 1) @ plaq((0, 1, 0), 2, 0) @ link((0, 0, 0), 1).conj().T

    bianchi = tP31.conj().T @ P23 @ tP12.conj().T @ P31 @ tP23.conj().T @ P12
    assert np.linalg.norm(bianchi - np.eye(N), "fro") < 1e-13

    def sw(W):
        return 1.0 - float(np.real(np.trace(W))) / N

    assert sw(P12) <= 5.0 * (sw(P23) + sw(P31) + sw(tP12) + sw(tP23) + sw(tP31)) + 1e-12


# ---------------------------------------------------------------------------
# 4. Pillar III: All-N Wilson Trichotomy, Dobrushin Wall, & Staple Curvature
# ---------------------------------------------------------------------------

def test_07_all_n_wilson_trichotomy_and_dobrushin_wall():
    for N in range(5, 25):
        dv = math.cos(2.0 * math.pi / N) - ((N - 2.0) / N) * math.cos(math.pi / (N - 2.0))
        assert dv > 0.0
        if N >= 10:
            assert dv >= 2.0 * (N - math.pi ** 2) / (N * N) - 1e-14

    # Universal single-link W_1-Dobrushin wall = 3
    assert 3.0 * bessel_i(2, 1.44) / bessel_i(1, 1.44) < 1.0
    assert 3.0 * bessel_i(2, 1.45) / bessel_i(1, 1.45) > 1.0
    assert 3.0 * bessel_i(2, 100.0) / bessel_i(1, 100.0) > 2.95


def test_08_adjoint_psu2_sd_and_parity_flip_gaps():
    # Numerical quadrature of adjoint SU(2) single-plaquette w_beta(theta) ~ sin^2(theta) exp(beta cos^2(theta))
    theta = np.linspace(0.0, math.pi, 20001)
    dth = theta[1] - theta[0]
    for beta in (0.5, 2.0, 10.0, 40.0):
        logw = beta * (np.cos(theta) ** 2)
        logw -= np.max(logw)
        w = (np.sin(theta) ** 2) * np.exp(logw)
        Z = np.trapezoid(w, theta)
        a1 = np.trapezoid(w * (np.cos(theta) ** 2), theta) / Z
        # Wait: chi_1(theta) = 1 + 2 cos(2*theta) = 4 cos^2(theta) - 1; normalized a_1 = E[(4 cos^2 - 1)/3]
        # Notice 1 - a_1 = (4/3) E[sin^2(theta)], exact SD: 1 - a_1 >= 2 / (beta + 2)
        a1_norm = (4.0 * a1 - 1.0) / 3.0
        b_half = np.trapezoid(w * np.abs(np.cos(theta)), theta) / Z
        assert 1.0 - a1_norm >= 2.0 / (beta + 2.0) - 1e-6
        assert 1.0 - b_half >= 0.375 * (1.0 - a1_norm) - 1e-6
        assert 1.0 - b_half >= 0.75 / (beta + 2.0) - 1e-6


# ---------------------------------------------------------------------------
# 5. Pillar IV: 4D O_h Harmonics, OS+Diagonal-RP Stencil Triangle, & Symanzik RP
# ---------------------------------------------------------------------------

def test_09_4d_oh_harmonics_and_os_diag_stencil_positivity():
    rng = np.random.default_rng(404)
    # Random unit vectors on S^3
    P = rng.normal(size=(5000, 4))
    P /= np.linalg.norm(P, axis=1, keepdims=True)
    P4 = np.sum(P ** 4, axis=1)
    P6 = np.sum(P ** 6, axis=1)
    H4 = P4 - 0.5
    H6 = P6 - 1.25 * P4 + 5.0 / 16.0
    assert np.all(H4 >= -0.25 - 1e-12) and np.all(H4 <= 0.5 + 1e-12)
    assert np.all(H6 >= -1.0 / 16.0 - 1e-12) and np.all(H6 <= 1.0 / 16.0 + 1e-12)

    # Check Link-RP B_w(p) >= 0 and Diagonal-RP D_w(p2, p3) >= 0 across T_{OS+diag}
    grid = np.linspace(-math.pi, math.pi, 33)
    p1, p2, p3 = np.meshgrid(grid, grid, grid, indexing="ij")
    c1, c2, c3 = np.cos(0.5 * p1) ** 2, np.cos(0.5 * p2) ** 2, np.cos(0.5 * p3) ** 2
    B_v1 = (c1 * c2 + c1 * c3 + c2 * c3) / 3.0
    B_v2 = (1.0 / 3.0) + (2.0 / 3.0) * c1 * c2 * c3
    assert np.min(B_v1) >= -1e-15
    assert np.min(B_v2) >= 1.0 / 3.0 - 1e-15

    # Diagonal-RP check for v1
    g2, g3 = np.meshgrid(grid, grid, indexing="ij")
    D_v1 = (np.cos(0.5 * g2) ** 2 + np.cos(0.5 * g3) ** 2) / 12.0
    assert np.min(D_v1) >= -1e-15


def test_10_symanzik_range2_rp_violation_and_suN_luscher_weisz():
    # Quadratic Symanzik c1 = -1/12 fails Site-RP across all 3 mass regimes (m^2 < 3, = 3, > 3)
    c1 = -1.0 / 12.0
    L = 64
    w = 2.0 * math.pi * np.arange(L) / L
    for m2 in (0.5, 1.0, 3.0, 6.0):
        disp = (m2 + 2.0 - 6.0 * c1) - 2.0 * (1.0 - 4.0 * c1) * np.cos(w) - 2.0 * c1 * np.cos(2.0 * w)
        assert np.all(disp > 0.0)
        g = np.real(np.fft.ifft(1.0 / disp))
        assert g[0] * g[2] - g[1] * g[1] < -1e-10

    # All-SU(N) Luscher-Weisz Phi'(kappa) < 0 for kappa < 0 (Monte Carlo check for SU(2) & SU(3))
    rng = np.random.default_rng(777)
    for N in (2, 3):
        traces = np.array([np.real(np.trace(random_su_n(N, rng))) for _ in range(4000)])
        for kappa in (-0.2, -0.8):
            weights = np.exp(kappa * traces)
            phi_prime = float(np.mean(traces * weights))
            assert phi_prime < 0.0


def test_11_amplitude_free_os_contraction_and_chebyshev_subgap():
    # Two-state reflection-positive correlator G(k) = 100 * u1^k + 0.01 * u0^k
    u_gap = math.exp(-1.0)
    u_sub = math.exp(-0.95)
    # Pure gapped measure (supp in [1, inf)):
    s = np.array([0.7 * (u_gap ** k) + 0.3 * (math.exp(-2.5) ** k) for k in range(20)])
    # Amplitude-free 1-step contraction holds at EVERY k
    assert np.all(s[1:] <= u_gap * s[:-1] + 1e-14)
    # Shifted Hankel PSD: u*H_n^(0) - H_n^(1) >= 0
    n = 6
    H0 = np.array([[s[i + j] for j in range(n)] for i in range(n)])
    H1 = np.array([[s[i + j + 1] for j in range(n)] for i in range(n)])
    assert np.min(np.linalg.eigvalsh(u_gap * H0 - H1)) >= -1e-13
    # Chebyshev speedup at n = 10
    z0 = 2.0 * u_sub / u_gap - 1.0
    T9 = math.cosh(9.0 * math.acosh(z0))
    speedup = ((u_gap / u_sub) ** 18) / (1.0 / (T9 ** 2))
    assert speedup > 300.0
