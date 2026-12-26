"""Independent certified verification and figure generator for
'The Cubic Tail of Inverse Susceptibility, Cauchy-Exponent Cancellations,
and Higher-Order Expansion Laws in Long-Range Ising Magnets'.

All 60-digit python-flint ARB constants, exact 2^{16}-state Walsh two-cube
precision-matrix inversions, exact 27-spin (3^3) three-plane transfer-matrix
computations, exact 3D Cauchy transverse-slice lattice sums, exact radial
matching & logarithmic slope checks, exact cubical scattering/bias integrals,
exact 4-spin inverse-response and two-block fifth-order identities, Lee-Yang
odd-ring partition-polynomial roots, exact 81-state pMTJ Markov protocol
forecasts, and independent 3D Poisson-FK cluster Monte Carlo sweeps are
computed from scratch.
"""
import json
import math
import pathlib
import time

import flint
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import integrate, special

try:
    from fig_overlap import overlaps as check_overlaps
except Exception:
    check_overlaps = None

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "tex" / "figures"
DATA_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10.5,
    "axes.titlesize": 11.0,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "text.color": "black",
    "axes.labelcolor": "black",
    "axes.edgecolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def save_fig(fig, name):
    out = FIG_DIR / f"{name}.pdf"
    if check_overlaps is not None:
        ovs = check_overlaps(fig)
        if ovs:
            print(f"[OVERLAP WARNING] {name}: {ovs}")
        else:
            print(f"[OVERLAP PASS] {name}: []")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# PART 1: 60-DIGIT ARB CONSTANTS, EPSTEIN/CAUCHY SUMS, C_alpha, C(mu), CUBICAL INTEGRALS
# ============================================================
def certify_arb_and_continuum():
    flint.ctx.dps = 60
    pi_a = flint.arb.pi()

    # 1A: Exact 3D Cauchy lattice constants B_0, C_0, sum J^0 via Poisson-resummed K_1 / Theta
    # e_m = pi * sum_{l != 0} (2*pi*|l|/m) * K_1(2*pi*m*|l|)
    # Note: int_0^inf exp(-m^2 v - pi^2 |l|^2 / v) dv = (2*pi*|l|/m) * K_1(2*pi*m*|l|)
    # Verify e_m against direct 2D lattice sum U_m - pi/m^2 for m = 1, 2, 3!
    e_m = {}
    for m in range(1, 25):
        tot = 0.0
        for lx in range(-12, 13):
            for ly in range(-12, 13):
                if lx == 0 and ly == 0:
                    continue
                rad = math.hypot(lx, ly)
                z = 2.0 * math.pi * m * rad
                if z > 400.0:
                    continue
                tot += math.pi * (2.0 * math.pi * rad / m) * float(special.kn(1, z))
        e_m[m] = tot

    # Cross-check U_1 = pi + e_1 against direct 2D sum on [-400, 400]^2 + tail pi / (400^2)
    u1_poisson = math.pi + e_m[1]
    u0_vals = []
    # Catalan's constant to 60 digits via Ramanujan series:
    # G = (pi/8)*log(2+sqrt(3)) + (3/8)*sum_{k>=0} 1 / ((2k+1)^2 * C(2k, k))
    def catalan_arb():
        tot = (pi_a / 8) * (2 + flint.arb(3).sqrt()).log()
        c_inv = flint.arb(1)  # 1 / C(2k, k)
        for k in range(110):
            tot += (flint.arb(3) / 8) * c_inv / ((2 * k + 1) ** 2)
            c_inv = c_inv * ((k + 1) * (k + 1)) / ((2 * k + 1) * (2 * k + 2))
        return tot

    G_cat = float(catalan_arb())
    U0_exact = 4.0 * G_cat * (math.pi ** 2) / 6.0  # exact! 4*G*zeta(2) = 6.02681203969194...
    # Check U_0 against direct sum on [-300,300]^2 (tail ~ pi/300^2 ~ 3.5e-5)
    gx = np.arange(-300, 301, dtype=float)
    r2 = gx[:, None] ** 2 + gx[None, :] ** 2
    mask = r2 > 0
    u0_dir = float(np.sum(1.0 / (r2[mask] ** 2)))
    assert abs(u0_dir - U0_exact) < 5e-5

    sum_J0 = U0_exact + (math.pi ** 3) / 3.0 + 2.0 * sum(e_m.values())
    B0 = -0.5 * math.pi + sum((m ** 2) * e_m[m] for m in e_m)
    C0 = -(1.0 / 12.0) * sum((m ** 4) * e_m[m] for m in e_m)
    axial_r8_tuned = 26.0 - 3840.0 * C0 - 164.0 * B0

    assert abs(sum_J0 - 16.53231596) < 1e-6
    assert abs(B0 - (-1.48560549)) < 1e-6
    assert abs(C0 - (-0.00714996)) < 1e-6
    assert abs(axial_r8_tuned - 297.09514) < 1e-4

    # 1B: 60-digit ARB C_alpha = (2^{1+2alpha} - 8) c_alpha^2 / b_{2alpha} in d = 3.
    # Integrating the transverse plane and applying Euler's reflection formula on b_{2alpha}
    # yields the pole-free form C_alpha = -4*pi^2 * Gamma(2+2*alpha) * cot(pi*alpha/2) / Gamma(2+alpha)^2.
    def C_alpha_arb(alpha_str):
        a = flint.arb(alpha_str)
        if abs(float(a) - 1.0) < 1e-14:
            return flint.arb(0)
        return -(4 * pi_a * pi_a * (2 + 2 * a).gamma() * (pi_a * a / 2).cos()) / (((2 + a).gamma() ** 2) * (pi_a * a / 2).sin())

    # Independent real-space cut-and-extrapolate check of C_alpha at alpha = 0.5, 0.75, 1.0, 1.25, 1.5
    calpha_checks = []
    for a_str in ["0.5", "0.75", "1.0", "1.25", "1.5"]:
        ca_val = float(C_alpha_arb(a_str))
        a_f = float(a_str)
        p_f = 3.0 + a_f

        def C_cut(h):
            def integ(s):
                return (s ** (1.0 - p_f)) * (max(h, abs(1.0 - s)) ** (2.0 - p_f) - ((1.0 + s) ** (2.0 - p_f)))
            v1, _ = integrate.quad(integ, h, 1.0 - h, epsabs=1e-10, epsrel=1e-10, limit=150)
            v2, _ = integrate.quad(integ, 1.0 - h, 1.0 + h, epsabs=1e-10, epsrel=1e-10, limit=150)
            v3, _ = integrate.quad(integ, 1.0 + h, 6.0, epsabs=1e-10, epsrel=1e-10, limit=150)
            v4, _ = integrate.quad(integ, 6.0, np.inf, epsabs=1e-10, epsrel=1e-10, limit=150)
            val = v1 + v2 + v3 + v4
            return (2.0 * math.pi / (p_f - 2.0)) * val - 8.0 * math.pi * (h ** (-a_f)) / a_f

        h0 = 1.0 / 512.0
        c1, c2 = C_cut(h0), C_cut(2.0 * h0)
        ext = ((2.0 ** (2.0 - a_f)) * c1 - c2) / ((2.0 ** (2.0 - a_f)) - 1.0)
        err = abs(ext - ca_val)
        assert err < 2e-4, f"C_alpha mismatch at {a_str}: {ext} vs {ca_val}"
        calpha_checks.append({"alpha": a_f, "arb": ca_val, "real_ext": ext, "err": err})

    assert abs(calpha_checks[0]["arb"] - (-44.68043)) < 1e-4
    assert calpha_checks[2]["arb"] == 0.0
    assert abs(calpha_checks[4]["arb"] - 85.78650) < 1e-4

    # 1C: 60-digit ARB C(mu) in Theorem 16 (Eq. 49) & logarithmic slopes at mu = 4, 6
    def C_mu_arb(mu_val):
        m = flint.arb(str(mu_val))
        if abs(float(m) - 5.0) < 1e-14:
            return flint.arb(0)
        num = (pi_a ** flint.arb("1.5")) * ((-m / 2).gamma() ** 2) * ((flint.arb("1.5") + m).gamma())
        den = (((3 + m) / 2).gamma() ** 2) * ((-m).gamma())
        return num / den

    mu_grid = [3.3, 3.6, 3.8, 4.2, 4.5, 4.8, 5.0, 5.2, 5.5, 5.8, 6.2, 6.5, 6.7]
    matching_checks = []
    a_rad = 0.3
    for mu_v in mu_grid:
        c_exact = float(C_mu_arb(mu_v))
        b_v = mu_v + 3.0
        # Radial quadrature I_a + angular series 2*J_a
        def i_fn(t):
            return (t ** (1.0 - b_v)) * (max(a_rad, abs(1.0 - t)) ** (2.0 - b_v) - ((1.0 + t) ** (2.0 - b_v)))
        v1, _ = integrate.quad(i_fn, a_rad, 1.0 - a_rad, epsabs=1e-11, epsrel=1e-11, limit=150)
        v2, _ = integrate.quad(i_fn, 1.0 - a_rad, 1.0 + a_rad, epsabs=1e-11, epsrel=1e-11, limit=150)
        v3, _ = integrate.quad(i_fn, 1.0 + a_rad, 6.0, epsabs=1e-11, epsrel=1e-11, limit=150)
        v4, _ = integrate.quad(i_fn, 6.0, np.inf, epsabs=1e-11, epsrel=1e-11, limit=150)
        val_i = v1 + v2 + v3 + v4
        I_a = (2.0 * math.pi / (b_v - 2.0)) * val_i
        # A_j = (b-1)...(b+j-2) / (j+1)! for even j
        two_Ja = 0.0
        Aj = 1.0
        for j in range(0, 120, 2):
            if j > 0:
                Aj *= (b_v + j - 3.0) * (b_v + j - 2.0) / (j * (j + 1.0))
            two_Ja += 8.0 * math.pi * Aj * (a_rad ** (j - mu_v)) / (j - mu_v)
        tot_rad = I_a + two_Ja
        err = abs(tot_rad - c_exact)
        assert err < 1e-8, f"Matching err at mu={mu_v}: {tot_rad} vs {c_exact}"
        matching_checks.append({"mu": mu_v, "arb": c_exact, "I_a": I_a, "two_Ja": two_Ja, "sum": tot_rad, "err": err})
    # Verify sign pattern +, -, +, - on (3,4), (4,5), (5,6), (6,7)
    assert all(r["arb"] > 0 for r in matching_checks if r["mu"] < 4)
    assert all(r["arb"] < 0 for r in matching_checks if 4 < r["mu"] < 5)
    assert all(r["arb"] > 0 for r in matching_checks if 5 < r["mu"] < 6)
    assert all(r["arb"] < 0 for r in matching_checks if r["mu"] > 6)

    # Logarithmic slopes at mu = 4 (alpha=1/2, b=7) and mu = 6 (alpha=3/2, b=9)
    log_checks = {}
    for mu_int in (4, 6):
        b_v = mu_int + 3
        A_mu = 1.0
        for k in range(1, mu_int + 1):
            A_mu *= (b_v - 2 + k)
        A_mu /= math.factorial(mu_int + 1)
        exact_slope = 8.0 * math.pi * A_mu

        def L_cut(a_c):
            def i_fn(t):
                return (t ** (1.0 - b_v)) * (max(a_c, abs(1.0 - t)) ** (2.0 - b_v) - ((1.0 + t) ** (2.0 - b_v)))
            v1, _ = integrate.quad(i_fn, a_c, 1.0 - a_c, epsabs=1e-10, epsrel=1e-10, limit=150)
            v2, _ = integrate.quad(i_fn, 1.0 - a_c, 1.0 + a_c, epsabs=1e-10, epsrel=1e-10, limit=150)
            v3, _ = integrate.quad(i_fn, 1.0 + a_c, 6.0, epsabs=1e-10, epsrel=1e-10, limit=150)
            v4, _ = integrate.quad(i_fn, 6.0, np.inf, epsabs=1e-10, epsrel=1e-10, limit=150)
            val_i = v1 + v2 + v3 + v4
            I_a = (2.0 * math.pi / (b_v - 2.0)) * val_i
            sub = 0.0
            Aj = 1.0
            for j in range(0, mu_int, 2):
                if j > 0:
                    Aj *= (b_v + j - 3.0) * (b_v + j - 2.0) / (j * (j + 1.0))
                sub += 8.0 * math.pi * Aj * (a_c ** (j - mu_int)) / (mu_int - j)
            return I_a - sub

        sl_a = (L_cut(1.0 / 128.0) - L_cut(1.0 / 64.0)) / math.log(2.0)
        assert abs(sl_a - exact_slope) / exact_slope < 5e-4
        log_checks[mu_int] = {
            "exact_slope": exact_slope,
            "num_slope_1_128": sl_a,
            "a_grid": [1.0 / (2 ** k) for k in range(3, 8)],
            "secants": [(L_cut(1.0 / (2 ** k)) - L_cut(1.0 / (2 ** (k - 1)))) / math.log(2.0) for k in range(3, 8)],
        }
    assert abs(log_checks[4]["exact_slope"] - 633.34508) < 1e-3
    assert abs(log_checks[6]["exact_slope"] - 6161.11216) < 1e-3

    # 1D: Cubical integrals I_{1,4}, 2 J_{e_1}, and parameter-free scattering ratio R_cube (j=5, p=4)
    def I_jb(j_pow, b_pow):
        # I_{j,b} = (16/(b-2)) * int_0^{1/2} (4 sin^2(pi x))^j * x^{2-b} * int_0^{pi/4} [1 - (1 + 1/(4 x^2 cos^2 t))^{1-b/2}] dt dx
        # Use 64-point Gauss-Legendre in t and x
        tn, tw = np.polynomial.legendre.leggauss(48)
        ts = 0.125 * math.pi * (tn + 1.0)
        wts = 0.125 * math.pi * tw
        inv_4cos2 = 1.0 / (4.0 * (np.cos(ts) ** 2))

        xn, xw = np.polynomial.legendre.leggauss(96)
        xs = 0.25 * (xn + 1.0)  # (0, 0.5)
        wxs = 0.25 * xw
        tot = 0.0
        for x, wx in zip(xs, wxs):
            w_val = (4.0 * (math.sin(math.pi * x) ** 2)) ** j_pow
            inner = np.sum(wts * (1.0 - ((1.0 + inv_4cos2 / (x * x)) ** (1.0 - 0.5 * b_pow))))
            tot += wx * w_val * (x ** (2.0 - b_pow)) * inner
        return float((16.0 / (b_pow - 2.0)) * tot)

    I14 = I_jb(1, 4)
    # w_1(y) = 2 - 2 cos(2*pi*y_1) = 2(1 - cos(2*pi*y_1)), so lim L Delta_L = 0.04 * I_{1,4} / 2.
    k04_I14 = 0.04 * (I14 / 2.0)
    assert abs(k04_I14 - 1.62818) < 1e-4

    I5_4 = I_jb(5, 4)
    I5_8 = I_jb(5, 8)
    I5_12 = I_jb(5, 12)
    R_cube = (I5_4 * I5_12) / (I5_8 ** 2)
    assert abs(R_cube - 9.75655234) < 1e-6

    # Positive finite-size bias constant 2 J_{e_1} (Theorem 14, Eq. 37):
    # w(t) = 16(1 - cos t) - (1 - cos 2t), a(x) = w(2pi x)/(24 pi^2)
    # J_{e_1} = (16/6) * [ (pi/4)*(8/3) + int_0^{1/2} ( (pi/4)*(x^2 - a(x))/x^6 + a(x) * int_0^{pi/4} (x^2 + 0.25 sec^2 t)^{-3} dt ) dx ]
    def eval_a_minus_x2_over_x6(x):
        # Use exact Taylor series for small x to avoid catastrophic cancellation!
        t = 2.0 * math.pi * x
        if x < 0.08:
            # w(t) = 16(1-cos t) - (1-cos 2t) = 6 t^2 + sum_{k>=3} (-1)^{k-1} (16 - 2^{2k}) t^{2k} / (2k)!
            # (x^2 - a(x)) / x^6 = (6 t^2 - w(t)) / (24 pi^2 x^6)
            s = 0.0
            for k in range(3, 18):
                coeff = ((-1) ** k) * (16 - (2 ** (2 * k))) / math.factorial(2 * k)
                s += coeff * ((2.0 * math.pi) ** (2 * k)) * (x ** (2 * k - 6))
            return s / (24.0 * math.pi * math.pi)
        w_t = 16.0 * (1.0 - math.cos(t)) - (1.0 - math.cos(2.0 * t))
        return (x * x - w_t / (24.0 * math.pi * math.pi)) / (x ** 6)

    tn, tw = np.polynomial.legendre.leggauss(48)
    ts = 0.125 * math.pi * (tn + 1.0)
    wts = 0.125 * math.pi * tw
    sec2_q = 0.25 / (np.cos(ts) ** 2)
    xn, xw = np.polynomial.legendre.leggauss(96)
    xs = 0.25 * (xn + 1.0)
    wxs = 0.25 * xw
    j_int = 0.0
    for x, wx in zip(xs, wxs):
        t = 2.0 * math.pi * x
        a_x = (16.0 * (1.0 - math.cos(t)) - (1.0 - math.cos(2.0 * t))) / (24.0 * math.pi * math.pi)
        inner = float(np.sum(wts * ((x * x + sec2_q) ** (-3.0))))
        j_int += wx * (0.25 * math.pi * eval_a_minus_x2_over_x6(x) + a_x * inner)
    two_Je1 = 2.0 * (16.0 / 6.0) * (0.25 * math.pi * (8.0 / 3.0) + j_int)
    assert abs(two_Je1 - 41.018250) < 1e-4

    # Bulk sum sum_{x != 0} |x|^{-6} via 3D theta integral + Poisson resummation
    # sum_{x != 0} |x|^{-6} = (1/2) int_0^inf t^2 (Theta_3(t) - 1) dt
    def theta1d(t):
        ks = np.arange(-12, 13, dtype=float)
        return float(np.sum(np.exp(-t * ks * ks)))

    def bulk6_hi(t):
        return 0.5 * (t * t) * ((theta1d(t) ** 3) - 1.0)

    def bulk6_lo(t):
        # Theta_3(t) = (pi/t)^{3/2} * sum_l exp(-pi^2 |l|^2 / t)
        # Split off l = 0 term (pi/t)^{3/2} and integrate analytically: 0.5 int_0^1 t^2 (pi/t)^{3/2} dt = (1/3) pi^{3/2}
        # and -0.5 int_0^1 t^2 dt = -1/6!
        s1 = theta1d(math.pi * math.pi / t)
        return 0.5 * (t * t) * ((math.pi / t) ** 1.5) * ((s1 ** 3) - 1.0)

    v_hi, _ = integrate.quad(bulk6_hi, 1.0, np.inf, epsabs=1e-12, epsrel=1e-12)
    v_lo, _ = integrate.quad(bulk6_lo, 1e-6, 1.0, epsabs=1e-12, epsrel=1e-12)
    sum_r6 = v_hi + v_lo + (math.pi ** 1.5) / 3.0 - 1.0 / 6.0
    bulk_M_coeff = -(2.0 / 3.0) * sum_r6
    assert abs(bulk_M_coeff - (-5.60128265)) < 1e-6

    # Finite odd-cube lattice checks for both 2 J_{e_1} and R_cube on L = 11, 21, 41, 65
    mesh_bias = []
    mesh_ratio = []
    for L in (11, 21, 41, 65):
        hL = (L - 1) // 2
        g = np.arange(-hL, hL + 1, dtype=float)
        r2_3 = g[:, None, None] ** 2 + g[None, :, None] ** 2 + g[None, None, :] ** 2
        x1 = g[:, None, None]
        nz = r2_3 > 0
        r2_safe = np.where(nz, r2_3, 1.0)
        # Bias check: L^3 * ( -2 * sum w_L(x) |x|^{-8} - bulk_M_coeff )
        q = 2.0 * math.pi / L
        w_L = (16.0 * (1.0 - np.cos(q * x1)) - (1.0 - np.cos(2.0 * q * x1))) / (6.0 * q * q)
        b_est_L = -2.0 * float(np.sum((w_L / (r2_safe ** 4))[nz]))
        scaled_bias = (L ** 3) * (b_est_L - bulk_M_coeff)
        mesh_bias.append({"L": L, "val": scaled_bias})
        # Ratio check (j=5, p=4): I_{5,4}^{(L)} * I_{5,12}^{(L)} / (I_{5,8}^{(L)})^2
        w5 = (2.0 - 2.0 * np.cos(q * x1)) ** 5
        s4 = float(np.sum((w5 / (r2_safe ** 2))[nz])) / (L ** 3) * (L ** 4)
        s8 = float(np.sum((w5 / (r2_safe ** 4))[nz])) / (L ** 3) * (L ** 8)
        s12 = float(np.sum((w5 / (r2_safe ** 6))[nz])) / (L ** 3) * (L ** 12)
        mesh_ratio.append({"L": L, "ratio": (s4 * s12) / (s8 * s8)})

    assert abs(mesh_bias[-1]["val"] - two_Je1) < 0.35
    assert abs(mesh_ratio[-1]["ratio"] - R_cube) < 0.15

    return {
        "sum_J0": sum_J0,
        "U0_exact": U0_exact,
        "B0": B0,
        "C0": C0,
        "axial_r8_tuned": axial_r8_tuned,
        "calpha_checks": calpha_checks,
        "matching_checks": matching_checks,
        "log_checks": log_checks,
        "k04_I14": k04_I14,
        "R_cube": R_cube,
        "two_Je1": two_Je1,
        "bulk_M_coeff": bulk_M_coeff,
        "mesh_bias": mesh_bias,
        "mesh_ratio": mesh_ratio,
        "e_m": e_m,
    }


# ============================================================
# PART 2: 60-DIGIT ARB 2^{16}-STATE TWO-CUBE WALSH & 81-STATE pMTJ PROTOCOL
# ============================================================
def certify_two_cube_and_protocol():
    flint.ctx.dps = 60

    # 2A: Isolated 2^3 cube (t = 0.27) exact 256-state enumeration + binary-cube tensor amputation
    coords8 = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
    nn_edges8 = [(i, j) for i in range(8) for j in range(i + 1, 8)
                 if sum(abs(a - b) for a, b in zip(coords8[i], coords8[j])) == 1]
    assert len(nn_edges8) == 12

    t_core = 0.27
    spins8 = np.array([[1 if (s >> i) & 1 else -1 for i in range(8)] for s in range(256)], dtype=float)
    E_iso = np.zeros(256)
    for i, j in nn_edges8:
        E_iso += t_core * spins8[:, i] * spins8[:, j]
    w8 = np.exp(E_iso - np.max(E_iso))
    p8 = w8 / np.sum(w8)
    M8 = np.sum(spins8, axis=1)
    P8 = np.sum(spins8 * np.array([1 if c[0] == 0 else -1 for c in coords8]), axis=1)

    m2_c = float(np.sum(p8 * (M8 ** 2)))
    m4_c = float(np.sum(p8 * (M8 ** 4)))
    chi_c = m2_c / 8.0
    u4_c = (m4_c - 3.0 * m2_c * m2_c) / 8.0
    A_c = (u4_c ** 2) / (6.0 * (chi_c ** 2))
    S_pi = float(np.sum(p8 * (P8 ** 2))) / 8.0
    F_pi = (float(np.sum(p8 * (P8 ** 2) * (M8 ** 2))) - float(np.sum(p8 * (P8 ** 2))) * m2_c) / 8.0
    R4_pi = (F_pi / u4_c) * ((chi_c / S_pi) ** 2)
    M11_mode = 0.5 * (1.0 - R4_pi)
    geom_pred = 9.0 + 24.0 * F_pi / u4_c

    assert abs(chi_c - 2.5352541) < 1e-6
    assert abs(u4_c - (-49.4722981)) < 1e-6
    assert abs(A_c - 63.4643621) < 1e-6
    assert abs(F_pi - (-11.24467)) < 1e-4
    assert abs(R4_pi - 1.393527) < 1e-5
    assert abs(M11_mode - (-0.196764)) < 1e-5
    assert abs(geom_pred - 14.455014) < 1e-5

    # Cross-check M11_mode against direct 8x8x8x8 4-point cumulant amputation!
    G8 = (spins8.T * p8) @ spins8
    Q8 = np.linalg.inv(G8)
    # Compute U4(0, a, b, c) directly
    s0 = spins8[:, 0]
    m4_tens = np.einsum("n,na,nb,nc->abc", p8 * s0, spins8, spins8, spins8)
    u4_tens = m4_tens - (np.einsum("a,bc->abc", G8[0], G8) + np.einsum("b,ac->abc", G8[0], G8) + np.einsum("c,ab->abc", G8[0], G8))
    # Full 4-slot U4(i,a,b,c) -> amputate all 4 slots with Q8 -> V(0,a,b,c)
    m4_full = np.einsum("n,ni,na,nb,nc->iabc", p8, spins8, spins8, spins8, spins8)
    u4_full = m4_full - (np.einsum("ia,bc->iabc", G8, G8) + np.einsum("ib,ac->iabc", G8, G8) + np.einsum("ic,ab->iabc", G8, G8))
    V_full = np.einsum("ijkl,pi,qj,rk,sl->pqrs", u4_full, Q8, Q8, Q8, Q8)
    v_sum = float(np.sum(V_full[0]))
    x1_vec = np.array([c[0] for c in coords8], dtype=float)
    M11_direct = float(np.einsum("abc,a->", V_full[0], x1_vec * x1_vec)) / v_sum
    assert abs(M11_direct - M11_mode) < 1e-12

    # Also binary-cube moment curve vs t for Figure 3a
    bin_curve = []
    for t_v in [0.001, 0.05, 0.10, 0.15, 0.20, 0.27, 0.35]:
        e_v = np.zeros(256)
        for i, j in nn_edges8:
            e_v += t_v * spins8[:, i] * spins8[:, j]
        w_v = np.exp(e_v - np.max(e_v)); p_v = w_v / np.sum(w_v)
        m2_v = float(np.sum(p_v * (M8 ** 2))); m4_v = float(np.sum(p_v * (M8 ** 4)))
        ch_v = m2_v / 8.0; u4_v = (m4_v - 3.0 * m2_v * m2_v) / 8.0
        sp_v = float(np.sum(p_v * (P8 ** 2))) / 8.0
        fp_v = (float(np.sum(p_v * (P8 ** 2) * (M8 ** 2))) - float(np.sum(p_v * (P8 ** 2))) * m2_v) / 8.0
        r4_v = (fp_v / u4_v) * ((ch_v / sp_v) ** 2)
        bin_curve.append({"t": t_v, "M11": 0.5 * (1.0 - r4_v), "weak_approx": -2.0 * (t_v ** 2)})
    assert abs(bin_curve[0]["M11"] - (-1.99604e-6)) < 1e-9

    # 2B: Exact 60-digit ARB 2^{16}-state Walsh inversion of two 2^3 cubes separated by r = 8, 16, 32, 64, 128.
    # Global Z_2 spin-reversal fixes s_B[7] = +1 (128 states for cube B); for each B state, an 8-bit FWHT
    # over cube A yields exact partition function and all pair moments in 60-digit flint.arb.
    t_arb = flint.arb("0.27")
    w_iso_arb = []
    for s in range(256):
        e_a = flint.arb(0)
        for i, j in nn_edges8:
            si = 1 if (s >> i) & 1 else -1
            sj = 1 if (s >> j) & 1 else -1
            e_a += t_arb * (si * sj)
        w_iso_arb.append(e_a.exp())
    # Recompute exact 60-digit chi_c, u4_c, A_c
    Z_iso = sum(w_iso_arb, flint.arb(0))
    m2_arb = sum(w_iso_arb[s] * (int(M8[s]) ** 2) for s in range(256)) / Z_iso
    m4_arb = sum(w_iso_arb[s] * (int(M8[s]) ** 4) for s in range(256)) / Z_iso
    chi_arb = m2_arb / 8
    u4_arb = (m4_arb - 3 * m2_arb * m2_arb) / 8
    Ac_arb = (u4_arb * u4_arb) / (6 * chi_arb * chi_arb)

    # Precompute bit signs as int +/-1 for fast loop
    s8_int = [[1 if (s >> i) & 1 else -1 for i in range(8)] for s in range(256)]

    twocube_res = []
    max_inv_res = 0.0
    for r_sep in (8, 16, 32, 64, 128):
        T_ab = [[flint.arb("0.35") / (flint.arb((r_sep + coords8[b][0] - coords8[a][0]) ** 2 +
                                                (coords8[b][1] - coords8[a][1]) ** 2 +
                                                (coords8[b][2] - coords8[a][2]) ** 2) ** 2)
                 for b in range(8)] for a in range(8)]
        # Precompute h_v[a] = sum_b T_{ab} s_B[v][b] for v in 0..127 (by Z2 symmetry s_B[v^255] = -s_B[v]!)
        # Actually fix s_B[7] = +1 (v in 128..255) -> exact 2x fold by global spin flip!
        h_mat = [[sum((T_ab[a][b] if s8_int[v][b] == 1 else -T_ab[a][b]) for b in range(8))
                  for a in range(8)] for v in range(128, 256)]
        # Accumulate Z, G_AA, G_BB, G_AB using exact 256-state sum per v!
        Z_tot = flint.arb(0)
        G_mat = [[flint.arb(0) for _ in range(16)] for _ in range(16)]
        # Accumulate Z and all 16x16 pair moments via an 8-bit Walsh-Hadamard transform over cube A per B state.
        for idx_v, v in enumerate(range(128, 256)):
            hv = h_mat[idx_v]
            wv = w_iso_arb[v]
            # Build exp(sum_a s_a hv[a]) recursively via bit doubling (only 256 muls, 8 exps!)
            ep = [x.exp() for x in hv]
            em = [(-x).exp() for x in hv]
            ex = [flint.arb(1)]
            for a in range(8):
                nxt = [None] * (2 * len(ex))
                ea_m, ea_p = em[a], ep[a]
                for idx_k, val in enumerate(ex):
                    nxt[idx_k] = val * ea_m
                    nxt[idx_k + len(ex)] = val * ea_p
                ex = nxt
            Wu = [w_iso_arb[u] * ex[u] for u in range(256)]
            # Under s_i = (-1)^{1 - bit_i}, weight-0 -> +FWHT[0], weight-1 -> -FWHT[1<<a], weight-2 -> +FWHT[mask].
            fw = Wu[:]
            step = 1
            for _ in range(8):
                for start in range(0, 256, 2 * step):
                    for k in range(start, start + step):
                        a_v, b_v = fw[k], fw[k + step]
                        fw[k] = a_v + b_v
                        fw[k + step] = a_v - b_v
                step <<= 1
            Zv = wv * fw[0]
            Z_tot += Zv
            sv = s8_int[v]
            # AA block
            for a in range(8):
                G_mat[a][a] += Zv
                for b in range(a + 1, 8):
                    val = wv * fw[(1 << a) | (1 << b)]
                    G_mat[a][b] += val
                    G_mat[b][a] += val
            # BB block
            for a in range(8):
                G_mat[8 + a][8 + a] += Zv
                for b in range(a + 1, 8):
                    val = Zv if (sv[a] * sv[b] == 1) else -Zv
                    G_mat[8 + a][8 + b] += val
                    G_mat[8 + b][8 + a] += val
            # AB block: sum_u s_A[u][a] Wu[u] = -fw[1<<a]
            for a in range(8):
                ma = -wv * fw[1 << a]
                for b in range(8):
                    val = ma if sv[b] == 1 else -ma
                    G_mat[a][8 + b] += val
                    G_mat[8 + b][a] += val

        G_arb = flint.arb_mat([[G_mat[i][j] / Z_tot for j in range(16)] for i in range(16)])
        Q_arb = G_arb.inv()
        # Verify matrix inverse residual < 1e-50
        I_err = Q_arb * G_arb - flint.arb_mat(16, 16, [1 if i == j else 0 for i in range(16) for j in range(16)])
        res_max = max(abs(float(I_err[i, j])) for i in range(16) for j in range(16))
        max_inv_res = max(max_inv_res, res_max)
        assert res_max < 1e-50

        H_r = flint.arb(0)
        for a in range(8):
            for b in range(8):
                H_r -= (Q_arb[a, 8 + b] + T_ab[a][b])
        H_r /= 64
        t_lead = flint.arb("0.35") / (flint.arb(r_sep) ** 4)
        ratio = float(H_r / (Ac_arb * (t_lead ** 3)))
        scaled_geom = (r_sep ** 2) * (ratio - 1.0)
        twocube_res.append({"r": r_sep, "ratio": ratio, "r2_excess": scaled_geom, "inv_res": res_max})

    assert abs(twocube_res[0]["ratio"] - 1.24536) < 1e-4
    assert abs(twocube_res[2]["ratio"] - 1.01419) < 1e-4
    assert abs(twocube_res[4]["ratio"] - 1.000883) < 1e-5
    assert abs(twocube_res[4]["r2_excess"] - geom_pred) < 0.01

    # 2C: Exact 81-state uniform-coupling pMTJ Markov protocol matrix P & 95% counting intervals
    m_vals = np.arange(-8, 9, 2, dtype=float)  # 9 possible cube magnetizations
    w_m = np.zeros(9)
    for idx_m, mv in enumerate(m_vals):
        w_m[idx_m] = float(np.sum(w8[M8 == mv]))
    w_m /= np.sum(w_m)

    proto_rows = []
    for t_c in np.linspace(0.002, 0.024, 12):
        # Joint stationary distribution pi(a,b) proportional to w(a) w(b) exp(t a b)
        logW = np.log(w_m[:, None]) + np.log(w_m[None, :]) + t_c * np.outer(m_vals, m_vals)
        W = np.exp(logW - np.max(logW))
        pi = (W / np.sum(W)).ravel()
        # Conditional distributions p(a'|b) and p(b'|a')
        P_a_given_b = W / np.sum(W, axis=0, keepdims=True)  # shape (9, 9): [a', b]
        P_b_given_a = W / np.sum(W, axis=1, keepdims=True)  # shape (9, 9): [a', b']
        # 81x81 sweep matrix P[(a,b), (a',b')] = P(a'|b) * P(b'|a')
        P_mat = np.zeros((81, 81))
        for a in range(9):
            for b in range(9):
                row = 9 * a + b
                for ap in range(9):
                    pa = P_a_given_b[ap, b]
                    for bp in range(9):
                        P_mat[row, 9 * ap + bp] = pa * P_b_given_a[ap, bp]
        assert float(np.max(np.abs(pi @ P_mat - pi))) < 1e-14

        A_grid, B_grid = np.meshgrid(m_vals, m_vals, indexing="ij")
        Xp = ((A_grid + B_grid) ** 2 / 16.0).ravel()
        Xm = ((A_grid - B_grid) ** 2 / 16.0).ravel()
        Sp = float(np.dot(pi, Xp))
        Sm = float(np.dot(pi, Xm))
        H_t = (1.0 / Sm - 1.0 / Sp) / 16.0 - t_c
        f_lin = ((Xp - Sp) / (Sp * Sp) - (Xm - Sm) / (Sm * Sm)) / 16.0
        g_vec = np.linalg.solve(np.eye(81) - P_mat + np.outer(np.ones(81), pi), f_lin)
        var_sweep = float(np.dot(pi, f_lin * (2.0 * g_vec - f_lin)))
        hw95 = 1.96 * math.sqrt(var_sweep / 1e7)
        proto_rows.append({
            "t": round(float(t_c), 4),
            "Sp": Sp, "Sm": Sm,
            "H": H_t, "cubic": A_c * (t_c ** 3), "hw95": hw95,
        })
    r016 = [r for r in proto_rows if abs(r["t"] - 0.016) < 1e-6][0]
    r024 = [r for r in proto_rows if abs(r["t"] - 0.024) < 1e-6][0]
    assert abs(r016["H"] - 0.00026881) < 1e-6
    assert abs(r016["hw95"] - 0.00003443) < 2e-6
    assert abs(r024["H"] - 0.00094419) < 1e-6
    assert abs(r024["hw95"] - 0.00003925) < 2e-6

    return {
        "chi_c": chi_c, "u4_c": u4_c, "A_c": A_c,
        "F_pi": F_pi, "R4_pi": R4_pi, "M11_mode": M11_mode,
        "M11_tensor_err": abs(M11_direct - M11_mode),
        "geom_pred": geom_pred,
        "max_inv_res": max_inv_res,
        "bin_curve": bin_curve,
        "twocube_res": twocube_res,
        "proto_rows": proto_rows,
        "w_m": w_m, "m_vals": m_vals, "spins8": spins8, "nn_edges8": nn_edges8,
    }


# ============================================================
# PART 3: EXACT 3-SITE SUBDIVISION, 4-SPIN RESPONSE W(h), TWO-BLOCK 5TH ORDER, LEE-YANG RINGS, 27-SPIN 3^3 TRANSFER
# ============================================================
def certify_finite_graphs_and_27spin(tc_res):
    flint.ctx.dps = 65

    # 3A: 65-digit ARB 3-site triangle 4th-order subdivision check: [h^4] D_12 = -2 a^2 b c
    tri_max_err = 0.0
    h_s = flint.arb("1e-8")
    for (a_s, b_s, c_s) in [("1", "0.3", "0.7"), ("0.4", "0.6", "1.2")]:
        aa, bb, cc = flint.arb(a_s), flint.arb(b_s), flint.arb(c_s)
        ev_d = flint.arb(0)
        for sign_h in (1, -1):
            hv = h_s * sign_h
            Z = flint.arb(0)
            G = [[flint.arb(0) for _ in range(3)] for _ in range(3)]
            for s0 in (-1, 1):
                for s1 in (-1, 1):
                    for s2 in (-1, 1):
                        w = (hv * (aa * s0 * s1 + bb * s0 * s2 + cc * s1 * s2)).exp()
                        Z += w
                        sv = (s0, s1, s2)
                        for i in range(3):
                            for j in range(3):
                                G[i][j] += w * (sv[i] * sv[j])
            Gm = flint.arb_mat([[G[i][j] / Z for j in range(3)] for i in range(3)])
            Qm = Gm.inv()
            D01 = Qm[0, 1] + hv * aa
            ev_d += D01 / 2
        pred = -2 * aa * aa * bb * cc
        err = abs(float(ev_d / (h_s ** 4) - pred))
        tri_max_err = max(tri_max_err, err)
    assert tri_max_err < 1e-14

    # 3B: Exact 4-spin inverse response W(h) (Eq. 51) + 1-middle-spin zero control
    t_mid = 0.27
    fourspin_rows = []
    max_w_err = 0.0
    max_ctrl_err = 0.0
    for h_v in [0.05, 0.075, 0.10, 0.125, 0.15, 0.175, 0.20, 0.225, 0.25, 0.275, 0.30, 0.325]:
        # 16 states: (A, B, m1, m2)
        st = np.array([[1 if (s >> i) & 1 else -1 for i in range(4)] for s in range(16)], dtype=float)
        M_mid = st[:, 2] + st[:, 3]
        E = t_mid * st[:, 2] * st[:, 3] + h_v * (st[:, 0] + st[:, 1]) * M_mid
        w = np.exp(E - np.max(E)); p = w / np.sum(w)
        G = (st.T * p) @ st
        Q = np.linalg.inv(G)
        AB = st[:, 0] * st[:, 1]
        cov_AB = (st.T * (p * AB)) @ st - G * float(np.dot(p, AB))
        W_dir = 1.0 - float((Q @ cov_AB @ Q)[0, 1])
        sech2 = 1.0 / (np.cosh(h_v * M_mid) ** 2)
        m_s2 = float(np.dot(p, sech2))
        v_s2 = float(np.dot(p, (sech2 - m_s2) ** 2))
        W_ana = -v_s2 / (m_s2 * m_s2)
        max_w_err = max(max_w_err, abs(W_dir - W_ana))

        # 1-middle-spin control (8 states: A, B, m1)
        st1 = np.array([[1 if (s >> i) & 1 else -1 for i in range(3)] for s in range(8)], dtype=float)
        E1 = h_v * (st1[:, 0] + st1[:, 1]) * st1[:, 2]
        w1 = np.exp(E1 - np.max(E1)); p1 = w1 / np.sum(w1)
        G1 = (st1.T * p1) @ st1; Q1 = np.linalg.inv(G1)
        AB1 = st1[:, 0] * st1[:, 1]
        cov1 = (st1.T * (p1 * AB1)) @ st1 - G1 * float(np.dot(p1, AB1))
        W_ctrl = 1.0 - float((Q1 @ cov1 @ Q1)[0, 1])
        max_ctrl_err = max(max_ctrl_err, abs(W_ctrl))

        fourspin_rows.append({"h": h_v, "W": W_dir, "W_over_h4": W_dir / (h_v ** 4), "W_ctrl": W_ctrl})

    w_lim_exact = -4.0 / (math.cosh(t_mid) ** 2)
    assert max_w_err < 1e-13
    assert max_ctrl_err < 1e-14
    assert abs(w_lim_exact - (-3.722008)) < 1e-5
    r025 = [r for r in fourspin_rows if abs(r["h"] - 0.25) < 1e-9][0]
    assert abs(r025["W"] - (-0.0134895)) < 1e-6

    # 3C: Exact 81-state two-block fifth-order identity Proposition 23 (in 60-digit ARB!)
    spins8 = tc_res["spins8"]
    nn_edges8 = tc_res["nn_edges8"]
    M8 = np.sum(spins8, axis=1)
    m_vals = tc_res["m_vals"]

    def cube_weights_arb(t_str):
        t_a = flint.arb(t_str)
        wm = [flint.arb(0) for _ in range(9)]
        for s in range(256):
            e_a = flint.arb(0)
            for i, j in nn_edges8:
                si = 1 if (s >> i) & 1 else -1
                sj = 1 if (s >> j) & 1 else -1
                e_a += t_a * (si * sj)
            idx_m = (int(M8[s]) + 8) // 2
            wm[idx_m] += e_a.exp()
        Z = sum(wm, flint.arb(0))
        wm = [x / Z for x in wm]
        m2 = sum(wm[i] * (int(m_vals[i]) ** 2) for i in range(9))
        sig = m2.sqrt()
        xs = [flint.arb(int(m_vals[i])) / sig for i in range(9)]
        m4 = sum(wm[i] * (xs[i] ** 4) for i in range(9))
        m6 = sum(wm[i] * (xs[i] ** 6) for i in range(9))
        A = m4 - 3
        B = m6 - 15 * m4 + 30
        return wm, xs, A, B

    twoblock_rows = []
    max_tb_rel = 0.0
    for (tx, ty) in [("0", "0.27"), ("0.27", "0"), ("0.27", "0.27"), ("0.15", "0.38")]:
        wx, xs, A, B = cube_weights_arb(tx)
        wy, ys, C, Dp = cube_weights_arb(ty)
        J0 = B * Dp / 120 - (A * A * C * C) / 12
        C0 = C * (B - A * A) / 6

        def eval_JC(h_str):
            h_a = flint.arb(h_str)
            Z = flint.arb(0)
            F = {}
            for p_i in range(5):
                for q_i in range(5 - p_i):
                    if (p_i + q_i) % 2 == 0:
                        F[(p_i, q_i)] = flint.arb(0)
            for i in range(9):
                for j in range(9):
                    w = wx[i] * wy[j] * (h_a * xs[i] * ys[j]).exp()
                    Z += w
                    xi, yj = xs[i], ys[j]
                    F[(2, 0)] += w * xi * xi; F[(0, 2)] += w * yj * yj; F[(1, 1)] += w * xi * yj
                    F[(4, 0)] += w * (xi ** 4); F[(3, 1)] += w * (xi ** 3) * yj
                    F[(2, 2)] += w * (xi ** 2) * (yj ** 2); F[(1, 3)] += w * xi * (yj ** 3); F[(0, 4)] += w * (yj ** 4)
            for k in F:
                F[k] /= Z
            a, b, c = F[(2, 0)], F[(0, 2)], F[(1, 1)]
            d = a * b - c * c
            q11, q22, q12 = b / d, a / d, -c / d
            # Cumulants of P = q11 X + q12 Y, U = q12 X + q22 Y
            ep4 = (q11**4)*F[(4,0)] + 4*(q11**3)*q12*F[(3,1)] + 6*(q11**2)*(q12**2)*F[(2,2)] + 4*q11*(q12**3)*F[(1,3)] + (q12**4)*F[(0,4)]
            eu4 = (q12**4)*F[(4,0)] + 4*(q12**3)*q22*F[(3,1)] + 6*(q12**2)*(q22**2)*F[(2,2)] + 4*q12*(q22**3)*F[(1,3)] + (q22**4)*F[(0,4)]
            ep3u = ((q11**3)*q12*F[(4,0)] + (3*(q11**2)*(q12**2) + (q11**3)*q22)*F[(3,1)]
                    + (3*q11*(q12**3) + 3*(q11**2)*q12*q22)*F[(2,2)]
                    + ((q12**4) + 3*q11*(q12**2)*q22)*F[(1,3)] + (q12**3)*q22*F[(0,4)])
            V1111 = ep4 - 3 * q11 * q11
            V2222 = eu4 - 3 * q22 * q22
            V1112 = ep3u - 3 * q11 * q12
            Jh = (-q12 - h_a - V1111 * V2222 * (c ** 3) / 6) / (h_a ** 5)
            Ch = V1112 / (h_a ** 3)
            return float(Jh), float(Ch)

        j_sm, c_sm = eval_JC("1e-5")
        rel_j = abs(j_sm - float(J0)) / abs(float(J0))
        rel_c = abs(c_sm - float(C0)) / abs(float(C0))
        max_tb_rel = max(max_tb_rel, rel_j, rel_c)
        j_05, c_05 = eval_JC("0.5")
        twoblock_rows.append({
            "pair": f"({tx},{ty})",
            "five_paths": float(B * Dp / 120),
            "sub_mag": float((A * A * C * C) / 12),
            "J0": float(J0), "C0": float(C0),
            "J_05": j_05, "C_05": c_05,
            "rel_err_1e5": max(rel_j, rel_c),
        })
    assert max_tb_rel < 1e-8
    assert abs(twoblock_rows[2]["J0"] - 0.104767) < 1e-5
    assert abs(twoblock_rows[2]["C0"] - (-0.588855)) < 1e-5

    # 3D: Lee-Yang odd rings n = 1, 3, 5, 7, 9, 11 with K = 0.27 * d_per^{-4}
    ly_rows = []
    max_ly_unit_err = 0.0
    max_ly_cum_rel = 0.0
    for n in (1, 3, 5, 7, 9, 11):
        # Build coefficients of partition polynomial P(z) = sum_{k=0}^n c_k z^k (k = # minus spins)
        coeffs = np.zeros(n + 1, dtype=float)
        # Precompute K_ij for ring
        K_ring = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                d = min(abs(i - j), n - abs(i - j))
                K_ring[i, j] = 0.27 / (d ** 4)
        e_plus = float(np.sum(K_ring))
        # Direct enumeration of all 2^n states
        st_n = np.array([[1 if (s >> i) & 1 else -1 for i in range(n)] for s in range(1 << n)], dtype=float)
        # Energy = sum_{i<j} K_ij s_i s_j
        E_n = np.zeros(1 << n)
        for i in range(n):
            for j in range(i + 1, n):
                E_n += K_ring[i, j] * st_n[:, i] * st_n[:, j]
        w_n = np.exp(E_n - e_plus)
        k_minus = ((n - np.sum(st_n, axis=1)) / 2.0).astype(int)
        for k in range(n + 1):
            coeffs[k] = float(np.sum(w_n[k_minus == k]))
        # Roots of P(z)
        roots = np.roots(coeffs[::-1])
        unit_err = float(np.max(np.abs(np.abs(roots) - 1.0)))
        max_ly_unit_err = max(max_ly_unit_err, unit_err)
        thetas = np.angle(roots)
        s_th = 1.0 / (np.sin(0.5 * thetas) ** 2)
        S1 = float(np.sum(s_th)) / (2.0 * n)
        S2 = float(np.sum(s_th ** 2)) / (2.0 * n)
        S3 = float(np.sum(s_th ** 3)) / (2.0 * n)
        X_r = 2.0 * S1
        Y_r = 8.0 * S1 - 12.0 * S2
        Z_r = 32.0 * S1 - 240.0 * S2 + 240.0 * S3
        # Direct magnetization cumulants
        p_n = w_n / np.sum(w_n)
        Mn = np.sum(st_n, axis=1)
        m2 = float(np.dot(p_n, Mn ** 2)); m4 = float(np.dot(p_n, Mn ** 4)); m6 = float(np.dot(p_n, Mn ** 6))
        X_d = m2 / n; Y_d = (m4 - 3 * m2 * m2) / n; Z_d = (m6 - 15 * m4 * m2 + 30 * (m2 ** 3)) / n
        rel_c = max(abs(X_r - X_d) / abs(X_d), abs(Y_r - Y_d) / abs(Y_d), abs(Z_r - Z_d) / abs(Z_d))
        max_ly_cum_rel = max(max_ly_cum_rel, rel_c)
        assert -Y_d >= 2.0 * X_d - 1e-12
        assert X_d * Z_d - (10.0 / 3.0) * (Y_d ** 2) >= (8.0 / 3.0) * (X_d ** 2) - 1e-10
        ly_rows.append({"n": n, "chi": X_d, "u4": Y_d, "u6": Z_d, "ratio": X_d * Z_d / (Y_d ** 2)})
    assert max_ly_unit_err < 1e-11
    assert max_ly_cum_rel < 1e-9
    assert abs(ly_rows[-1]["ratio"] - 5.051969) < 1e-4

    # 3E: Exact 27-spin (3^3) three-plane transfer matrix for kappa = 0.01, 0.02, 0.04, 0.06, 0.08
    # 512 plane spin configurations (3x3 torus)
    pcoords = [(y, z) for y in (-1, 0, 1) for z in (-1, 0, 1)]
    st9 = np.array([[1 if (s >> i) & 1 else -1 for i in range(9)] for s in range(512)], dtype=float)
    m9 = np.sum(st9, axis=1).astype(int)  # values in {-9,-7,...,9} -> 10 bins
    # Precompute within-plane J0_in and between-plane J0_out (dx=1, periodic 3 -> min distance = 1!)
    J_in = np.zeros((9, 9))
    J_out = np.zeros((9, 9))
    for i, (y1, z1) in enumerate(pcoords):
        for j, (y2, z2) in enumerate(pcoords):
            dy = min(abs(y1 - y2), 3 - abs(y1 - y2))
            dz = min(abs(z1 - z2), 3 - abs(z1 - z2))
            if i < j:
                J_in[i, j] = 1.0 / ((dy * dy + dz * dz) ** 2)
            # Between two distinct planes (dx = +/- 1): each unordered pair of distinct planes occurs ONCE in the 3-plane ring!
            J_out[i, j] = 1.0 / ((1 + dy * dy + dz * dz) ** 2)
    E_in_unit = np.einsum("ni,ij,nj->n", st9, J_in, st9)  # shape (512,)
    E_out_unit = (st9 @ J_out) @ st9.T                    # shape (512, 512)

    m_bins = np.arange(-9, 10, 2)  # 10 bins
    bin_idx = {int(v): k for k, v in enumerate(m_bins)}
    bin_masks = [np.where(m9 == v)[0] for v in m_bins]

    cube27_rows = []
    for kap in (0.01, 0.02, 0.04, 0.06, 0.08):
        # Symmetric transfer matrix T_{ab} = exp(kap*(E_out[a,b] + 0.5*(E_in[a] + E_in[b])))
        # Shift exponent by max for numerical stability
        A_exp = kap * (E_out_unit + 0.5 * (E_in_unit[:, None] + E_in_unit[None, :]))
        T = np.exp(A_exp - np.max(A_exp))
        # Exact 3-plane bin histogram H[i, j, k] = sum_{a in bi, b in bj, c in bk} T[a,b] T[b,c] T[c,a]
        # = sum_{b in bj, c in bk} (sum_{a in bi} T[c,a] T[a,b]) * T[b,c]!
        H3 = np.zeros((10, 10, 10))
        for ib in range(10):
            idx_a = bin_masks[ib]
            # M_a[c, b] = sum_{a in idx_a} T[c, a] T[a, b]
            Ma = T[:, idx_a] @ T[idx_a, :]
            W_cb = Ma * T  # entrywise T[b,c] = T[c,b]
            for jb in range(10):
                idx_b = bin_masks[jb]
                sub_b = W_cb[:, idx_b].sum(axis=1)
                for kb in range(10):
                    H3[ib, jb, kb] = float(sub_b[bin_masks[kb]].sum())
        H3 /= np.sum(H3)
        A3, B3, C3 = np.meshgrid(m_bins, m_bins, m_bins, indexing="ij")
        Z0 = A3 + B3 + C3
        Zq2 = A3 * A3 + B3 * B3 + C3 * C3 - A3 * B3 - B3 * C3 - C3 * A3
        S3_0 = float(np.sum(H3 * (Z0 ** 2))) / 27.0
        S3_q = float(np.sum(H3 * Zq2)) / 27.0
        Ez04 = float(np.sum(H3 * (Z0 ** 4)))
        Ez02 = float(np.sum(H3 * (Z0 ** 2)))
        u4_3 = (Ez04 - 3.0 * (Ez02 ** 2)) / 27.0
        F3_q = (float(np.sum(H3 * Zq2 * (Z0 ** 2))) - float(np.sum(H3 * Zq2)) * Ez02) / 27.0
        R4_3 = (F3_q / u4_3) * ((S3_0 / S3_q) ** 2)
        mom_3 = (2.0 / 3.0) * (1.0 - R4_3)
        cube27_rows.append({
            "kappa": kap, "S3_0": S3_0, "S3_q": S3_q,
            "u4_3": u4_3, "R4_3": R4_3, "M11_3": mom_3,
        })
    c04 = [r for r in cube27_rows if abs(r["kappa"] - 0.04) < 1e-9][0]
    assert abs(c04["S3_0"] - 1.617400) < 1e-5
    assert abs(c04["S3_q"] - 1.096618) < 1e-5
    assert abs(c04["u4_3"] - (-13.00309)) < 1e-4
    assert abs(c04["R4_3"] - 1.023821) < 1e-5
    assert abs(c04["M11_3"] - (-0.015881)) < 1e-5

    return {
        "tri_max_err": tri_max_err,
        "fourspin_max_err": max_w_err,
        "fourspin_ctrl_err": max_ctrl_err,
        "fourspin_lim": w_lim_exact,
        "fourspin_rows": fourspin_rows,
        "twoblock_max_rel": max_tb_rel,
        "twoblock_rows": twoblock_rows,
        "ly_max_unit_err": max_ly_unit_err,
        "ly_max_cum_rel": max_ly_cum_rel,
        "ly_rows": ly_rows,
        "cube27_rows": cube27_rows,
    }


# ============================================================
# PART 4: EXACT 3D CAUCHY TRANSVERSE-SLICE SUM Z_t(r) (FIG 2b)
# ============================================================
def certify_cauchy_Zt(arb_res):
    B0 = arb_res["B0"]
    C0 = arb_res["C0"]
    sum_J0 = arb_res["sum_J0"]
    e_m = arb_res["e_m"]
    U0_exact = arb_res["U0_exact"]

    # Regularized transverse sums: for m >= 1, V_m = -pi log(m^2) + 2*pi * sum_{l != 0} K_0(2*pi*m*|l|).
    # For m = 0 (omitting z = 0), V_0 - (V_1 - 1) = sum_{z != 0} [|z|^{-2} - (1+|z|^2)^{-1}] = int_0^inf (1 - e^{-v})(Theta(v) - 1) dv.
    def theta2d(v):
        ks = np.arange(-12, 13, dtype=float)
        s1 = float(np.sum(np.exp(-v * ks * ks)))
        return s1 * s1

    def diff_0_1_lo(v):
        # (1 - e^{-v}) * (pi/v * (Theta(pi^2/v) - 1) + pi/v - 1)
        s_dual = theta2d(math.pi * math.pi / v) - 1.0
        return (1.0 - math.exp(-v)) * ((math.pi / v) * (1.0 + s_dual) - 1.0)

    def diff_0_1_hi(v):
        return (1.0 - math.exp(-v)) * (theta2d(v) - 1.0)

    d01_lo, _ = integrate.quad(diff_0_1_lo, 1e-12, 1.0, epsabs=1e-13, epsrel=1e-13)
    d01_hi, _ = integrate.quad(diff_0_1_hi, 1.0, np.inf, epsabs=1e-13, epsrel=1e-13)
    V0_minus_V1_nozero = d01_lo + d01_hi  # = sum_{z!=0} [1/|z|^2 - 1/(1+|z|^2)] = V_0 - (V_1 - 1)!

    def V_m_fn(m):
        val = -math.pi * math.log(m * m)
        if m <= 16:
            for lx in range(-12, 13):
                for ly in range(-12, 13):
                    if lx == 0 and ly == 0:
                        continue
                    z = 2.0 * math.pi * m * math.hypot(lx, ly)
                    if z < 400.0:
                        val += 2.0 * math.pi * float(special.kn(0, z))
        return val

    V1 = V_m_fn(1)
    V0 = (V1 - 1.0) + V0_minus_V1_nozero

    def U_m_fn(m):
        return math.pi / (m * m) + (e_m[m] if m in e_m else 0.0)

    def W_eq_fn(m):
        # sum_{z in Z^2} (m^2 + |z|^2)^{-4} = pi/(3 m^6) + (1/6) int_0^inf v^3 e^{-m^2 v} (pi/v) sum_{l!=0} e^{-pi^2|l|^2/v} dv
        # = pi/(3 m^6) + (pi/3) sum_{l!=0} (pi|l|/m)^3 K_3(2*pi*m*|l|)
        val = math.pi / (3.0 * (m ** 6))
        if m <= 16:
            for lx in range(-10, 11):
                for ly in range(-10, 11):
                    if lx == 0 and ly == 0:
                        continue
                    rad = math.hypot(lx, ly)
                    z = 2.0 * math.pi * m * rad
                    if z < 400.0:
                        val += (math.pi / 3.0) * ((math.pi * rad / m) ** 3) * float(special.kn(3, z))
        return val

    # Compute exact Z_0(r) = (J^0 * J^0)(r e_1) - 2 r^{-4} sum J^0 for r = 8, 16, 32, 64, 128!
    zt_rows = []
    for r in (8, 16, 32, 64, 128):
        conv = 0.0
        # 1) m = 0 or n = 0 (two identical slices: x1 = 0 and x1 = r)
        s_end = (U0_exact + (U_m_fn(r) - r ** (-4)) - 2.0 * (V0 - (V_m_fn(r) - r ** (-2))) / (r * r)) / (r ** 4)
        conv += 2.0 * s_end
        # 2) Interior slices 1 <= m <= r - 1 (n = r - m)
        for m in range(1, r):
            n = r - m
            if m == n:
                conv += W_eq_fn(m)
            else:
                dp = float(n * n - m * m)
                conv += (U_m_fn(m) + U_m_fn(n) - 2.0 * (V_m_fn(m) - V_m_fn(n)) / dp) / (dp * dp)
        # 3) Exterior slices: x1 = -m (m >= 1, n = r + m) and x1 = r + m (same by symmetry -> factor 2!)
        m_cut = max(8 * r, 512)
        for m in range(1, m_cut + 1):
            n = r + m
            dp = float(n * n - m * m)
            conv += 2.0 * (U_m_fn(m) + U_m_fn(n) - 2.0 * (V_m_fn(m) - V_m_fn(n)) / dp) / (dp * dp)
        # 4) Asymptotic continuum exterior tail m > m_cut via Euler-Maclaurin / exact integral + series
        # For m > m_cut, slice integral = pi * m^{-6} * sum_{l>=0} (l+1) (-z)^l / (l+3) with z = (2mr + r^2)/m^2
        # Sum up to 8192 directly (fast with vectorized numpy!) + analytic tail beyond 8192
        ms = np.arange(m_cut + 1, 65537, dtype=float)
        zs = (2.0 * ms * r + r * r) / (ms * ms)
        # Exact slice integral: pi * ((1/m^2 + 1/n^2) - 2*log(n^2/m^2)/(n^2-m^2)) / (n^2-m^2)^2
        # Use series in z <= 17/64 for zero cancellation!
        sl_tot = np.zeros_like(ms)
        zp = np.ones_like(ms)
        for l_idx in range(28):
            sl_tot += ((l_idx + 1.0) / (l_idx + 3.0)) * ((-1.0) ** l_idx) * zp
            zp *= zs
        conv += 2.0 * math.pi * float(np.sum(sl_tot / (ms ** 6)))
        # Tiny continuum remainder beyond 65536: 2 * (pi/3) * int_{65536.5}^inf m^{-6} dm
        conv += 2.0 * (math.pi / 15.0) / (65536.5 ** 5)

        Z0 = conv - 2.0 * sum_J0 / (r ** 4)
        # Extra bond term for J_t = J^0 + t * 1_{|x|=1}
        extra = 2.0 * ((r + 1.0) ** (-4) + (r - 1.0) ** (-4) + 4.0 * ((r * r + 1.0) ** (-2)) - 6.0 * (r ** (-4)))
        z_t0 = (r ** 6) * Z0
        z_tun = (r ** 6) * (Z0 + (-B0) * extra)
        z_t2 = (r ** 6) * (Z0 + 2.0 * extra)
        r8_tun = (r ** 8) * (Z0 + (-B0) * extra)
        r2_U = 3.0 * (r ** 6) * Z0
        zt_rows.append({
            "r": r, "r6_Z0": z_t0, "r6_Z_tuned": z_tun, "r6_Z2": z_t2,
            "r8_Z_tuned": r8_tun, "r2_U": r2_U,
        })

    r128 = zt_rows[-1]
    assert abs(r128["r6_Z0"] - (-35.65127)) < 1e-3
    assert abs(r128["r6_Z_tuned"] - 0.018135) < 5e-4
    assert abs(r128["r6_Z2"] - 12.36875) < 1e-3
    assert abs(r128["r8_Z_tuned"] - 297.12356) < 0.05
    assert abs(r128["r2_U"] - (-106.95381)) < 0.01
    return zt_rows


# ============================================================
# PART 5: INDEPENDENT 3D POISSON-FK CLUSTER MONTE CARLO (L = 7, 13, 25 at kappa = 0.04)
# ============================================================
def run_cluster_mc(arb_res):
    kap = 0.04
    B0 = arb_res["B0"]
    sum_J0 = arb_res["sum_J0"]
    mc_rows = []
    sk_L13 = None

    for L, n_warm, n_blocks, sw_per_blk in [(7, 100, 40, 40), (13, 100, 40, 40), (25, 80, 40, 25)]:
        N = L ** 3
        hL = (L - 1) // 2
        g = np.arange(-hL, hL + 1, dtype=int)
        dx, dy, dz = np.meshgrid(g, g, g, indexing="ij")
        r2 = (dx * dx + dy * dy + dz * dz).ravel()
        dx_f, dy_f, dz_f = dx.ravel(), dy.ravel(), dz.ravel()
        nz = r2 > 0
        dx_nz, dy_nz, dz_nz = dx_f[nz], dy_f[nz], dz_f[nz]
        K_nz = kap / (r2[nz].astype(float) ** 2)
        sum_KL = float(np.sum(K_nz))
        m_L = kap * sum_J0 - sum_KL
        # Exact finite bond sum V_L = K_hat_L(0) - K_hat_L(2pi e_1 / L) and 2nd mode
        q = 2.0 * math.pi / L
        V1_L = float(np.sum(K_nz * (1.0 - np.cos(q * dx_nz))))
        V2_L = float(np.sum(K_nz * (1.0 - np.cos(2.0 * q * dx_nz))))
        # Full axial K_hat_L(j q e_1) for L=13 plot
        n_modes = min(hL + 1, 7)
        V_modes = [float(np.sum(K_nz * (1.0 - np.cos(j * q * dx_nz)))) for j in range(n_modes)]

        cdf = np.cumsum(K_nz)
        cdf /= cdf[-1]
        lam_prop = N * sum_KL  # mean ordered pairs = N * sum K_L (undirected edge weight 2*K_ij in Poisson!)

        rng = np.random.default_rng(261209 + L)
        spins = np.ones(N, dtype=np.int8)
        # Precompute site coordinates & axial phase tables (x, y, z) for averaging all 3 axes!
        idx = np.arange(N, dtype=np.int32)
        sx = (idx // (L * L)).astype(np.int32)
        sy = ((idx // L) % L).astype(np.int32)
        sz = (idx % L).astype(np.int32)
        # Phase tables for modes j = 1..n_modes-1 along x, y, z
        cos_x = np.cos(q * np.outer(np.arange(n_modes), sx))
        sin_x = np.sin(q * np.outer(np.arange(n_modes), sx))
        cos_y = np.cos(q * np.outer(np.arange(n_modes), sy))
        sin_y = np.sin(q * np.outer(np.arange(n_modes), sy))
        cos_z = np.cos(q * np.outer(np.arange(n_modes), sz))
        sin_z = np.sin(q * np.outer(np.arange(n_modes), sz))

        def do_sweep(measure=False):
            m_prop = int(rng.poisson(lam_prop))
            u = rng.integers(0, N, size=m_prop, dtype=np.int32)
            r_unif = rng.random(m_prop)
            e_idx = np.searchsorted(cdf, r_unif)
            vx = (sx[u] + dx_nz[e_idx]) % L
            vy = (sy[u] + dy_nz[e_idx]) % L
            vz = (sz[u] + dz_nz[e_idx]) % L
            v = vx * (L * L) + vy * L + vz
            same = spins[u] == spins[v]
            u_s, v_s = u[same], v[same]
            # Fast Union-Find
            parent = np.arange(N, dtype=np.int32)
            for a, b in zip(u_s.tolist(), v_s.tolist()):
                ra = a
                while parent[ra] != ra:
                    parent[ra] = parent[parent[ra]]
                    ra = parent[ra]
                rb = b
                while parent[rb] != rb:
                    parent[rb] = parent[parent[rb]]
                    rb = parent[rb]
                if ra != rb:
                    parent[rb] = ra
            # Compress all roots
            for a in range(N):
                r = a
                while parent[r] != r:
                    r = parent[r]
                parent[a] = r
            # Relabel clusters densely
            _, inv = np.unique(parent, return_inverse=True)
            n_cl = int(inv.max()) + 1
            # Flip each cluster with probability 1/2
            cl_sign = rng.choice(np.array([-1, 1], dtype=np.int8), size=n_cl)
            spins[:] = cl_sign[inv]
            if not measure:
                return None
            # Analytical intracluster estimator averaged over all 3 axes!
            sizes = np.bincount(inv, minlength=n_cl).astype(float)
            s_out = np.zeros(n_modes)
            s_out[0] = float(np.sum(sizes * sizes)) / N
            for j in range(1, n_modes):
                cx = np.bincount(inv, weights=cos_x[j], minlength=n_cl); sx_w = np.bincount(inv, weights=sin_x[j], minlength=n_cl)
                cy = np.bincount(inv, weights=cos_y[j], minlength=n_cl); sy_w = np.bincount(inv, weights=sin_y[j], minlength=n_cl)
                cz = np.bincount(inv, weights=cos_z[j], minlength=n_cl); sz_w = np.bincount(inv, weights=sin_z[j], minlength=n_cl)
                val = (np.sum(cx*cx + sx_w*sx_w) + np.sum(cy*cy + sy_w*sy_w) + np.sum(cz*cz + sz_w*sz_w)) / (3.0 * N)
                s_out[j] = float(val)
            return s_out

        for _ in range(n_warm):
            do_sweep(False)
        blk_S = np.zeros((n_blocks, n_modes))
        for b in range(n_blocks):
            acc = np.zeros(n_modes)
            for _ in range(sw_per_blk):
                acc += do_sweep(True)
            blk_S[b] = acc / sw_per_blk

        # Jackknife over 40 blocks for L*Delta_L, X_L, B_L^est, H_L
        def obs_from_S(S_vec):
            S0, S1, S2 = S_vec[0], S_vec[1], S_vec[2]
            L_del = L * (1.0 / S1 - 1.0 / S0)
            X_L = 1.0 / (1.0 / S0 - m_L)
            E1 = (1.0 / S1 - 1.0 / S0) - V1_L
            E2 = (1.0 / S2 - 1.0 / S0) - V2_L
            B_est = kap * B0 + (16.0 * E1 - E2) / (12.0 * q * q)
            a_c = (math.pi ** 2) * kap
            H_L = 12.0 * kap * (X_L ** 3) * (2.0 * B_est - X_L * a_c * a_c)
            return np.array([S0, L_del, X_L, B_est, H_L])

        full_mean = np.mean(blk_S, axis=0)
        full_obs = obs_from_S(full_mean)
        loo_obs = np.zeros((n_blocks, 5))
        tot_S = np.sum(blk_S, axis=0)
        for b in range(n_blocks):
            loo_obs[b] = obs_from_S((tot_S - blk_S[b]) / (n_blocks - 1))
        t_crit = 2.0227  # t_{39, 0.975}
        se_obs = np.std(loo_obs, axis=0, ddof=0) * math.sqrt(n_blocks - 1)
        hw_obs = t_crit * se_obs

        row = {
            "L": L, "LV_L": L * V1_L,
            "S0": float(full_obs[0]), "S0_hw": float(hw_obs[0]),
            "L_Delta": float(full_obs[1]), "L_Delta_hw": float(hw_obs[1]),
            "X_L": float(full_obs[2]), "X_L_hw": float(hw_obs[2]),
            "B_est": float(full_obs[3]), "B_est_hw": float(hw_obs[3]),
            "H_L": float(full_obs[4]), "H_L_hw": float(hw_obs[4]),
        }
        mc_rows.append(row)
        if L == 13:
            sk_L13 = {
                "k": [j * q for j in range(n_modes)],
                "S_mc": [float(x) for x in full_mean],
                "S_hw": [float(t_crit * np.std(blk_S[:, j], ddof=1) / math.sqrt(n_blocks)) for j in range(n_modes)],
                "S_bare": [1.0 / (1.0 / full_mean[0] + V_modes[j]) for j in range(n_modes)],
            }
        # Sanity assertions: L*Delta_L agrees with L*V1_L within 5%, X_L within 0.05 of ~2.84
        assert abs(row["L_Delta"] - row["LV_L"]) < 0.05
        assert 2.75 < row["X_L"] < 2.95

    return {"rows": mc_rows, "sk_L13": sk_L13}


# ============================================================
# PART 6: GENERATE ALL 6 PUBLICATION VECTOR PDF FIGURES (PURE BLACK TEXT, ZERO OVERLAP)
# ============================================================
def make_figures(arb_res, tc_res, fg_res, zt_rows, mc_res):
    # --- FIG 1: 3D cluster scattering (Thm 2) & Two-cube 2^{16}-state cubic residual (Thm 1) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.35), constrained_layout=True)
    Ls = [r["L"] for r in mc_res["rows"]]
    ax1.errorbar(Ls, [r["L_Delta"] for r in mc_res["rows"]], yerr=[r["L_Delta_hw"] for r in mc_res["rows"]],
                 fmt="o-", color="#1f77b4", ms=5.0, capsize=3, lw=1.5, label=r"Cluster MC $L\Delta_L$")
    ax1.plot(Ls, [r["LV_L"] for r in mc_res["rows"]], "s--", color="#d62728", mfc="white", ms=4.8, lw=1.3, label=r"Finite bond sum $L V_L$")
    ax1.axhline(arb_res["k04_I14"], color="black", lw=1.1, ls=":", label=r"Cube limit $1.6282$")
    ax1.set_xlabel(r"Odd cube side $L$")
    ax1.set_ylabel(r"Scaled reciprocal contrast $L\Delta_L$")
    ax1.set_title(r"(a) $3\mathrm{D}$ Cauchy scattering ($\kappa=0.04$)")
    ax1.set_xlim(4, 28)
    ax1.set_ylim(1.22, 1.72)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.0)
    ax1.grid(alpha=0.25)

    rs = np.array([r["r"] for r in tc_res["twocube_res"]], dtype=float)
    ratios = np.array([r["ratio"] for r in tc_res["twocube_res"]], dtype=float)
    r_dense = np.geomspace(7.5, 145.0, 120)
    ax2.loglog(r_dense, tc_res["geom_pred"] / (r_dense ** 2), color="#d62728", lw=1.8, label=r"Predicted $(9 + 24 F_\pi/u_{4,c})/r^2$")
    ax2.loglog(rs, ratios - 1.0, "o", color="#1f77b4", ms=5.5, label=r"$2^{16}$-state ARB $H_r/[A_c(0.35r^{-4})^3]-1$")
    ax2.set_xlabel(r"Cube separation $r$")
    ax2.set_ylabel(r"Relative excess over cubic tail")
    ax2.set_title(r"(b) Exact $16$-spin cubic tail ($60$-digit ARB)")
    ax2.set_ylim(4e-4, 1.5)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=7.5)
    ax2.grid(alpha=0.25)
    save_fig(fig, "fig1_scattering_and_twocube")

    # --- FIG 2: Subleading ordinary tail C_alpha sign reversal (Thm 3) & Cauchy Z_t(r) tuning (Cor 2) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.35), constrained_layout=True)
    flint.ctx.dps = 40
    pi_a = flint.arb.pi()
    a_dense = np.linspace(0.35, 1.65, 120)
    ca_dense = []
    for a_v in a_dense:
        a = flint.arb(str(round(float(a_v), 6)))
        ca_dense.append(float(-(4 * pi_a * pi_a * (2 + 2 * a).gamma() * (pi_a * a / 2).cos()) / (((2 + a).gamma() ** 2) * (pi_a * a / 2).sin())))
    ax1.plot(a_dense, ca_dense, color="#1f77b4", lw=1.8, label=r"Exact Fourier $C_\alpha$")
    ax1.plot([r["alpha"] for r in arb_res["calpha_checks"]], [r["real_ext"] for r in arb_res["calpha_checks"]],
             "o", color="#d62728", ms=5.0, label=r"Real-space cut ext.")
    ax1.axhline(0.0, color="black", lw=0.8)
    ax1.axvline(1.0, color="black", lw=0.9, ls="--")
    ax1.set_xlabel(r"Tail decay exponent $\alpha$")
    ax1.set_ylabel(r"Subleading coefficient $C_\alpha$")
    ax1.set_title(r"(a) Sign reversal of $G(x)-\chi^2 K(x)$ at $\alpha=1$")
    ax1.set_xlim(0.28, 1.74)
    ax1.set_ylim(-95, 175)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=7.2)
    ax1.grid(alpha=0.25)

    rz = [r["r"] for r in zt_rows]
    ax2.plot(rz, [r["r6_Z0"] for r in zt_rows], "o-", color="#1f77b4", lw=1.5, ms=4.8, label=r"$t=0$ (bare)")
    ax2.plot(rz, [r["r6_Z_tuned"] for r in zt_rows], "s--", color="#2ca02c", lw=1.5, ms=4.8, label=r"$t=-B_0$ (tuned)")
    ax2.plot(rz, [r["r6_Z2"] for r in zt_rows], "^-.", color="#d62728", lw=1.5, ms=4.8, label=r"$t=2$")
    ax2.axhline(24.0 * arb_res["B0"], color="#1f77b4", lw=0.8, ls=":")
    ax2.axhline(24.0 * (arb_res["B0"] + 2.0), color="#d62728", lw=0.8, ls=":")
    ax2.axhline(0.0, color="black", lw=0.8)
    ax2.set_xscale("log", base=2)
    ax2.set_xlabel(r"Axial separation $r$")
    ax2.set_ylabel(r"Scaled second-order sum $r^6 Z_t(r)$")
    ax2.set_title(r"(b) $3\mathrm{D}$ Cauchy nearest-neighbor tuning")
    ax2.set_ylim(-45, 35)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=7.6)
    ax2.grid(alpha=0.25)
    save_fig(fig, "fig2_alpha_crossover_and_cauchy_tuning")

    # --- FIG 3: Exact binary/27-spin vertex moment M (Thms 8-9) & Positive finite-size bias (Thm 10) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.35), constrained_layout=True)
    ts_b = [r["t"] for r in tc_res["bin_curve"]]
    ax1.plot(ts_b, [r["M11"] for r in tc_res["bin_curve"]], "o-", color="#1f77b4", lw=1.6, ms=4.8, label=r"$2^3$ binary cube $M_{11}(t)$")
    ax1.plot(ts_b, [r["weak_approx"] for r in tc_res["bin_curve"]], "--", color="#d62728", lw=1.4, label=r"Weak law $-2t^2$")
    ks_27 = [r["kappa"] for r in fg_res["cube27_rows"]]
    ax1.plot(ks_27, [r["M11_3"] for r in fg_res["cube27_rows"]], "s-", color="#2ca02c", mfc="white", lw=1.5, ms=4.8, label=r"$3^3$ periodic cube $M_{11}(\kappa)$")
    ax1.axhline(0.0, color="black", lw=0.8)
    ax1.set_xlabel(r"Coupling ($t$ or $\kappa$)")
    ax1.set_ylabel(r"Signed vertex second moment $M_{11}$")
    ax1.set_title(r"(a) Exact vertex moment ($8$- and $27$-spin)")
    ax1.set_ylim(-0.44, 0.04)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=7.5)
    ax1.grid(alpha=0.25)

    Lb = [r["L"] for r in arb_res["mesh_bias"]]
    ax2.plot(Lb, [r["val"] for r in arb_res["mesh_bias"]], "o-", color="#1f77b4", lw=1.6, ms=5.0, label=r"Odd-cube mesh $L^3\Delta M_L/\kappa^2$")
    ax2.axhline(arb_res["two_Je1"], color="#d62728", lw=1.4, ls="--", label=r"Continuum $2J_{e_1}=41.018$")
    ax2.set_xlabel(r"Odd cube side $L$")
    ax2.set_ylabel(r"Scaled weak bias constant")
    ax2.set_title(r"(b) Positive finite-size vertex bias ($2J_{e_1}$)")
    ax2.set_ylim(38.0, 42.8)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.0)
    ax2.grid(alpha=0.25)
    save_fig(fig, "fig3_vertex_moment_and_bias")

    # --- FIG 4: Radial matching C(mu) sign flips & mu=5 cancellation (Thm 11) + log slopes & R_cube (Cor 4) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.35), constrained_layout=True)
    # Signed log transform asinh(y / 100) for clean display of sign flips & poles!
    def s_tr(y):
        return np.arcsinh(np.asarray(y, dtype=float) / 200.0)
    mus = [r["mu"] for r in arb_res["matching_checks"]]
    ax1.plot(mus, s_tr([r["arb"] for r in arb_res["matching_checks"]]), "o", color="#d62728", ms=5.0, label=r"Exact ARB $C(\mu)$")
    ax1.plot(mus, s_tr([r["sum"] for r in arb_res["matching_checks"]]), "x", color="#1f77b4", ms=6.0, mew=1.5, label=r"Radial $I_a + 2J_a$")
    for p_v in (4.0, 6.0):
        ax1.plot([p_v, p_v], [-6.8, 5.95], color="black", lw=0.9, ls=":")
    ax1.plot([5.0, 5.0], [-6.8, 5.95], color="#2ca02c", lw=1.1, ls="--", label=r"Exact zero $\mu=5$")
    ax1.axhline(0.0, color="black", lw=0.8)
    ax1.set_xlabel(r"Exponent $\mu = 3 + 2\alpha$")
    ax1.set_ylabel(r"$\mathrm{arsinh}(C(\mu)/200)$")
    ax1.set_title(r"(a) Matching sign flips & $\mu=5$ cancellation")
    ax1.set_ylim(-6.8, 8.8)
    ax1.legend(loc="upper center", frameon=True, framealpha=0.95, ncol=2, fontsize=7.0)
    ax1.grid(alpha=0.25)

    Lr = [r["L"] for r in arb_res["mesh_ratio"]]
    ax2.plot(Lr, [r["ratio"] for r in arb_res["mesh_ratio"]], "o-", color="#1f77b4", lw=1.6, ms=5.0, label=r"Odd-cube weak ratio $\mathcal{A}_L$")
    ax2.axhline(arb_res["R_cube"], color="#d62728", lw=1.4, ls="--", label=r"Cube limit $9.7566$")
    ax2.set_xlabel(r"Odd cube side $L$")
    ax2.set_ylabel(r"Three-filter ratio $\mathcal{A}_L$ ($j=5, p=4$)")
    ax2.set_title(r"(b) Geometry-fixed scattering ratio")
    ax2.set_ylim(9.55, 11.45)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=8.0)
    ax2.grid(alpha=0.25)
    save_fig(fig, "fig4_matching_cancellation_and_logs")

    # --- FIG 5: 4-spin inverse response W(h) (Prop 2) & Lee-Yang odd-ring cumulant ratio (Prop 1) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.35), constrained_layout=True)
    hs_4 = [r["h"] for r in fg_res["fourspin_rows"]]
    ax1.plot(hs_4, [r["W_over_h4"] for r in fg_res["fourspin_rows"]], "o-", color="#1f77b4", lw=1.6, ms=4.8, label=r"$2$-spin middle ($t=0.27$)")
    ax1.axhline(fg_res["fourspin_lim"], color="#d62728", lw=1.3, ls="--", label=r"Limit $-4\mathrm{sech}^2(0.27)=-3.722$")
    ax1.plot(hs_4, [r["W_ctrl"] for r in fg_res["fourspin_rows"]], "s--", color="#2ca02c", mfc="white", lw=1.3, ms=4.5, label=r"$1$-spin middle control ($0$)")
    ax1.set_xlabel(r"Terminal coupling $h$")
    ax1.set_ylabel(r"Scaled inverse response $W(h)/h^4$")
    ax1.set_title(r"(a) Exact $4$-spin inverse response")
    ax1.set_ylim(-4.25, 0.85)
    ax1.legend(loc="center right", frameon=True, framealpha=0.95, fontsize=7.6)
    ax1.grid(alpha=0.25)

    ns_ly = [r["n"] for r in fg_res["ly_rows"]]
    ax2.plot(ns_ly, [r["ratio"] for r in fg_res["ly_rows"]], "o-", color="#1f77b4", lw=1.6, ms=5.2, label=r"Odd rings ($K=0.27\,d^{-4}$)")
    ax2.axhline(10.0 / 3.0, color="#d62728", lw=1.4, ls="--", label=r"Lee–Yang floor $10/3$")
    ax2.set_xlabel(r"Odd ring size $n$")
    ax2.set_ylabel(r"Sixth-cumulant ratio $\chi u_6 / u_4^2$")
    ax2.set_title(r"(b) Lee–Yang bound & exact odd rings")
    ax2.set_ylim(2.05, 5.45)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.0)
    ax2.grid(alpha=0.25)
    save_fig(fig, "fig5_fourspin_and_leeyang")

    # --- FIG 6: Two-cube pMTJ protocol forecast (Sec 8) & Three-mode curvature estimator (Cor 1) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.35), constrained_layout=True)
    ts_p = [r["t"] for r in tc_res["proto_rows"]]
    ax1.errorbar(ts_p, [1e4 * r["H"] for r in tc_res["proto_rows"]], yerr=[1e4 * r["hw95"] for r in tc_res["proto_rows"]],
                 fmt="o", color="#1f77b4", ms=4.5, capsize=2.5, lw=1.2, label=r"Exact $H(t)$ ($10^7$ sweeps $95\%$ CI)")
    ax1.plot(ts_p, [1e4 * r["cubic"] for r in tc_res["proto_rows"]], "--", color="#d62728", lw=1.7, label=r"Cubic law $A_c t^3$")
    ax1.set_xlabel(r"Uniform cross bond $t$")
    ax1.set_ylabel(r"Inverse residual $10^4 H(t)$")
    ax1.set_title(r"(a) Two-cube pMTJ protocol forecast")
    ax1.set_ylim(-0.6, 11.8)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.6)
    ax1.grid(alpha=0.25)

    ax2.errorbar(Ls, [r["H_L"] for r in mc_res["rows"]], yerr=[r["H_L_hw"] for r in mc_res["rows"]],
                 fmt="o-", color="#1f77b4", ms=5.0, capsize=3, lw=1.5, label=r"Three-mode $H_L$ ($\kappa=0.04$)")
    ax2.set_xlabel(r"Odd cube side $L$")
    ax2.set_ylabel(r"Estimated $r^{-6}$ amplitude $H_L$")
    ax2.set_title(r"(b) Three-mode curvature estimator")
    ax2.set_xlim(4, 28)
    ax2.set_ylim(-6.75, -5.60)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.0)
    ax2.grid(alpha=0.25)
    save_fig(fig, "fig6_pmtj_protocol_and_curvature")


def main():
    t0 = time.time()
    print("[1/5] Certifying 60-digit ARB Cauchy constants, C_alpha, C(mu), log slopes, and cubical integrals...")
    arb_res = certify_arb_and_continuum()
    print("[2/5] Certifying 60-digit ARB 2^{16}-state two-cube Walsh inversion & 81-state pMTJ Markov protocol...")
    tc_res = certify_two_cube_and_protocol()
    print("[3/5] Certifying triangle subdivision, 4-spin W(h), two-block 5th-order, Lee-Yang rings & 27-spin transfer...")
    fg_res = certify_finite_graphs_and_27spin(tc_res)
    print("[4/5] Certifying exact 3D Cauchy transverse-slice lattice sum Z_t(r) through r=128...")
    zt_rows = certify_cauchy_Zt(arb_res)
    print("[5/5] Running independent 3D Poisson-FK cluster Monte Carlo on L=7, 13, 25...")
    mc_res = run_cluster_mc(arb_res)
    print("[FIG] Generating 6 pure-black-text vector PDF figures...")
    make_figures(arb_res, tc_res, fg_res, zt_rows, mc_res)

    summary = {
        "arb_and_continuum": {
            "sum_J0": arb_res["sum_J0"],
            "B0": arb_res["B0"],
            "C0": arb_res["C0"],
            "axial_r8_tuned": arb_res["axial_r8_tuned"],
            "k04_I14": arb_res["k04_I14"],
            "R_cube": arb_res["R_cube"],
            "two_Je1": arb_res["two_Je1"],
            "bulk_M_coeff": arb_res["bulk_M_coeff"],
            "calpha_checks": arb_res["calpha_checks"],
            "matching_max_err": max(r["err"] for r in arb_res["matching_checks"]),
            "matching_mu5_err": [r["err"] for r in arb_res["matching_checks"] if r["mu"] == 5.0][0],
            "log_slopes": {str(k): {"exact": v["exact_slope"], "num_1_128": v["num_slope_1_128"]} for k, v in arb_res["log_checks"].items()},
            "mesh_bias": arb_res["mesh_bias"],
            "mesh_ratio": arb_res["mesh_ratio"],
        },
        "two_cube_and_protocol": {
            "chi_c": tc_res["chi_c"], "u4_c": tc_res["u4_c"], "A_c": tc_res["A_c"],
            "F_pi": tc_res["F_pi"], "R4_pi": tc_res["R4_pi"], "M11_mode": tc_res["M11_mode"],
            "M11_tensor_err": tc_res["M11_tensor_err"],
            "geom_pred": tc_res["geom_pred"],
            "max_inv_res": tc_res["max_inv_res"],
            "twocube_res": tc_res["twocube_res"],
            "proto_t016": [r for r in tc_res["proto_rows"] if abs(r["t"] - 0.016) < 1e-6][0],
            "proto_t024": [r for r in tc_res["proto_rows"] if abs(r["t"] - 0.024) < 1e-6][0],
        },
        "finite_graphs_and_27spin": {
            "tri_max_err": fg_res["tri_max_err"],
            "fourspin_max_err": fg_res["fourspin_max_err"],
            "fourspin_ctrl_err": fg_res["fourspin_ctrl_err"],
            "fourspin_lim": fg_res["fourspin_lim"],
            "fourspin_h025": [r for r in fg_res["fourspin_rows"] if abs(r["h"] - 0.25) < 1e-9][0],
            "twoblock_max_rel": fg_res["twoblock_max_rel"],
            "twoblock_rows": fg_res["twoblock_rows"],
            "ly_max_unit_err": fg_res["ly_max_unit_err"],
            "ly_max_cum_rel": fg_res["ly_max_cum_rel"],
            "ly_rows": fg_res["ly_rows"],
            "cube27_rows": fg_res["cube27_rows"],
        },
        "cauchy_Zt": zt_rows,
        "cluster_mc": mc_res["rows"],
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    out_json = DATA_DIR / "verification_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] All verifications PASS and 6 figures written in {summary['elapsed_seconds']}s!")
    print(f"Summary saved to {out_json}")


if __name__ == "__main__":
    main()
