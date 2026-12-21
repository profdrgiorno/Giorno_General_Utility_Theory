"""
verify_theory.py -- numerical checks of the propositions in
"A General Utility Theory: The Superstatistics of Physics and Economics" (J. Giorno).

Each block prints a closed form next to a direct numerical computation.
Run:  python verify_theory.py          Requires: numpy, scipy, sympy.
"""
import numpy as np
import sympy as sp
from scipy import integrate, stats, special

line = lambda t: print("\n" + "=" * 78 + "\n" + t + "\n" + "=" * 78)

# ---------------------------------------------------------------------------
line("1. Giorno-Tsallis tilt: risk aversion, prudence, temperance and special cases")
R, A, eta, W, g, q = sp.symbols("R A eta W gamma q", real=True)
psi = (1 + A * R / eta) ** (-eta)
d1, d2, d3 = (sp.diff(psi, R, k).subs(R, 0) for k in (1, 2, 3))
Pi = sp.simplify(d2 / (-d1))
T = sp.simplify(-d3 / d2)
print("psi'(0) =", sp.simplify(d1), "| Pi =", sp.factor(Pi), "| T =", sp.factor(T))
print("CRRA (eta = A): Pi, T =", sp.simplify(Pi.subs(eta, A)), ",", sp.simplify(T.subs(eta, A)))
print("CARA (eta -> inf): psi =", sp.limit(psi, eta, sp.oo))
for n in (-1, -2, -3):
    print(f"eta = {n}: psi = {sp.expand(psi.subs(eta, n))} | Pi = {sp.simplify(Pi.subs(eta, n))}")
u = -(1 - (1 - q) * g * W) ** (1 / (1 - q))          # Tsallis q-exponential utility
up = sp.diff(u, W)
Arel = -W * sp.diff(u, W, 2) / up
tilt = up.subs(W, W * (1 + R)) / up
cand = (1 + Arel * R / (q / (q - 1))) ** (-(q / (q - 1)))
for vals in ({q: sp.Rational(13, 10), g: 2, W: sp.Rational(3, 2), R: sp.Rational(-1, 5)},
             {q: sp.Rational(2, 3), g: 1, W: sp.Rational(1, 2), R: sp.Rational(-3, 10)}):
    print("Tsallis tilt vs HARA tilt with eta = q/(q-1):", sp.N(tilt.subs(vals)), sp.N(cand.subs(vals)))

# ---------------------------------------------------------------------------
line("2. Superstatistics of fear: (1 + A R/eta)^(-eta) = E[exp(-A G R)], G ~ Gamma(eta, 1/eta)")
for A_, e_, R_ in ((3, 3.0, -0.2), (3, 2.5, -0.2), (3, 0.6, -0.05), (2, 10.0, -0.2), (3, 2.5, 0.3)):
    lhs = (1 + A_ * R_ / e_) ** (-e_)
    f = lambda x: np.exp(-A_ * x * R_ + stats.gamma.logpdf(x, e_, scale=1 / e_))
    rhs = integrate.quad(f, 0, 400, limit=400)[0]
    print(f"A={A_} eta={e_:4.1f} R={R_:5.2f}: closed form {lhs:.10f}  Gamma-mixed CARA {rhs:.10f}")
print("CRRA (eta = A): coefficient of variation of risk aversion = 1/sqrt(A)")

# ---------------------------------------------------------------------------
line("3. General Giorno Utility: Pi = A E[g^2], T = A E[g^3]/E[g^2]; the three classes")
A_ = 3.0
def measures(dist):
    m = [integrate.quad(lambda x: (A_ * x) ** k * dist.pdf(x), 0, np.inf, limit=400)[0] for k in range(4)]
    return m[1] / m[0], m[2] / m[1], m[3] / m[2]
classes = {"chi2 / Gamma (eta=2.5)": (stats.gamma(a=2.5, scale=1 / 2.5), lambda A, P: 2 * P - A),
           "inverse chi2 (alpha=6)": (stats.invgamma(a=6, scale=5), lambda A, P: A * P / (2 * A - P)),
           "lognormal (s=0.4)":      (stats.lognorm(s=0.4, scale=np.exp(-0.08)), lambda A, P: P ** 2 / A)}
for name, (d, law) in classes.items():
    Ae, P_, T_ = measures(d)
    print(f"{name:24s} mean g={d.mean():.4f}  A={Ae:.4f}  Pi={P_:.4f}  T={T_:.4f}  T from class law={law(Ae, P_):.4f}")
al, be, s = 6.0, 5.0, A_ * 0.1
num = integrate.quad(lambda x: np.exp(-s * x) * stats.invgamma(a=al, scale=be).pdf(x), 0, np.inf)[0]
print("inverse-Gamma tilt, numeric vs Bessel form:", num,
      2 * (be * s) ** (al / 2) * special.kv(al, 2 * np.sqrt(be * s)) / special.gamma(al))

# ---------------------------------------------------------------------------
line("4. Gamma jumps: risk-neutral closure, CRRA test and identification of (A, Pi)")
k, th = 2.5, 0.0576            # Gamma law of the log crash size G; crash return R = exp(-G) - 1
a, b = 3.0, 3.0 * 8.0          # A = 3, A*Pi = 24  (Pi = 8)
gp = lambda G: stats.gamma.pdf(G, k, scale=th)
Rg = lambda G: np.exp(-G) - 1
psi2 = lambda G: 1 - a * Rg(G) + 0.5 * b * Rg(G) ** 2
m = {j: integrate.quad(lambda G: Rg(G) ** j * gp(G), 0, np.inf)[0] for j in (1, 2, 3)}
r1 = integrate.quad(lambda G: psi2(G) * gp(G), 0, np.inf)[0]
r2 = integrate.quad(lambda G: psi2(G) * Rg(G) * gp(G), 0, np.inf)[0]
Mx = np.array([[-m[1], 0.5 * m[2]], [-m[2], 0.5 * m[3]]])
sol = np.linalg.solve(Mx, np.array([r1 - 1, r2 - m[1]]))
print(f"recovered A = {sol[0]:.6f}, Pi = {sol[1] / sol[0]:.6f}  (true 3, 8); determinant = {np.linalg.det(Mx):.3e} < 0")
gam = 3.0
rc = integrate.quad(lambda G: np.exp(gam * G + stats.gamma.logpdf(G, k, scale=th)), 0, 50, limit=400)[0]
print(f"CRRA intensity ratio: numeric {rc:.8f}, closed (1-gamma*theta)^-k {(1 - gam * th) ** (-k):.8f}")

# ---------------------------------------------------------------------------
line("5. Order of fear implied by published measurements: eta = A / (Pi - A)")
rows = [("Bostian and Heinzel (2011), lab saving, relative averages", 2.06, 3.90),
        ("Lau and Yoo (2022 WP), income 400", 0.097, 0.525),
        ("Lau and Yoo (2022 WP), income 700", 0.349, 0.383),
        ("Lau and Yoo (2022 WP), income 500", 0.136, 0.015),
        ("Lau and Yoo (2022 WP), income 600", 0.469, -0.131)]
for name, A_, P_ in rows:
    print(f"{name:58s} Pi/A={P_ / A_:6.2f}  eta=" + (f"{A_ / (P_ - A_):.2f}" if P_ > A_ else "none (Pi < A)"))
print("Christelis et al. (2020): Pi = 1.926 -> eta = A/(1.926 - A), CRRA requires A close to 1")
