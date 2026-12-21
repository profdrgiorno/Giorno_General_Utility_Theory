"""
simulate_feller_river.py -- the leaf on the river, simulated.

Market depth (return precision) follows Feller's square-root process
    d lambda = kappa (theta - lambda) dt + sigma sqrt(lambda) dW,   a = 2 kappa theta / sigma^2.
Returns, Gaussian given depth, are then Student-t with nu = 2a: a q-Gaussian with
q_r = 1 + 2/(2a + 1). Variance is finite exactly when a > 1 (q_r < 5/3).

Part 1: depth slow relative to the return interval -> fitted nu close to 2a.
Part 2: the speed of depth matters -> as depth moves faster than returns, the
        superstatistics fades toward the Gaussian (larger fitted nu).
Run:  python simulate_feller_river.py        Requires: numpy, scipy.   (About half a minute.)
"""
import numpy as np
from scipy import stats

rng = np.random.default_rng(1993)

def cir_step(lam, kappa, theta, sigma, h):
    """Exact transition of Feller's process over a step h (noncentral chi-square)."""
    c = sigma ** 2 * (1 - np.exp(-kappa * h)) / (4 * kappa)
    df = 4 * kappa * theta / sigma ** 2
    return c * rng.noncentral_chisquare(df, lam * np.exp(-kappa * h) / c)

print("Part 1. Slow depth: fitted nu against the theory 2a")
print("   a   fitted nu   2a    q_r fitted   q_r theory   finite variance")
theta, N = 1.0, 400_000
for a in (0.8, 1.5, 3.0, 6.0):
    lam = rng.gamma(a, theta / a, N)               # stationary Gamma law of depth
    r = rng.standard_normal(N) / np.sqrt(lam)
    nu, _, _ = stats.t.fit(r, floc=0)
    print(f"{a:4.1f}   {nu:8.2f}   {2 * a:4.1f}   {(nu + 3) / (nu + 1):9.3f}   {1 + 2 / (2 * a + 1):9.3f}   {a > 1}")

print("\nPart 2. Speed of depth relative to the return interval (a = 2, theory nu = 4)")
print(" kappa*Delta   fitted nu   q_r fitted")
a, sub = 2.0, 50
for kD in (0.002, 0.02, 0.2, 1.0, 5.0):
    kappa = kD; sigma = np.sqrt(2 * kappa * theta / a); h = 1.0 / sub
    lam = rng.gamma(a, theta / a, N)
    iv = np.zeros(N)
    for _ in range(sub):
        lam = cir_step(lam, kappa, theta, sigma, h)
        iv += h / lam                               # integrated variance over the interval
    r = rng.standard_normal(N) * np.sqrt(iv)
    nu, _, _ = stats.t.fit(r, floc=0)
    print(f"{kD:10.3f}   {nu:9.2f}   {(nu + 3) / (nu + 1):9.3f}")
