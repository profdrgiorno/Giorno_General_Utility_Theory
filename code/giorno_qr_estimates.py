"""
giorno_qr_estimates.py  --  Giorno-Tsallis tail index q_r by regime (HMM-14)

Estimates, on daily log returns of any index:
  * a two-state Student-t HMM without jumps, and
  * HMM-14: the same model with Bernoulli-Gamma down and up jumps,
and reports for each regime (calm, stress):
  * nu, the Student-t degrees of freedom
  * q_r = (nu + 3) / (nu + 1), the Tsallis q-Gaussian tail index
It also writes the daily stress index (real-time and hindsight stress probabilities).

Input: a CSV of daily prices. Two layouts are read:
  * Yahoo Finance download (two extra header rows; columns Price/Date, Close, ...)
  * any CSV with a date column and a price column (use --date-col and --price-col)

Usage:
  python giorno_qr_estimates.py GSPC_daily_1928.csv
  python giorno_qr_estimates.py prices.csv --date-col Date --price-col Adjusted_Close --start 1990-01-01
  python giorno_qr_estimates.py prices.csv --no-jumps        # fast: no-jump model only

Outputs (next to the input, prefix set by --out):
  <out>_estimates.json     all parameters, q_r, implied a, log-likelihoods, LR
  <out>_stress_index.csv   date, return, stress belief prior day / end of day / hindsight

Requires: numpy, pandas, scipy.   J. Giorno, December 2026.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats, optimize, special

NQ = 40  # Gauss-Laguerre nodes for the Gamma jump integrals


# ----------------------------------------------------------------------------- data
def load_returns(path, date_col=None, price_col=None, start=None, end=None):
    head = open(path, encoding="utf-8").read(400).splitlines()
    if len(head) > 2 and head[1].startswith("Ticker"):           # Yahoo layout
        df = pd.read_csv(path, skiprows=[1, 2]).rename(columns={"Price": "Date"})
        date_col, price_col = "Date", price_col or "Close"
    else:
        df = pd.read_csv(path)
        date_col = date_col or df.columns[0]
        price_col = price_col or next(c for c in df.columns if "close" in c.lower())
    df[date_col] = pd.to_datetime(df[date_col])
    df = df[[date_col, price_col]].dropna().sort_values(date_col)
    if start: df = df[df[date_col] >= pd.Timestamp(start)]
    if end:   df = df[df[date_col] <= pd.Timestamp(end)]
    px = df[price_col].astype(float).values
    y = 100 * np.diff(np.log(px))                                  # percent log returns
    dates = df[date_col].values[1:]
    ok = np.isfinite(y)
    return y[ok], pd.to_datetime(dates[ok])


# ----------------------------------------------------------------------------- model
def unpack(th, jumps):
    sig = special.expit
    P = dict(p00=sig(th[0]), p11=sig(th[1]), mu0=th[2], mu1=th[3],
             s0=np.exp(th[4]), s1=np.exp(th[5]), nu0=2 + np.exp(th[6]), nu1=2 + np.exp(th[7]))
    if jumps:
        P.update(em0=0.2 * sig(th[8]), em1=0.2 * sig(th[9]), ep0=0.2 * sig(th[10]), ep1=0.2 * sig(th[11]),
                 km=np.exp(th[12]), thm=np.exp(th[13]), kp=np.exp(th[14]), thp=np.exp(th[15]))
    return P


def gamma_nodes(k, th):
    x, w = special.roots_genlaguerre(NQ, k - 1)                   # E[f(G)], G ~ Gamma(k, th)
    return x * th, w / special.gamma(k)


def emission(y, P, jumps):
    f = np.empty((len(y), 2))
    for j in (0, 1):
        mu, s, nu = P[f"mu{j}"], P[f"s{j}"], P[f"nu{j}"]
        t = lambda x: stats.t.pdf(x, nu, scale=s)
        fj = t(y - mu)
        if jumps:
            gm, wm = gamma_nodes(P["km"], P["thm"])
            gp, wp = gamma_nodes(P["kp"], P["thp"])
            hm = t((y - mu)[:, None] + gm[None, :]) @ wm               # Y = X - G (down jump)
            hp = t((y - mu)[:, None] - gp[None, :]) @ wp               # Y = X + G (up jump)
            em, ep = P[f"em{j}"], P[f"ep{j}"]
            fj = (1 - em - ep) * fj + em * hm + ep * hp
        f[:, j] = fj
    return f + 1e-300


def filter_smooth(y, P, jumps, smooth=False):
    f = emission(y, P, jumps)
    A = np.array([[P["p00"], 1 - P["p00"]], [1 - P["p11"], P["p11"]]])
    a = np.array([1 - P["p11"], 1 - P["p00"]]); a /= a.sum()
    T = len(y); ll = 0.0
    pred = np.empty((T, 2)); filt = np.empty((T, 2))
    for t in range(T):
        pred[t] = a
        v = a * f[t]; c = v.sum(); ll += np.log(c); v /= c
        filt[t] = v; a = v @ A
    if not smooth:
        return ll, pred, filt, None
    sm = np.empty((T, 2)); sm[-1] = filt[-1]
    for t in range(T - 2, -1, -1):
        sm[t] = filt[t] * ((sm[t + 1] / pred[t + 1]) @ A.T); sm[t] /= sm[t].sum()
    return ll, pred, filt, sm


def negll(th, y, jumps):
    try:
        ll = filter_smooth(y, unpack(th, jumps), jumps)[0]
        return -ll if np.isfinite(ll) else 1e10
    except Exception:
        return 1e10


def fit(y, jumps, starts, label):
    best = None
    for i, th0 in enumerate(starts, 1):
        t0 = time.time()
        r = optimize.minimize(negll, th0, args=(y, jumps), method="L-BFGS-B",
                              options=dict(maxiter=3000, maxfun=60000))
        print(f"  {label} start {i}/{len(starts)}: logL = {-r.fun:.2f}  ({time.time() - t0:.0f} s)")
        if best is None or r.fun < best.fun:
            best = r
    return best


def report(P):
    out = {k: float(v) for k, v in P.items()}
    for j, name in ((0, "calm"), (1, "stress")):
        nu = P[f"nu{j}"]
        out[f"q_r_{name}"] = (nu + 3) / (nu + 1)
    if "km" in P:
        out["down_jump_mean_pct"] = P["km"] * P["thm"]
        out["down_jump_sd_pct"] = np.sqrt(P["km"]) * P["thm"]
    return out


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Giorno-Tsallis tail index q_r by regime (HMM-14)")
    ap.add_argument("csv")
    ap.add_argument("--date-col"); ap.add_argument("--price-col")
    ap.add_argument("--start"); ap.add_argument("--end")
    ap.add_argument("--no-jumps", action="store_true", help="fit only the no-jump model (fast)")
    ap.add_argument("--out", help="output prefix (default: input name + _qr)")
    a = ap.parse_args()

    y, dates = load_returns(a.csv, a.date_col, a.price_col, a.start, a.end)
    print(f"{len(y)} daily returns, {dates[0].date()} to {dates[-1].date()}; "
          f"sd {y.std():.3f}%, min {y.min():.2f}%, max {y.max():.2f}%")

    lg = special.logit
    base = [lg(0.99), lg(0.97), 0.07, -0.08, np.log(0.6), np.log(1.4), np.log(6), np.log(4)]
    r6 = fit(y, False, [np.array(base)], "no-jump")
    P6 = unpack(r6.x, False)
    res = {"sample": f"{dates[0].date()} to {dates[-1].date()}", "T": int(len(y)),
           "nojump": report(P6), "logL_nojump": -float(r6.fun)}
    P_use, jumps = P6, False

    if not a.no_jumps:
        starts = [np.array(list(r6.x) + [lg(0.003 / 0.2), lg(0.02 / 0.2), lg(0.002 / 0.2), lg(0.01 / 0.2),
                                         np.log(2), np.log(2.0), np.log(2), np.log(1.5)]),
                  np.array(list(r6.x) + [lg(0.02 / 0.2), lg(0.1 / 0.2), lg(0.0005 / 0.2), lg(0.005 / 0.2),
                                         np.log(50), np.log(0.03), np.log(1.5), np.log(1.5)])]
        print("HMM-14 with jumps (several minutes per start)...")
        r14 = fit(y, True, starts, "HMM-14")
        P14 = unpack(r14.x, True)
        res.update(hmm14=report(P14), logL_hmm14=-float(r14.fun), LR=float(2 * (r6.fun - r14.fun)))
        P_use, jumps = P14, True

    _, pred, filt, sm = filter_smooth(y, P_use, jumps, smooth=True)
    stem = a.out or str(Path(a.csv).with_suffix("")) + "_qr"
    json.dump(res, open(stem + "_estimates.json", "w"), indent=1)
    pd.DataFrame({"Date": dates, "log_return_pct": y,
                  "stress_belief_realtime_prior_day": pred[:, 1],
                  "stress_belief_realtime_end_of_day": filt[:, 1],
                  "stress_belief_full_hindsight": sm[:, 1]}).to_csv(stem + "_stress_index.csv",
                                                                     index=False, float_format="%.6f")
    print("\n               nu     q_r")
    for m in ("nojump", "hmm14"):
        if m in res:
            for reg in ("calm", "stress"):
                e = res[m]; j = 0 if reg == "calm" else 1
                print(f"{m:7s} {reg:6s} {e[f'nu{j}']:6.2f}  {e[f'q_r_{reg}']:6.3f}")
    if "LR" in res:
        print(f"LR (jumps vs no jumps) = {res['LR']:.2f}")
    print(f"share of days in stress (hindsight > 0.5): {100 * (sm[:, 1] > 0.5).mean():.1f}%")
    print(f"written: {stem}_estimates.json, {stem}_stress_index.csv")


if __name__ == "__main__":
    main()
