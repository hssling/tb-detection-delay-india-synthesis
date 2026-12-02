# -*- coding: utf-8 -*-
"""Canonical, reproducible R5 analysis on the 13-study / 23-row dataset.

Hierarchical Bayesian random-effects model (matches the Methods text):
    sd_i  = dispersion if SD ; IQR/1.349 if IQR ; else CV*central (CV=0.75)
    se_i  = sd_i / sqrt(n_i)
    mu    ~ Normal(30, 50)
    tau   ~ HalfNormal(20)
    theta_i ~ Normal(mu, tau)
    y_i   ~ Normal(theta_i, se_i)
NUTS: 4 chains x 2000 draws, 1500 tune, target_accept 0.95.

Also runs PCA on standardised study-level features.
Outputs: r5_bayesian.csv, r5_bayesian_draws.csv, r5_pca.csv
"""
from __future__ import annotations
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import pymc as pm, arviz as az
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from r5_dataset import load

CV = 0.75


def se_of(row):
    v = float(row.central_value); n = max(float(row.n), 1.0)
    dt = row.dispersion_type; dv = row.dispersion_value
    if dt == "SD" and pd.notna(dv):
        sd = float(dv)
    elif dt == "IQR" and pd.notna(dv):
        sd = float(dv) / 1.349
    else:
        sd = CV * v
    return sd / np.sqrt(n)


def hdi_interval(x, prob=0.95):
    x = np.sort(np.asarray(x)); n = len(x); k = int(np.floor(prob * n))
    widths = x[k:] - x[:n-k]
    i = int(np.argmin(widths))
    return float(x[i]), float(x[i+k])


def rhat_ess(arr):
    """arr shape (chains, draws). Returns (split-rhat, bulk-ess approx)."""
    m, n = arr.shape
    # split chains
    half = n // 2
    s = np.vstack([arr[:, :half], arr[:, half:half*2]])
    m2, n2 = s.shape
    chain_means = s.mean(axis=1); chain_vars = s.var(axis=1, ddof=1)
    B = n2 * chain_means.var(ddof=1)
    W = chain_vars.mean()
    var_hat = (n2 - 1) / n2 * W + B / n2
    rhat = float(np.sqrt(var_hat / W)) if W > 0 else float("nan")
    # crude ess via autocorrelation of pooled chains
    x = arr.ravel() - arr.mean()
    ac = np.correlate(x, x, mode="full")[len(x)-1:]
    ac = ac / ac[0]
    # sum until negative
    tau = 1.0
    for t in range(1, min(len(ac), 1000)):
        if ac[t] < 0: break
        tau += 2 * ac[t]
    ess = float(m * n / tau)
    return rhat, ess


def fit(values, ses, seed=42):
    with pm.Model():
        mu = pm.Normal("mu", 30, 50)
        tau = pm.HalfNormal("tau", 20)
        theta = pm.Normal("theta", mu, tau, shape=len(values))
        pm.Normal("y", theta, ses, observed=values)
        idata = pm.sample(2000, tune=1500, chains=4, cores=1, target_accept=0.95,
                          progressbar=False, random_seed=seed)
    return idata


def main():
    df = load()
    df["se"] = df.apply(se_of, axis=1)
    rows, draws = [], []
    order = ["patient", "diagnostic", "treatment", "total"]
    for dt in order:
        g = df[df.delay_type == dt]
        if len(g) < 2:
            continue
        v = g.central_value.astype(float).values
        se = g.se.astype(float).values
        idata = fit(v, se)
        post = idata.posterior
        mu_chains = post["mu"].values  # (chains, draws)
        mu = mu_chains.ravel(); tau = post["tau"].values.ravel()
        lo, hi = hdi_interval(mu, 0.95)
        hdi = (lo, hi)
        rh, ess = rhat_ess(mu_chains)
        rows.append(dict(delay_type=dt, k=len(v),
                         mu_mean=mu.mean(), mu_sd=mu.std(),
                         hdi_low=hdi[0], hdi_high=hdi[1],
                         tau_mean=tau.mean(), rhat=rh, ess=ess))
        for d in mu[::4]:  # thin for file size
            draws.append((dt, d))
        print(f"{dt:11s} k={len(v):2d}  mu={mu.mean():5.1f}  "
              f"95%HDI[{hdi[0]:5.1f},{hdi[1]:5.1f}]  tau={tau.mean():4.1f}  "
              f"rhat={rh:.3f}  ess={ess:.0f}")
    pd.DataFrame(rows).to_csv("r5_bayesian.csv", index=False)
    pd.DataFrame(draws, columns=["delay_type", "mu_draw"]).to_csv("r5_bayesian_draws.csv", index=False)

    # ---- PCA on standardised study-level features ----
    piv = (df.pivot_table(index="study_id", columns="delay_type",
                          values="central_value", aggfunc="mean"))
    meta = df.groupby("study_id").agg(n=("n", "first"), year=("year", "first"),
                                      setting=("setting", "first")).reindex(piv.index)
    feat = piv.copy()
    feat["n"] = meta["n"]; feat["year"] = meta["year"]
    feat["tertiary"] = meta["setting"].str.contains("Tertiary", case=False, na=False).astype(int)
    feat = feat.fillna(feat.mean(numeric_only=True))
    X = StandardScaler().fit_transform(feat.values)
    pca = PCA().fit(X)
    ev = pca.explained_variance_ratio_
    pd.DataFrame({"pc": [f"PC{i+1}" for i in range(len(ev))],
                  "explained_var": ev}).to_csv("r5_pca.csv", index=False)
    print("\nPCA explained variance (top 4):", np.round(ev[:4]*100, 1),
          "| cumulative PC1-3:", round(ev[:3].sum()*100, 1), "%")


if __name__ == "__main__":
    main()
