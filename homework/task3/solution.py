"""Task 3 Solution: Unsupervised Bayesian HMM + Physical PV + L1-Optimal Mixture Median.

Method overview (strictly leak-free, offline, deterministic with RANDOM_SEED=42):
1. Site-specific physical clear-sky envelope G_cs(doy, hour) and 1-harmonic seasonal
   temperature baseline T_seas(doy), both smooth and periodic for multi-year generalization.
2. Site-specific physical PV conversion curve (PVWatts/NOCT thermal-derating form)
   fitted with L1 (MAE) loss on historical (lmd_ghi, lmd_temp) -> power_mw / capacity_mw.
3. Unsupervised K=3 daily Gaussian Hidden Markov Model (Baum-Welch EM on observed daily
   clearness index, intraday volatility, intraday std, and temperature anomaly) to learn
   latent weather regimes (Overcast, Partly Cloudy, Clear) and site transition matrix A.
4. Calibrated discriminative NWP likelihood ratio p(z_nwp | S_t) / p(S_t) with internal
   4-fold time-blocked cross-validation for likelihood tempering tau (preventing
   overconfidence from correlated NWP features and tail-flipping).
5. Online inference: Forward-filter 7-day history -> one-step Markov prior P(S_t | H)
   -> Bayesian fusion with forecast-day NWP likelihood -> posterior P(S_t | H, NWP).
6. State-conditioned multi-scale intraday clearness calibration (Huber regression) +
   physical PV propagation -> L1-optimal posterior predictive mixture median (Gneiting 2011).
"""

import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, ndtr
from sklearn.cluster import KMeans
from sklearn.linear_model import HuberRegressor, LogisticRegression

RANDOM_SEED = 42
N_STATES = 3
N_EM_ITER = 50
LOGISTIC_C = 1.0


# ---------------------------------------------------------------------------
# 1. Physical Clear-Sky Envelope, Seasonal Temperature & NOCT PV Curve
# ---------------------------------------------------------------------------
def _eval_clearsky(doy, hour, params):
    lat, t_noon, a0, a1, power = params
    decl = np.deg2rad(23.44) * np.sin(2.0 * np.pi * (doy - 80.0) / 365.25)
    ha = np.deg2rad(15.0 * (hour - t_noon))
    lat_r = np.deg2rad(lat)
    sin_el = np.maximum(np.sin(lat_r) * np.sin(decl) + np.cos(lat_r) * np.cos(decl) * np.cos(ha), 0.0)
    sin_noon = np.maximum(np.sin(lat_r) * np.sin(decl) + np.cos(lat_r) * np.cos(decl), 1e-6)
    u = sin_el / sin_noon
    peak = a0 - a1 * np.cos(2.0 * np.pi * (doy + 10.0) / 365.25)
    return np.where(sin_el > 0.0, peak * np.power(u, power), 0.0)


def _fit_clearsky(site_df):
    doy = site_df["time"].dt.dayofyear.to_numpy(dtype=float)
    hour = site_df["time"].dt.hour.to_numpy(dtype=float) + site_df["time"].dt.minute.to_numpy(dtype=float) / 60.0
    ghi = site_df["lmd_ghi"].to_numpy(dtype=float)
    pos = ghi > 0.0

    # Step 1: Fit effective latitude & solar noon from exact daylight mask
    def mask_loss(p2):
        lat, t_noon = p2
        decl = np.deg2rad(23.44) * np.sin(2.0 * np.pi * (doy - 80.0) / 365.25)
        ha = np.deg2rad(15.0 * (hour - t_noon))
        lat_r = np.deg2rad(lat)
        sin_el = np.sin(lat_r) * np.sin(decl) + np.cos(lat_r) * np.cos(decl) * np.cos(ha)
        return float(np.mean(np.log1p(np.exp(np.clip(-np.where(pos, 1.0, -1.0) * sin_el * 200.0, -50.0, 50.0)))))

    lat0, t_noon0 = minimize(mask_loss, [32.5, 12.0], method="Nelder-Mead", options={"xatol": 1e-3}).x

    # Step 2: Fit upper clear-sky envelope (96th quantile pinball loss)
    doy_p, hour_p, ghi_p = doy[pos], hour[pos], ghi[pos]
    decl_p = np.deg2rad(23.44) * np.sin(2.0 * np.pi * (doy_p - 80.0) / 365.25)
    ha_p = np.deg2rad(15.0 * (hour_p - t_noon0))
    lat_r = np.deg2rad(lat0)
    sin_el_p = np.maximum(np.sin(lat_r) * np.sin(decl_p) + np.cos(lat_r) * np.cos(decl_p) * np.cos(ha_p), 1e-6)
    sin_noon_p = np.maximum(np.sin(lat_r) * np.sin(decl_p) + np.cos(lat_r) * np.cos(decl_p), 1e-6)
    u_p = sin_el_p / sin_noon_p
    cos_p = np.cos(2.0 * np.pi * (doy_p + 10.0) / 365.25)

    def q_loss(p3):
        a0, a1, power = p3
        if a0 < 400.0 or a0 > 1200.0 or a1 < 50.0 or a1 > 350.0 or power < 0.7 or power > 1.6:
            return 1e9
        cs = (a0 - a1 * cos_p) * np.power(u_p, power)
        r = ghi_p - cs
        return float(np.mean(np.where(r >= 0.0, 0.96 * r, -0.04 * r)))

    a0, a1, power = minimize(q_loss, [770.0, 165.0, 1.14], method="Nelder-Mead").x
    return np.array([lat0, t_noon0, a0, a1, power], dtype=float)


def _fit_seasonal_temp(site_df):
    doy = site_df["time"].dt.dayofyear.to_numpy(dtype=float)
    temp = site_df["lmd_temp"].to_numpy(dtype=float)
    c = np.cos(2.0 * np.pi * (doy - 15.0) / 365.25)
    s = np.sin(2.0 * np.pi * (doy - 15.0) / 365.25)
    X = np.column_stack([np.ones_like(doy), c, s])
    # Regularize orthogonal phase shift so partial-year training sets extrapolate smoothly
    reg = np.diag([0.0, 1.0, 500.0])
    return np.linalg.solve(X.T @ X + reg, X.T @ temp)


def _eval_seasonal_temp(doy, w):
    c = np.cos(2.0 * np.pi * (doy - 15.0) / 365.25)
    s = np.sin(2.0 * np.pi * (doy - 15.0) / 365.25)
    return w[0] + w[1] * c + w[2] * s


def _fit_pv_curve(site_df):
    gd = site_df[site_df["lmd_ghi"] > 1.0]
    g = gd["lmd_ghi"].to_numpy(dtype=float) / 1000.0
    t = gd["lmd_temp"].to_numpy(dtype=float) - 25.0
    y = (gd["power_mw"] / gd["capacity_mw"]).to_numpy(dtype=float)
    X = np.column_stack([g, g * t, g * g])
    w0, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = minimize(lambda w: float(np.mean(np.abs(y - np.clip(X @ w, 0.0, 1.0)))), w0, method="Nelder-Mead")
    return res.x


def _eval_pv_curve(ghi, temp, w):
    g = np.maximum(ghi, 0.0) / 1000.0
    t = temp - 25.0
    p = w[0] * g + w[1] * g * t + w[2] * g * g
    return np.where(ghi > 0.0, np.clip(p, 0.0, 1.0), 0.0)


# ---------------------------------------------------------------------------
# 2. Unsupervised Daily Gaussian HMM (Baum-Welch EM + Exact Forward Filter)
# ---------------------------------------------------------------------------
def _log_mvnorm(X, means, covs):
    n_samples, dim = X.shape
    k_states = means.shape[0]
    out = np.empty((n_samples, k_states), dtype=float)
    for k in range(k_states):
        cov = covs[k] + 1e-4 * np.eye(dim)
        L = np.linalg.cholesky(cov)
        logdet = 2.0 * np.sum(np.log(np.diag(L)))
        diff = (X - means[k]).T
        sol = np.linalg.solve(L, diff)
        maha = np.sum(sol * sol, axis=0)
        out[:, k] = -0.5 * (dim * np.log(2.0 * np.pi) + logdet + maha)
    return out


def _fit_gaussian_hmm(X_raw, dates, n_states=N_STATES, n_iter=N_EM_ITER, seed=RANDOM_SEED):
    mu_scale = X_raw.mean(axis=0)
    sd_scale = np.maximum(X_raw.std(axis=0), 1e-6)
    X = (X_raw - mu_scale) / sd_scale
    n_days, dim = X.shape

    # Respect any calendar gaps (e.g., in purged blocked cross-validation)
    is_new_seg = np.zeros(n_days, dtype=bool)
    is_new_seg[0] = True
    if n_days > 1:
        is_new_seg[1:] = np.diff(dates) != 1
    seg_starts = np.where(is_new_seg)[0]
    seg_ends = np.append(seg_starts[1:], n_days)

    km = KMeans(n_clusters=n_states, n_init=20, random_state=seed).fit(X)
    labels = km.labels_
    order = np.argsort([X_raw[labels == k, 0].mean() for k in range(n_states)])
    remap = {old: new for new, old in enumerate(order)}
    labels = np.array([remap[l] for l in labels])

    means = np.array([X[labels == k].mean(axis=0) for k in range(n_states)])
    covs = np.array([
        np.cov(X[labels == k].T) + 0.05 * np.eye(dim) if (labels == k).sum() > dim else np.eye(dim)
        for k in range(n_states)
    ])
    pi0 = np.array([(labels == k).mean() for k in range(n_states)], dtype=float)
    pi0 = np.clip(pi0, 1e-3, 1.0)
    pi0 /= pi0.sum()
    A = np.full((n_states, n_states), 0.1 / max(n_states - 1, 1), dtype=float)
    np.fill_diagonal(A, 0.9)

    for _ in range(n_iter):
        logB = _log_mvnorm(X, means, covs)
        logA = np.log(np.clip(A, 1e-12, 1.0))
        logPi = np.log(np.clip(pi0, 1e-12, 1.0))

        gamma = np.zeros((n_days, n_states), dtype=float)
        xi_sum = np.zeros((n_states, n_states), dtype=float)
        pi_acc = np.zeros(n_states, dtype=float)

        for s_idx, e_idx in zip(seg_starts, seg_ends):
            seg_len = e_idx - s_idx
            log_alpha = np.zeros((seg_len, n_states), dtype=float)
            log_alpha[0] = logPi + logB[s_idx]
            for t in range(1, seg_len):
                log_alpha[t] = logsumexp(log_alpha[t - 1][:, None] + logA, axis=0) + logB[s_idx + t]

            log_beta = np.zeros((seg_len, n_states), dtype=float)
            for t in range(seg_len - 2, -1, -1):
                log_beta[t] = logsumexp(logA + logB[s_idx + t + 1][None, :] + log_beta[t + 1][None, :], axis=1)

            log_g = log_alpha + log_beta
            log_g -= logsumexp(log_g, axis=1, keepdims=True)
            g_seg = np.exp(log_g)
            gamma[s_idx:e_idx] = g_seg
            pi_acc += g_seg[0]

            for t in range(seg_len - 1):
                log_xi = log_alpha[t][:, None] + logA + logB[s_idx + t + 1][None, :] + log_beta[t + 1][None, :]
                log_xi -= logsumexp(log_xi)
                xi_sum += np.exp(log_xi)

        pi0 = (pi_acc + 0.5) / (pi_acc.sum() + 0.5 * n_states)
        A = (xi_sum + 0.5) / (xi_sum.sum(axis=1, keepdims=True) + 0.5 * n_states)
        nk = np.maximum(gamma.sum(axis=0), 1e-6)
        for k in range(n_states):
            means[k] = (gamma[:, k : k + 1] * X).sum(axis=0) / nk[k]
            diff = X - means[k]
            covs[k] = ((gamma[:, k : k + 1] * diff).T @ diff) / nk[k] + 0.02 * np.eye(dim)

    unscaled_kt = means[:, 0] * sd_scale[0] + mu_scale[0]
    order = np.argsort(unscaled_kt)
    return {
        "K": n_states,
        "mu_scale": mu_scale,
        "sd_scale": sd_scale,
        "means": means[order],
        "covs": covs[order],
        "pi0": pi0[order],
        "A": A[np.ix_(order, order)],
        "gamma": gamma[:, order],
    }


def _forward_filter_hmm(hmm, X_raw):
    X = (X_raw - hmm["mu_scale"]) / hmm["sd_scale"]
    logB = _log_mvnorm(X, hmm["means"], hmm["covs"])
    logA = np.log(np.clip(hmm["A"], 1e-12, 1.0))
    log_alpha = np.log(np.clip(hmm["pi0"], 1e-12, 1.0)) + logB[0]
    log_alpha -= logsumexp(log_alpha)
    for t in range(1, len(X)):
        log_alpha = logsumexp(log_alpha[:, None] + logA, axis=0) + logB[t]
        log_alpha -= logsumexp(log_alpha)
    return np.exp(log_alpha)


# ---------------------------------------------------------------------------
# 3. Feature Engineering & L1-Optimal Mixture Median
# ---------------------------------------------------------------------------
def _smooth_1d(arr, win=5):
    pad = win // 2
    if arr.ndim == 1:
        padded = np.pad(arr, (pad, pad), mode="edge")
        return np.convolve(padded, np.ones(win) / win, mode="valid")
    padded = np.pad(arr, ((0, 0), (pad, pad)), mode="edge")
    kernel = np.ones(win) / win
    return np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="valid"), axis=1, arr=padded)


def _extract_daily_features(site_df, cs_params, t_seas_w, has_obs=True):
    doy = site_df["time"].dt.dayofyear.to_numpy(dtype=float)
    hour = site_df["time"].dt.hour.to_numpy(dtype=float) + site_df["time"].dt.minute.to_numpy(dtype=float) / 60.0
    cs = _eval_clearsky(doy, hour, cs_params)
    t_seas = _eval_seasonal_temp(doy, t_seas_w)

    n_days = len(site_df) // 96
    cs_2d = cs.reshape(n_days, 96)
    nwp_g = site_df["nwp_ghi"].to_numpy(dtype=float).reshape(n_days, 96)
    nwp_t = site_df["nwp_temp"].to_numpy(dtype=float).reshape(n_days, 96)
    t_seas_2d = t_seas.reshape(n_days, 96)
    dates = site_df["time"].iloc[::96].dt.date.map(lambda d: d.toordinal()).to_numpy()

    cs_sum = np.maximum(cs_2d.sum(axis=1), 1.0)
    kt_nwp = np.clip(nwp_g.sum(axis=1) / cs_sum, 0.0, 1.2)
    day_peak = np.maximum(cs_2d.max(axis=1, keepdims=True), 1.0)
    core = cs_2d > 0.25 * day_peak
    r_nwp = np.where(core, nwp_g / np.maximum(cs_2d, 1.0), np.nan)
    d1_nwp = np.diff(r_nwp, axis=1)
    d2_nwp = np.diff(d1_nwp, axis=1)
    vol1_nwp = np.nan_to_num(np.nanmean(np.abs(d1_nwp), axis=1), nan=0.0)
    vol2_nwp = np.nan_to_num(np.nanmean(np.abs(d2_nwp), axis=1), nan=0.0)
    std_nwp = np.nan_to_num(np.nanstd(r_nwp, axis=1), nan=0.0)
    iqr_nwp = np.nan_to_num(
        np.nanpercentile(r_nwp, 75, axis=1) - np.nanpercentile(r_nwp, 25, axis=1), nan=0.0
    )
    nt_anom = (nwp_t - t_seas_2d).mean(axis=1)
    kt_clipped = np.clip(kt_nwp, 0.10, 1.05)
    kt_mid_dist = np.abs(kt_clipped - 0.62)

    z_nwp = np.column_stack([kt_clipped, vol1_nwp, vol2_nwp, std_nwp, iqr_nwp, nt_anom, kt_mid_dist])
    out = {"dates": dates, "z_nwp": z_nwp, "cs_2d": cs_2d, "t_seas_2d": t_seas_2d, "kt_nwp": kt_nwp}

    if has_obs:
        lmd_g = site_df["lmd_ghi"].to_numpy(dtype=float).reshape(n_days, 96)
        lmd_t = site_df["lmd_temp"].to_numpy(dtype=float).reshape(n_days, 96)
        kt_lmd = np.clip(lmd_g.sum(axis=1) / cs_sum, 0.0, 1.2)
        r_lmd = np.where(core, lmd_g / np.maximum(cs_2d, 1.0), np.nan)
        vol_lmd = np.nan_to_num(np.nanmean(np.abs(np.diff(r_lmd, axis=1)), axis=1), nan=0.0)
        std_lmd = np.nan_to_num(np.nanstd(r_lmd, axis=1), nan=0.0)
        lt_anom = (lmd_t - t_seas_2d).mean(axis=1)
        out["z_obs"] = np.column_stack([kt_lmd, vol_lmd, std_lmd, lt_anom])
        out["kt_lmd"] = kt_lmd
    return out


def _mixture_median(weights, means, stds):
    """Exact vectorized bisection for median of sum_k w_k N(mu_k, sigma_k^2)."""
    lo = np.min(means - 3.0 * stds, axis=1)
    hi = np.max(means + 3.0 * stds, axis=1)
    stds_safe = np.maximum(stds, 1e-5)
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        cdf = np.sum(weights[None, :] * ndtr((mid[:, None] - means) / stds_safe), axis=1)
        lo = np.where(cdf < 0.5, mid, lo)
        hi = np.where(cdf >= 0.5, mid, hi)
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# 4. Required Course Interface: fit(train) & predict(models, history, forecast)
# ---------------------------------------------------------------------------
def fit(train):
    """Fit site-specific Physical-PV + Unsupervised Gaussian HMM + Calibrated Bayes models."""
    models = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for site, df in train.groupby("site"):
            g = df.sort_values("time").reset_index(drop=True)
            cs_p = _fit_clearsky(g)
            ts_w = _fit_seasonal_temp(g)
            pv_w = _fit_pv_curve(g)
            feats = _extract_daily_features(g, cs_p, ts_w, has_obs=True)

            # 1. Fit unsupervised 3-state daily Gaussian HMM via Baum-Welch EM
            hmm = _fit_gaussian_hmm(feats["z_obs"], feats["dates"], n_states=N_STATES, n_iter=N_EM_ITER, seed=RANDOM_SEED)
            gamma = hmm["gamma"]
            stationary_p = np.clip(gamma.mean(axis=0), 1e-3, 1.0)
            stationary_p /= stationary_p.sum()

            # 2. Fit calibrated discriminative NWP likelihood ratio model
            zn = feats["z_nwp"]
            zn_mu = zn.mean(axis=0)
            zn_sd = np.maximum(zn.std(axis=0), 1e-6)
            zn_s = np.clip((zn - zn_mu) / zn_sd, -3.5, 3.5)

            clf = LogisticRegression(C=LOGISTIC_C, max_iter=500, random_state=RANDOM_SEED)
            clf.fit(np.repeat(zn_s, N_STATES, axis=0), np.tile(np.arange(N_STATES), len(zn_s)), sample_weight=gamma.ravel())

            # Internal 4-fold time-blocked CV to calibrate NWP likelihood tempering tau
            n_days_tr = len(zn_s)
            fold_sz = max(n_days_tr // 4, 1)
            oof_llr = np.zeros((n_days_tr, N_STATES), dtype=float)
            for f_idx in range(4):
                va = np.arange(f_idx * fold_sz, min((f_idx + 1) * fold_sz, n_days_tr))
                tr_mask = np.ones(n_days_tr, dtype=bool)
                tr_mask[va] = False
                if tr_mask.sum() < 25 or len(va) == 0:
                    continue
                c_cv = LogisticRegression(C=LOGISTIC_C, max_iter=500, random_state=RANDOM_SEED)
                c_cv.fit(
                    np.repeat(zn_s[tr_mask], N_STATES, axis=0),
                    np.tile(np.arange(N_STATES), tr_mask.sum()),
                    sample_weight=gamma[tr_mask].ravel(),
                )
                sp_cv = np.clip(gamma[tr_mask].mean(axis=0), 1e-3, 1.0)
                sp_cv /= sp_cv.sum()
                p_va = np.clip(c_cv.predict_proba(zn_s[va]), 1e-6, 1.0)
                oof_llr[va] = np.log(p_va) - np.log(sp_cv[None, :])

            contig = np.zeros(n_days_tr, dtype=bool)
            if n_days_tr > 1:
                contig[1:] = np.diff(feats["dates"]) == 1
            priors = np.tile(stationary_p, (n_days_tr, 1))
            if n_days_tr > 1:
                priors[1:] = gamma[:-1] @ hmm["A"]
            tau_eff = 1.0
            if contig.sum() > 20:
                log_pr = np.log(np.clip(priors[contig], 1e-12, 1.0))
                llr_c = oof_llr[contig]
                g_c = gamma[contig]
                best_nll = float("inf")
                for cand in np.linspace(0.25, 1.25, 21):
                    lp = log_pr + cand * llr_c
                    lp -= logsumexp(lp, axis=1, keepdims=True)
                    nll = float(-np.mean(np.sum(g_c * lp, axis=1)))
                    if nll < best_nll:
                        best_nll = nll
                        tau_eff = float(cand)

            # 3. Fit state-conditioned multi-scale intraday clearness & temperature models
            cs_2d = feats["cs_2d"]
            nwp_g = g["nwp_ghi"].to_numpy(dtype=float).reshape(n_days_tr, 96)
            lmd_g = g["lmd_ghi"].to_numpy(dtype=float).reshape(n_days_tr, 96)
            nwp_t = g["nwp_temp"].to_numpy(dtype=float).reshape(n_days_tr, 96)
            lmd_t = g["lmd_temp"].to_numpy(dtype=float).reshape(n_days_tr, 96)

            mask = (nwp_g > 0.0) & (cs_2d > 20.0)
            r_nwp = np.where(mask, np.clip(nwp_g / np.maximum(cs_2d, 1.0), 0.0, 1.25), 0.0)
            r_lmd = np.where(mask, np.clip(lmd_g / np.maximum(cs_2d, 1.0), 0.0, 1.25), 0.0)
            r_sm5 = _smooth_1d(r_nwp, win=5)
            r_sm13 = _smooth_1d(r_nwp, win=13)
            kt_n = np.repeat(np.clip(feats["kt_nwp"], 0.05, 1.10)[:, None], 96, axis=1)

            state_w_r, state_sig_r, state_w_t = [], [], []
            ta_n = (nwp_t - feats["t_seas_2d"]).mean(axis=1)
            ta_l = (lmd_t - feats["t_seas_2d"]).mean(axis=1)
            Xt_day = np.column_stack([np.ones(n_days_tr), ta_n])

            for k in range(N_STATES):
                gk = np.repeat(gamma[:, k : k + 1], 96, axis=1)
                wt = np.maximum(gk[mask], 1e-6) * (cs_2d[mask] / 1000.0)
                X_slot = np.column_stack([
                    np.ones(mask.sum()),
                    kt_n[mask],
                    (r_nwp - kt_n)[mask],
                    (r_sm5 - kt_n)[mask],
                    (r_sm13 - kt_n)[mask],
                ])
                y_slot = r_lmd[mask]
                hub = HuberRegressor(epsilon=1.15, alpha=1.0, fit_intercept=False, max_iter=300)
                hub.fit(X_slot, y_slot, sample_weight=wt)
                wk = hub.coef_.copy()
                res = y_slot - X_slot @ wk
                w_var = float(np.sum(wt * (res ** 2)) / max(np.sum(wt), 1e-6))
                state_w_r.append(wk)
                state_sig_r.append(np.sqrt(max(w_var, 1e-4)))

                wt_day = np.sqrt(np.maximum(gamma[:, k], 1e-6))
                Xw_t = Xt_day * wt_day[:, None]
                w_tk = np.linalg.solve(Xw_t.T @ Xw_t + np.diag([0.0, 1.0]), Xw_t.T @ (ta_l * wt_day))
                state_w_t.append(w_tk)

            models[site] = {
                "cs_p": cs_p,
                "ts_w": ts_w,
                "pv_w": pv_w,
                "hmm": hmm,
                "zn_mu": zn_mu,
                "zn_sd": zn_sd,
                "clf": clf,
                "stationary_p": stationary_p,
                "tau_eff": tau_eff,
                "state_w_r": np.array(state_w_r, dtype=float),
                "state_sig_r": np.array(state_sig_r, dtype=float),
                "state_w_t": np.array(state_w_t, dtype=float),
            }
    return models


def predict(models, history, forecast):
    """Predict 96 day-ahead PV power values (MW) in exact forecast row order."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        site = forecast["site"].iloc[0]
        m = models[site]

        # Preserve exact caller row order even if unsorted
        f_order = np.argsort(forecast["time"].to_numpy())
        inv_order = np.empty_like(f_order)
        inv_order[f_order] = np.arange(len(f_order))
        f_sorted = forecast.iloc[f_order].reset_index(drop=True)
        h_sorted = history.sort_values("time").reset_index(drop=True)

        # 1. Forward-filter 7-day history -> one-step Markov prior P(S_t | H)
        if len(h_sorted) >= 96:
            h_trim = h_sorted.iloc[-(len(h_sorted) // 96) * 96 :].reset_index(drop=True)
            h_feats = _extract_daily_features(h_trim, m["cs_p"], m["ts_w"], has_obs=True)
            alpha_prev = _forward_filter_hmm(m["hmm"], h_feats["z_obs"])
            prior = alpha_prev @ m["hmm"]["A"]
        else:
            prior = m["stationary_p"].copy()

        # 2. Forecast-day NWP likelihood ratio -> Bayesian posterior P(S_t | H, NWP)
        f_feats = _extract_daily_features(f_sorted, m["cs_p"], m["ts_w"], has_obs=False)
        zn = f_feats["z_nwp"][0]
        zn_s = np.clip((zn - m["zn_mu"]) / m["zn_sd"], -3.5, 3.5)[None, :]
        p_disc = np.clip(m["clf"].predict_proba(zn_s)[0], 1e-6, 1.0)
        log_lr = np.log(p_disc) - np.log(np.clip(m["stationary_p"], 1e-6, 1.0))
        log_post = np.log(np.clip(prior, 1e-12, 1.0)) + m["tau_eff"] * log_lr
        post = np.exp(log_post - logsumexp(log_post))

        # 3. State-conditioned slot-level power distributions
        cs = f_feats["cs_2d"][0]
        t_seas = f_feats["t_seas_2d"][0]
        nwp_g = f_sorted["nwp_ghi"].to_numpy(dtype=float)
        nwp_t = f_sorted["nwp_temp"].to_numpy(dtype=float)
        cap = f_sorted["capacity_mw"].to_numpy(dtype=float)

        mask = (nwp_g > 0.0) & (cs > 20.0)
        r_nwp = np.where(mask, np.clip(nwp_g / np.maximum(cs, 1.0), 0.0, 1.25), 0.0)
        r_sm5 = _smooth_1d(r_nwp, win=5)
        r_sm13 = _smooth_1d(r_nwp, win=13)
        kt_n = float(np.clip(f_feats["kt_nwp"][0], 0.05, 1.10))

        X_slot = np.column_stack([
            np.ones(96),
            np.full(96, kt_n),
            r_nwp - kt_n,
            r_sm5 - kt_n,
            r_sm13 - kt_n,
        ])
        ta_n = nwp_t - t_seas
        ta_n_mean = float(ta_n.mean())

        p_means = np.zeros((96, N_STATES), dtype=float)
        p_stds = np.zeros((96, N_STATES), dtype=float)
        for k in range(N_STATES):
            r_hat = np.clip(X_slot @ m["state_w_r"][k], 0.0, 1.15)
            g_hat = np.where(nwp_g > 0.0, np.where(cs > 20.0, r_hat * cs, nwp_g), 0.0)
            ta_hat_mean = m["state_w_t"][k, 0] + m["state_w_t"][k, 1] * ta_n_mean
            t_hat = t_seas + ta_hat_mean + 0.5 * (ta_n - ta_n_mean)
            p_means[:, k] = _eval_pv_curve(g_hat, t_hat, m["pv_w"])

            sig_k = m["state_sig_r"][k]
            g_hi = np.where(nwp_g > 0.0, np.where(cs > 20.0, np.clip(r_hat + sig_k, 0.0, 1.2) * cs, nwp_g), 0.0)
            g_lo = np.where(nwp_g > 0.0, np.where(cs > 20.0, np.clip(r_hat - sig_k, 0.0, 1.2) * cs, nwp_g), 0.0)
            p_stds[:, k] = np.maximum(
                0.5 * (_eval_pv_curve(g_hi, t_hat, m["pv_w"]) - _eval_pv_curve(g_lo, t_hat, m["pv_w"])),
                1e-4,
            )

        # 4. L1-optimal posterior predictive mixture median
        p_pred = _mixture_median(post, p_means, p_stds)
        p_pred = np.where(nwp_g > 0.0, np.clip(p_pred, 0.0, 1.0), 0.0)
        out_mw = (p_pred * cap)[inv_order]
        return np.asarray(out_mw, dtype=float)
