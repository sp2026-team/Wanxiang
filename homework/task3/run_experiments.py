"""Reproducible experiment suite for Task 3 (EDA, Multi-Season Validation, Ablations, Failure Analysis & 300 dpi Figures).

Run from homework/task3/ (where train.csv and solution.py reside):
    python run_experiments.py
"""

import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logsumexp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import solution

warnings.filterwarnings("ignore", category=RuntimeWarning)

# Configure crisp CJK-capable publication styling
plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "PingFang SC", "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
RES_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

STATE_NAMES_CN = ["状态0: 阴天", "状态1: 多云波动", "状态2: 晴朗"]
STATE_COLORS = ["#4C72B0", "#DD8452", "#55A868"]


# ---------------------------------------------------------------------------
# Helper: Strict Leak-Free Window Builder
# ---------------------------------------------------------------------------
def build_cases(df_slice):
    cases, labels = [], []
    for site, d in df_slice.groupby("site"):
        d = d.sort_values("time").reset_index(drop=True)
        n_win = len(d) // 768
        for i in range(n_win):
            c = d.iloc[i * 768 : (i + 1) * 768]
            cid = f"{site}_{c.time.iloc[-1].strftime('%Y%m%d')}"
            cases.append((cid, c.iloc[:-96].copy(), c.iloc[-96:, :5].copy()))
            labels.append(c.iloc[-96:].copy())
    return cases, pd.concat(labels, ignore_index=True)


# ---------------------------------------------------------------------------
# Baseline & Ablation Model Variants (Built Directly on solution.py Primitives)
# ---------------------------------------------------------------------------
def fit_orig_ridge(train):
    models = {}
    for site, df in train.groupby("site"):
        x = df["nwp_ghi"].to_numpy(dtype=float) / 1000.0
        y = (df["power_mw"] / df["capacity_mw"]).to_numpy(dtype=float)
        models[site] = float((x @ y) / (x @ x + 1.0))
    return models


def pred_orig_ridge(models, history, forecast):
    coef = models[forecast["site"].iloc[0]]
    return np.clip(coef * forecast["nwp_ghi"].to_numpy(dtype=float) / 1000.0, 0.0, 1.0) * forecast["capacity_mw"].to_numpy(dtype=float)


def fit_phys_raw(train):
    return {s: solution._fit_pv_curve(g.sort_values("time")) for s, g in train.groupby("site")}


def pred_phys_raw(models, history, forecast):
    w = models[forecast["site"].iloc[0]]
    p = solution._eval_pv_curve(forecast["nwp_ghi"].to_numpy(dtype=float), forecast["nwp_temp"].to_numpy(dtype=float), w)
    return p * forecast["capacity_mw"].to_numpy(dtype=float)


def fit_stateless_calib(train):
    models = {}
    for s, g in train.groupby("site"):
        g = g.sort_values("time").reset_index(drop=True)
        cs_p = solution._fit_clearsky(g)
        ts_w = solution._fit_seasonal_temp(g)
        pv_w = solution._fit_pv_curve(g)
        feats = solution._extract_daily_features(g, cs_p, ts_w, has_obs=True)
        n_days = len(g) // 96
        cs_2d = feats["cs_2d"]
        nwp_g = g["nwp_ghi"].to_numpy(dtype=float).reshape(n_days, 96)
        lmd_g = g["lmd_ghi"].to_numpy(dtype=float).reshape(n_days, 96)
        nwp_t = g["nwp_temp"].to_numpy(dtype=float).reshape(n_days, 96)
        lmd_t = g["lmd_temp"].to_numpy(dtype=float).reshape(n_days, 96)
        mask = (nwp_g > 0.0) & (cs_2d > 20.0)
        r_nwp = np.where(mask, np.clip(nwp_g / np.maximum(cs_2d, 1.0), 0.0, 1.25), 0.0)
        r_lmd = np.where(mask, np.clip(lmd_g / np.maximum(cs_2d, 1.0), 0.0, 1.25), 0.0)
        r_sm5 = solution._smooth_1d(r_nwp, win=5)
        r_sm13 = solution._smooth_1d(r_nwp, win=13)
        kt_n = np.repeat(np.clip(feats["kt_nwp"], 0.05, 1.10)[:, None], 96, axis=1)
        vol_n = np.repeat(feats["z_nwp"][:, 1:2], 96, axis=1)
        nta = np.repeat(feats["z_nwp"][:, 5:6], 96, axis=1)
        X = np.column_stack([
            np.ones(mask.sum()), kt_n[mask], vol_n[mask], nta[mask],
            (r_nwp - kt_n)[mask], (r_sm5 - kt_n)[mask], (r_sm13 - kt_n)[mask],
        ])
        y = r_lmd[mask]
        wt = cs_2d[mask] / 1000.0
        Xw = X * np.sqrt(wt)[:, None]
        yw = y * np.sqrt(wt)
        w_r = np.linalg.solve(Xw.T @ Xw + np.diag([0.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]), Xw.T @ yw)
        ta_n = (nwp_t - feats["t_seas_2d"]).ravel()
        ta_l = (lmd_t - feats["t_seas_2d"]).ravel()
        w_t, *_ = np.linalg.lstsq(np.column_stack([np.ones_like(ta_n), ta_n]), ta_l, rcond=None)
        models[s] = {"cs_p": cs_p, "ts_w": ts_w, "pv_w": pv_w, "w_r": w_r, "w_t": w_t}
    return models


def pred_stateless_calib(models, history, forecast):
    m = models[forecast["site"].iloc[0]]
    f_s = forecast.sort_values("time").reset_index(drop=True)
    feats = solution._extract_daily_features(f_s, m["cs_p"], m["ts_w"], has_obs=False)
    cs = feats["cs_2d"][0]
    t_seas = feats["t_seas_2d"][0]
    nwp_g = f_s["nwp_ghi"].to_numpy(dtype=float)
    nwp_t = f_s["nwp_temp"].to_numpy(dtype=float)
    mask = (nwp_g > 0.0) & (cs > 20.0)
    r_nwp = np.where(mask, np.clip(nwp_g / np.maximum(cs, 1.0), 0.0, 1.25), 0.0)
    r_sm5 = solution._smooth_1d(r_nwp, win=5)
    r_sm13 = solution._smooth_1d(r_nwp, win=13)
    kt_n = float(np.clip(feats["kt_nwp"][0], 0.05, 1.10))
    vol_n = float(feats["z_nwp"][0, 1])
    nta = float(feats["z_nwp"][0, 5])
    X = np.column_stack([
        np.ones(96), np.full(96, kt_n), np.full(96, vol_n), np.full(96, nta),
        r_nwp - kt_n, r_sm5 - kt_n, r_sm13 - kt_n,
    ])
    r_hat = np.clip(X @ m["w_r"], 0.0, 1.15)
    g_hat = np.where(nwp_g > 0.0, np.where(cs > 20.0, r_hat * cs, nwp_g), 0.0)
    t_hat = t_seas + m["w_t"][0] + m["w_t"][1] * (nwp_t - t_seas)
    return solution._eval_pv_curve(g_hat, t_hat, m["pv_w"]) * f_s["capacity_mw"].to_numpy(dtype=float)


def predict_hmm_variant(models, history, forecast, hist_days=7, decision="median", oracle_day_df=None, return_diag=False):
    """Unified predictor for ablation variants (hist_days=0/1/3/7, decision='mean'/'median', or oracle true state)."""
    site = forecast["site"].iloc[0]
    m = models[site]
    f_s = forecast.sort_values("time").reset_index(drop=True)
    h_s = history.sort_values("time").reset_index(drop=True)

    # Prior from history (L days)
    if hist_days > 0 and len(h_s) >= 96:
        use_rows = min(len(h_s), hist_days * 96)
        use_rows = (use_rows // 96) * 96
        h_trim = h_s.iloc[-use_rows:].reset_index(drop=True)
        h_feats = solution._extract_daily_features(h_trim, m["cs_p"], m["ts_w"], has_obs=True)
        alpha_prev = solution._forward_filter_hmm(m["hmm"], h_feats["z_obs"])
        prior = alpha_prev @ m["hmm"]["A"]
    else:
        alpha_prev = m["stationary_p"].copy()
        prior = m["stationary_p"].copy()

    # NWP likelihood
    f_feats = solution._extract_daily_features(f_s, m["cs_p"], m["ts_w"], has_obs=False)
    zn = f_feats["z_nwp"][0]
    zn_s = np.clip((zn - m["zn_mu"]) / m["zn_sd"], -3.5, 3.5)[None, :]
    p_disc = np.clip(m["clf"].predict_proba(zn_s)[0], 1e-6, 1.0)
    log_lr = np.log(p_disc) - np.log(np.clip(m["stationary_p"], 1e-6, 1.0))

    if oracle_day_df is not None:
        # Reference upper bound using true forecast-day observation (NEVER used in actual model)
        comb = pd.concat([h_s.iloc[-672:], oracle_day_df], ignore_index=True)
        c_feats = solution._extract_daily_features(comb, m["cs_p"], m["ts_w"], has_obs=True)
        post = solution._forward_filter_hmm(m["hmm"], c_feats["z_obs"])
    else:
        log_post = np.log(np.clip(prior, 1e-12, 1.0)) + m["tau_eff"] * log_lr
        post = np.exp(log_post - logsumexp(log_post))

    cs = f_feats["cs_2d"][0]
    t_seas = f_feats["t_seas_2d"][0]
    nwp_g = f_s["nwp_ghi"].to_numpy(dtype=float)
    nwp_t = f_s["nwp_temp"].to_numpy(dtype=float)
    cap = f_s["capacity_mw"].to_numpy(dtype=float)
    mask = (nwp_g > 0.0) & (cs > 20.0)
    r_nwp = np.where(mask, np.clip(nwp_g / np.maximum(cs, 1.0), 0.0, 1.25), 0.0)
    r_sm5 = solution._smooth_1d(r_nwp, win=5)
    r_sm13 = solution._smooth_1d(r_nwp, win=13)
    kt_n = float(np.clip(f_feats["kt_nwp"][0], 0.05, 1.10))

    X_slot = np.column_stack([np.ones(96), np.full(96, kt_n), r_nwp - kt_n, r_sm5 - kt_n, r_sm13 - kt_n])
    ta_n = nwp_t - t_seas
    ta_nm = float(ta_n.mean())

    p_means = np.zeros((96, solution.N_STATES), dtype=float)
    p_stds = np.zeros((96, solution.N_STATES), dtype=float)
    for k in range(solution.N_STATES):
        r_hat = np.clip(X_slot @ m["state_w_r"][k], 0.0, 1.15)
        g_hat = np.where(nwp_g > 0.0, np.where(cs > 20.0, r_hat * cs, nwp_g), 0.0)
        t_hat = t_seas + m["state_w_t"][k, 0] + m["state_w_t"][k, 1] * ta_nm + 0.5 * (ta_n - ta_nm)
        p_means[:, k] = solution._eval_pv_curve(g_hat, t_hat, m["pv_w"])
        sig_k = m["state_sig_r"][k]
        g_hi = np.where(nwp_g > 0.0, np.where(cs > 20.0, np.clip(r_hat + sig_k, 0.0, 1.2) * cs, nwp_g), 0.0)
        g_lo = np.where(nwp_g > 0.0, np.where(cs > 20.0, np.clip(r_hat - sig_k, 0.0, 1.2) * cs, nwp_g), 0.0)
        p_stds[:, k] = np.maximum(0.5 * (solution._eval_pv_curve(g_hi, t_hat, m["pv_w"]) - solution._eval_pv_curve(g_lo, t_hat, m["pv_w"])), 1e-4)

    p_pred = (p_means @ post) if decision == "mean" else solution._mixture_median(post, p_means, p_stds)
    p_pred = np.where(nwp_g > 0.0, np.clip(p_pred, 0.0, 1.0), 0.0) * cap
    if return_diag:
        return p_pred, {
            "alpha_prev": alpha_prev, "prior": prior, "p_disc": p_disc, "post": post,
            "kt_nwp": kt_n, "vol_nwp": float(zn[1]), "tau_eff": m["tau_eff"],
        }
    return p_pred


# ---------------------------------------------------------------------------
# Main Experiment Pipeline
# ---------------------------------------------------------------------------
def main():
    df_all = pd.read_csv(ROOT / "train.csv", parse_dates=["time"])
    t_min = df_all["time"].min()

    # =======================================================================
    # PART 1: EDA & Full-Year Unsupervised HMM Regime Discovery
    # =======================================================================
    print("=== [1/5] Running EDA & HMM Regime Analysis ===")
    full_models = solution.fit(df_all)
    eda_rows = []
    eda_plot_data = {}
    for s in ["A", "B", "C"]:
        g = df_all[df_all["site"] == s].sort_values("time").reset_index(drop=True)
        m = full_models[s]
        feats = solution._extract_daily_features(g, m["cs_p"], m["ts_w"], has_obs=True)
        hmm = m["hmm"]
        states = np.argmax(hmm["gamma"], axis=1)
        pv_w = m["pv_w"]
        eta = pv_w[0]
        gamma_t = -pv_w[1] / pv_w[0]
        k_noct = pv_w[2] / pv_w[1]
        eda_plot_data[s] = {
            "g": g, "feats": feats, "states": states, "A": hmm["A"], "pv_w": pv_w,
            "cap": float(g["capacity_mw"].iloc[0]),
        }
        for k in range(3):
            mk = states == k
            eda_rows.append({
                "site": s,
                "capacity_mw": float(g["capacity_mw"].iloc[0]),
                "pv_eta": round(float(eta), 4),
                "pv_temp_coeff_per_C": round(float(-gamma_t), 5),
                "pv_noct_factor": round(float(k_noct), 2),
                "state": k,
                "state_name": STATE_NAMES_CN[k],
                "n_days": int(mk.sum()),
                "share_pct": round(float(mk.mean() * 100), 1),
                "stay_prob_A_kk": round(float(hmm["A"][k, k]), 3),
                "kt_lmd_mean": round(float(feats["kt_lmd"][mk].mean()), 3),
                "kt_lmd_std": round(float(feats["kt_lmd"][mk].std()), 3),
                "vol_lmd_mean": round(float(feats["z_obs"][mk, 1].mean()), 4),
                "kt_nwp_mean": round(float(feats["kt_nwp"][mk].mean()), 3),
                "kt_nwp_std": round(float(feats["kt_nwp"][mk].std()), 3),
                "vol_nwp_mean": round(float(feats["z_nwp"][mk, 1].mean()), 4),
                "temp_anom_lmd_C": round(float(feats["z_obs"][mk, 3].mean()), 2),
                "temp_anom_nwp_C": round(float(feats["z_nwp"][mk, 5].mean()), 2),
            })
    eda_df = pd.DataFrame(eda_rows)
    eda_df.to_csv(RES_DIR / "eda_site_states.csv", index=False)
    print(eda_df[["site", "state", "n_days", "stay_prob_A_kk", "kt_lmd_mean", "vol_lmd_mean", "kt_nwp_std", "vol_nwp_mean", "temp_anom_lmd_C"]].to_string(index=False))

    # Build reference day-level true state lookup (used ONLY for post-hoc regime stratification & failure diagnosis!)
    true_state_map = {}
    for s in ["A", "B", "C"]:
        d_ords = eda_plot_data[s]["feats"]["dates"]
        st = eda_plot_data[s]["states"]
        for i, d_ord in enumerate(d_ords):
            true_state_map[(s, int(d_ord))] = (int(st[i]), int(st[i - 1]) if i > 0 else int(st[i]))

    # =======================================================================
    # PART 2: Multi-Season Expanding Validation (4 Seasons, 48 Samples)
    #         & Full-Year 4-Quarter Purged Blocked CV (132 Samples)
    # =======================================================================
    print("\n=== [2/5] Running Multi-Season Expanding & 4-Quarter Purged Blocked CV ===")
    model_specs = [
        ("SeasonalNaive",          lambda tr: None,          lambda m, h, f, od: h["power_mw"].to_numpy(dtype=float)[-96:]),
        ("OrigRidge",              fit_orig_ridge,           lambda m, h, f, od: pred_orig_ridge(m, h, f)),
        ("PhysicalPV_RawNWP",      fit_phys_raw,             lambda m, h, f, od: pred_phys_raw(m, h, f)),
        ("Stateless_NWPCalib",     fit_stateless_calib,      lambda m, h, f, od: pred_stateless_calib(m, h, f)),
        ("HMM_NoHist_Mean",        solution.fit,             lambda m, h, f, od: predict_hmm_variant(m, h, f, hist_days=0, decision="mean")),
        ("HMM_NoHist_Median",      solution.fit,             lambda m, h, f, od: predict_hmm_variant(m, h, f, hist_days=0, decision="median")),
        ("HMM_7dHist_Mean",        solution.fit,             lambda m, h, f, od: predict_hmm_variant(m, h, f, hist_days=7, decision="mean")),
        ("HMM_7dHist_Median_Ours", solution.fit,             lambda m, h, f, od: solution.predict(m, h, f)),
        ("Oracle_TrueState_Bound", solution.fit,             lambda m, h, f, od: predict_hmm_variant(m, h, f, hist_days=7, decision="median", oracle_day_df=od)),
    ]

    # Pre-fit shared HMM model per split so we don't repeat identical solution.fit() 5 times!
    def run_splits(split_specs, purged=False):
        per_model_split = {name: {} for name, _, _ in model_specs}
        per_model_site = {name: {"A": [], "B": [], "C": []} for name, _, _ in model_specs}
        per_model_all = {name: [] for name, _, _ in model_specs}
        case_records = []  # detailed per-sample records for Default(Dec) and 4Q-CV

        for sp_name, d0, d1 in split_specs:
            c0 = t_min + pd.Timedelta(days=d0)
            c1 = t_min + pd.Timedelta(days=d1)
            if purged:
                tr = df_all[(df_all["time"] < c0 - pd.Timedelta(days=7)) | (df_all["time"] >= c1 + pd.Timedelta(days=7))].copy()
            else:
                tr = df_all[df_all["time"] < c0].copy()
            te = df_all[(df_all["time"] >= c0) & (df_all["time"] < c1)].copy()
            cases, truth = build_cases(te)

            # Fit distinct model families once per split
            fitted_cache = {
                "none": None,
                "orig": fit_orig_ridge(tr),
                "phys": fit_phys_raw(tr),
                "stateless": fit_stateless_calib(tr),
                "hmm": solution.fit(tr),
            }
            cache_key = {
                "SeasonalNaive": "none",
                "OrigRidge": "orig",
                "PhysicalPV_RawNWP": "phys",
                "Stateless_NWPCalib": "stateless",
                "HMM_NoHist_Mean": "hmm",
                "HMM_NoHist_Median": "hmm",
                "HMM_7dHist_Mean": "hmm",
                "HMM_7dHist_Median_Ours": "hmm",
                "Oracle_TrueState_Bound": "hmm",
            }

            # Also evaluate history window lengths L = 0, 1, 3, 7 on 4Q-CV!
            split_preds = {}
            for name, _, pfn in model_specs:
                m_obj = fitted_cache[cache_key[name]]
                preds = []
                for idx, (cid, h, f) in enumerate(cases):
                    od = truth.iloc[idx * 96 : (idx + 1) * 96]
                    preds.append(np.asarray(pfn(m_obj, h.copy(), f.copy(), od), dtype=float))
                pred_arr = np.concatenate(preds)
                split_preds[name] = pred_arr
                err = np.abs(pred_arr - truth["power_mw"].to_numpy()) / truth["capacity_mw"].to_numpy() * 100.0
                per_model_split[name][sp_name] = float(err.mean())
                per_model_all[name].append(err)
                for s in ["A", "B", "C"]:
                    ms = (truth["site"].to_numpy() == s)
                    per_model_site[name][s].append(err[ms])

            # Store rich per-sample diagnostics (including L=0,1,3,7 history lengths)
            m_hmm = fitted_cache["hmm"]
            for idx, (cid, h, f) in enumerate(cases):
                s = f["site"].iloc[0]
                cap = float(f["capacity_mw"].iloc[0])
                od = truth.iloc[idx * 96 : (idx + 1) * 96]
                y_true = od["power_mw"].to_numpy(dtype=float)
                d_ord = int(f["time"].iloc[0].date().toordinal())
                st_true, st_prev = true_state_map[(s, d_ord)]
                regime_type = "Persistent" if st_true == st_prev else "Transition"

                p_ours, diag = predict_hmm_variant(m_hmm, h.copy(), f.copy(), hist_days=7, decision="median", return_diag=True)
                p_L0 = predict_hmm_variant(m_hmm, h.copy(), f.copy(), hist_days=0, decision="median")
                p_L1 = predict_hmm_variant(m_hmm, h.copy(), f.copy(), hist_days=1, decision="median")
                p_L3 = predict_hmm_variant(m_hmm, h.copy(), f.copy(), hist_days=3, decision="median")
                p_orig = split_preds["OrigRidge"][idx * 96 : (idx + 1) * 96]
                p_naive = split_preds["SeasonalNaive"][idx * 96 : (idx + 1) * 96]
                p_oracle = split_preds["Oracle_TrueState_Bound"][idx * 96 : (idx + 1) * 96]

                # True daily kt
                f_true_feats = solution._extract_daily_features(od.sort_values("time"), m_hmm[s]["cs_p"], m_hmm[s]["ts_w"], has_obs=True)
                h_feats = solution._extract_daily_features(h.sort_values("time"), m_hmm[s]["cs_p"], m_hmm[s]["ts_w"], has_obs=True)

                case_records.append({
                    "split": sp_name, "case_id": cid, "site": s, "date": f["time"].iloc[0].strftime("%Y-%m-%d"),
                    "state_prev": st_prev, "state_true": st_true, "regime_type": regime_type,
                    "kt_prev": round(float(h_feats["kt_lmd"][-1]), 3),
                    "kt_nwp": round(float(diag["kt_nwp"]), 3),
                    "kt_true": round(float(f_true_feats["kt_lmd"][0]), 3),
                    "vol_nwp": round(float(diag["vol_nwp"]), 4),
                    "vol_true": round(float(f_true_feats["z_obs"][0, 1]), 4),
                    "prior_s0": round(float(diag["prior"][0]), 3), "prior_s1": round(float(diag["prior"][1]), 3), "prior_s2": round(float(diag["prior"][2]), 3),
                    "nwp_p0": round(float(diag["p_disc"][0]), 3), "nwp_p1": round(float(diag["p_disc"][1]), 3), "nwp_p2": round(float(diag["p_disc"][2]), 3),
                    "post_s0": round(float(diag["post"][0]), 3), "post_s1": round(float(diag["post"][1]), 3), "post_s2": round(float(diag["post"][2]), 3),
                    "nmae_naive": float(np.mean(np.abs(p_naive - y_true)) / cap * 100.0),
                    "nmae_orig": float(np.mean(np.abs(p_orig - y_true)) / cap * 100.0),
                    "nmae_L0": float(np.mean(np.abs(p_L0 - y_true)) / cap * 100.0),
                    "nmae_L1": float(np.mean(np.abs(p_L1 - y_true)) / cap * 100.0),
                    "nmae_L3": float(np.mean(np.abs(p_L3 - y_true)) / cap * 100.0),
                    "nmae_ours": float(np.mean(np.abs(p_ours - y_true)) / cap * 100.0),
                    "nmae_oracle": float(np.mean(np.abs(p_oracle - y_true)) / cap * 100.0),
                    "y_true": y_true, "p_orig": p_orig, "p_ours": p_ours, "p_L0": p_L0,
                    "nwp_ghi": f["nwp_ghi"].to_numpy(dtype=float), "lmd_ghi": od["lmd_ghi"].to_numpy(dtype=float),
                    "cap": cap,
                })

        summary_rows = []
        for name, _, _ in model_specs:
            row = {"model": name}
            for sp_name, _, _ in split_specs:
                row[sp_name] = round(per_model_split[name][sp_name], 4)
            for s in ["A", "B", "C"]:
                row[f"Site_{s}"] = round(float(np.concatenate(per_model_site[name][s]).mean()), 4)
            row["Overall_nMAE"] = round(float(np.concatenate(per_model_all[name]).mean()), 4)
            summary_rows.append(row)
        return pd.DataFrame(summary_rows), case_records

    exp_specs = [
        ("Spring_May", 120, 152),
        ("Summer_Aug", 200, 232),
        ("Autumn_Oct", 270, 302),
        ("Winter_Dec", 333, 365),
    ]
    exp_df, exp_cases = run_splits(exp_specs, purged=False)
    exp_df.to_csv(RES_DIR / "multiseason_expanding_results.csv", index=False)

    q_specs = [("Q1_WinSpr", 0, 88), ("Q2_SprSum", 91, 179), ("Q3_SumAut", 182, 270), ("Q4_AutWin", 273, 361)]
    q_df, q_cases = run_splits(q_specs, purged=True)
    q_df.to_csv(RES_DIR / "full_year_4q_cv_results.csv", index=False)

    # Default validation (Winter_Dec) per-site breakdown
    dec_only_df, dec_cases = run_splits([("Winter_Dec", 333, 365)], purged=False)
    dec_only_df.to_csv(RES_DIR / "default_val_comparison.csv", index=False)

    # Component Ablation Master Table
    abl_df = pd.DataFrame({
        "model": exp_df["model"],
        "Default_Dec_12": dec_only_df["Overall_nMAE"],
        "Expanding_4Season_48": exp_df["Overall_nMAE"],
        "FullYear_4QCV_132": q_df["Overall_nMAE"],
    })
    orig_dec = float(abl_df.loc[abl_df["model"] == "OrigRidge", "Default_Dec_12"].iloc[0])
    orig_exp = float(abl_df.loc[abl_df["model"] == "OrigRidge", "Expanding_4Season_48"].iloc[0])
    orig_4q = float(abl_df.loc[abl_df["model"] == "OrigRidge", "FullYear_4QCV_132"].iloc[0])
    abl_df["RelGain_vs_Orig_Dec_pct"] = ((orig_dec - abl_df["Default_Dec_12"]) / orig_dec * 100.0).round(2)
    abl_df["RelGain_vs_Orig_Exp4S_pct"] = ((orig_exp - abl_df["Expanding_4Season_48"]) / orig_exp * 100.0).round(2)
    abl_df["RelGain_vs_Orig_4QCV_pct"] = ((orig_4q - abl_df["FullYear_4QCV_132"]) / orig_4q * 100.0).round(2)
    abl_df.to_csv(RES_DIR / "ablation_components.csv", index=False)

    print("\n--- Component Ablation Master Table ---")
    print(abl_df.to_string(index=False))
    print("\n--- Default Local Val (Dec, 12 samples) Per-Site ---")
    print(dec_only_df.to_string(index=False))
    print("\n--- Expanding 4-Season Validation (48 samples) ---")
    print(exp_df.to_string(index=False))
    print("\n--- Full-Year 4Q Purged CV (132 samples) ---")
    print(q_df.to_string(index=False))

    # =======================================================================
    # PART 3: History Window Length & Regime-Conditioned Ablation (Tests H3!)
    # =======================================================================
    print("\n=== [3/5] Running History Window & Regime-Conditioned Ablation (H3) ===")
    q_meta = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, np.ndarray)} for r in q_cases])
    reg_rows = []
    subsets = [
        ("All_Days", np.ones(len(q_meta), dtype=bool)),
        ("Persistent_(S_t==S_{t-1})", q_meta["regime_type"] == "Persistent"),
        ("Transition_(S_t!=S_{t-1})", q_meta["regime_type"] == "Transition"),
        ("True_Overcast_(S=0)", q_meta["state_true"] == 0),
        ("True_Cloudy_(S=1)", q_meta["state_true"] == 1),
        ("True_Clear_(S=2)", q_meta["state_true"] == 2),
    ]
    for label, mask in subsets:
        sub = q_meta[mask]
        reg_rows.append({
            "subset": label,
            "n_samples": int(len(sub)),
            "SeasonalNaive": round(float(sub["nmae_naive"].mean()), 4),
            "OrigRidge": round(float(sub["nmae_orig"].mean()), 4),
            "HMM_L0_NoHist": round(float(sub["nmae_L0"].mean()), 4),
            "HMM_L1_1Day": round(float(sub["nmae_L1"].mean()), 4),
            "HMM_L3_3Days": round(float(sub["nmae_L3"].mean()), 4),
            "HMM_L7_7Days_Ours": round(float(sub["nmae_ours"].mean()), 4),
            "Hist_Gain_L7_vs_L0_pp": round(float(sub["nmae_L0"].mean() - sub["nmae_ours"].mean()), 4),
            "Oracle_Bound": round(float(sub["nmae_oracle"].mean()), 4),
        })
    reg_df = pd.DataFrame(reg_rows)
    reg_df.to_csv(RES_DIR / "ablation_history_and_regimes.csv", index=False)
    print(reg_df.to_string(index=False))

    # =======================================================================
    # PART 4: Failure Case Analysis (Default Dec + Full-Year 4Q-CV)
    # =======================================================================
    print("\n=== [4/5] Running Failure Case Analysis ===")
    dec_meta = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, np.ndarray)} for r in dec_cases])
    dec_meta["source"] = "Default_Dec"
    q_meta_copy = q_meta.copy()
    q_meta_copy["source"] = "4Q_CV"
    all_meta = pd.concat([dec_meta, q_meta_copy], ignore_index=True)
    all_meta["delta_vs_orig"] = (all_meta["nmae_ours"] - all_meta["nmae_orig"]).round(4)
    all_meta["delta_vs_L0"] = (all_meta["nmae_ours"] - all_meta["nmae_L0"]).round(4)

    # Top failure cases (highest nmae_ours) in 4Q-CV and Default Dec
    top_fail = pd.concat([
        dec_meta.sort_values("nmae_ours", ascending=False).head(5),
        q_meta_copy.sort_values("nmae_ours", ascending=False).head(10),
    ], ignore_index=True)
    top_fail["delta_vs_orig"] = (top_fail["nmae_ours"] - top_fail["nmae_orig"]).round(4)
    top_fail["delta_vs_L0"] = (top_fail["nmae_ours"] - top_fail["nmae_L0"]).round(4)
    top_fail.to_csv(RES_DIR / "failure_cases_detail.csv", index=False)
    print("\n--- Default Dec All 12 Samples ---")
    print(dec_meta[["case_id", "state_prev", "state_true", "regime_type", "kt_prev", "kt_nwp", "kt_true", "nmae_orig", "nmae_L0", "nmae_ours"]].to_string(index=False))
    print("\n--- Top 8 Highest-Error Cases in 4Q-CV ---")
    print(q_meta_copy.sort_values("nmae_ours", ascending=False).head(8)[
        ["case_id", "state_prev", "state_true", "regime_type", "kt_prev", "kt_nwp", "kt_true", "nmae_orig", "nmae_L0", "nmae_ours"]
    ].to_string(index=False))

    # =======================================================================
    # PART 5: Generate 4 Publication-Grade 300 dpi Figures
    # =======================================================================
    print("\n=== [5/5] Generating 300 dpi Figures ===")

    # --- Figure 1: EDA & Unsupervised HMM Regime Discovery ---
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    # Panel (a): Site B 2D latent regime scatter (kt_lmd vs vol_lmd)
    ax = axes[0]
    dB = eda_plot_data["B"]
    for k in range(3):
        mk = dB["states"] == k
        ax.scatter(
            dB["feats"]["kt_lmd"][mk], dB["feats"]["z_obs"][mk, 1],
            c=STATE_COLORS[k], label=f"{STATE_NAMES_CN[k]} (n={mk.sum()})",
            alpha=0.78, s=28, edgecolors="white", linewidth=0.4,
        )
    ax.set_xlabel("日实测晴空指数 $K_t^{\\mathrm{lmd}}$", fontsize=10.5)
    ax.set_ylabel("日内辐照度波动率 $\\mathrm{vol}_{\\mathrm{lmd}}$", fontsize=10.5)
    ax.set_title("(a) 场站 B 日级观测特征与无监督 HMM 隐状态分离", fontsize=11, fontweight="bold")
    ax.legend(frameon=False, fontsize=8.8, loc="upper left")
    ax.grid(alpha=0.25, linestyle="--")

    # Panel (b): Learned Markov Transition Matrix A (Site B & C comparison or 3-site persistence bar + Site B heatmap)
    ax = axes[1]
    A_mat = dB["A"]
    im = ax.imshow(A_mat, cmap="YlGnBu", vmin=0.0, vmax=0.85)
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xticklabels(["阴天(0)", "多云(1)", "晴朗(2)"], fontsize=9.5)
    ax.set_yticklabels(["阴天(0)", "多云(1)", "晴朗(2)"], fontsize=9.5)
    ax.set_xlabel("次日状态 $S_t$", fontsize=10.5)
    ax.set_ylabel("前日状态 $S_{t-1}$", fontsize=10.5)
    ax.set_title("(b) 场站 B 学习得到的马尔可夫转移矩阵 $A$", fontsize=11, fontweight="bold")
    for i in range(3):
        for j in range(3):
            val = A_mat[i, j]
            ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                    color="white" if val > 0.48 else "black", fontsize=10.5, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8.5)

    # Panel (c): Physical PV Curve & Thermal Derating (Winter Cold vs Summer Hot on Site B)
    ax = axes[2]
    gB = dB["g"]
    g_day = gB[gB["lmd_ghi"] > 50].copy()
    g_day["p_norm"] = g_day["power_mw"] / g_day["capacity_mw"]
    cold = g_day[g_day["lmd_temp"] < 5.0]
    hot = g_day[g_day["lmd_temp"] > 28.0]
    ax.scatter(cold["lmd_ghi"], cold["p_norm"], c="#3B75AF", alpha=0.22, s=8, label="低温时段 ($T<5^\\circ$C)")
    ax.scatter(hot["lmd_ghi"], hot["p_norm"], c="#D65F5F", alpha=0.22, s=8, label="高温时段 ($T>28^\\circ$C)")
    g_grid = np.linspace(0, 950, 200)
    ax.plot(g_grid, solution._eval_pv_curve(g_grid, np.full_like(g_grid, 0.0), dB["pv_w"]),
            color="#1F4E79", lw=2.2, label="物理曲线 ($T=0^\\circ$C)")
    ax.plot(g_grid, solution._eval_pv_curve(g_grid, np.full_like(g_grid, 33.0), dB["pv_w"]),
            color="#A61C1C", lw=2.2, label="物理曲线 ($T=33^\\circ$C)")
    ax.set_xlabel("实测辐照度 $\\mathrm{lmd\\_ghi}$ (W/m$^2$)", fontsize=10.5)
    ax.set_ylabel("归一化功率 $P / C_{\\mathrm{cap}}$", fontsize=10.5)
    ax.set_title("(c) 场站 B 光伏非线性与温度衰减效应 (H1)", fontsize=11, fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.25, linestyle="--")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_eda_hmm_regimes.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Multi-Season Expanding & Full-Year 4Q-CV Comparison ---
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8))
    plot_models = [
        ("SeasonalNaive", "SeasonalNaive", "#999999", "--", "o"),
        ("OrigRidge", "原版岭回归", "#C44E52", "-.", "s"),
        ("HMM_NoHist_Median", "HMM-无历史 (仅NWP)", "#DD8452", ":", "^"),
        ("HMM_7dHist_Mean", "HMM+7天历史 (均值)", "#4C72B0", "-", "D"),
        ("HMM_7dHist_Median_Ours", "本文方法 (HMM+中位数)", "#2CA02C", "-", "P"),
    ]
    # Panel (a): Expanding 4-Season
    ax = axes[0]
    x_labels = ["春季 (5-6月)", "夏季 (7-8月)", "秋季 (10月)", "冬季 (12月*)"]
    cols_exp = ["Spring_May", "Summer_Aug", "Autumn_Oct", "Winter_Dec"]
    xs = np.arange(len(cols_exp))
    for mkey, mlab, col, ls, mk in plot_models:
        row = exp_df[exp_df["model"] == mkey].iloc[0]
        vals = [row[c] for c in cols_exp]
        lw = 2.6 if "Ours" in mkey else 1.7
        ax.plot(xs, vals, color=col, linestyle=ls, marker=mk, lw=lw, markersize=6.5, label=mlab)
    # Observed-weather reference
    or_row = exp_df[exp_df["model"] == "Oracle_TrueState_Bound"].iloc[0]
    ax.plot(xs, [or_row[c] for c in cols_exp], color="#222222", linestyle=":", lw=1.6, label="Oracle 实测气象对照")
    ax.set_xticks(xs)
    ax.set_xticklabels(x_labels, fontsize=10)
    ax.set_ylabel("三站平均 nMAE (%)", fontsize=10.5)
    ax.set_title("(a) 严格时序扩展 4 季验证（主结果，共 48 样本）", fontsize=11, fontweight="bold")
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    # Panel (b): Full-Year 4-Quarter Purged Blocked CV
    ax = axes[1]
    q_labels = ["Q1 (冬春)", "Q2 (春夏)", "Q3 (夏秋)", "Q4 (秋冬)", "全年总均值"]
    cols_q = ["Q1_WinSpr", "Q2_SprSum", "Q3_SumAut", "Q4_AutWin", "Overall_nMAE"]
    xq = np.arange(len(cols_q))
    width = 0.16
    bar_models = [
        ("SeasonalNaive", "SeasonalNaive", "#A6A6A6"),
        ("OrigRidge", "原版岭回归", "#C44E52"),
        ("HMM_NoHist_Median", "HMM-无历史", "#DD8452"),
        ("HMM_7dHist_Mean", "HMM+历史(均值)", "#4C72B0"),
        ("HMM_7dHist_Median_Ours", "本文方法(中位数)", "#2CA02C"),
    ]
    for bi, (mkey, mlab, col) in enumerate(bar_models):
        row = q_df[q_df["model"] == mkey].iloc[0]
        vals = [row[c] for c in cols_q]
        offset = (bi - 2) * width
        bars = ax.bar(xq + offset, vals, width=width, color=col, label=mlab, edgecolor="white", linewidth=0.5)
        if mkey == "HMM_7dHist_Median_Ours":
            for rect, v in zip(bars, vals):
                ax.text(rect.get_x() + rect.get_width() / 2, v + 0.06, f"{v:.2f}",
                        ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1E7B1E")
    or_q = float(q_df[q_df["model"] == "Oracle_TrueState_Bound"]["Overall_nMAE"].iloc[0])
    ax.axhline(or_q, color="#222222", linestyle="--", lw=1.3, label=f"Oracle 实测气象对照 ({or_q:.2f}%)")
    ax.set_xticks(xq)
    ax.set_xticklabels(q_labels, fontsize=9.8)
    ax.set_ylabel("三站平均 nMAE (%)", fontsize=10.5)
    ax.set_title("(b) 补充性 4 季度分块验证（非因果，132 样本）", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(frameon=False, fontsize=8.2, ncol=2, loc="upper right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_multiseason_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 3: Component Ablation & History-Length Regime Breakdown (H2 & H3) ---
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8))
    # Panel (a): Model Configurations & Ablation on Strictly-Causal Expanding 4-Season (48 samples)
    ax = axes[0]
    abl_order = [
        ("OrigRidge", "1. 原版岭回归"),
        ("PhysicalPV_RawNWP", "2. 物理PV曲线\n(原始NWP)"),
        ("Stateless_NWPCalib", "3. 无状态NWP校准"),
        ("HMM_NoHist_Mean", "4. HMM隐状态混合\n(无历史均值)"),
        ("HMM_7dHist_Mean", "5. HMM+7天历史\n(均值)"),
        ("HMM_7dHist_Median_Ours", "6. 本文方法\n(7天历史+中位数)"),
        ("Oracle_TrueState_Bound", "参考: Oracle\n实测气象对照"),
    ]
    labels_a = [x[1] for x in abl_order]
    vals_a = [float(abl_df[abl_df["model"] == x[0]]["Expanding_4Season_48"].iloc[0]) for x in abl_order]
    colors_a = ["#C44E52", "#E07B53", "#E8A85A", "#7A9EC2", "#4C72B0", "#2CA02C", "#444444"]
    y_pos = np.arange(len(labels_a))
    bars = ax.barh(y_pos, vals_a, color=colors_a, height=0.62, edgecolor="white")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_a, fontsize=9.2)
    ax.invert_yaxis()
    ax.set_xlabel("扩展 4 季严格时序验证三站平均 nMAE (%)", fontsize=10.5)
    ax.set_title("(a) 不同模型配置与消融对比（严格时序 48 样本）", fontsize=11, fontweight="bold")
    ax.set_xlim(0, 3.45)
    ax.grid(axis="x", alpha=0.25, linestyle="--")
    for bar, v in zip(bars, vals_a):
        ax.text(v + 0.05, bar.get_y() + bar.get_height() / 2, f"{v:.4f}%",
                va="center", ha="left", fontsize=9.2, fontweight="bold")

    # Panel (b): History Window Length L=0,1,3,7 split by Persistent vs Transition Days (Tests H3!)
    ax = axes[1]
    L_vals = [0, 1, 3, 7]
    L_cols = ["HMM_L0_NoHist", "HMM_L1_1Day", "HMM_L3_3Days", "HMM_L7_7Days_Ours"]
    for sub_key, sub_lab, col, mk in [
        ("Persistent_(S_t==S_{t-1})", "天气持续日 ($S_t = S_{t-1}$)", "#2CA02C", "o"),
        ("Transition_(S_t!=S_{t-1})", "天气跃迁突变日 ($S_t \\neq S_{t-1}$)", "#D62728", "s"),
        ("All_Days", "全样本均值", "#1F77B4", "D"),
    ]:
        row = reg_df[reg_df["subset"] == sub_key].iloc[0]
        ys = [row[c] for c in L_cols]
        n_s = int(row["n_samples"])
        ax.plot(L_vals, ys, color=col, marker=mk, lw=2.3, markersize=7.5, label=f"{sub_lab} (n={n_s})")
        for idx_l, (lx, ly) in enumerate(zip(L_vals, ys)):
            if idx_l == 0:
                if "Persistent" in sub_key:
                    ax.text(lx + 0.14, ly + 0.055, f"{ly:.2f}%", ha="left", va="bottom", fontsize=8.4, color=col, fontweight="bold")
                elif "All" in sub_key:
                    ax.text(lx + 0.18, ly - 0.015, f"{ly:.2f}%", ha="left", va="center", fontsize=8.4, color=col, fontweight="bold")
                else:
                    ax.text(lx + 0.12, ly - 0.065, f"{ly:.2f}%", ha="left", va="top", fontsize=8.4, color=col, fontweight="bold")
            else:
                if "Transition" in sub_key:
                    ax.text(lx, ly + 0.05, f"{ly:.2f}%", ha="center", va="bottom", fontsize=8.4, color=col, fontweight="bold")
                elif "All" in sub_key:
                    ax.text(lx, ly + 0.04, f"{ly:.2f}%", ha="center", va="bottom", fontsize=8.4, color=col, fontweight="bold")
                else:
                    ax.text(lx, ly - 0.06, f"{ly:.2f}%", ha="center", va="top", fontsize=8.4, color=col, fontweight="bold")
    ax.set_xticks(L_vals)
    ax.set_xticklabels(["L=0天\n(无历史)", "L=1天", "L=3天", "L=7天\n(完整历史)"], fontsize=9.5)
    ax.set_xlim(-0.4, 7.6)
    ax.set_ylim(1.90, 3.10)
    ax.set_ylabel("nMAE (%)", fontsize=10.5)
    ax.set_title("(b) 历史窗口长度与事后推断持续/跃迁分组分析 (4Q-CV)", fontsize=11, fontweight="bold")
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(frameon=False, fontsize=9.0, loc="upper right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_ablation_and_regime_gain.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 4: Representative Success & Failure Case Studies (2x2) ---
    dec_by_id = {r["case_id"]: r for r in dec_cases}
    q_by_id = {r["case_id"]: r for r in q_cases}
    # Success 1: B_20251207 (Persistent Overcast where NWP wrongly predicted kt=0.64, Markov prior rescued it: 2.99% -> 1.13%)
    # Success 2: B_20251231 (Persistent Clear in cold winter: physical PV + HMM median cut error 2.37% -> 0.44%)
    # Failure 1: A_20251231 (Default Dec abrupt Clear->Cloudy transition: both history & NWP pointed to Clear, 1.51% -> 2.35%)
    # Failure 2: B_20250709 (Summer Overcast->Cloudy jump in 4Q-CV: history prior lagged jump, L0=5.24% -> Ours=6.52%)
    succ1 = dec_by_id["B_20251207"]
    succ2 = dec_by_id["B_20251231"]
    fail1 = dec_by_id["A_20251231"]
    fail2 = q_by_id["B_20250709"]

    case_quad = [
        (succ1, "成功案例 1（阴天持续期：马尔可夫先验纠偏 NWP 误报）"),
        (succ2, "成功案例 2（冬季晴天：物理温度修正 + 隐状态后验增益）"),
        (fail1, "失败案例 1（默认验证集：晴转多云突变且 NWP 未预警）"),
        (fail2, "失败案例 2（夏季跃迁日：历史先验惯性滞后于阴转多云）"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 9.0))
    hours = np.arange(96) * 0.25
    for ax, (rec, title_prefix) in zip(axes.ravel(), case_quad):
        ax.plot(hours, rec["y_true"], color="#111111", lw=2.3, label="实测功率 (True)")
        ax.plot(hours, rec["p_orig"], color="#C44E52", ls="--", lw=1.7, label=f"原版岭回归 (nMAE={rec['nmae_orig']:.2f}%)")
        ax.plot(hours, rec["p_L0"], color="#DD8452", ls=":", lw=1.7, label=f"HMM-无历史 (nMAE={rec['nmae_L0']:.2f}%)")
        ax.plot(hours, rec["p_ours"], color="#2CA02C", lw=2.2, label=f"本文方法 (nMAE={rec['nmae_ours']:.2f}%)")
        ax.set_xlim(4.5, 19.5)
        ax.set_xlabel("本地时间 (小时)", fontsize=9.8)
        ax.set_ylabel("功率 (MW)", fontsize=9.8)
        reg_cn = "持续" if rec["regime_type"] == "Persistent" else "跃迁"
        ax.set_title(
            f"{title_prefix}\n{rec['case_id']} | $S_{{t-1}}={rec['state_prev']}\\rightarrow S_t={rec['state_true']}$ ({reg_cn})"
            f" | $K_t^{{\\mathrm{{nwp}}}}={rec['kt_nwp']:.2f},\\ K_t^{{\\mathrm{{true}}}}={rec['kt_true']:.2f}$",
            fontsize=10.0, fontweight="bold",
        )
        ax.grid(alpha=0.25, linestyle="--")
        ax.legend(frameon=False, fontsize=8.3, loc="upper left")

        # Annotate Bayesian prior -> NWP classifier posterior -> fused posterior in top-right box
        txt = (
            f"马尔可夫先验: [{rec['prior_s0']:.2f}, {rec['prior_s1']:.2f}, {rec['prior_s2']:.2f}]\n"
            f"NWP分类后验: [{rec['nwp_p0']:.2f}, {rec['nwp_p1']:.2f}, {rec['nwp_p2']:.2f}]\n"
            f"融合后验分布: [{rec['post_s0']:.2f}, {rec['post_s1']:.2f}, {rec['post_s2']:.2f}]"
        )
        ax.text(0.98, 0.96, txt, transform=ax.transAxes, ha="right", va="top", fontsize=7.9,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9FA", edgecolor="#CCCCCC", alpha=0.92))

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_failure_and_success_cases.png", bbox_inches="tight")
    plt.close(fig)

    print("Saved all CSVs to:", RES_DIR)
    print("Saved all 300 dpi PNGs to:", FIG_DIR)


if __name__ == "__main__":
    main()
