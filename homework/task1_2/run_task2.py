"""Task 2 reproducible experiment script: Multi-method, multi-scenario PV comparison & error analysis.

Follows the exact leakage-free chronological 60%/20%/20% rolling evaluation protocol
from Task 1 (`eneygyexpert.pipeline.train_validation_test`):
- Models (4 distinct families / information scopes + automatic prediction ensembles):
  1. SeasonalNaive   (StatsForecast baseline, y only, fixed / frozen)
  2. AutoRidge       (MLForecast regularized linear, y only, native Optuna / frozen)
  3. AutoLGBM        (MLForecast gradient boosted trees, y only, native Optuna / frozen)
  4. DirectRidgeNWP  (Framework-tuned direct multi-step ridge, y + lmd_* + nwp_*, lower_bound=0)
  + WeightedEnsemble / MedianEnsemble (validation-MAE weighted prediction ensembles)

- Scenarios (strictly uniform split, rolling windows, and metrics within each scenario):
  Dimension A - Weather Regimes (within h=96, step=96 test set, 32 windows):
    Objective irradiance-only partition (independent of model errors):
    * Clear & Stable   : daily mean lmd_totalirrad >= 280 W/m^2 AND day-to-day irradiance shift <= 70 W/m^2
    * Cloudy / Volatile: otherwise (overcast/rainy days or sharp day-to-day weather transitions)
  Dimension B - Forecast Horizons (same 60%/20%/20% split on station00.csv):
    * Medium-short 12h horizon: h=48, step=48
    * Day-ahead 24h horizon   : h=96, step=96

- Deep Error Analysis:
  Continuous 5-day high-error weather transition episode (2019-06-03 17:30 to 2019-06-08 17:30)
  combining power predictions, observed vs NWP irradiance, and temperature.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = REPO_ROOT / "packages" / "energy-expert"
OUT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = OUT_ROOT / "results"
FIGURES_DIR = OUT_ROOT / "figures"

sys.path.insert(0, str(PKG_ROOT / "examples"))

from eneygyexpert.data import ForecastData
from eneygyexpert.pipeline import train_validation_test
from eneygyexpert.rolling_models import create_model
from eneygyexpert.rolling_models.report import save_pipeline_result
from eneygyexpert.tuning import GridTunedWindowModel, direct_ridge_grid
from pvod_split_pipeline import load_station

# Objective weather regime thresholds (purely physical irradiance criteria, zero leakage)
CLEAR_IRR_MEAN_THRESHOLD = 280.0  # W/m^2
CLEAR_IRR_D2D_THRESHOLD = 70.0    # W/m^2

# High-error weather transition episode: 5 consecutive daily test windows
EPISODE_START = pd.Timestamp("2019-06-03 17:30:00")
EPISODE_END = pd.Timestamp("2019-06-08 17:30:00")

MODEL_ORDER = [
    "SeasonalNaive",
    "AutoRidge",
    "AutoLGBM",
    "DirectRidgeNWP",
    "WeightedEnsemble",
]

MODEL_COLORS = {
    "SeasonalNaive": "#d95f02",
    "AutoRidge": "#1b7837",
    "AutoLGBM": "#7570b3",
    "DirectRidgeNWP": "#1f78b4",
    "WeightedEnsemble": "#e7298a",
    "MedianEnsemble": "#66a61e",
}


def configure_matplotlib() -> None:
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150


def build_pvod_data(csv_path: Path) -> tuple[pd.DataFrame, ForecastData, tuple[str, ...], tuple[str, ...]]:
    frame = load_station(str(csv_path))
    frame["unique_id"] = "PVOD"
    historical = tuple(c for c in frame if c.startswith("lmd_"))
    future = tuple(c for c in frame if c.startswith("nwp_"))
    data = ForecastData(
        frame,
        freq="15min",
        historical_covariate_cols=historical + future,
        future_covariate_cols=future,
        future_covariates=frame[["unique_id", "ds", *future]],
    )
    return frame, data, historical, future


def build_models(
    h: int,
    step: int,
    historical: tuple[str, ...],
    future: tuple[str, ...],
    num_samples: int = 3,
    context_length: int = 672,
    season_length: int = 96,
) -> list:
    direct_ridge = GridTunedWindowModel(
        direct_ridge_grid(
            historical_covariate_cols=historical,
            future_covariate_cols=future,
            lags=(4, 8),
            context_lengths=(context_length,),
            alphas=(1.0, 10.0, 100.0),
            lower_bound=0.0,
        ),
        alias="DirectRidgeNWP",
        inner_h=h,
        inner_step_size=step,
        seasonality=season_length,
    )
    return [
        create_model("SeasonalNaive", h=h, season_length=season_length),
        create_model(
            "AutoRidge",
            h=h,
            season_length=season_length,
            context_length=context_length,
            num_samples=num_samples,
        ),
        create_model(
            "AutoLGBM",
            h=h,
            season_length=season_length,
            context_length=context_length,
            num_samples=num_samples,
        ),
        direct_ridge,
    ]


def classify_weather_windows(frame: pd.DataFrame, forecasts_df: pd.DataFrame) -> pd.DataFrame:
    """Assign each h=96 test window an objective weather regime using only lmd_totalirrad."""
    df_idx = frame.set_index("ds")
    ref_model = forecasts_df["model"].iloc[0]
    ref = forecasts_df[forecasts_df["model"] == ref_model].copy()
    ref = ref.merge(frame.drop(columns=["unique_id", "y"]), on="ds", how="left")

    rows = []
    for origin, g in ref.groupby("origin"):
        g = g.sort_values("ds")
        irr = g["lmd_totalirrad"].to_numpy(dtype=float)
        nwp_irr = g["nwp_globalirrad"].to_numpy(dtype=float)
        prev_ds = g["ds"] - pd.Timedelta(days=1)
        prev_irr = df_idx.loc[prev_ds, "lmd_totalirrad"].to_numpy(dtype=float)

        irr_mean = float(irr.mean())
        irr_max = float(irr.max())
        irr_ramp = float(np.abs(np.diff(irr)).mean())
        irr_d2d = float(np.abs(irr - prev_irr).mean())
        nwp_irr_mae = float(np.abs(irr - nwp_irr).mean())
        y_mean = float(g["y"].mean())
        y_max = float(g["y"].max())

        is_clear = (irr_mean >= CLEAR_IRR_MEAN_THRESHOLD) and (irr_d2d <= CLEAR_IRR_D2D_THRESHOLD)
        regime = "Clear_Stable" if is_clear else "Cloudy_Volatile"
        rows.append(
            {
                "origin": origin,
                "window_start": g["ds"].iloc[0],
                "window_end": g["ds"].iloc[-1],
                "regime": regime,
                "lmd_irr_mean": irr_mean,
                "lmd_irr_max": irr_max,
                "lmd_irr_ramp": irr_ramp,
                "lmd_irr_d2d": irr_d2d,
                "nwp_irr_mean": float(nwp_irr.mean()),
                "nwp_irr_mae": nwp_irr_mae,
                "y_mean": y_mean,
                "y_max": y_max,
            }
        )
    return pd.DataFrame(rows).sort_values("origin").reset_index(drop=True)


def compute_regime_metrics(forecasts_df: pd.DataFrame, weather_df: pd.DataFrame) -> pd.DataFrame:
    merged = forecasts_df.merge(weather_df[["origin", "regime"]], on="origin", how="left")
    rows = []
    for regime in ["All", "Clear_Stable", "Cloudy_Volatile"]:
        sub_r = merged if regime == "All" else merged[merged["regime"] == regime]
        for model in MODEL_ORDER:
            sub = sub_r[sub_r["model"] == model]
            if sub.empty:
                continue
            mae = float(sub["absolute_error"].mean())
            rmse = float(np.sqrt(sub["squared_error"].mean()))
            bias = float((sub["y_pred"] - sub["y"]).mean())
            day = sub[sub["y"] > 0.05]
            night = sub[sub["y"] <= 0.05]
            rows.append(
                {
                    "regime": regime,
                    "model": model,
                    "n_windows": int(sub["origin"].nunique()),
                    "n_predictions": int(len(sub)),
                    "mae": mae,
                    "rmse": rmse,
                    "bias": bias,
                    "daytime_mae": float(day["absolute_error"].mean()) if len(day) else np.nan,
                    "night_mae": float(night["absolute_error"].mean()) if len(night) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def plot_scenarios_comparison(
    regime_df: pd.DataFrame, horizon_df: pd.DataFrame, save_path: Path
) -> None:
    configure_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6))

    models = MODEL_ORDER
    x = np.arange(len(models))
    width = 0.35

    # Panel A: Weather regimes MAE
    ax = axes[0, 0]
    clear = regime_df[regime_df["regime"] == "Clear_Stable"].set_index("model").loc[models]
    cloudy = regime_df[regime_df["regime"] == "Cloudy_Volatile"].set_index("model").loc[models]
    b1 = ax.bar(x - width / 2, clear["mae"], width, label="晴朗稳定日 (14窗)", color="#4c78a8")
    b2 = ax.bar(x + width / 2, cloudy["mae"], width, label="多云/天气突变日 (18窗)", color="#f58518")
    for bars in (b1, b2):
        for bar in bars:
            h_val = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h_val + 0.018,
                f"{h_val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
            )
    ax.set_title("场景 A（天气条件）：测试集 MAE 对比", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("MAE (功率单位)")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha="right", fontsize=9)
    ax.set_ylim(0, max(cloudy["mae"].max(), clear["mae"].max()) * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(frameon=True, fontsize=9)

    # Panel B: Weather regimes RMSE
    ax = axes[0, 1]
    b1 = ax.bar(x - width / 2, clear["rmse"], width, label="晴朗稳定日 (14窗)", color="#4c78a8")
    b2 = ax.bar(x + width / 2, cloudy["rmse"], width, label="多云/天气突变日 (18窗)", color="#f58518")
    for bars in (b1, b2):
        for bar in bars:
            h_val = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h_val + 0.025,
                f"{h_val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
            )
    ax.set_title("场景 A（天气条件）：测试集 RMSE 对比", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("RMSE (功率单位)")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha="right", fontsize=9)
    ax.set_ylim(0, max(cloudy["rmse"].max(), clear["rmse"].max()) * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(frameon=True, fontsize=9)

    # Panel C: Forecast horizon MAE (h=48 vs h=96)
    ax = axes[1, 0]
    h48 = horizon_df[horizon_df["scenario"] == "H48_12h"].set_index("model").loc[models]
    h96 = horizon_df[horizon_df["scenario"] == "H96_24h"].set_index("model").loc[models]
    b1 = ax.bar(x - width / 2, h48["test_mae"], width, label="12h 半日预测 (h=48)", color="#54a24b")
    b2 = ax.bar(x + width / 2, h96["test_mae"], width, label="24h 日前预测 (h=96)", color="#e45756")
    for bars in (b1, b2):
        for bar in bars:
            h_val = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h_val + 0.018,
                f"{h_val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
            )
    ax.set_title("场景 B（预测时长）：测试集 MAE 对比", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("MAE (功率单位)")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha="right", fontsize=9)
    ax.set_ylim(0, max(h48["test_mae"].max(), h96["test_mae"].max()) * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(frameon=True, fontsize=9)

    # Panel D: Forecast horizon RMSE (h=48 vs h=96)
    ax = axes[1, 1]
    b1 = ax.bar(x - width / 2, h48["test_rmse"], width, label="12h 半日预测 (h=48)", color="#54a24b")
    b2 = ax.bar(x + width / 2, h96["test_rmse"], width, label="24h 日前预测 (h=96)", color="#e45756")
    for bars in (b1, b2):
        for bar in bars:
            h_val = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h_val + 0.025,
                f"{h_val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
            )
    ax.set_title("场景 B（预测时长）：测试集 RMSE 对比", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("RMSE (功率单位)")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha="right", fontsize=9)
    ax.set_ylim(0, max(h48["test_rmse"].max(), h96["test_rmse"].max()) * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(frameon=True, fontsize=9)

    fig.suptitle(
        "第二题多方法与多场景测试误差对比（PVOD station00，严格 60%/20%/20% 滚动评测）",
        fontsize=13.5,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_lead_and_daily_profile(
    by_lead_df: pd.DataFrame, window_scores_df: pd.DataFrame, save_path: Path
) -> None:
    configure_matplotlib()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.8, 8.0), gridspec_kw={"height_ratios": [1.05, 1.2]})

    # Top panel: MAE by lead time (hours) across the 24h forecast window
    for model in MODEL_ORDER:
        sub = by_lead_df[by_lead_df["model"] == model].sort_values("lead")
        hours = sub["lead"] * 0.25
        lw = 2.1 if model in ("DirectRidgeNWP", "WeightedEnsemble") else 1.5
        ls = "--" if model == "SeasonalNaive" else ("-." if model == "AutoLGBM" else "-")
        ax1.plot(hours, sub["mae"], label=model, color=MODEL_COLORS[model], linewidth=lw, linestyle=ls)
    ax1.axvspan(4.5, 16.5, color="#fdae61", alpha=0.10, label="主要日间光伏出力时段 (Lead 4.5h–16.5h)")
    ax1.set_title("各方法在 h=96（24h）测试窗口内的逐预测步长 MAE 分布", fontsize=12, fontweight="bold")
    ax1.set_xlabel("预测提前时长 Lead Time (小时，起点为 17:30 UTC)")
    ax1.set_ylabel("平均绝对误差 MAE")
    ax1.set_xlim(0, 24)
    ax1.set_ylim(0, float(by_lead_df["mae"].max()) * 1.24)
    ax1.set_xticks(range(0, 25, 2))
    ax1.grid(True, linestyle="--", alpha=0.3)
    ax1.legend(loc="upper right", ncol=3, fontsize=8.8, frameon=True)

    # Bottom panel: 32 test windows daily MAE vs daily irradiance (highlighting cloudy/volatile windows)
    ws = window_scores_df.sort_values("origin").copy()
    dates = ws["origin"]
    for model in ["SeasonalNaive", "AutoRidge", "DirectRidgeNWP", "WeightedEnsemble"]:
        col = f"mae_{model}"
        lw = 2.0 if model in ("DirectRidgeNWP", "WeightedEnsemble") else 1.4
        ls = "--" if model == "SeasonalNaive" else "-"
        ax2.plot(
            dates,
            ws[col],
            marker="o",
            markersize=3.8,
            linewidth=lw,
            linestyle=ls,
            color=MODEL_COLORS[model],
            label=f"{model} 日窗口 MAE",
        )
    # Shade Cloudy/Volatile windows and highlight the 5-day high-error episode
    for _, row in ws.iterrows():
        if row["regime"] == "Cloudy_Volatile":
            ax2.axvspan(
                row["origin"] - pd.Timedelta(hours=10),
                row["origin"] + pd.Timedelta(hours=10),
                color="#f58518",
                alpha=0.09,
            )
    ax2.axvspan(
        EPISODE_START - pd.Timedelta(hours=12),
        EPISODE_END - pd.Timedelta(hours=12),
        color="#d62728",
        alpha=0.14,
        label="典型高误差分析时段 (06-03 至 06-07)",
    )
    ax2_r = ax2.twinx()
    ax2_r.bar(
        dates,
        ws["lmd_irr_mean"],
        width=0.55,
        color="#4c78a8",
        alpha=0.18,
        label="实测日均总辐照度 (W/m², 右轴)",
    )
    ax2_r.set_ylabel("实测日均总辐照度 (W/m²)", color="#355c7d")
    ax2_r.set_ylim(0, 460)
    ax2_r.tick_params(axis="y", labelcolor="#355c7d")

    ax2.set_title("测试集 32 个滚动窗口的逐日 MAE 演变与实测辐照度对照（橙底为多云/突变日）", fontsize=12, fontweight="bold")
    ax2.set_xlabel("测试窗口预测起点 (Origin Date)")
    ax2.set_ylabel("窗口 MAE (功率单位)")
    ax2.set_ylim(0, 1.12)
    ax2.grid(True, linestyle="--", alpha=0.28)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax2.xaxis.set_major_locator(mdates.DayLocator(interval=3))

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", ncol=3, fontsize=8.4, frameon=True)

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_error_analysis_episode(
    frame: pd.DataFrame, forecasts_df: pd.DataFrame, save_path: Path
) -> pd.DataFrame:
    """Plot 3-panel deep error analysis over the 2019-06-03..2019-06-08 weather transition episode."""
    ep_fc = forecasts_df[
        (forecasts_df["origin"] >= EPISODE_START) & (forecasts_df["origin"] < EPISODE_END)
    ].copy()
    ep_wx = frame[(frame["ds"] > EPISODE_START) & (frame["ds"] <= EPISODE_END)].sort_values("ds").copy()

    # Episode summary table by model
    ep_rows = []
    for model in MODEL_ORDER:
        sub = ep_fc[ep_fc["model"] == model]
        ep_rows.append(
            {
                "model": model,
                "episode_mae": float(sub["absolute_error"].mean()),
                "episode_rmse": float(np.sqrt(sub["squared_error"].mean())),
                "episode_max_abs_err": float(sub["absolute_error"].max()),
                "episode_bias": float((sub["y_pred"] - sub["y"]).mean()),
            }
        )
    ep_summary = pd.DataFrame(ep_rows)

    configure_matplotlib()
    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(13.6, 10.6), sharex=True, gridspec_kw={"height_ratios": [1.35, 1.15, 1.0]}
    )

    # Panel A: Power actual vs predictions
    truth = ep_fc[ep_fc["model"] == "AutoRidge"].sort_values("ds")
    ax1.plot(truth["ds"], truth["y"], color="#111111", linewidth=2.0, label="实测功率 (Actual)", zorder=5)
    for model, ls, lw in [
        ("SeasonalNaive", "--", 1.35),
        ("AutoRidge", "-.", 1.5),
        ("AutoLGBM", ":", 1.4),
        ("DirectRidgeNWP", "-", 1.9),
        ("WeightedEnsemble", "-", 1.7),
    ]:
        sub = ep_fc[ep_fc["model"] == model].sort_values("ds")
        m_mae = float(sub["absolute_error"].mean())
        ax1.plot(
            sub["ds"],
            sub["y_pred"],
            color=MODEL_COLORS[model],
            linestyle=ls,
            linewidth=lw,
            alpha=0.92,
            label=f"{model} (时段MAE={m_mae:.3f})",
        )

    # Vertical dashed lines at daily forecast origins + regime phase annotations
    origins = sorted(ep_fc["origin"].unique())
    for orig in origins:
        ax1.axvline(orig, color="#868e96", linestyle=":", linewidth=1.0, alpha=0.7)
        ax2.axvline(orig, color="#868e96", linestyle=":", linewidth=1.0, alpha=0.7)
        ax3.axvline(orig, color="#868e96", linestyle=":", linewidth=1.0, alpha=0.7)

    phase_notes = [
        (pd.Timestamp("2019-06-04 04:00"), "① 晴转阴骤降\n纯y模型严重高估"),
        (pd.Timestamp("2019-06-05 04:00"), "② 持续深阴雨\nNWP预警显著减误"),
        (pd.Timestamp("2019-06-07 04:00"), "③ 多云强波动\nNWP预报亦失准"),
        (pd.Timestamp("2019-06-08 04:00"), "④ 雨后骤晴反弹\n纯y模型严重低估"),
    ]
    y_max = float(max(truth["y"].max(), ep_fc["y_pred"].max()))
    ax1.set_ylim(-0.2, y_max * 1.24)
    for ts, text in phase_notes:
        ax1.text(
            ts,
            y_max * 1.19,
            text,
            ha="center",
            va="top",
            fontsize=8.6,
            color="#2b2d42",
            bbox=dict(boxstyle="round,pad=0.25", fc="#fff8e7", ec="#f58518", alpha=0.92),
        )
    ax1.set_title(
        "典型高误差时段深度分析（2019-06-03 17:45 至 2019-06-08 17:30，连续 5 日晴→阴雨→转晴突变过程）",
        fontsize=12.8,
        fontweight="bold",
        pad=38,
    )
    ax1.set_ylabel("发电功率 (Power)")
    ax1.grid(True, linestyle="--", alpha=0.28)
    ax1.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        fontsize=8.6,
        frameon=True,
    )

    # Panel B: Observed vs NWP Irradiance + Temperature on twin axis
    ax2.plot(
        ep_wx["ds"],
        ep_wx["lmd_totalirrad"],
        color="#111111",
        linewidth=1.8,
        label="实测总辐照度 lmd_totalirrad (W/m²)",
    )
    ax2.plot(
        ep_wx["ds"],
        ep_wx["nwp_globalirrad"],
        color="#1f78b4",
        linestyle="--",
        linewidth=1.7,
        label="NWP预报总辐照度 nwp_globalirrad (W/m²)",
    )
    ax2.fill_between(
        ep_wx["ds"],
        ep_wx["lmd_totalirrad"],
        ep_wx["nwp_globalirrad"],
        color="#e45756",
        alpha=0.18,
        label="NWP 辐照度预报偏差区",
    )
    ax2.set_ylabel("总辐照度 (W/m²)")
    ax2.set_ylim(-20, 1280)
    ax2.grid(True, linestyle="--", alpha=0.28)

    ax2_r = ax2.twinx()
    ax2_r.plot(
        ep_wx["ds"],
        ep_wx["lmd_temperature"],
        color="#d95f02",
        linewidth=1.2,
        alpha=0.8,
        label="实测温度 lmd_temperature (°C, 右轴)",
    )
    ax2_r.plot(
        ep_wx["ds"],
        ep_wx["nwp_temperature"],
        color="#d95f02",
        linestyle=":",
        linewidth=1.2,
        alpha=0.8,
        label="NWP温度 nwp_temperature (°C, 右轴)",
    )
    ax2_r.set_ylabel("环境温度 (°C)", color="#b34d00")
    ax2_r.set_ylim(14, 42)
    ax2_r.tick_params(axis="y", labelcolor="#b34d00")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", ncol=3, fontsize=8.4, frameon=True)
    ax2.set_title("同期气象驱动特征：实测 vs NWP 辐照度偏差与环境温度变化", fontsize=11)

    # Panel C: Absolute error comparison across models
    for model, lw in [
        ("SeasonalNaive", 1.3),
        ("AutoRidge", 1.4),
        ("DirectRidgeNWP", 1.9),
        ("WeightedEnsemble", 1.6),
    ]:
        sub = ep_fc[ep_fc["model"] == model].sort_values("ds")
        ax3.plot(
            sub["ds"],
            sub["absolute_error"],
            color=MODEL_COLORS[model],
            linewidth=lw,
            label=f"{model} |误差|",
        )
    ax3.set_title("各核心方法在突变时段内的逐时刻绝对误差 |y - ŷ|", fontsize=11)
    ax3.set_ylabel("绝对误差 |y - ŷ|")
    ax3.set_ylim(-0.1, 4.65)
    ax3.set_xlabel("时间 (Timestamp, UTC)")
    ax3.grid(True, linestyle="--", alpha=0.28)
    ax3.legend(loc="upper left", ncol=4, fontsize=8.6, frameon=True)
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    ax3.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 12]))

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return ep_summary


def main() -> None:
    t_all = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    station_csv = PKG_ROOT / "dataset" / "PVOD" / "station00.csv"
    frame, data, historical, future = build_pvod_data(station_csv)
    print(f"[INFO] Loaded PVOD station00 cleaned rows: {len(frame)}")

    # ------------------------------------------------------------------
    # Scenario Run 1: Day-ahead 24h rolling evaluation (h=96, step=96)
    # ------------------------------------------------------------------
    t0 = time.time()
    print("\n[STEP 1/2] Running h=96, step=96 (24h day-ahead) 4-model rolling benchmark...")
    models_96 = build_models(h=96, step=96, historical=historical, future=future)
    res_96 = train_validation_test(
        data, models_96, h=96, step_size=96, seasonality=96, metric="mae", top_k=4
    )
    out_96 = save_pipeline_result(res_96, PKG_ROOT / "outputs" / "task2_h96")
    print(f"[DONE] h=96 finished in {time.time() - t0:.1f}s -> {out_96}")
    print("h=96 Validation Leaderboard:\n", res_96.leaderboard.to_string(index=False))
    test_96_summary = pd.concat([r.summary for r in res_96.test_results.values()], ignore_index=True)
    print("h=96 Test Summary:\n", test_96_summary.to_string(index=False))

    # ------------------------------------------------------------------
    # Scenario Run 2: Medium-short 12h rolling evaluation (h=48, step=48)
    # ------------------------------------------------------------------
    t1 = time.time()
    print("\n[STEP 2/2] Running h=48, step=48 (12h half-day) 4-model rolling benchmark...")
    models_48 = build_models(h=48, step=48, historical=historical, future=future)
    res_48 = train_validation_test(
        data, models_48, h=48, step_size=48, seasonality=96, metric="mae", top_k=4
    )
    out_48 = save_pipeline_result(res_48, PKG_ROOT / "outputs" / "task2_h48")
    print(f"[DONE] h=48 finished in {time.time() - t1:.1f}s -> {out_48}")
    print("h=48 Validation Leaderboard:\n", res_48.leaderboard.to_string(index=False))
    test_48_summary = pd.concat([r.summary for r in res_48.test_results.values()], ignore_index=True)
    print("h=48 Test Summary:\n", test_48_summary.to_string(index=False))

    # ------------------------------------------------------------------
    # Assemble CSV summaries
    # ------------------------------------------------------------------
    fc_96 = pd.concat([r.forecasts for r in res_96.test_results.values()], ignore_index=True)
    weather_df = classify_weather_windows(frame, fc_96)
    regime_df = compute_regime_metrics(fc_96, weather_df)

    # Per-window MAE pivot merged with objective weather metrics
    piv_mae = fc_96.pivot_table(index="origin", columns="model", values="absolute_error", aggfunc="mean")
    piv_mae.columns = [f"mae_{c}" for c in piv_mae.columns]
    piv_rmse = fc_96.pivot_table(
        index="origin", columns="model", values="squared_error", aggfunc=lambda s: float(np.sqrt(s.mean()))
    )
    piv_rmse.columns = [f"rmse_{c}" for c in piv_rmse.columns]
    window_scores_df = weather_df.merge(piv_mae.reset_index(), on="origin").merge(
        piv_rmse.reset_index(), on="origin"
    )

    # By-lead table for h=96
    by_lead_list = []
    for alias, r in res_96.test_results.items():
        bl = r.by_lead.copy()
        bl["model"] = alias
        by_lead_list.append(bl)
    by_lead_96 = pd.concat(by_lead_list, ignore_index=True)

    # Combined horizon comparison table (h=48 vs h=96, both val and test)
    horizon_rows = []
    for scen_name, h_val, step_val, res_obj in [
        ("H48_12h", 48, 48, res_48),
        ("H96_24h", 96, 96, res_96),
    ]:
        val_map = res_obj.leaderboard.set_index("model")
        for alias, r in res_obj.test_results.items():
            s = r.summary.iloc[0]
            v = val_map.loc[alias] if alias in val_map.index else None
            horizon_rows.append(
                {
                    "scenario": scen_name,
                    "h": h_val,
                    "step_size": step_val,
                    "inner_n_windows": res_obj.inner_n_windows,
                    "model": alias,
                    "weight_policy": s["weight_policy"],
                    "val_mae": float(v["mae"]) if v is not None else np.nan,
                    "val_rmse": float(v["rmse"]) if v is not None else np.nan,
                    "val_mase": float(v["mean_mase"]) if v is not None else np.nan,
                    "test_origins": int(s["n_origins"]),
                    "test_predictions": int(s["n_predictions"]),
                    "test_mae": float(s["mae"]),
                    "test_rmse": float(s["rmse"]),
                    "test_mase": float(s["mean_mase"]),
                }
            )
    horizon_df = pd.DataFrame(horizon_rows)

    # Save CSVs
    horizon_df.to_csv(RESULTS_DIR / "task2_horizon_comparison.csv", index=False)
    regime_df.to_csv(RESULTS_DIR / "task2_weather_regime_comparison.csv", index=False)
    window_scores_df.to_csv(RESULTS_DIR / "task2_window_scores_h96.csv", index=False)
    by_lead_96.to_csv(RESULTS_DIR / "task2_by_lead_h96.csv", index=False)

    # Save selection / metadata JSONs
    meta = {
        "h96_boundaries": {k: str(v) for k, v in res_96.boundaries.items()},
        "h96_inner_n_windows": res_96.inner_n_windows,
        "h96_selected_models": res_96.selected_models,
        "h96_ensemble_weights": res_96.ensemble_weights,
        "h48_boundaries": {k: str(v) for k, v in res_48.boundaries.items()},
        "h48_inner_n_windows": res_48.inner_n_windows,
        "h48_selected_models": res_48.selected_models,
        "h48_ensemble_weights": res_48.ensemble_weights,
        "weather_split_criteria": {
            "clear_irr_mean_min": CLEAR_IRR_MEAN_THRESHOLD,
            "clear_irr_d2d_max": CLEAR_IRR_D2D_THRESHOLD,
            "clear_windows": int((weather_df["regime"] == "Clear_Stable").sum()),
            "cloudy_volatile_windows": int((weather_df["regime"] == "Cloudy_Volatile").sum()),
        },
        "direct_ridge_h96_selected_params": res_96.fixed_models["DirectRidgeNWP"].get_params(),
        "direct_ridge_h48_selected_params": res_48.fixed_models["DirectRidgeNWP"].get_params(),
        "auto_ridge_h96_selected_params": repr(res_96.fixed_models["AutoRidge"].get_params()),
        "auto_lgbm_h96_selected_params": repr(res_96.fixed_models["AutoLGBM"].get_params()),
    }
    (RESULTS_DIR / "task2_metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # Generate 3 publication-quality 300 dpi figures
    # ------------------------------------------------------------------
    plot_scenarios_comparison(
        regime_df, horizon_df, FIGURES_DIR / "task2_methods_weather_scenarios.png"
    )
    plot_lead_and_daily_profile(
        by_lead_96, window_scores_df, FIGURES_DIR / "task2_lead_time_error.png"
    )
    ep_summary = plot_error_analysis_episode(
        frame, fc_96, FIGURES_DIR / "task2_error_analysis_episode.png"
    )
    ep_summary.to_csv(RESULTS_DIR / "task2_error_episode_summary.csv", index=False)

    print("\n=== WEATHER REGIME SUMMARY (h=96) ===")
    print(regime_df.to_string(index=False))
    print("\n=== HIGH-ERROR EPISODE SUMMARY (2019-06-03 to 2019-06-08) ===")
    print(ep_summary.to_string(index=False))
    print(f"\n[ALL DONE] Total elapsed: {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
