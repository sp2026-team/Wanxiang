"""Task 1 reproducible workflow script: Agentic Workflow reproduction on PVOD station00.

Runs:
1. Official synthetic quickstart (`examples/quickstart.py`).
2. Official PVOD rolling benchmark (`examples/pvod_models_pipeline.py`) comparing
   SeasonalNaive and AutoRidge with 60%/20%/20% chronological split.
3. Exports clean CSV artifacts and a publication-quality 300 dpi representative
   test-window comparison figure to `homework/task1_2/`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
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

# Representative window: 2019-05-14 17:30 origin -> covers 2019-05-14 17:45 to 2019-05-15 17:30
# Shows clear diurnal cycle where AutoRidge substantially outperforms SeasonalNaive.
REP_ORIGIN = pd.Timestamp("2019-05-14 17:30:00")
PLOT_SEED = 42


def configure_matplotlib() -> None:
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Hiragino Sans GB",
        "PingFang SC",
        "Noto Sans CJK SC",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150


def run_cmd(cmd: list[str], cwd: Path) -> None:
    print(f"[RUN] {' '.join(cmd)} (cwd={cwd})")
    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def plot_representative_window(
    station_csv: Path,
    forecasts_csv: Path,
    save_path: Path,
    origin: pd.Timestamp = REP_ORIGIN,
    history_steps: int = 192,
) -> dict:
    sys.path.insert(0, str(PKG_ROOT / "examples"))
    from pvod_split_pipeline import load_station

    df = load_station(str(station_csv))
    fc = pd.read_csv(forecasts_csv, parse_dates=["ds", "origin"])

    hist = df[df["ds"] <= origin].tail(history_steps).copy()
    sub = fc[fc["origin"] == origin].copy()
    if sub.empty:
        raise ValueError(f"Representative origin {origin} not found in forecasts.")

    ar = sub[sub["model"] == "AutoRidge"].sort_values("ds")
    sn = sub[sub["model"] == "SeasonalNaive"].sort_values("ds")
    truth = ar[["ds", "y"]].reset_index(drop=True)

    ar_mae = float(ar["absolute_error"].mean())
    ar_rmse = float(np.sqrt(ar["squared_error"].mean()))
    sn_mae = float(sn["absolute_error"].mean())
    sn_rmse = float(np.sqrt(sn["squared_error"].mean()))

    configure_matplotlib()
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12, 6.8), gridspec_kw={"height_ratios": [2.6, 1.2]}, sharex=False
    )

    # Top panel: recent 48h history + 24h forecast comparison
    ax1.plot(
        hist["ds"],
        hist["y"],
        color="#6c757d",
        linewidth=1.3,
        alpha=0.85,
        label="历史实测功率 (History, 48h)",
    )
    ax1.plot(
        truth["ds"],
        truth["y"],
        color="#111111",
        linewidth=2.0,
        label="预测窗口实测功率 (Actual)",
    )
    ax1.plot(
        sn["ds"],
        sn["y_pred"],
        color="#d95f02",
        linestyle="--",
        linewidth=1.6,
        label=f"SeasonalNaive (MAE={sn_mae:.3f}, RMSE={sn_rmse:.3f})",
    )
    ax1.plot(
        ar["ds"],
        ar["y_pred"],
        color="#1b7837",
        linestyle="-.",
        linewidth=1.8,
        label=f"AutoRidge (MAE={ar_mae:.3f}, RMSE={ar_rmse:.3f})",
    )
    y_top = max(float(hist["y"].max()), float(truth["y"].max()), float(sn["y_pred"].max()), float(ar["y_pred"].max()))
    ax1.set_ylim(-0.2, y_top * 1.32)
    ax1.axvline(origin, color="#495057", linestyle=":", linewidth=1.3)
    ax1.axvspan(truth["ds"].iloc[0], truth["ds"].iloc[-1], color="#4c78a8", alpha=0.07)
    ax1.text(
        origin,
        y_top * 1.27,
        f" 预测起点\n {origin.strftime('%Y-%m-%d %H:%M')}",
        va="top",
        ha="left",
        fontsize=9,
        color="#343a40",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#adb5bd", alpha=0.88),
    )
    ax1.set_title(
        "第一题代表性测试窗口预测功率对比（PVOD station00，h=96 / 24h）",
        fontsize=13,
        fontweight="bold",
        pad=10,
    )
    ax1.set_ylabel("发电功率 (Power)")
    ax1.grid(True, linestyle="--", alpha=0.28)
    ax1.legend(loc="upper left", frameon=True, fontsize=9.5)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))

    # Bottom panel: zoomed 24h absolute error curves
    ax2.fill_between(
        sn["ds"],
        0,
        sn["absolute_error"],
        color="#d95f02",
        alpha=0.22,
        label="SeasonalNaive |误差|",
    )
    ax2.plot(sn["ds"], sn["absolute_error"], color="#d95f02", linewidth=1.3)
    ax2.fill_between(
        ar["ds"],
        0,
        ar["absolute_error"],
        color="#1b7837",
        alpha=0.28,
        label="AutoRidge |误差|",
    )
    ax2.plot(ar["ds"], ar["absolute_error"], color="#1b7837", linewidth=1.5)
    ax2.set_title(
        f"预测窗口内逐时刻绝对误差对比（{truth['ds'].iloc[0].strftime('%Y-%m-%d %H:%M')} 至 {truth['ds'].iloc[-1].strftime('%Y-%m-%d %H:%M')}）",
        fontsize=11,
    )
    ax2.set_ylabel("绝对误差 |y - ŷ|")
    ax2.set_xlabel("时间 (Timestamp)")
    ax2.grid(True, linestyle="--", alpha=0.28)
    ax2.legend(loc="upper right", frameon=True, fontsize=9.5)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "origin": str(origin),
        "window_start": str(truth["ds"].iloc[0]),
        "window_end": str(truth["ds"].iloc[-1]),
        "SeasonalNaive_mae": sn_mae,
        "SeasonalNaive_rmse": sn_rmse,
        "AutoRidge_mae": ar_mae,
        "AutoRidge_rmse": ar_rmse,
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    py = sys.executable

    # 1. Official quickstart
    run_cmd([py, "examples/quickstart.py"], cwd=PKG_ROOT)

    # 2. Official PVOD pipeline (exact command from Issue #1)
    run_cmd(
        [
            py,
            "examples/pvod_models_pipeline.py",
            "dataset/PVOD/station00.csv",
            "--models",
            "SeasonalNaive",
            "AutoRidge",
            "--h",
            "96",
            "--step",
            "96",
            "--season-length",
            "96",
            "--num-samples",
            "3",
            "--top-k",
            "2",
            "--plot",
            "--plot-seed",
            str(PLOT_SEED),
        ],
        cwd=PKG_ROOT,
    )

    # 3. Copy official artifacts to homework/task1_2/
    qs_out = PKG_ROOT / "outputs" / "quickstart"
    pvod_out = PKG_ROOT / "outputs" / "pvod_models"

    shutil.copy2(qs_out / "validation_scores.csv", RESULTS_DIR / "task1_quickstart_validation.csv")
    shutil.copy2(pvod_out / "validation_scores.csv", RESULTS_DIR / "task1_validation_scores.csv")
    shutil.copy2(
        pvod_out / "test_comparison_scores.csv",
        RESULTS_DIR / "task1_test_comparison_scores.csv",
    )
    shutil.copy2(pvod_out / "test_by_lead.csv", RESULTS_DIR / "task1_test_by_lead.csv")
    shutil.copy2(pvod_out / "selection.json", RESULTS_DIR / "task1_selection.json")
    shutil.copy2(pvod_out / "plotted_test_windows.csv", RESULTS_DIR / "task1_plotted_windows.csv")
    shutil.copy2(pvod_out / "test_windows.png", FIGURES_DIR / "task1_official_test_windows.png")

    # 4. Generate 300 dpi representative window figure
    rep_stats = plot_representative_window(
        PKG_ROOT / "dataset" / "PVOD" / "station00.csv",
        pvod_out / "test_comparison_forecasts.csv",
        FIGURES_DIR / "task1_representative_window.png",
    )
    (RESULTS_DIR / "task1_representative_window_stats.json").write_text(
        json.dumps(rep_stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[DONE] Task 1 artifacts saved to:", OUT_ROOT)
    print("Representative window stats:", json.dumps(rep_stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
