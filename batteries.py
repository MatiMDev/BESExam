"""
Mini-project: Battery lifetime estimation for an energy arbitrage operation.

- Reads Elspotprices.csv (hourly DK1 spot prices)
- Builds threshold-based arbitrage reference profiles (multiple test cases)
- Simulates a simple BESS performance model (energy/SOC with efficiency, SOC bounds, power limits)
- Estimates lifetime using Wh-throughput -> Equivalent Full Cycles (EFC)
- Generates figures and LaTeX outputs for the report

Outputs:
- figures/*.pdf
- results/results.json                  (all cases)
- results/results_summary.tex           (LaTeX macros for the selected base case)
- results/results_table.tex             (LaTeX table for all cases)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# 1. User-defined parameters

# BESS (general performance model parameters)
E_NOM_KWH = 1000.0     # nominal energy capacity [kWh]
P_MAX_KW = 500.0       # max charge/discharge power magnitude [kW]
SOC_MIN = 0.10         # lower SOC bound [-]
SOC_MAX = 0.90         # upper SOC bound [-]
SOC0 = 0.50            # initial SOC [-]
ETA_CH = 0.95          # charging efficiency [-] (grid -> stored energy)
ETA_DIS = 0.95         # discharging efficiency [-] (stored energy -> grid)

# Lifetime assumption (EFC to end-of-life, typical datasheet-level input)
LIFETIME_EFC = 3000    # EFC at EOL

# Plot a one-week window for illustration
WEEK_START = "2024-01-01"
WEEK_DAYS = 7

BASE_CASE_NAME = "CaseB_DailyThreshold"


# 2. Helpers

def read_elspot_csv(csv_path: Path) -> pd.DataFrame:
    """Read the semicolon-separated CSV with comma decimal separator."""
    df = pd.read_csv(csv_path, sep=";")
    df["HourDK"] = pd.to_datetime(df["HourDK"])
    for col in ["SpotPriceDKK", "SpotPriceEUR"]:
        df[col] = df[col].astype(str).str.replace(",", ".", regex=False).astype(float)
    df = df.sort_values("HourDK").reset_index(drop=True)
    return df


def save_fig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


@dataclass(frozen=True)
class CaseResult:
    name: str
    threshold_description: str
    threshold_value_info: str  # human-readable (e.g., "median=XX")
    throughput_kwh: float
    efc_year: float
    life_years: float
    revenue_eur: float
    mae_kw: float
    rmse_kw: float


def build_threshold_series_fixed(df: pd.DataFrame, theta_fixed: float) -> np.ndarray:
    """Fixed threshold over the full dataset."""
    return np.full(len(df), float(theta_fixed), dtype=float)


def build_threshold_series_daily(df: pd.DataFrame, daily_stat: str = "median") -> np.ndarray:
    """
    Daily threshold updated once per day at midnight and kept constant during the day.
    daily_stat: "median" or "mean"
    """
    s = df.set_index("HourDK")["SpotPriceEUR"]
    if daily_stat == "median":
        daily_theta = s.resample("D").median()
    elif daily_stat == "mean":
        daily_theta = s.resample("D").mean()
    else:
        raise ValueError("daily_stat must be 'median' or 'mean'.")

    theta_hourly = daily_theta.reindex(s.resample("h").mean().index, method="ffill")
    # Map back to df row order
    theta = theta_hourly.reindex(df["HourDK"]).to_numpy(dtype=float)
    return theta


def build_arbitrage_reference_threshold(
    price_eur_per_mwh: np.ndarray,
    theta: np.ndarray,
) -> np.ndarray:
    """
    Rule-based energy arbitrage reference:
      - charge at -P_MAX_KW when price < theta
      - discharge at +P_MAX_KW when price > theta
      - idle otherwise
    """
    p_ref = np.zeros(len(price_eur_per_mwh), dtype=float)

    charge_mask = price_eur_per_mwh < theta
    dis_mask = price_eur_per_mwh > theta

    p_ref[charge_mask] = -P_MAX_KW
    p_ref[dis_mask] = +P_MAX_KW

    return p_ref


def simulate_bess_general_model(
    p_ref_kw: np.ndarray,
    dt_h: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Simple energy/SOC-based BESS model:
    - clip power to +/- P_MAX_KW
    - enforce SOC bounds by limiting power
    - update energy using charge/discharge efficiencies

    Sign convention:
      +P  => discharging to grid
      -P  => charging from grid

    Returns:
      p_bat_kw: feasible battery power at grid side [kW]
      e_kwh: energy state trajectory [kWh] (same length as p_ref)
      p_through_mag_kw: battery-side throughput magnitude used for Wh-throughput [kW]
                        (conservative: counts more when efficiency < 1)
    """
    e_min = E_NOM_KWH * SOC_MIN
    e_max = E_NOM_KWH * SOC_MAX
    e0 = E_NOM_KWH * SOC0

    n = len(p_ref_kw)
    e = np.zeros(n + 1, dtype=float)
    e[0] = e0

    p_bat = np.zeros(n, dtype=float)
    p_through_mag = np.zeros(n, dtype=float)

    for t in range(n):
        p_cmd = float(np.clip(p_ref_kw[t], -P_MAX_KW, P_MAX_KW))
        e_t = e[t]

        if p_cmd >= 0.0:
            # discharge: stored energy decreases by P/eta_dis
            e_next = e_t - (p_cmd / ETA_DIS) * dt_h
            if e_next < e_min:
                # limit discharge so we land at e_min
                p_cmd = max(0.0, (e_t - e_min) * ETA_DIS / dt_h)
                e_next = e_t - (p_cmd / ETA_DIS) * dt_h

            # throughput magnitude (battery-side) - conservative
            p_through_mag[t] = p_cmd / ETA_DIS

        else:
            # charge: stored energy increases by (-P)*eta_ch
            e_next = e_t + (-p_cmd * ETA_CH) * dt_h
            if e_next > e_max:
                # limit charge so we land at e_max
                p_cmd = -max(0.0, (e_max - e_t) / (ETA_CH * dt_h))
                e_next = e_t + (-p_cmd * ETA_CH) * dt_h

            # throughput magnitude (battery-side) - conservative
            p_through_mag[t] = (-p_cmd) / ETA_CH

        p_bat[t] = p_cmd
        e[t + 1] = e_next

    return p_bat, e[1:], p_through_mag


def evaluate_case(df: pd.DataFrame, case_name: str, theta: np.ndarray, theta_desc: str, theta_info: str) -> CaseResult:
    dt_h = 1.0

    price = df["SpotPriceEUR"].to_numpy(dtype=float)
    p_ref = build_arbitrage_reference_threshold(price, theta)

    p_bat, e_kwh, p_through_mag = simulate_bess_general_model(p_ref, dt_h=dt_h)

    # tracking error
    p_err = p_ref - p_bat
    mae_kw = float(np.mean(np.abs(p_err)))
    rmse_kw = float(np.sqrt(np.mean(p_err ** 2)))

    # revenue (EUR) using grid-side power and EUR/MWh price
    revenue = (p_bat / 1000.0) * price * dt_h
    revenue_eur = float(np.sum(revenue))

    # throughput / EFC
    throughput_kwh = float(np.sum(p_through_mag * dt_h))
    efc_year = float(throughput_kwh / (2.0 * E_NOM_KWH))
    life_years = float(LIFETIME_EFC / efc_year) if efc_year > 0 else float("inf")

    return CaseResult(
        name=case_name,
        threshold_description=theta_desc,
        threshold_value_info=theta_info,
        throughput_kwh=throughput_kwh,
        efc_year=efc_year,
        life_years=life_years,
        revenue_eur=revenue_eur,
        mae_kw=mae_kw,
        rmse_kw=rmse_kw,
    )


def write_results_table_tex(path: Path, results: list[CaseResult]) -> None:
    """
    Writes a LaTeX tabular snippet (no table environment) so the report can input{} it.
    """
    lines = []
    lines.append(r"\begin{tabular}{@{}lllllll@{}}")
    lines.append(r"\toprule")
    lines.append(r"Case & Threshold & Throughput (MWh) & EFC/yr & Life (yr) & Revenue (EUR) & MAE (kW) \\")
    lines.append(r"\midrule")

    for r in results:
        lines.append(
            f"{r.name} & {r.threshold_description} ({r.threshold_value_info}) & "
            f"{r.throughput_kwh/1000.0:.1f} & {r.efc_year:.1f} & {r.life_years:.1f} & "
            f"{r.revenue_eur:.0f} & {r.mae_kw:.1f} \\\\"
        )

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    root = Path(".")
    csv_path = root / "Elspotprices.csv"
    figures_dir = root / "figures"
    results_dir = root / "results"
    figures_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)

    # --- Load data ---
    df = read_elspot_csv(csv_path)

    # --- Price summary ---
    price_series = df["SpotPriceEUR"]
    price_stats = {
        "min": float(price_series.min()),
        "p25": float(price_series.quantile(0.25)),
        "median": float(price_series.median()),
        "mean": float(price_series.mean()),
        "p75": float(price_series.quantile(0.75)),
        "max": float(price_series.max()),
    }

    # Define test cases (several)
    # Case A: fixed threshold = overall median
    theta_fixed = float(price_series.median())
    theta_A = build_threshold_series_fixed(df, theta_fixed)

    # Case B: daily threshold = daily median (updated once per day)
    theta_B = build_threshold_series_daily(df, daily_stat="median")

    cases = [
        ("CaseA_FixedThreshold", theta_A, "Fixed", f"median={theta_fixed:.1f}"),
        ("CaseB_DailyThreshold", theta_B, "Daily", "median/day"),
    ]

    # Evaluate each case
    all_results: list[CaseResult] = []
    for (name, theta, desc, info) in cases:
        all_results.append(evaluate_case(df, name, theta, desc, info))

    # Save combined JSON results
    out_json = {
        "n_hours": int(len(df)),
        "price_eur_per_mwh": price_stats,
        "battery_params": {
            "E_nom_kWh": E_NOM_KWH,
            "P_max_kW": P_MAX_KW,
            "SOC_min": SOC_MIN,
            "SOC_max": SOC_MAX,
            "SOC0": SOC0,
            "eta_ch": ETA_CH,
            "eta_dis": ETA_DIS,
        },
        "lifetime": {"lifetime_EFC_assumed": LIFETIME_EFC},
        "cases": [
            {
                "name": r.name,
                "threshold_description": r.threshold_description,
                "threshold_value_info": r.threshold_value_info,
                "throughput_kWh": r.throughput_kwh,
                "EFC_per_year": r.efc_year,
                "expected_lifetime_years": r.life_years,
                "revenue_EUR": r.revenue_eur,
                "MAE_kW": r.mae_kw,
                "RMSE_kW": r.rmse_kw,
            }
            for r in all_results
        ],
    }
    (results_dir / "results.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    # Write LaTeX table for all cases
    write_results_table_tex(results_dir / "results_table.tex", all_results)

    # Pick base case for detailed figures and LaTeX macros
    base = next((r for r in all_results if r.name == BASE_CASE_NAME), all_results[0])

    # Re-run base case to get full timeseries for plotting/macros
    if base.name == "CaseA_FixedThreshold":
        theta_base = theta_A
    else:
        theta_base = theta_B

    price = df["SpotPriceEUR"].to_numpy(dtype=float)
    p_ref = build_arbitrage_reference_threshold(price, theta_base)
    p_bat, e_kwh, p_through_mag = simulate_bess_general_model(p_ref, dt_h=1.0)

    soc = e_kwh / E_NOM_KWH
    revenue = (p_bat / 1000.0) * price * 1.0
    cum_revenue = np.cumsum(revenue)

    p_err = p_ref - p_bat
    mae_kw = float(np.mean(np.abs(p_err)))
    rmse_kw = float(np.sqrt(np.mean(p_err ** 2)))
    throughput_kwh = float(np.sum(p_through_mag * 1.0))
    efc_year = float(throughput_kwh / (2.0 * E_NOM_KWH))
    life_years = float(LIFETIME_EFC / efc_year) if efc_year > 0 else float("inf")

    # Write LaTeX macros (base case)
    tex_macros = f"""% Auto-generated by analysis_bess.py
% Base case: {base.name}

\\newcommand\\nHours{{{len(df)}}}
\\newcommand\\priceMean{{{price_stats['mean']:.2f}}}
\\newcommand\\priceMin{{{price_stats['min']:.2f}}}
\\newcommand\\priceMax{{{price_stats['max']:.2f}}}

\\newcommand\\batteryENom{{{E_NOM_KWH:.0f}}}
\\newcommand\\batteryPMax{{{P_MAX_KW:.0f}}}
\\newcommand\\socMin{{{SOC_MIN:.2f}}}
\\newcommand\\socMax{{{SOC_MAX:.2f}}}
\\newcommand\\socInit{{{SOC0:.2f}}}
\\newcommand\\etaCh{{{ETA_CH:.2f}}}
\\newcommand\\etaDis{{{ETA_DIS:.2f}}}

\\newcommand\\throughputYear{{{throughput_kwh/1000.0:.1f}}} % MWh/year (base case)
\\newcommand\\efcYear{{{efc_year:.1f}}}
\\newcommand\\lifetimeEFC{{{LIFETIME_EFC}}}
\\newcommand\\lifeYears{{{life_years:.1f}}}

\\newcommand\\revYear{{{float(np.sum(revenue)):.0f}}}
\\newcommand\\maePower{{{mae_kw:.1f}}}
\\newcommand\\rmsePower{{{rmse_kw:.1f}}}
"""
    (results_dir / "results_summary.tex").write_text(tex_macros, encoding="utf-8")

    # Figures
    # Daily average price
    daily = df.set_index("HourDK")["SpotPriceEUR"].resample("D").mean()
    plt.figure()
    plt.plot(daily.index, daily.values)
    plt.xlabel("Date")
    plt.ylabel("Spot price [EUR/MWh]")
    save_fig(figures_dir / "price_daily_avg.pdf")

    # Price histogram
    plt.figure()
    plt.hist(df["SpotPriceEUR"].to_numpy(), bins=60)
    plt.xlabel("Spot price [EUR/MWh]")
    plt.ylabel("Count (hours)")
    save_fig(figures_dir / "price_hist.pdf")

    # One-week detail (base case)
    week_start = pd.Timestamp(WEEK_START)
    week_end = week_start + pd.Timedelta(days=WEEK_DAYS)
    mask = (df["HourDK"] >= week_start) & (df["HourDK"] < week_end)

    wk_time = df.loc[mask, "HourDK"].to_numpy()
    wk_price = price[mask.to_numpy()]
    wk_pref = p_ref[mask.to_numpy()]
    wk_pbat = p_bat[mask.to_numpy()]
    wk_soc = soc[mask.to_numpy()]

    plt.figure()
    plt.plot(wk_time, wk_price)
    plt.xlabel("Time")
    plt.ylabel("Spot price [EUR/MWh]")
    save_fig(figures_dir / "price_week.pdf")

    plt.figure()
    plt.plot(wk_time, wk_pref, label="P_ref")
    plt.plot(wk_time, wk_pbat, label="P_bat")
    plt.xlabel("Time")
    plt.ylabel("Power [kW]")
    plt.legend()
    save_fig(figures_dir / "power_week.pdf")

    plt.figure()
    plt.plot(wk_time, wk_soc)
    plt.xlabel("Time")
    plt.ylabel("SOC [-]")
    save_fig(figures_dir / "soc_week.pdf")

    plt.figure()
    plt.plot(df["HourDK"], cum_revenue)
    plt.xlabel("Time")
    plt.ylabel("Cumulative revenue [EUR]")
    save_fig(figures_dir / "cum_revenue.pdf")


if __name__ == "__main__":
    main()
