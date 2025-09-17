# -*- coding: utf-8 -*-
"""
Created on Tue Sep 16 20:48:10 2025

@author: user
"""

# -*- coding: utf-8 -*-
# """
# Week 1 case study:
# - choose 10 stocks, 5 cryptos, 5 macro indices (FRED)
# - download & harmonize (cryptos aligned to equity trading days)
# - compute closes + daily log returns; save CSVs
# - plots: normalized prices, daily log returns
# - investor categorization (Age 30% + Income 30% + Preference 40%)
# - plotted tables (PNG): investor categorizations + available categories (reference)
# Required: yfinance, pandas_datareader, pandas, numpy, matplotlib
# """

import os
import numpy as np
import pandas as pd
import yfinance as yf
from pandas_datareader import data as pdr
import matplotlib.pyplot as plt

# =========================
# CONFIG
# =========================
START_DATE = "2019-01-01"
END_DATE   = "2025-09-05"
END_DATE_YF = (pd.to_datetime(END_DATE) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

EQUITY_TICKERS = {
    "AMZN": "Amazon",
    "KO": "CocaCola",
    "PFE": "Pfizer",
    "NVDA": "NVIDIA",
    "MSFT": "Microsoft",
    "GOOGL": "Alphabet",
    "CVX": "Chevron",
    "XOM": "ExxonMobil",
    "CSCO": "Cisco",
    "PANW": "PaloAlto"
}

CRYPTO_TICKERS = {
    "BTC-USD": "Bitcoin",
    "ETH-USD": "Ethereum",
    "XRP-USD": "XRP",
    "BNB-USD": "BNB",
    "ADA-USD": "Cardano",
}

FRED_SERIES = {
    "CPIAUCSL": "CPI",
    "PPIACO": "PPI",
    "UNRATE": "Unemployment",
    "FEDFUNDS": "FedFunds",
    "A191RL1Q225SBEA": "GDP_Growth",
}

OUTPUT_DIR = "outputs"
PLOTS_DIR  = os.path.join(OUTPUT_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

# =========================
# HELPERS
# =========================
def download_yf_ohlc(tickers: dict, start: str, end: str) -> pd.DataFrame:
    """Download daily OHLC (no Volume) from Yahoo; MultiIndex columns (PrettyName, Field)."""
    symbols = list(tickers.keys())
    df = yf.download(
        symbols, start=start, end=end, interval="1d", group_by="ticker",
        auto_adjust=False, actions=False, threads=True
    )
    if not isinstance(df.columns, pd.MultiIndex):
        df.columns = pd.MultiIndex.from_product([symbols, df.columns])
    df.columns = pd.MultiIndex.from_tuples(
        [(tickers.get(sym, sym), field) for (sym, field) in df.columns],
        names=["Symbol", "Field"]
    )
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    keep = [c for c in df.columns if c[1] in ("Open", "High", "Low", "Close", "Adj Close")]
    return df.loc[:, keep]

def multi_to_close(df_multi: pd.DataFrame) -> pd.DataFrame:
    """Extract Close into wide frame (columns = symbols)."""
    return df_multi.xs("Close", axis=1, level="Field").sort_index(axis=1)

def to_business_days(df: pd.DataFrame) -> pd.DataFrame:
    """Convert to business-day frequency with forward-fill."""
    out = df.copy()
    out.index = pd.to_datetime(out.index)
    return out.sort_index().asfreq("B").ffill()

def save_csv(df: pd.DataFrame, name: str):
    path = os.path.join(OUTPUT_DIR, name)
    df.to_csv(path, index=True)
    print(f"Saved: {path}")

# =========================
# TABLE / FIGURE HELPERS
# =========================
def plot_table(df: pd.DataFrame, title: str, filename: str, max_rows: int = 20, fontsize: int = 10):
    """Render a DataFrame as a matplotlib table and save to outputs/plots/."""
    df_show = df.iloc[:max_rows, :].copy()
    ncols = len(df_show.columns); nrows = len(df_show)
    fig_w = min(22, 1.0 * ncols + 6); fig_h = max(2.5, 0.45 * nrows + 2.5)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis("off")
    tbl = ax.table(cellText=df_show.values, colLabels=df_show.columns.tolist(),
                   loc="center", cellLoc="left")
    tbl.auto_set_font_size(False); tbl.set_fontsize(fontsize); tbl.scale(1.0, 1.25)
    # header + zebra
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#F3F4F6"); cell.set_edgecolor("#E5E7EB"); cell.set_linewidth(1.0)
        else:
            cell.set_facecolor("#FBFDFF" if r % 2 == 0 else "#F8FAFC")
            cell.set_edgecolor("#EAEAEA"); cell.set_linewidth(0.5)
    ax.set_title(title, fontsize=14, pad=12)
    out = os.path.join(PLOTS_DIR, filename)
    plt.tight_layout(); plt.savefig(out, dpi=150, bbox_inches="tight"); plt.close()
    print(f"Saved plot: {out}")

def build_available_categories_df(BAND_TO_LABEL: dict,
                                  W_AGE: float, W_INCOME: float, W_EXP: float, W_PREF: float) -> pd.DataFrame:
    """Create a tidy DataFrame describing risk categories, thresholds, and weights."""
    rows = []
    for band in ["Low", "Medium", "High"]:
        rows.append(["Risk Band", band, BAND_TO_LABEL[band]])
    rows.append(["Age bands", "18–40 ➜ High | 41–55 ➜ Medium | 56+ ➜ Low", ""])
    rows.append(["Income bands (USD)", "<10k ➜ Not Accepted | 10k–25k ➜ Low | 25,001–48,000 ➜ Medium | ≥48,001 ➜ High", ""])
    rows.append(["Investor Experience", "Beginner ➜ Low | Intermediate ➜ Medium | Advanced ➜ High (or 0–33/34–66/67–100)", ""])
    rows.append(["Risk Preference", "0–33 ➜ Low | 34–66 ➜ Medium | 67–100 ➜ High (or 'low/med/high')", ""])
    rows.append(["Weights", f"Age {W_AGE:.0%} | Income {W_INCOME:.0%} | Experience {W_EXP:.0%} | Preference {W_PREF:.0%}", ""])
    rows.append(["Score→Band", "0–0.333 ➜ Low | 0.334–0.666 ➜ Medium | >0.666 ➜ High", ""])
    return pd.DataFrame(rows, columns=["Dimension", "Rule / Band", "Description"])

def plot_available_categories_table(BAND_TO_LABEL: dict,
                                    W_AGE: float, W_INCOME: float, W_EXP: float, W_PREF: float,
                                    title: str = "Investor Profiles — Available Categories",
                                    save_path: str | None = None,
                                    show: bool = False,
                                    fontsize: int = 11) -> None:
    """Pretty matplotlib table for the available categories reference."""
    df = build_available_categories_df(BAND_TO_LABEL, W_AGE, W_INCOME, W_EXP, W_PREF)
    nrows = df.shape[0]
    fig_w = min(22, 9 + 0.12 * max(df["Rule / Band"].str.len().max(), 40))
    fig_h = 2.8 + 0.55 * nrows
    fig, ax = plt.subplots(figsize=(fig_w, fig_h)); ax.axis("off")
    tbl = ax.table(cellText=df.values, colLabels=df.columns.tolist(), loc="center", cellLoc="left")
    tbl.auto_set_font_size(False); tbl.set_fontsize(fontsize); tbl.scale(1.0, 1.18)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_text_props(weight="bold")
            cell.set_edgecolor("#DDDDDD"); cell.set_linewidth(1.0); cell.set_facecolor("#F4F6F8")
        else:
            cell.set_edgecolor("#EEEEEE"); cell.set_linewidth(0.5)
            cell.set_facecolor("#FBFBFD" if r % 2 == 0 else "#F8FAFC")
    ax.set_title(title, fontsize=14, pad=12)
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.tight_layout(); plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved table figure: {save_path}")
    if show: plt.show()
    plt.close(fig)

# =========================
# MAIN DATA PIPELINE
# =========================
def main():
    print("== JP6 (Equities + Crypto + Macro) ==")
    print(f"Period: {START_DATE} → {END_DATE}")

    # 1) Equities
    print("Downloading equities (yfinance)…")
    eq_ohlc = download_yf_ohlc(EQUITY_TICKERS, START_DATE, END_DATE_YF)
    eq_close = multi_to_close(eq_ohlc)
    save_csv(eq_ohlc,  "equities_OHLC.csv")
    save_csv(eq_close, "equities_Close.csv")

    # 2) Cryptos aligned to equity trading days
    print("Downloading cryptos (yfinance)…")
    cr_ohlc_full = download_yf_ohlc(CRYPTO_TICKERS, START_DATE, END_DATE_YF)
    equity_days = eq_ohlc.index
    cr_ohlc = cr_ohlc_full.reindex(equity_days)
    price_cols = [c for c in cr_ohlc.columns if c[1] in ("Open", "High", "Low", "Close", "Adj Close")]
    cr_ohlc.loc[:, price_cols] = cr_ohlc.loc[:, price_cols].ffill()
    cr_ohlc = cr_ohlc.dropna(how="all")
    cr_close = multi_to_close(cr_ohlc)
    save_csv(cr_ohlc,  "crypto_OHLC_equity_days.csv")
    save_csv(cr_close, "crypto_Close_equity_days.csv")

    # 3) Merge closes (equity days)
    closes_assets = pd.concat([eq_close, cr_close], axis=1, join="inner").sort_index()
    save_csv(closes_assets, "all_assets_Close_equity_days_only_assets.csv")
    print("Closes (assets) shape:", closes_assets.shape)

    # 4) Macros from FRED
    print("Downloading macro series (FRED)…")
    fred_frames = []
    for fred_code, nice_name in FRED_SERIES.items():
        try:
            s = pdr.DataReader(fred_code, "fred", START_DATE, END_DATE_YF)
            s.columns = [nice_name]
            fred_frames.append(s)
            print(f"  - {fred_code} -> {nice_name}: OK")
        except Exception as e:
            print(f"  - {fred_code} FAILED: {e}")

    macro_b = None
    macro_monthly_changes = None

    if fred_frames:
        macro_raw = pd.concat(fred_frames, axis=1)
        save_csv(macro_raw, "macro_raw_native.csv")

        macro_m = macro_raw.resample("M").ffill()
        macro_monthly_changes = np.log(macro_m).diff().dropna(how="all")
        save_csv(macro_m, "macro_monthly_levels.csv")
        save_csv(macro_monthly_changes, "macro_log_changes_monthly.csv")

        macro_b = to_business_days(macro_m)
        closes_with_macro = closes_assets.join(macro_b, how="left").ffill()
        closes_with_macro = closes_with_macro.loc[(closes_with_macro.index >= START_DATE) & (closes_with_macro.index <= END_DATE)]
        save_csv(closes_with_macro, "all_closes_with_macro_equity_days.csv")
        print("All closes with macro shape:", closes_with_macro.shape)
    else:
        print("No macro series downloaded.")

    # 5) Asset daily log returns (equities + cryptos only)
    asset_log_returns = np.log(closes_assets).diff().dropna(how="all")
    save_csv(asset_log_returns, "asset_log_returns_daily.csv")
    print("Asset log-returns shape:", asset_log_returns.shape)

    return closes_assets, asset_log_returns, macro_b, macro_monthly_changes

# =========================
# RISK SCORING (Age 30% + Income 20% + Experience 20% + Preference 30%)
# =========================
W_AGE = 0.30
W_INCOME = 0.20
W_EXP = 0.20
W_PREF = 0.30

RISK_TO_SCORE = {"Low": 0.0, "Medium": 0.5, "High": 1.0}
SCORE_TO_BAND = lambda s: ("Low" if s <= 1/3 else ("Medium" if s <= 2/3 else "High"))
BAND_TO_LABEL = {"Low": "Risk Averse", "Medium": "Risk Neutral", "High": "Risk Lover"}

def age_to_band(age: float) -> str:
    """18–40 High, 41–55 Medium, 56+ Low (lit. suggests declining risk with age)."""
    if age is None or (isinstance(age, float) and np.isnan(age)):
        return "Medium"
    age = float(age)
    if 18 <= age <= 40:   return "High"
    elif 41 <= age <= 55: return "Medium"
    elif age >= 56:       return "High"
    else:                 return "Medium"

def income_to_band(annual_income_usd: float) -> str:
    """<10k Low; 10k–25k Low; 25,001–48,000 Medium; >=48,001 High."""
    if annual_income_usd is None or (isinstance(annual_income_usd, float) and np.isnan(annual_income_usd)):
        return "Medium"
    y = float(annual_income_usd)
    if y < 10000:                return "Low"
    if 10000 <= y <= 25000:      return "Low"
    if 25001 <= y <= 48000:      return "Medium"
    if y >= 48001:               return "High"
    return "Medium"

def _str_or_num_band(val) -> str:
    """Helper: accepts 'low/med/high' or 0–100 numeric to bands."""
    if val is None: return "Medium"
    if isinstance(val, str):
        p = val.strip().lower()
        if p.startswith("low"): return "Low"
        if p.startswith("med"): return "Medium"
        if p.startswith("hi"):  return "High"
        try:
            v = float(p)
        except:
            return "Medium"
        val = v
    try:
        v = float(val)
    except:
        return "Medium"
    if v <= 33:   return "Low"
    elif v <= 66: return "Medium"
    else:         return "High"

def experience_to_band(experience) -> str:
    """
    Investor Experience → band:
      - 'Beginner'/'Intermediate'/'Advanced' mapped to Low/Medium/High
      - OR numeric 0..100 (0–33 Low, 34–66 Medium, 67–100 High)
      - OR 'low'/'medium'/'high' strings
    """
    # map common labels
    if isinstance(experience, str):
        p = experience.strip().lower()
        label_map = {"beginner": "Low", "intermediate": "Medium", "advanced": "High"}
        if p in label_map: return label_map[p]
    return _str_or_num_band(experience)

def preference_to_band(pref) -> str:
    """Risk preference via 0–100 or 'low/medium/high' strings."""
    return _str_or_num_band(pref)

def score_investor(age, annual_income_usd, experience, preference) -> dict:
    band_age = age_to_band(age)
    band_inc = income_to_band(annual_income_usd)
    band_exp = experience_to_band(experience)
    band_prf = preference_to_band(preference)

    score = (RISK_TO_SCORE[band_age] * W_AGE +
             RISK_TO_SCORE[band_inc] * W_INCOME +
             RISK_TO_SCORE[band_exp] * W_EXP +
             RISK_TO_SCORE[band_prf] * W_PREF)

    final_band = SCORE_TO_BAND(score)
    final_label = BAND_TO_LABEL[final_band]
    return {
        "AgeBand": band_age,
        "IncomeBand": band_inc,
        "ExperienceBand": band_exp,
        "PreferenceBand": band_prf,
        "RiskScore": round(float(score), 4),
        "RiskBand": final_band,
        "RiskLabel": final_label
    }

def score_investor_df(df: pd.DataFrame,
                      age_col="Age",
                      income_col="Income",
                      experience_col="Experience",
                      pref_col="Preference") -> pd.DataFrame:
    """Batch scoring over a DataFrame; missing Experience/Preference default to Medium."""
    df2 = df.copy()
    if experience_col not in df2.columns:
        df2[experience_col] = "Medium"
    if pref_col not in df2.columns:
        df2[pref_col] = "Medium"

    results = df2.apply(
        lambda r: score_investor(r.get(age_col, np.nan),
                                 r.get(income_col, np.nan),
                                 r.get(experience_col, None),
                                 r.get(pref_col, None)),
        axis=1, result_type="expand"
    )
    return pd.concat([df2, results], axis=1)

# -------------------------
# RUN + PLOTS
# -------------------------
if __name__ == "__main__":
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 200)

    closes_assets, asset_log_returns, macro_b, macro_monthly_changes = main()

    # Plot 1: Closing prices (only equities + cryptos)
    if closes_assets is not None and not closes_assets.empty:
        ax = (closes_assets / closes_assets.iloc[0] * 100).plot(figsize=(12, 6))
        ax.set_title("Equities & Cryptos — Normalized Closing Prices (Start=100)")
        ax.set_ylabel("Index"); ax.set_xlabel("Date"); ax.grid(True)
        plt.tight_layout(); plt.show()

    # Plot 2: Daily % Changes (Log Returns × 100) — only assets
    if asset_log_returns is not None and not asset_log_returns.empty:
        ax2 = (asset_log_returns * 100).plot(figsize=(12, 6))
        ax2.set_title("Daily % Changes (Log Returns × 100) — Equities & Cryptos")
        ax2.set_ylabel("Log Return (%)"); ax2.set_xlabel("Date"); ax2.axhline(0, linewidth=0.8)
        ax2.grid(True); plt.tight_layout(); plt.show()

    # =========================
    # RISK SCORING USAGE + TABLE PLOTS (PNG only)
    # =========================
    # Example 1: single investor demo
    ex = score_investor(age=35, annual_income_usd=52000, experience="Intermediate", preference="High")
    print("Single investor example:", ex)

    try:
        investor_profiles  # if defined earlier in your run
        print("\nScoring investor_profiles DataFrame …")
        scored = score_investor_df(investor_profiles,
                                   age_col="Age",
                                   income_col="Income",
                                   experience_col="Experience",
                                   pref_col="Preference")
        scored.to_csv(os.path.join(OUTPUT_DIR, "investor_risk_scores.csv"), index=False)
        print("Saved:", os.path.join(OUTPUT_DIR, "investor_risk_scores.csv"))
        print(scored[["CustomerID","Age","Income","Experience","Preference","RiskScore","RiskBand","RiskLabel"]].head())

        # Table of categorizations (PNG)
        cols = ["CustomerID","Age","Income","Experience","Preference","RiskScore","RiskBand","RiskLabel"]
        cols = [c for c in cols if c in scored.columns]
        plot_table(scored[cols], title="Investor Categorization (Sample)", filename="investor_categorization_table.png")

    except NameError:
        # Demo rows if no investor_profiles in memory
        demo = pd.DataFrame({
            "CustomerID": ["CUST_00001","CUST_00002","CUST_00003"],
            "Age": [28, 47, 62],
            "Income": [23000, 42000, 90000],
            "Experience": ["Beginner", "Intermediate", "Advanced"],  # or 0..100
            "Preference": ["High", "Medium", 20]
        })
        scored_demo = score_investor_df(demo)
        scored_demo.to_csv(os.path.join(OUTPUT_DIR, "investor_risk_scores.csv"), index=False)
        print("Saved demo scores:", os.path.join(OUTPUT_DIR, "investor_risk_scores.csv"))
        print(scored_demo)

        # Demo table (PNG)
        cols = ["CustomerID","Age","Income","Experience","Preference","RiskScore","RiskBand","RiskLabel"]
        cols = [c for c in cols if c in scored_demo.columns]
        plot_table(scored_demo[cols], title="Investor Categorization (Demo)", filename="investor_categorization_table_demo.png")

    # Always save the categories reference PNG (no HTML)
    plot_available_categories_table(
        BAND_TO_LABEL, W_AGE, W_INCOME, W_EXP, W_PREF,
        save_path=os.path.join(PLOTS_DIR, "investor_category_reference.png"),
        show=False
    )

    # Optional: display the categories reference as a third plot
    ref_img_path = os.path.join(PLOTS_DIR, "investor_category_reference.png")
    if os.path.exists(ref_img_path):
        import matplotlib.image as mpimg
        img = mpimg.imread(ref_img_path)
        fig, ax3 = plt.subplots(figsize=(10, 5))
        ax3.imshow(img); ax3.axis("off")
        ax3.set_title("Investor Categories — Reference Table", fontsize=14, pad=10)
        plt.tight_layout(); plt.show()