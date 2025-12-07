from blueshift.research import list_datasets, use_dataset
from blueshift.research import run_pipeline
from blueshift.pipeline import Pipeline
from blueshift.library.pipelines import select_universe
from blueshift.research import use_dataset, symbol, history, fundamentals, get_sectors
from blueshift.pipeline.data import EquityPricing
from blueshift.pipeline.data import AnnualFundamental, EquitySector
import numpy as np
import pandas as pd
from pandas.api.types import is_datetime64_any_dtype, DatetimeTZDtype
import matplotlib.pyplot as plt
import math
from scipy.stats import skew, kurtosis, linregress

use_dataset('nse')

# ---------------------- CONFIG ----------------------
INITIAL_CAPITAL = 1000000

START_DATE = "2024-01-01"   # string 'YYYY-MM-DD'
END_DATE = "2024-05-01"          # None => latest available
TRADING_DAYS_PER_MONTH = 22  # user-defined mapping

# Lookback months list: e.g., [1, 3, 12] -> 22, 66, 264 trading days lookbacks
PORTFOLIO_TYPES = [
    (["FMCG"], {"Profitability": ["ROA","ROIC","ROTC","ROCE","ROCEQ","ROE","ROTE","CFROA","CFROE","CFROIC","CFPPE","GROSS_MGN","OPER_MGN","EBIT_MGN","EBITDA_MGN","PTX_MGN","OCF_MGN","FCF_MGN","NET_MGN","TAX_BURDEN","INT_BURDEN","SGA_SALES","GPROA","GPROE","GPROIC","ROA-CHG","ROIC-CHG","ROTC-CHG","ROCE-CHG","ROE-CHG","ROTE-CHG","CFROA-CHG","CFROE-CHG","CFROIC-CHG","GROSS_MGN-CHG","OPER_MGN-CHG","EBIT_MGN-CHG","EBITDA_MGN-CHG","PTX_MGN-CHG","OCF_MGN-CHG","FCF_MGN-CHG","NET_MGN-CHG","SGA_SALES-CHG","GPROA-CHG","GPROE-CHG","GPROIC-CHG"]}, [(3,30)])
]
 
# Portfolio selection / universe
TOP_N = 100                # universe = top N by liquidity
FIXED_N_SELECTION = 10     # if SELECTION_BY_PERCENT False

# Momentum Factor calculation needs
MONO_WINDOW = 5            # X days
SLOPE_PASS = 0.0           # minimum slope to pass
SLOPE_R2_MIN = 0.0         # minimum R^2 to pass
SLOPE_WEIGHT = 0.25        # w for blending slope
SLOPE_CLIP = 3.0           # clip z-scores for slopes
TODAY_Z_CLIP = 3.0         # clip per-factor today z-scores
MIN_VALID_FRAC = 0.0       # min fraction of valid days in X-window per factor
MIN_FACTORS_FRAC = 0.0     # min fraction of selected factors available for today_score

# Factor calculation needs
STABLE_YEARS = 5

# winsorise/trimming
WINSORIZE_PCT = 0.05       # used for clipping and trimming top/bottom removal

# Pipeline refresh control
REFRESH_UNIVERSE_EACH_REBAL = True  # run pipeline every rebalance (user requested)
PLOT = True

# Market ticker for calendar and residual momentum
MARKET_TICKER = symbol("NIFTY")

VALUE_FACTOR_FIELDS = {
    "EY": ["pat","price","number_of_shares"],
    "DY": ["pat","dividend_payout_ratio","price","number_of_shares","dividend_per_share"],
    "BP": ["total_equity","price","number_of_shares"],
    "TBP": ["total_equity","intangible_assets","price","number_of_shares"],
    "OCFY": ["cfo","price","number_of_shares"],
    "FCFY": ["cfo","capex","cfi","fixed_assets","price","number_of_shares"],
    "SP": ["total_revenue","price","number_of_shares"],
    "EBITDAEV": ["ebitda","lt_debt","st_debt","cash","price","number_of_shares"],
    "EBITEV": ["ebit","lt_debt","st_debt","cash","price","number_of_shares"],
    "FCFEV": ["cfo","capex","cfi","lt_debt","st_debt","cash","price","number_of_shares"],
    "EBITDA_minus_CapEx_EV": ["ebitda","capex","cfi","lt_debt","st_debt","cash","price","number_of_shares"],
    "ICEV": ["total_equity","lt_debt","st_debt","cash","price","number_of_shares"],
    "REVEV": ["total_revenue","lt_debt","st_debt","cash","price","number_of_shares"],
    "PEG": ["pat","price","number_of_shares","earnings_growth","pat_prev"],
    "PEGY": ["pat","price","number_of_shares","earnings_growth","pat_prev","dividend_payout_ratio"],
    "CASH_MV": ["cash","price","number_of_shares"]
}

GROWTH_FACTOR_FIELDS = {
    "SALES_GR":            {"annual": ["total_revenue"], "quarterly": []},
    "EBIT_GR":             {"annual": ["ebit"], "quarterly": []},
    "EBITDA_GR":           {"annual": ["ebitda"], "quarterly": []},
    "NET_INC_GR":          {"annual": ["pat"], "quarterly": []},
    "EPS_GR":              {"annual": ["eps"], "quarterly": []},   # if eps exists we can use eps directly too
    "OCF_GR":              {"annual": ["cfo"], "quarterly": []},
    "FCF_GR":              {"annual": ["cfo","cfi"], "quarterly": []},                  # capex from cfi if capex missing
    "DPS_GR":              {"annual": ["dividend_payout_ratio","pat","number_of_shares"], "quarterly": []},

    # stable factors use same fields as raw
    "STABLE_SALES_GR":     {"annual": ["total_revenue"], "quarterly": []},
    "STABLE_EBIT_GR":      {"annual": ["ebit"], "quarterly": []},
    "STABLE_EBITDA_GR":    {"annual": ["ebitda"], "quarterly": []},
    "STABLE_NET_INC_GR":   {"annual": ["pat"], "quarterly": []},
    "STABLE_EPS_GR":       {"annual": ["eps"], "quarterly": []},
    "STABLE_OCF_GR":       {"annual": ["cfo"], "quarterly": []},
    "STABLE_FCF_GR":       {"annual": ["cfo","cfi"], "quarterly": []},
    "STABLE_DPS_GR":       {"annual": ["dividend_payout_ratio","pat","number_of_shares"], "quarterly": []},

    # R&D factors need quarterly R&D
    "RD_SALES":            {"annual": ["total_revenue"], "quarterly": ["rnd_expenses"]},
    "RD_BV":               {"annual": ["total_equity","share_capital","reservers_and_surpluses"], "quarterly": ["rnd_expenses"]},
    "RD_MV":               {"annual": ["number_of_shares"], "quarterly": ["rnd_expenses"]},

    "CFI_SALES":           {"annual": ["cfi","total_revenue"], "quarterly": []},
    "CFI_BV":              {"annual": ["cfi","total_equity","share_capital","reservers_and_surpluses"], "quarterly": []},
    "CFI_MV":              {"annual": ["cfi","number_of_shares"], "quarterly": []},

    "DIV_PAYOUT":          {"annual": ["dividend_payout_ratio","pat","number_of_shares"], "quarterly": []},
    "RET_RATIO":           {"annual": ["dividend_payout_ratio","pat","number_of_shares"], "quarterly": []},

    # market share needs
    "MKT_SHR_SECT_GR":     {"annual": ["number_of_shares"], "quarterly": []},
}

MANAGEMENT_FACTOR_FIELDS = {
    "ASSET_GR": {"annual": ["total_assets"], "quarterly": []},
    "CAPEX_GR": {"annual": ["cfi"], "quarterly": []},
    "DEBT_GR": {"annual": ["lt_debt","st_debt"], "quarterly": []},
    "EQ_ISS_GR": {"annual": ["number_of_shares"], "quarterly": []},
    "BUYBACK_RATIO": {"annual": ["number_of_shares", "price"], "quarterly": []},
    "EPS_MGMT": {"annual": ["eps","pat"], "quarterly": []},
    "CAPEX_DEP": {"annual": ["cfi","depreciation"], "quarterly": []},
    "GP_RD": {"annual": ["total_revenue","cogs"], "quarterly": ["rnd_expenses"]},
    "DA_RATIO": {"annual": ["depreciation","fixed_assets","intangible_assets"], "quarterly": []},
    "DA_VAR": {"annual": ["depreciation","fixed_assets","intangible_assets"], "quarterly": []}
}

EFFICIENCY_FACTOR_FIELDS = {
    "ASSET_TURN":        ["asset_turnover_ratio"],
    "INVEN_TURN":        ["inventory_turnover_ratio"],
    "FIXED_ASSET_TURN":  ["total_revenue","fixed_assets"],
    "EQUITY_TURN":       ["total_revenue","total_equity","share_capital","reservers_and_surpluses"],
    "WORKCAP_TURN":      ["total_revenue","current_assets","current_liabilities"],
    "INV_SALES":         ["inventories","total_revenue"],

    "ASSET_TURN_GR":        ["asset_turnover_ratio"],
    "INVEN_TURN_GR":        ["inventory_turnover_ratio"],
    "FIXED_ASSET_TURN_GR":  ["total_revenue","fixed_assets"],
    "EQUITY_TURN_GR":       ["total_revenue","total_equity","share_capital","reservers_and_surpluses"],
    "WORKCAP_TURN_GR":      ["total_revenue","current_assets","current_liabilities"],
    "INV_SALES_GR":         ["inventories","total_revenue"],
}


QUALITY_FACTOR_FIELDS = {

    
    # CASH-FLOW & ACCRUALS
    "cash_gen_power":            {"annual": ["cfo","cff","total_revenue"], "quarterly": []},
    "ocf_earnings":              {"annual": ["cfo","pat"], "quarterly": []},
    "ocf_earnings_var":          {"annual": ["cfo","pat"], "quarterly": []},
    "efr":                       {"annual": ["cfo","cff","total_assets"], "quarterly": []},
    "efdr":                      {"annual": ["total_assets","cfo"], "quarterly": []},

    # Accruals via Net Operating Assets
    "accruals_bs":               {"annual": ["total_assets","cash","current_liabilities","non_current_liabilities","lt_debt","st_debt"], "quarterly": []},
    "accruals_cf":               {"annual": ["pat","cfo","cfi","total_assets","cash","current_liabilities","non_current_liabilities","lt_debt","st_debt"], "quarterly": []},

    # EARNINGS STABILITY
    "sales_stability":           {"annual": ["total_revenue"], "quarterly": []},
    "ebit_stability":            {"annual": ["ebit"], "quarterly": []},
    "ebitda_stability":          {"annual": ["ebitda"], "quarterly": []},
    "net_income_stability":      {"annual": ["pat"], "quarterly": []},
    "eps_stability":             {"annual": ["eps"], "quarterly": []},
    "ocf_stability":             {"annual": ["cfo"], "quarterly": []},
    "fcf_stability":             {"annual": ["cfo","cfi"], "quarterly": []},

    # MARGIN STABILITY
    "gross_margin_stability":    {"annual": ["total_revenue","cogs"], "quarterly": []},
    "ebit_margin_stability":     {"annual": ["ebit","total_revenue"], "quarterly": []},
    "ebitda_margin_stability":   {"annual": ["ebitda","total_revenue","ebitda_margin"], "quarterly": []},
    "net_margin_stability":      {"annual": ["pat","total_revenue","npm"], "quarterly": []},
    "ocf_margin_stability":      {"annual": ["cfo","total_revenue"], "quarterly": []},
    "fcf_margin_stability":      {"annual": ["cfo","cfi","total_revenue"], "quarterly": []},
    "ptx_margin_stability":      {"annual": ["pbt","total_revenue"], "quarterly": []},

    # MARGIN/EXPENSE 
    "fcf_volatility":            {"annual": ["cfo","cfi"], "quarterly": []},
    "roa_volatility":            {"annual": ["roa"], "quarterly": []},             


    # ASSET QUALITY
    "asset_life":                {"annual": ["fixed_assets","depreciation"], "quarterly": []},
    "intangible_sales":          {"annual": ["intangible_assets","total_revenue"], "quarterly": []},
    "intangible_change_sales":   {"annual": ["intangible_assets","total_revenue"], "quarterly": []},

    # PIOTROSKI SUB-FACTORS + COMPOSITE
    "piotroski_roa":             {"annual": ["pat","total_assets"], "quarterly": []},
    "piotroski_roa_change":      {"annual": ["pat","total_assets"], "quarterly": []},
    "piotroski_cfo":             {"annual": ["cfo"], "quarterly": []},
    "piotroski_accrual":         {"annual": ["pat","cfo"], "quarterly": []},
    "piotroski_margin_change":   {"annual": ["pat","total_revenue","npm"], "quarterly": []},
    "piotroski_turn_change":     {"annual": ["total_revenue","total_assets"], "quarterly": []},
    "piotroski_leverage_change": {"annual": ["lt_debt","st_debt","total_assets"], "quarterly": []},
    "piotroski_liquid_change":   {"annual": ["current_assets","current_liabilities"], "quarterly": []},
    "piotroski_eq_offer":        {"annual": ["number_of_shares"], "quarterly": []},

    "piotroski_score":           {"annual": ["pat","cfo","total_assets","current_assets","current_liabilities","lt_debt","st_debt","total_revenue","npm","number_of_shares"], "quarterly": []},

    # ALTMAN Z + COMPONENTS
    "altman_x1":                 {"annual": ["current_assets","current_liabilities","total_assets"], "quarterly": []},
    "altman_x2":                 {"annual": ["reservers_and_surpluses","total_assets"], "quarterly": []},
    "altman_x3":                 {"annual": ["ebit","total_assets"], "quarterly": []},
    "altman_x4":                 {"annual": ["ev","total_capital_liabilities"], "quarterly": []},
    "altman_x5":                 {"annual": ["total_revenue","total_assets"], "quarterly": []},

    "altman_z":                  {"annual": ["current_assets","current_liabilities","total_assets","reservers_and_surpluses","ebit","ev","total_capital_liabilities","total_revenue"], "quarterly": []},

    # BENEISH 6-VARIABLE
    "beneish_gmi":               {"annual": ["total_revenue","cogs"], "quarterly": []},
    "beneish_aqi":               {"annual": ["current_assets","total_assets","fixed_assets"], "quarterly": []},
    "beneish_sgi":               {"annual": ["total_revenue"], "quarterly": []},
    "beneish_sgai":              {"annual": ["total_revenue"], "quarterly": ["sgna_expenses"]},
    "beneish_lvgi":              {"annual": ["lt_debt","st_debt","total_assets"], "quarterly": []},
    "beneish_tata":              {"annual": ["pat","cfo","total_assets"], "quarterly": []},

    "beneish_m":                 {"annual": ["total_revenue","cogs","current_assets","total_assets","fixed_assets","lt_debt","st_debt","pat","cfo"], "quarterly": ["sgna_expenses"]}
}

# QUALITY_SKIPPED_FACTORS = [
#     # Beneish missing 2 variables
#     "beneish_dsri",      # needs receivables data (not available)
#     "beneish_depi",      # needs accumulated depreciation (not available)

#     # Asset quality (missing receivables / DA detail)
#     "asset_quality_frac",     # needs non-current receivables
#     "asset_quality_change",   # same reason

#     # Accrual variants requiring net operating assets decomposition detail
#     "accruals_noa_ratio",     # needs receivables & payables split
#     "accruals_abnormal",      # same reason

#     # Some detailed margin/expense factors needing R&D split, inventory turn, etc.
#     "rd_to_sales_growth",        
#     "inventory_adjusted_margin",
#     "fcf_volatility",             # needs long quarterly series
#     "roa_volatility",             # needs quarterly or long annual history

#     # Other Piotroski variants not standard 9
#     "piotroski_gm_change",        # redundant with margin_change
#     "piotroski_tax_shield",       # needs interest expense breakdown

#     # DuPont detail not in your fields
#     "dupont_leverage_effect",
#     "dupont_tax_burden",
#     "dupont_interest_burden",

#     # Factors requiring **non-core** disclosures unavailable in your fields
#     "abnormal_cfo",
#     "abnormal_production_costs",
#     "abnormal_discretionary_expenses"
# ]

SOLVENCY_FACTOR_FIELDS = {

    # Liquidity
    "CURRENT_RATIO": ["current_assets","current_liabilities"],
    "CASH_RATIO": ["cash","current_liabilities"],
    "CURRENT_ASSET_LIQ": ["cash","current_assets"],

    # Short-term debt structure
    "ST_DEBT_PCT": ["st_debt","lt_debt"],                     # st_debt / (st_debt + lt_debt)
    "ST_DEBT_TO_CAPITAL": ["st_debt","lt_debt","total_equity"],
    "ST_DEBT_TO_ASSETS": ["st_debt","total_assets"],
    "ST_DEBT_TO_EQUITY": ["st_debt","total_equity"],

    # Long-term debt structure
    "LT_DEBT_TO_CAPITAL": ["st_debt","lt_debt","total_equity"],
    "LT_DEBT_TO_ASSETS": ["lt_debt","total_assets"],
    "LT_DEBT_TO_EQUITY": ["lt_debt","total_equity"],

    # Total debt structure
    "DEBT_TO_CAPITAL": ["st_debt","lt_debt","total_equity"],
    "DEBT_TO_ASSETS": ["st_debt","lt_debt","total_assets"],
    "DEBT_TO_EQUITY": ["st_debt","lt_debt","total_equity"],

    # Leverage
    "FINANCIAL_LEVERAGE": ["total_assets","total_equity"],

    # Coverage
    "INTEREST_COVERAGE": ["ebit","interest"],
    "CASH_COVERAGE": ["cash","interest"],
    "DEBT_SERVICE_RATIO": ["ebit","interest","st_debt"],
    "ASSET_COVERAGE_RATIO": ["total_assets","intangible_assets","st_debt","lt_debt"],

    # CAPEX Coverage (cfo / -cfi)
    "CAPEX_COVERAGE_RATIO": ["cfo","cfi"],

    # Dividend Coverage (1 / payout_ratio)
    "DIVIDEND_COVERAGE_RATIO": ["dividend_payout_ratio"],

    # FCF coverage
    "FCF_LIABILITY_COVERAGE": ["cfo","cfi","total_capital_liabilities"],
    "LIABILITY_COVERAGE_RATIO": ["ebit","total_capital_liabilities"],
    "FCF_CURR_LIAB_COVERAGE": ["cfo","cfi","current_liabilities"],
    "CURRENT_LIAB_COVERAGE": ["ebit","current_liabilities"],

    # Fixed Charge Coverage
    "FIXED_CHARGE_COVERAGE": ["ebit","interest"],
}


PROFITABILITY_FACTOR_FIELDS = {

    # Return / Capital Efficiency
    "ROA":        {"annual": ["roa"], "quarterly": []},
    "ROIC":       {"annual": ["pat","total_equity","lt_debt"], "quarterly": []},
    "ROTC":       {"annual": ["ebit","total_equity","lt_debt"], "quarterly": []},
    "ROCE":       {"annual": ["roce"], "quarterly": []},
    "ROCEQ":      {"annual": ["pat","total_equity"], "quarterly": []},
    "ROE":        {"annual": ["roe"], "quarterly": []},
    "ROTE":       {"annual": ["pat","total_equity","intangible_assets"], "quarterly": []},

    # Cash Flow-Based
    "CFROA":      {"annual": ["cfo","total_assets"], "quarterly": []},
    "CFROE":      {"annual": ["cfo","total_equity"], "quarterly": []},
    "CFROIC":     {"annual": ["cfo","total_equity","lt_debt"], "quarterly": []},
    "CFPPE":      {"annual": ["cfo","fixed_assets"], "quarterly": []},

    # Margins
    "GROSS_MGN":  {"annual": ["total_revenue","cogs"], "quarterly": []},
    "OPER_MGN":   {"annual": ["opm"], "quarterly": []},
    "EBIT_MGN":   {"annual": ["ebit","total_revenue"], "quarterly": []},
    "EBITDA_MGN": {"annual": ["ebitda_margin"], "quarterly": []},
    "PTX_MGN":    {"annual": ["pbt","total_revenue"], "quarterly": []},
    "OCF_MGN":    {"annual": ["cfo","total_revenue"], "quarterly": []},
    "FCF_MGN":    {"annual": ["cfo","cfi","total_revenue"], "quarterly": []},
    "NET_MGN":    {"annual": ["npm"], "quarterly": []},

    # DuPont
    "TAX_BURDEN": {"annual": ["pat","pbt"], "quarterly": []},
    "INT_BURDEN": {"annual": ["pbt","ebit"], "quarterly": []},

    # Overhead (SG&A is Quarterly )
    "SGA_SALES":  {"annual": ["total_revenue"], "quarterly": ["sgna_expenses"]},

    # Gross Profit Return Measures
    "GPROA":      {"annual": ["total_revenue","cogs","total_assets"], "quarterly": []},
    "GPROE":      {"annual": ["total_revenue","cogs","total_equity"], "quarterly": []},
    "GPROIC":     {"annual": ["total_revenue","cogs","total_equity","lt_debt"], "quarterly": []}
}



def make_marketcap_pipeline():
    pipe = Pipeline()
    price = EquityPricing.close.latest
    nos = AnnualFundamental.number_of_shares.latest
    market_cap = price * nos
    sector = EquitySector.sector.latest
    pipe.add(sector, 'sector')
    pipe.add(nos, 'nos')
    pipe.add(market_cap, 'market_cap')
    return pipe

def get_top100_by_marketcap(date, sectors):
    """
    Runs pipeline from start_date to end_date, returns a dict:
     { date: list_of_top100_assets_on_that_date }
    """
    pipe = make_marketcap_pipeline()
    result = run_pipeline(pipe, date, date)

    df = result.droplevel(0)                  
    df = df.dropna(subset=['market_cap'])    

    if sectors is not None:
        allowed = set(sectors)
        mask = df['sector'].apply(lambda s: s in allowed)
        df = df[mask]

    df_sorted = df.sort_values('market_cap', ascending=False)
    top = df_sorted.head(100).index.tolist()
    return top

def fetch_history_for_assets(assets, start_date, end_date, freq='1d'):
    """
    Minimal helper (assumes history() returns DataFrame).
    Trims returned DataFrames to inclusive [start_date, end_date], handling tz-aware indexes.
    """
    
    end_ts = pd.Timestamp(end_date)
    start_ts = pd.Timestamp(start_date)
    
    bar_count = max(1, (end_ts.normalize() - start_ts.normalize()).days + 1)
    # if bar_count is not None and bar_count > 50:
    #     end_ts = end_ts - pd.Timedelta(days=TRADING_DAYS_PER_MONTH)
    #     start_ts = start_ts - pd.Timedelta(days=TRADING_DAYS_PER_MONTH)
        
    dt_str = end_ts.strftime("%Y-%m-%d 23:59:00")

    df = history(assets, 'close', bar_count, '1d', dt=dt_str)
    
    start_bound = start_ts.tz_localize("Asia/Calcutta")
    end_bound   = end_ts.tz_localize("Asia/Calcutta")

    df = df[(df.index >= start_bound) & (df.index <= end_bound)]
    return df

def get_price_at_time(asset, date_ts, hhmm="10:00"):
    """
    Try to fetch intraday (1m) bars for asset on date_ts and return the close at or before hh:mm.
    If intraday not available or failure, returns daily close for date.
    date_ts: pd.Timestamp (date)
    hhmm: 'HH:MM' string
    """
    date_str = date_ts.strftime("%Y-%m-%d 10:00:00")

    try:
        hist_at_time = history(asset, 'close', 1, '1m', date_str) 
    except Exception:
        hist_at_time = None
    return hist_at_time

# --------------------------------------------------------------------------------------------------------------------------------


def compute_momentum_factors_timeseries(price_df: pd.DataFrame, market_close: pd.Series,
                              lb_days: int, X: int):
    """
    Robust version: accepts price_df in several common shapes and canonicalizes to
    MultiIndex columns (field, ticker) before computing factors for the last X days.
    """
    price_df_can = None
    try:
        if price_df.columns.nlevels == 2:
            # already has MultiIndex columns; ensure first level contains 'close','high','low'
            if 'close' in price_df.columns.get_level_values(0):
                price_df_can = price_df.copy()
            elif 'close' in price_df.columns.get_level_values(1):
                # maybe (asset, field) -> swap to (field, asset)
                price_df_can = price_df.swaplevel(axis=1).sort_index(axis=1)
            else:
                raise ValueError("price_df MultiIndex columns do not contain 'close'/'high'/'low'")
        elif price_df.index.nlevels == 2 and set(['close', 'high', 'low']).issubset(set(price_df.columns)):
            # index is (asset, date) and columns are fields -> unstack asset level into columns
            # assume level 0 of index is the asset level (e.g. Equity(...))
            price_df_can = price_df.unstack(level=0)  # results in columns like ('close', asset)
            # After unstack, columns are (field, asset). Ensure ordering is (field, asset)
            if 'close' not in price_df_can.columns.get_level_values(0):
                # if not, swap the levels to make them (field, asset)
                price_df_can = price_df_can.swaplevel(axis=1).sort_index(axis=1)
        else:
            raise ValueError("price_df must have MultiIndex columns with close/high/low or index MultiIndex (asset, date) with close/high/low as columns")
    except Exception as e:
        # re-raise with more context
        raise ValueError(f"Failed to canonicalize price_df columns: {e}. Got price_df.columns = {price_df.columns}") from e

    price_df = price_df_can  # canonical shape from here on
    
    # If canonicalization failed, provide diagnostic
    if price_df_can is None:
        raise ValueError(
            "price_df must have MultiIndex columns containing 'close','high','low' "
            "or be index-MultiIndex (date, asset) with those fields. "
            f"Got price_df.columns = {price_df.columns}"
        )

    # From here price_df_can should have columns (field, ticker)
    price_df = price_df_can
    if 'close' not in price_df.columns.get_level_values(0) or \
       'high' not in price_df.columns.get_level_values(0) or \
       'low' not in price_df.columns.get_level_values(0):
        raise ValueError(f"After canonicalization columns do not contain close/high/low. Columns: {price_df.columns}")

    close_w = price_df['close']
    high_w  = price_df['high']
    low_w   = price_df['low']

    # normalize market_close
    if isinstance(market_close, pd.DataFrame):
        market_close = market_close.iloc[:, 0]
    market_close = market_close.astype(float).sort_index()

    # alignment & length checks
    common_idx = close_w.index.intersection(high_w.index).intersection(low_w.index).intersection(market_close.index)
    common_idx = common_idx.sort_values()
    needed = lb_days + X - 1
    if len(common_idx) < needed:
        raise ValueError(f"Need at least {needed} days (lb_days + X - 1); got {len(common_idx)}. "
                         f"Index sample: start={common_idx[0] if len(common_idx)>0 else None}, end={common_idx[-1] if len(common_idx)>0 else None}")

    last_dates = common_idx[-X:]
    pos_index = list(common_idx)
    idx_map = {d: i for i, d in enumerate(pos_index)}

    tickers = close_w.columns
    factors = ["stochastic", "rsi", "ret_mom", "res_ret_mom", "velocity", "accel"]
    factor_ts = {t: pd.DataFrame(index=last_dates, columns=factors, dtype=float) for t in tickers}

    def compute_for_window(s_close, s_high, s_low, mkt):
        # factors as before
        last_close = s_close.iloc[-1]
        lo, hi = s_low.min(), s_high.max()
        stochastic = np.nan if hi == lo else (last_close - lo) / (hi - lo)
        delta = np.log(s_close).diff().dropna()
        gain, loss = delta.clip(lower=0), -delta.clip(upper=0)
        avg_gain, avg_loss = (gain.mean() if not gain.empty else 0.0), (loss.mean() if not loss.empty else 0.0)
        if avg_loss == 0 and avg_gain == 0:
            rsi = 50.0
        elif avg_loss == 0:
            rsi = 100.0
        else:
            rsi = 100 - 100/(1 + (avg_gain/avg_loss))
        rsi_scaled = rsi/100.0
        ret_mom = np.log(last_close / s_close.iloc[0]) if s_close.iloc[0] > 0 else np.nan
        r_stock = np.log(s_close).diff().dropna()
        r_mkt = np.log(mkt).diff().dropna()
        r_stock, r_mkt = r_stock.align(r_mkt, join='inner')
        if len(r_stock) < 3:
            res_ret_mom = np.nan
        else:
            beta, _ = np.polyfit(r_mkt.values, r_stock.values, 1)
            res_ret_mom = (r_stock - beta * r_mkt).sum()
        logp = np.log(s_close).dropna()
        velocity = np.nan if len(logp) < 2 else np.polyfit(np.arange(len(logp)), logp, 1)[0]
        accel = np.nan
        if len(logp) >= 3:
            d1 = np.gradient(logp.values)
            d2 = np.gradient(d1)
            accel = d2[-1]
        return [stochastic, rsi_scaled, ret_mom, res_ret_mom, velocity, accel]

    for d in last_dates:
        end_pos = idx_map[d]
        start_pos = end_pos - (lb_days - 1)
        window_idx = pos_index[start_pos:end_pos+1]
        close_win = close_w.loc[window_idx]
        high_win = high_w.loc[window_idx]
        low_win = low_w.loc[window_idx]
        mkt_win = market_close.loc[window_idx]
        for t in tickers:
            try:
                vals = compute_for_window(
                    close_win[t].astype(float),
                    high_win[t].astype(float),
                    low_win[t].astype(float),
                    mkt_win
                )
            except Exception:
                vals = [np.nan]*6
            factor_ts[t].loc[d] = vals

    return factor_ts, list(last_dates)

def normalize_and_score_momentum_timeseries_by_slope_z(factor_ts: dict, last_dates: list, selected_factors: list,
                                              slope_pass: float = 0.0, slope_r2_min: float = 0.2,
                                              slope_weight: float = 0.25, slope_clip: float = 3.0,
                                              today_z_clip: float = 3.0, min_valid_frac: float = 0.8,
                                              min_factors_frac: float = 0.6):
    """
    Uses per-ticker across-time z-score for each factor to build daily_mean_series,
    applies slope+R2 filter, computes today_score by per-factor cross-sectional z on last date,
    then blends slope into final score.
    Returns: final_score (pd.Series ticker->score), diagnostics dict
    """
    X = len(last_dates)
    assert X >= 2

    daily_mean = {}
    slopes, r2s = {}, {}

    # Per-ticker z across time and build daily_mean_series
    for t, df in factor_ts.items():
        if df.shape[0] != X:
            continue
        per_factor_z = pd.DataFrame(index=last_dates, columns=selected_factors, dtype=float)
        valid = True
        for f in selected_factors:
            if f not in df.columns:
                per_factor_z[f] = np.nan
                continue
            s = df[f].astype(float)
            n_valid = s.dropna().shape[0]
            if n_valid < max(1, int(np.ceil(min_valid_frac * X))):
                valid = False
                break
            mu, sigma = s.mean(), s.std(ddof=0)
            if sigma == 0 or np.isnan(sigma):
                per_factor_z[f] = 0.0
            else:
                per_factor_z[f] = (s - mu) / sigma
        if not valid:
            continue

        mean_series = per_factor_z.mean(axis=1, skipna=True)
        if mean_series.isna().all():
            continue

        # slope & r2 
        y = mean_series.values
        if np.isnan(y).all():
            continue
        x = np.arange(len(y))
        if len(y) < 2:
            continue
        slope = np.polyfit(x, y, 1)[0]
        if np.std(y) == 0:
            r2 = 0.0
        else:
            corr = np.corrcoef(x, y)[0, 1]
            r2 = float(corr**2) if not np.isnan(corr) else 0.0

        if (slope >= slope_pass) and (r2 >= slope_r2_min):
            daily_mean[t] = mean_series
            slopes[t], r2s[t] = slope, r2

    if not daily_mean:
        return pd.Series(dtype=float), {"passed": []}

    # Today score: per-factor cross-sectional z on last date
    last_date = last_dates[-1]
    latest_vals = {}
    for t in daily_mean.keys():
        latest_vals[t] = {f: factor_ts[t].loc[last_date, f] for f in selected_factors}

    # Per-factor z across passers
    today_scores_dict = {}
    for f in selected_factors:
        col = pd.Series({t: latest_vals[t][f] for t in daily_mean.keys()})
        mu, sigma = col.mean(), col.std(ddof=0)
        if sigma == 0 or np.isnan(sigma):
            z = pd.Series(0.0, index=col.index)
        else:
            z = (col - mu) / sigma
        z = z.clip(-today_z_clip, today_z_clip)
        mapped = (z + today_z_clip) / (2 * today_z_clip)  # map [-clip,clip] -> [0,1]
        for t in mapped.index:
            today_scores_dict.setdefault(t, []).append(mapped[t])

    # Average mapped per-factor today z's into today_score (require min_factors_frac)
    today_score = pd.Series({t: (np.nanmean(v) if (len(v) >= min_factors_frac * len(selected_factors)) else np.nan)
                             for t, v in today_scores_dict.items()})
    today_score = today_score.dropna()
    if today_score.empty:
        return pd.Series(dtype=float), {"passed": []}

    # Slope normalization across passers (z-score, clip, map to [0,1])
    slopes_s = pd.Series(slopes).loc[today_score.index]
    mu_s, sigma_s = slopes_s.mean(), slopes_s.std(ddof=0)
    if sigma_s == 0 or np.isnan(sigma_s):
        z_s = pd.Series(0.0, index=slopes_s.index)
    else:
        z_s = (slopes_s - mu_s) / sigma_s
    z_s = z_s.clip(-slope_clip, slope_clip)
    norm_slope = (z_s + slope_clip) / (2 * slope_clip)

    # Final blend using the function argument slope_weight
    w = slope_weight

    # Align indices and compute final score
    common_idx = today_score.index.intersection(norm_slope.index)
    final_score = (1 - w) * today_score.loc[common_idx] + w * norm_slope.loc[common_idx]
    final_score = final_score.sort_values(ascending=False)
    
    # wrap into DataFrame to match value function structure
    final_scores = pd.DataFrame(index=final_score.index)
    final_scores['composite_score'] = final_score
    
    diag = {
        "passed": list(final_scores.index),
        "today_score": today_score,
        "slopes": slopes_s,
        "norm_slope": norm_slope,
        "r2": pd.Series(r2s)
    }
    
    return final_scores, diag

# --------------------------------------------------------------------------------------------------------------------------------

def fundamentals_dict_to_df(fund_dict, keep_latest=True):
    """
    Convert dict-of-DataFrames output from fundamentals() into a single DataFrame.
    """
    records = []
    for asset, df in fund_dict.items():
        if df.empty:
            continue
        if keep_latest:
            row = df.iloc[-1]  # latest row
            row = row.to_dict()
            row['asset'] = asset
            records.append(row)
        else:
            for idx, row in df.iterrows():
                row = row.to_dict()
                row['asset'] = asset
                row['year'] = idx.year
                records.append(row)
    
    if not records:
        return pd.DataFrame()  # empty

    result = pd.DataFrame(records)
    if 'year' in result.columns:
        result['year'] = pd.to_numeric(result['year'], errors='coerce')
        result = result.set_index(['asset', 'year']).sort_index()
    else:
        result = result.set_index('asset')
   
    return result


def normalize_and_score_value(assets, selected_factors, dt, hhmm="10:00"):
    """
    Fetch minimal fundamentals (annual + ratios) and market prices (via get_price_at_time)
    for the selected value factors, compute z-scored factors, and return composite scores.
    
    Parameters
    ----------
    assets : list[str]
    selected_factors : list[str]
    dt : datetime-like
    hhmm : str, optional
        time string, e.g. "10:00" for intraday price snapshot
    """
    # validate factors
    for f in selected_factors:
        if f not in VALUE_FACTOR_FIELDS:
            raise ValueError(f"Unknown factor: {f}")
    
    # --- collect required fields (excluding price) ---
    fields_needed = set()
    for f in selected_factors:
        fields_needed.update(VALUE_FACTOR_FIELDS[f])
    if "price" in fields_needed:
        fields_needed.remove("price")  # exclude from fundamentals fetch
    fields_needed.add("number_of_shares")
    fields_needed = list(fields_needed)
    
    # --- fetch annual + ratio fundamentals ---
    df_dict = fundamentals(assets, fields_needed, 1, 'A', dt)
    df = fundamentals_dict_to_df(df_dict)
    
    df['price'] = pd.NA

    # Loop over assets and fetch price individually
    for asset in df.index:
        price_val = get_price_at_time(asset, pd.to_datetime(dt), hhmm=hhmm)
        if price_val is not None:
            price_val = price_val.item()
        df.at[asset, 'price'] = price_val

    
    # --- prepare numerics and derived values ---
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    if df['price'].isna().any():
        raise KeyError(f"Missing price for {df[df['price'].isna()].index.tolist()}")
    if 'number_of_shares' not in df.columns:
        raise KeyError("Missing number_of_shares in fundamentals.")
    
   # --- Market Cap ---
    if 'price' in df.columns and 'number_of_shares' in df.columns:
        df['market_cap'] = df['price'] * df['number_of_shares']
    
    # --- Long-term and Short-term Debt ---
    if 'lt_debt' in df.columns:
        df['lt_debt'] = df['lt_debt'].fillna(0)
    else:
        df['lt_debt'] = 0
    
    if 'st_debt' in df.columns:
        df['st_debt'] = df['st_debt'].fillna(0)
    else:
        df['st_debt'] = 0
    
    df['total_debt'] = df['lt_debt'] + df['st_debt']
    
    # --- Cash ---
    if 'cash' in df.columns:
        df['cash'] = df['cash'].fillna(0)
    else:
        df['cash'] = 0
    
    # --- Enterprise Value (EV) ---
    if 'market_cap' in df.columns:
        df['EV'] = df['market_cap'] + df['total_debt'] - df['cash']
    else:
        df['EV'] = np.nan
    
    # --- Capex ---
    if 'capex' not in df.columns:
        if 'cfi' in df.columns:
            df['capex'] = -df['cfi']
        else:
            df['capex'] = np.nan
    
    # --- Earnings Growth ---
    if 'earnings_growth' not in df.columns:
        if 'pat_prev' in df.columns and 'pat' in df.columns:
            with np.errstate(divide='ignore', invalid='ignore'):
                df['earnings_growth'] = (df['pat'] - df['pat_prev']) / df['pat_prev']
        else:
            df['earnings_growth'] = np.nan

    # --- compute requested factors ---
    raw = pd.DataFrame(index=assets)
    if "EY" in selected_factors:
        raw['EY'] = df['pat'] / df['market_cap']
    if "DY" in selected_factors:
        if 'dividend_payout_ratio' in df.columns:
            ey_series = raw['EY'] if 'EY' in raw.columns else df['pat'] / df['market_cap']
            raw['DY'] = ey_series * df['dividend_payout_ratio']
        elif 'dividend_per_share' in df.columns:
            raw['DY'] = df['dividend_per_share'] / df['price']
    if "BP" in selected_factors:
        raw['BP'] = df['total_equity'] / df['market_cap']
    if "TBP" in selected_factors:
        raw['TBP'] = (df['total_equity'] - df.get('intangible_assets', 0)) / df['market_cap']
    if "OCFY" in selected_factors:
        raw['OCFY'] = df['cfo'] / df['market_cap']
    if "FCFY" in selected_factors:
        raw['FCFY'] = (df['cfo'] - df['capex']) / df['market_cap']
    if "SP" in selected_factors:
        raw['SP'] = df['total_revenue'] / df['market_cap']
    if "EBITDAEV" in selected_factors:
        raw['EBITDAEV'] = df['ebitda'] / df['EV']
    if "EBITEV" in selected_factors:
        raw['EBITEV'] = df['ebit'] / df['EV']
    if "FCFEV" in selected_factors:
        raw['FCFEV'] = (df['cfo'] - df['capex']) / df['EV']
    if "EBITDA_minus_CapEx_EV" in selected_factors:
        raw['EBITDA_minus_CapEx_EV'] = (df['ebitda'] - df['capex']) / df['EV']
    if "ICEV" in selected_factors:
        raw['ICEV'] = (df['total_equity'] + df['lt_debt']) / df['EV']
    if "REVEV" in selected_factors:
        raw['REVEV'] = df['total_revenue'] / df['EV']
    if "PEG" in selected_factors:
        ey_s = raw['EY'] if 'EY' in raw.columns else df['pat'] / df['market_cap']
        with np.errstate(divide='ignore', invalid='ignore'):
            pe = 1.0 / ey_s
    
        # Align eg to raw's index
        eg = df.get('earnings_growth', np.nan)
        eg = eg.reindex(raw.index)  # <-- ensure same shape
    
        raw['PEG'] = np.where(eg > 0, pe / eg, np.nan)
    if "PEGY" in selected_factors:
        ey_s = raw['EY'] if 'EY' in raw.columns else df['pat'] / df['market_cap']
        dy_s = raw['DY'] if 'DY' in raw.columns else ey_s * df.get('dividend_payout_ratio', np.nan)
        with np.errstate(divide='ignore', invalid='ignore'):
            pe = 1.0 / ey_s
    
        denom = df.get('earnings_growth', np.nan) + dy_s
        denom = denom.reindex(raw.index)  # <-- align index
    
        raw['PEGY'] = np.where(denom > 0, pe / denom, np.nan)
    if "CASH_MV" in selected_factors:
        raw['CASH_MV'] = df['cash'] / df['market_cap']

    # --- normalize (z-score) and composite ---
    z_df = pd.DataFrame(index=assets)
    for col in raw.columns:
        series = raw[col]
        mean, std = series.mean(skipna=True), series.std(ddof=0, skipna=True)
        z_df[col + "-z"] = (series - mean) / std if std not in [0, np.nan] else np.nan
    z_cols = z_df.columns
    z_df['n_factors_available'] = z_df[z_cols].notna().sum(axis=1)
    z_df['composite_score'] = z_df[z_cols].mean(axis=1, skipna=True)
    
    if not z_df['composite_score'].isna().all():
        z_df = z_df.sort_values('composite_score', ascending=False)
    else:
        z_df = None

    return z_df




# --------------------------------------------------------------------------------------------------------------------------------

def normalize_and_score_growth(assets, sectors, selected_factors, lb_years, dt, hhmm="10:00"):
    
    # -------------------------
    # Validate factors
    # -------------------------
    for f in selected_factors:
        if f not in GROWTH_FACTOR_FIELDS:
            raise ValueError(f"Unknown growth factor: {f}")

    # -------------------------
    # Decide fetch requirements
    # -------------------------
    annual_fields = set()
    quarterly_fields = set()
    annual_years_needed = lb_years
    # stable needs up to STABLE_YEARS
    for f in selected_factors:
        # add annual fields
        for fld in GROWTH_FACTOR_FIELDS[f]["annual"]:
            annual_fields.add(fld)

        # add quarterly fields
        for fld in GROWTH_FACTOR_FIELDS[f]["quarterly"]:
            quarterly_fields.add(fld)

        # if stable, increase annual_years_needed
        if f.startswith("STABLE_"):
            annual_years_needed = max(annual_years_needed, STABLE_YEARS)

    annual_fields = list(annual_fields)
    quarterly_fields = list(quarterly_fields)

    # always need number_of_shares
    if "number_of_shares" not in annual_fields:
        annual_fields.append("number_of_shares")

    # -------------------------
    # Fetch annual fundamentals
    # -------------------------
    # fetch for required years
    df_annual_raw = fundamentals(assets, annual_fields, annual_years_needed, 'A', dt)
    df_annual = fundamentals_dict_to_df(df_annual_raw, keep_latest=False)
    
    # -------------------------
    # Fetch quarterly and aggregate to annual if needed
    # ----------------------------------------------------------------------------------------------------------------
    # -------------------------
    if quarterly_fields:
        q_periods = 4
        df_quarter_raw = fundamentals(assets, quarterly_fields, q_periods, 'Q', dt)
        df_quarter = fundamentals_dict_to_df(df_quarter_raw, keep_latest=False)
    
        if not df_quarter.empty:
            # aggregate quarterly into annual
            for fld in quarterly_fields:
                agg = df_quarter.groupby(['asset', 'year'])[fld].sum()
    
                # Ensure df_annual is sorted once before assignment
                df_annual.sort_index(inplace=True)
    
                for (a, y), val in agg.items():
                    try:
                        df_annual.loc[(a, y), fld] = float(val)
                    except KeyError:
                        # Create a missing row safely
                        new_row = pd.Series({c: np.nan for c in df_annual.columns}, name=(a, y))
                        df_annual = pd.concat([df_annual, new_row.to_frame().T])
                        df_annual.loc[(a, y), fld] = float(val)
    
            # Sort again at the end (optional, to keep index clean)
            df_annual.sort_index(inplace=True)


    # -------------------------
    # Clean numeric
    # -------------------------
    for c in df_annual.columns:
        df_annual[c] = pd.to_numeric(df_annual[c], errors='coerce')

    # -------------------------
    # Simple helpers for growth
    # -------------------------
    def get_series(a, fld):
        """ return sorted by year Series for asset-fld """
        if fld not in df_annual.columns:
            return pd.Series(dtype=float)
        s = df_annual.loc[a][fld].dropna()
        if len(s)==0:
            return pd.Series(dtype=float)
        return s.sort_index()

    def log_reg_or_cagr(s, allow_zero_cagr_as_zero=False, prefer_index_years=True):
        """
        Growth via log-regression (if >=3 pts & mostly positive), else CAGR.
        - s: Series indexed by fiscal years (ints) or anything sortable.
        - allow_zero_cagr_as_zero: if True and both ends are 0, return 0 instead of NaN.
        - prefer_index_years: if True and index is numeric & strictly increasing, use year gaps for time;
                              otherwise use equal spacing (0..n-1).
        """
        s = pd.to_numeric(pd.Series(s).dropna(), errors="coerce").dropna().astype(float)
        if len(s) < 2:
            return np.nan
    
        # ----- Try log-regression when we have enough positive points
        pos_count = int(np.count_nonzero(s.values > 0))
        need_pos  = max(1, int(np.ceil(0.8 * len(s))))
        if len(s) >= 3 and pos_count >= need_pos:
            # x-axis
            idx_vals = np.asarray(s.index)
            use_year_axis = False
            if prefer_index_years and np.issubdtype(idx_vals.dtype, np.number):
                # strictly increasing?
                diffs = np.diff(idx_vals.astype(float))
                use_year_axis = np.all(diffs > 0)
    
            x = idx_vals.astype(float) if use_year_axis else np.arange(len(s), dtype=float)
    
            # y-axis (log), only if strictly positive
            y_vals = s.values
            if np.all(y_vals > 0):
                y = np.log(y_vals)
                x_mean = x.mean()
                y_mean = y.mean()
                denom = ((x - x_mean) ** 2).sum()
                if denom > 0:
                    slope = ((x - x_mean) * (y - y_mean)).sum() / denom
                    return float(np.exp(slope) - 1.0)
    
        # ----- CAGR fallback
        v0 = float(s.iloc[0])
        v1 = float(s.iloc[-1])
    
        # compute 'n' (time span)
        idx_vals = np.asarray(s.index)
        if prefer_index_years and np.issubdtype(idx_vals.dtype, np.number):
            n = float(idx_vals[-1] - idx_vals[0])
            if not np.isfinite(n) or n <= 0:
                n = float(len(s) - 1)
        else:
            n = float(len(s) - 1)
    
        if n <= 0:
            return np.nan
    
        if v0 <= 0 or v1 <= 0:
            if allow_zero_cagr_as_zero and v0 == 0.0 and v1 == 0.0:
                return 0.0
            return np.nan
    
        return float((v1 / v0) ** (1.0 / n) - 1.0)

    def compute_raw_growth(a, fld, yrs):
        s = get_series(a, fld)
        if len(s) < 2:
            return np.nan
        # take only last yrs years if available
        max_year = s.index.max()
        min_allowed = max_year - yrs + 1
        s2 = s.loc[s.index >= min_allowed]
        if len(s2) < 2:
            return np.nan
        return log_reg_or_cagr(s2)

    def compute_stability(a, fld, yrs):
        """stability = std dev of YoY % changes over last `yrs` window"""
        s = get_series(a, fld)
        if len(s) < 2:
            return np.nan
    
        # restrict to last yrs
        max_year = s.index.max()
        min_allowed = max_year - yrs + 1
        s2 = s.loc[s.index >= min_allowed]
        if len(s2) < 2:
            return np.nan
    
        # YoY percentage changes
        years = sorted(s2.index.values.tolist())
        changes = []
    
        for i in range(1, len(years)):
            prev = s2.loc[years[i-1]]
            cur  = s2.loc[years[i]]
    
            # force to float (avoids ambiguous truth errors)
            try:
                prev = float(prev)
                cur  = float(cur)
            except:
                continue
    
            if not np.isnan(prev) and prev != 0:
                changes.append((cur - prev) / abs(prev))
    
        return np.std(changes) if len(changes) >= 2 else np.nan

    
    def compute_stability_series(s, years=STABLE_YEARS):
        """
        Stability = std dev of YoY % changes over last `years`.
        `s` should be a Series indexed by fiscal years.
        """
        if s is None:
            return np.nan
    
        s = pd.to_numeric(pd.Series(s).dropna().sort_index(), errors="coerce")
        if len(s) < 2:
            return np.nan
    
        max_year = int(max(s.index))
        s2 = s.loc[s.index >= max_year - years]
    
        years_idx = list(s2.index)
        changes = []
    
        for i in range(1, len(years_idx)):
            prev = s2.loc[years_idx[i-1]]
            cur  = s2.loc[years_idx[i]]
    
            # force scalar
            try:
                prev = float(prev)
                cur  = float(cur)
            except:
                continue
    
            if not np.isnan(prev) and prev != 0:
                changes.append((cur - prev) / abs(prev))
    
        return np.std(changes) if len(changes) >= 2 else np.nan


    # -------------------------
    # R&D, BookVal, MarketCap
    # -------------------------
    # Book Value
    if "total_equity" in df_annual.columns:
        df_annual['book_value'] = df_annual['total_equity']
    else:
        if ("share_capital" in df_annual.columns) and ("reservers_and_surpluses" in df_annual.columns):
            df_annual['book_value'] = df_annual['share_capital'].fillna(0) + df_annual['reservers_and_surpluses'].fillna(0)
        else:
            df_annual['book_value'] = np.nan
    
    need_mv = any(f in selected_factors for f in ("RD_MV", "CFI_MV"))
    need_mshare = ("MKT_SHR_SECT_GR" in selected_factors)

    if need_mshare:

        # -------- CASE A: Market Share also needed --------
            pipe = make_marketcap_pipeline()

            # snapshot date start = dt
            snap_date = pd.to_datetime(dt)

            for i in range(lb_years):                 # lb_years
                # run pipeline at snap_date
                for x in range(7):
                    try:
                        result = run_pipeline(pipe, snap_date, snap_date)
                        dfp = result.droplevel(0).dropna(subset=['market_cap'])
                        break
                    except:
                        snap_date = snap_date - pd.Timedelta(days=1)

                # compute sector top-100 total and write asset mcaps + market share
                for sector_name in sectors:

                    # filter to this sector
                    df_sect = dfp[dfp['sector'] == sector_name]
                    if len(df_sect) == 0:
                        sector_total = np.nan
                    else:
                        df_sorted = df_sect.sort_values('market_cap', ascending=False)
                        top100 = df_sorted.head(100)
                        sector_total = float(top100['market_cap'].sum())

                    # write into df_annual for each asset in this sector
                    for a in df_sect.index.intersection(assets):   # ✅ only your assets
                        rowp = df_sect.loc[a]
                    
                        # safe market cap
                        try:
                            mc = float(rowp['market_cap'])
                        except:
                            mc = np.nan
                    
                        
                        # write into correct year
                        try:
                            y_latest = int(df_annual.loc[a].index.max())
                            y_target = y_latest - i
                            df_annual.loc[(a, y_target), 'market_cap'] = mc
                        except:
                            # print(f"⚠️ Skipping missing asset: {a}")
                            df_annual.loc[(a, y_target), 'market_cap'] = mc
                            pass
                
                        if pd.notna(mc) and pd.notna(sector_total) and sector_total != 0:
                            df_annual.loc[(a, y_target), 'market_share'] = mc / sector_total
                        else:
                            df_annual.loc[(a, snap_date.year-i), 'market_share'] = np.nan
                    
                        

                # move date back 1 year (NO relativedelta)
                try:
                    snap_date = snap_date.replace(year=snap_date.year - 1)
                except ValueError:
                    # handle Feb 29 case
                    snap_date = snap_date.replace(month=2, day=28, year=snap_date.year - 1)

        # -------- CASE B: Only MV ratios (NO market share) --------
    elif need_mv:
        df_annual['price'] = pd.NA

        for a in assets:
            if a not in df_annual.index.get_level_values(0):
                continue

            y = int(df_annual.loc[a].index.max())
            p = get_price_at_time(a, pd.to_datetime(dt), hhmm=hhmm)
            if p is not None:
                p = p.item()

            df_annual.loc[(a, y), 'price'] = p

        df_annual['price'] = pd.to_numeric(df_annual['price'], errors='coerce')
        df_annual['number_of_shares'] = pd.to_numeric(df_annual['number_of_shares'], errors='coerce')

        df_annual['market_cap'] = df_annual['price'] * df_annual['number_of_shares']


    # -------------------------
    # Compute factors for each asset
    # -------------------------
    all_results = {}

    for a in assets:
        row = {}
        if a not in df_annual.index.get_level_values(0):
            continue

        # ensure share counts exist
        shares_s = get_series(a, "number_of_shares")
        if len(shares_s)==0:
            # no data, skip
            continue

        # Common fetches
        pat_s = get_series(a,"pat")
        cfo_s = get_series(a,"cfo")
        cfi_s = get_series(a,"cfi")
        rev_s = get_series(a,"total_revenue")
        ebit_s= get_series(a,"ebit")
        ebd_s = get_series(a,"ebitda")
        payout_s= get_series(a,"dividend_payout_ratio")
        bv_s = get_series(a,"book_value")

        # compute raw + stable
        for f in selected_factors:

            if f == "SALES_GR":
                row[f] = compute_raw_growth(a,"total_revenue", lb_years)

            elif f == "EBIT_GR":
                row[f] = compute_raw_growth(a,"ebit", lb_years)

            elif f == "EBITDA_GR":
                row[f] = compute_raw_growth(a,"ebitda", lb_years)

            elif f == "NET_INC_GR":
                row[f] = compute_raw_growth(a,"pat", lb_years)

            elif f == "EPS_GR":
                row[f] = compute_raw_growth(a,"eps", lb_years)

            elif f == "OCF_GR":
                row[f] = compute_raw_growth(a,"cfo", lb_years)

            elif f == "FCF_GR":
                # fcf = cfo - capex, if capex missing use -cfi
                if len(cfo_s)==0 or len(cfi_s)==0:
                    row[f]=np.nan
                else:
                    # create fcf series
                    years = sorted(set(cfo_s.index).intersection(set(cfi_s.index)))
                    if not years:
                        row[f]=np.nan
                    else:
                        fcf = pd.Series({y: cfo_s.loc[y] - (-cfi_s.loc[y]) if 'capex' not in df_annual.columns else cfo_s.loc[y]-df_annual.at[(a,y),'capex'] for y in years})
                        fcf = fcf.sort_index()
                        if len(fcf)>=2:
                            # last lb_years
                            max_y = fcf.index.max()
                            fcf2 = fcf.loc[fcf.index>=max_y-lb_years+1]
                            row[f] = log_reg_or_cagr(fcf2)
                        else:
                            row[f]=np.nan

            elif f == "DPS_GR":
                # dps = payout_ratio * eps
                if len(payout_s) == 0 or len(pat_s) == 0 or len(shares_s) == 0:
                    row[f] = np.nan
                else:
                    payout_s = pd.to_numeric(payout_s, errors="coerce")
                    pat_s    = pd.to_numeric(pat_s, errors="coerce")
                    shares_s = pd.to_numeric(shares_s, errors="coerce")
            
                    years = sorted(set(payout_s.index).intersection(shares_s.index).intersection(pat_s.index))
                    if not years:
                        row[f] = np.nan
                    else:
                        dps_vals = {}
                        for y in years:
                            sh = shares_s.loc[y]
            
                            # force scalar -> avoids ambiguous truth value
                            try:
                                sh = float(sh)
                            except:
                                dps_vals[y] = np.nan
                                continue
            
                            if np.isnan(sh) or sh == 0:
                                dps_vals[y] = np.nan
                            else:
                                dps_vals[y] = payout_s.loc[y] * (pat_s.loc[y] / sh)
            
                        dps = pd.Series(dps_vals).dropna().sort_index()
            
                        if len(dps) >= 2:
                            max_y = dps.index.max()
                            # need lb_years data → take last (lb_years) points
                            dps2 = dps.loc[dps.index >= max_y - (lb_years - 1)]
                            row[f] = log_reg_or_cagr(dps2)
                        else:
                            row[f] = np.nan


            elif f.startswith("STABLE_"):
                base = f.replace("STABLE_", "")   # SALES_GR, EPS_GR, etc.
            
                raw = np.nan
            
                # ---------- RAW growth ----------
                if base == "SALES_GR":
                    raw = compute_raw_growth(a, "total_revenue", lb_years)
            
                elif base == "EBIT_GR":
                    raw = compute_raw_growth(a, "ebit", lb_years)
            
                elif base == "EBITDA_GR":
                    raw = compute_raw_growth(a, "ebitda", lb_years)
            
                elif base == "NET_INC_GR":
                    raw = compute_raw_growth(a, "pat", lb_years)
            
                elif base == "EPS_GR":
                    raw = compute_raw_growth(a, "eps", lb_years)
            
                elif base == "OCF_GR":
                    raw = compute_raw_growth(a, "cfo", lb_years)
            
                elif f == "FCF_GR":
                    if len(cfo_s) and len(cfi_s):
                        years = sorted(set(cfo_s.index).intersection(cfi_s.index))
                        if years:
                            fcf_vals = {}
                            for y in years:
                
                                # --- CFO safe ---
                                tmp = pd.to_numeric(cfo_s.loc[y], errors="coerce")
                                try: tmp = tmp.iloc[0]
                                except: pass
                                try: cfo_val = float(tmp)
                                except: cfo_val = np.nan
                
                                # --- CFI safe ---
                                tmp = pd.to_numeric(cfi_s.loc[y], errors="coerce")
                                try: tmp = tmp.iloc[0]
                                except: pass
                                try: cfi_val = float(tmp)
                                except: cfi_val = np.nan
                
                                # capex fallback
                                if 'capex' in df_annual.columns:
                                    cap = df_annual.at[(a,y),'capex']
                                    try: cap = float(cap)
                                    except: cap = 0.0
                                    fcf_vals[y] = cfo_val - cap
                                else:
                                    fcf_vals[y] = cfo_val - (-cfi_val)
                
                            fcf = pd.Series(fcf_vals).dropna().sort_index()
                            if len(fcf) >= 2:
                                max_y = fcf.index.max()
                                fcf2 = fcf.loc[fcf.index >= max_y - (lb_years - 1)]
                                row[f] = log_reg_or_cagr(fcf2)
                            else:
                                row[f] = np.nan
                    else:
                        row[f] = np.nan

            
                elif base == "DPS_GR":
                    # same safe DPS logic as above
                    payout_s2 = pd.to_numeric(payout_s, errors="coerce")
                    pat_s2    = pd.to_numeric(pat_s, errors="coerce")
                    shares_s2 = pd.to_numeric(shares_s, errors="coerce")
            
                    years = sorted(set(payout_s2.index).intersection(shares_s2.index).intersection(pat_s2.index))
                    if years:
                        dps_vals = {}
                        for y in years:
                            sh = shares_s2.loc[y]
                            try:
                                sh = float(sh)
                            except:
                                dps_vals[y] = np.nan
                                continue
            
                            if np.isnan(sh) or sh == 0:
                                dps_vals[y] = np.nan
                            else:
                                dps_vals[y] = payout_s2.loc[y] * (pat_s2.loc[y] / sh)
            
                        dps = pd.Series(dps_vals).dropna().sort_index()
            
                        if len(dps) >= 2:
                            max_y = dps.index.max()
                            dps2 = dps.loc[dps.index >= max_y - (lb_years - 1)]
                            raw = log_reg_or_cagr(dps2)
            
                # ---------- STABILITY ----------
                stability = np.nan
            
                if base == "SALES_GR":
                    stability = compute_stability(a, "total_revenue", STABLE_YEARS)
            
                elif base == "EBIT_GR":
                    stability = compute_stability(a, "ebit", STABLE_YEARS)
            
                elif base == "EBITDA_GR":
                    stability = compute_stability(a, "ebitda", STABLE_YEARS)
            
                elif base == "NET_INC_GR":
                    stability = compute_stability(a, "pat", STABLE_YEARS)
            
                elif base == "EPS_GR":
                    stability = compute_stability(a, "eps", STABLE_YEARS)
            
                elif base == "OCF_GR":
                    stability = compute_stability(a, "cfo", STABLE_YEARS)
            
                elif base == "FCF_GR":
                    if len(cfo_s) and len(cfi_s):
                        years = sorted(set(cfo_s.index).intersection(cfi_s.index))
                        if years:
                            fcf_vals = {}
                            for y in years:
                
                                # --- SAFE CFO extract ---
                                tmp = pd.to_numeric(cfo_s.loc[y], errors="coerce")
                                try: tmp = tmp.iloc[0]        # if Series
                                except: pass
                                try: cfo_val = float(tmp)     # final scalar
                                except: cfo_val = np.nan
                
                                # --- SAFE CFI extract ---
                                tmp = pd.to_numeric(cfi_s.loc[y], errors="coerce")
                                try: tmp = tmp.iloc[0]
                                except: pass
                                try: cfi_val = float(tmp)
                                except: cfi_val = np.nan
                
                                # --- Use capex if present, else fallback ---
                                if 'capex' in df_annual.columns:
                                    capex_val = df_annual.at[(a, y), 'capex']
                                    try:
                                        capex_val = float(capex_val)
                                    except:
                                        capex_val = 0.0
                                    fcf_vals[y] = cfo_val - capex_val
                                else:
                                    fcf_vals[y] = cfo_val - (-cfi_val)
                
                            # build series
                            fcf = pd.Series(fcf_vals).dropna().sort_index()
                
                            if len(fcf) >= 2:
                                stability = compute_stability_series(fcf, STABLE_YEARS)
            
                elif base == "DPS_GR":
                    payout_s2 = pd.to_numeric(payout_s, errors="coerce")
                    pat_s2    = pd.to_numeric(pat_s, errors="coerce")
                    shares_s2 = pd.to_numeric(shares_s, errors="coerce")
            
                    years = sorted(set(payout_s2.index).intersection(shares_s2.index).intersection(pat_s2.index))
                    if years:
                        dps_vals = {}
                        for y in years:
                            sh = shares_s2.loc[y]
                            try:
                                sh = float(sh)
                            except:
                                dps_vals[y] = np.nan
                                continue
                            if np.isnan(sh) or sh == 0:
                                dps_vals[y] = np.nan
                            else:
                                dps_vals[y] = payout_s2.loc[y] * (pat_s2.loc[y] / sh)
            
                        dps = pd.Series(dps_vals).dropna().sort_index()
                        if len(dps) >= 2:
                            stability = compute_stability_series(dps, STABLE_YEARS)
            
                # ---------- FINAL ----------
                if pd.notna(raw) and pd.notna(stability) and stability != 0:
                    row[f] = raw / stability
                else:
                    row[f] = np.nan
            

            elif f == "RD_SALES":
                # need last year R&D annual field
                rnd_s = get_series(a,"rnd_expenses")
                if len(rnd_s) and len(rev_s):
                    y = sorted(set(rnd_s.index).intersection(set(rev_s.index)))
                    if y:
                        last = y[-1]
                        try:
                            num = float(rnd_s.loc[last])
                        except Exception:
                            row[f] = np.nan
                        try:
                            den = float(rev_s.loc[last])
                        except Exception:
                            row[f] = np.nan

                        if pd.isna(num) or pd.isna(den) or den == 0:
                            row[f] = np.nan
                        else:
                            row[f] = num/den
                    else:
                        row[f]=np.nan
                else:
                    row[f] = np.nan

            elif f == "RD_BV":
                rnd_s = get_series(a,"rnd_expenses")
                if len(rnd_s) and len(bv_s):
                    y = sorted(set(rnd_s.index).intersection(set(bv_s.index)))
                    if y:
                        last = y[-1]
                        try:
                            num = float(rnd_s.loc[last])
                        except Exception:
                            row[f] = np.nan
                        try:
                            den = float(bv_s.loc[last])
                        except Exception:
                            row[f] = np.nan

                        if pd.isna(num) or pd.isna(den) or den == 0:
                            row[f] = np.nan
                        else:
                            row[f] = num/den
                    else:
                        row[f]=np.nan
                else:
                    row[f] = np.nan

            elif f == "RD_MV":
                rnd_s = get_series(a,"rnd_expenses")
                mcap_s = get_series(a,"market_cap")
                if len(cfi_s) and len(mcap_s):
                    y = sorted(set(rnd_s.index).intersection(set(mcap_s.index)))
                    if y:
                        last = y[-1]
                        try:
                            num = float(rnd_s.loc[last])
                        except Exception:
                            row[f] = np.nan
                        try:
                            den = float(mcap_s.loc[last])
                        except Exception:
                            row[f] = np.nan

                        if pd.isna(num) or pd.isna(den) or den == 0:
                            row[f] = np.nan
                        else:
                            row[f] = num/den
                    else:
                        row[f]=np.nan
                else:
                    row[f]=np.nan

            elif f == "CFI_SALES":
                if len(cfi_s) and len(rev_s):
                    y = sorted(set(cfi_s.index).intersection(set(rev_s.index)))
                    if y:
                        last = y[-1]
                        try:
                            num = float(cfi_s.loc[last])
                        except Exception as e:
                            row[f] = np.nan
                        try:
                            den = float(rev_s.loc[last])
                        except Exception as e:
                            row[f] = np.nan

                        if pd.isna(num) or pd.isna(den) or den == 0:
                            row[f] = np.nan
                        else:
                            row[f] = num/den
                    else:
                        row[f]=np.nan
                else:
                    row[f]=np.nan

            elif f == "CFI_BV":
                if len(cfi_s) and len(bv_s):
                    y = sorted(set(cfi_s.index).intersection(set(bv_s.index)))
                    if y:
                        last = y[-1]
                        try:
                            num = float(cfi_s.loc[last])
                        except Exception:
                            row[f] = np.nan
                        try:
                            den = float(bv_s.loc[last])
                        except Exception:
                            row[f] = np.nan

                        if pd.isna(num) or pd.isna(den) or den == 0:
                            row[f] = np.nan
                        else:
                            row[f] = num/den
                    else:
                        row[f]=np.nan
                else:
                    row[f]=np.nan

            elif f == "CFI_MV":
                mcap_s = get_series(a,"market_cap")
                if len(cfi_s) and len(mcap_s):
                    y = sorted(set(cfi_s.index).intersection(set(mcap_s.index)))
                    if y:
                        last = y[-1]
                        try:
                            num = float(cfi_s.loc[last])
                        except Exception:
                            row[f] = np.nan
                        try:
                            den = float(mcap_s.loc[last])
                        except Exception:
                            row[f] = np.nan

                        if pd.isna(num) or pd.isna(den) or den == 0:
                            row[f] = np.nan
                        else:
                            row[f] = num/den
                    else:
                        row[f]=np.nan
                else:
                    row[f]=np.nan

            elif f == "DIV_PAYOUT":
                if len(payout_s):
                    y = payout_s.dropna().index
                    if len(y):
                        row[f] = payout_s.loc[y.max()]
                    else:
                        row[f]=np.nan
                else:
                    # fallback dps/eps approach omitted for brevity
                    row[f]=np.nan

            elif f == "RET_RATIO":
                if len(payout_s):
                    y = payout_s.dropna().index
                    if len(y):
                        p = payout_s.loc[y.max()]
                        row[f] = 1.0 - p if p is not None else np.nan
                    else:
                        row[f]=np.nan
                else:
                    row[f]=np.nan

            elif f == "MKT_SHR_SECT_GR":
                row[f] = compute_raw_growth(a, "market_share", lb_years)


        all_results[a]=row
        
    # -------------------------
    # Convert to DataFrame
    # -------------------------
    res = pd.DataFrame.from_dict(all_results, orient='index')
    # z-score normalize
    for c in res.columns:
        mean = res[c].mean(skipna=True)
        std = res[c].std(skipna=True)
        if pd.notna(mean) and pd.notna(std) and std!=0:
            res[c+"-z"] = (res[c]-mean)/std
        else:
            res[c+"-z"] = np.nan

    # composite
    z_cols = [c+"-z" for c in selected_factors]
    res['composite_score'] = res[z_cols].mean(axis=1, skipna=True)

    # sort
    if not res['composite_score'].isna().all():
        res = res.sort_values('composite_score', ascending=False)
    else:
        res = None

    return res




# --------------------------------------------------------------------------------------------------------------------------------

def normalise_and_score_liquidity(assets, selected_factors, lb_days, dt, mins_per_day=390):
    """
    Compute Liquidity factor composite score for given assets.

    assets: list of tickers
    selected_factors: list of factor names ["ADT", "MDT", "ATVR", ...]
    lb_days: rolling window (21, 63, 252 etc)
    dt: reference date (end date)
    mins_per_day: number of minute bars per day (default 390 for equities)
    """

    # ===== 1) LOAD MINUTE DATA WITH BUFFER =====
    total_minutes = lb_days * mins_per_day + 50
    df_min = history(assets, ["open", "high", "low", "close", "volume"], total_minutes, "1m", dt)
    df_min.index.set_names(['asset', 'timestamp'], inplace=True)

    # ===== 2) BUILD MINUTE VWAP COLUMN =====
    # Minute VWAP proxy = (O + H + L + C) / 4 * Volume
    df_min['min_vwap_num'] = ((df_min['open'] + df_min['high'] + df_min['low'] + df_min['close']) / 4) * df_min['volume']

    # ===== 3) ADD DATE COLUMN AND GROUP =====
    df_min['date'] = df_min.index.get_level_values('timestamp').date
    g = df_min.groupby(['asset', 'date'])

    # ===== 4) DAILY AGGREGATES =====
    vol_daily = g['volume'].sum().unstack()
    open_daily = g['open'].first().unstack()
    close_daily = g['close'].last().unstack()
    high_daily = g['high'].max().unstack()
    low_daily = g['low'].min().unstack()

    # Proper daily VWAP from minute VWAP components
    num_daily = g['min_vwap_num'].sum().unstack()
    denom_daily = vol_daily.replace(0, np.nan)
    vwap_daily = num_daily / denom_daily
    vwap_daily = vwap_daily.fillna(close_daily)  # fallback when vol=0

    # Daily dollars traded
    dollars_daily = vol_daily * vwap_daily

    # ===== 5) CROP TO LAST lb_days ONLY =====
    unique_dates = sorted(df_min['date'].unique())
    last_dates = unique_dates[-lb_days:]
    vol_daily = vol_daily[last_dates]
    open_daily = open_daily[last_dates]
    close_daily = close_daily[last_dates]
    high_daily = high_daily[last_dates]
    low_daily = low_daily[last_dates]
    vwap_daily = vwap_daily[last_dates]
    dollars_daily = dollars_daily[last_dates]

    # ===== 6) FUNDAMENTALS =====
    fund_dict = fundamentals(assets, ["number_of_shares"], 1, 'A', dt)
    df_funda = fundamentals_dict_to_df(fund_dict, keep_latest=False)
    
    if not df_funda.empty and "number_of_shares" in df_funda.columns:
        shares = df_funda["number_of_shares"]
        if isinstance(shares.index, pd.MultiIndex) and "year" in shares.index.names:
            shares = shares.droplevel("year")
    else:
        shares = pd.Series(1e6, index=assets)  # fallback
    
    shares_daily = pd.DataFrame({a: shares.get(a, np.nan) for a in assets},
                                index=last_dates).ffill().T


    # ===== 7) DAILY TURNOVER + LIX =====
    turnover_daily = vol_daily / shares_daily
    eps = 1e-9
    lix_daily = np.log((vol_daily * close_daily) / ((high_daily - low_daily).abs() + eps))

    # ===== 8) ROLLING FACTORS =====
    for df in [dollars_daily, turnover_daily, vol_daily, shares_daily]:
        df.columns = pd.to_datetime(df.columns)
        df.sort_index(axis=1, inplace=True)
    
    adt = dollars_daily.rolling(lb_days, axis=1, min_periods=1).mean()
    mdt = dollars_daily.rolling(lb_days, axis=1, min_periods=1).median()
    atvr = turnover_daily.rolling(lb_days, axis=1, min_periods=1).mean()
    mtvr = turnover_daily.rolling(lb_days, axis=1, min_periods=1).median()
    shareturn = np.log(
        (vol_daily.rolling(lb_days, axis=1, min_periods=1).sum()) /
        (shares_daily.rolling(lb_days, axis=1, min_periods=1).mean())
    )

    # print(f"adt {adt} mdt {mdt} atvr {atvr} mtvr {mtvr} shareturn {shareturn} lix {lix_daily}")
    out = pd.DataFrame(index=assets)

    def add_factor(name, df):
        if name in selected_factors:
            last_col = df.columns[-1]  # most recent date
            out[name] = df[last_col]
    
    add_factor("ADT", adt)
    add_factor("MDT", mdt)
    add_factor("ATVR", atvr)
    add_factor("MTVR", mtvr)
    add_factor("SHARETURN", shareturn)
    add_factor("LIX", lix_daily)

    # ===== 9) NORMALISE & SCORE =====
    for col in out.columns:
        x = out[col]
        out[col] = (x - x.mean()) / (x.std(ddof=0) + 1e-9)

    out['composite_score'] = out.mean(axis=1)

    return out


# --------------------------------------------------------------------------------------------------------------------------------

def normalize_and_score_management(assets, selected_factors, lb_years, dt, hhmm="10:00"):

    # -------------------------
    # Validate factors
    # -------------------------
    for f in selected_factors:
        if f not in MANAGEMENT_FACTOR_FIELDS:
            raise ValueError(f"Unknown management factor: {f}")

    # -------------------------
    # Decide fetch requirements
    # -------------------------
    annual_fields = set()
    quarterly_fields = set()

    for f in selected_factors:
        for fld in MANAGEMENT_FACTOR_FIELDS[f]["annual"]:
            annual_fields.add(fld)
        for fld in MANAGEMENT_FACTOR_FIELDS[f]["quarterly"]:
            quarterly_fields.add(fld)

    annual_fields = list(annual_fields)
    quarterly_fields = list(quarterly_fields)

    # always require number_of_shares
    if "number_of_shares" not in annual_fields:
        annual_fields.append("number_of_shares")

    # -------------------------
    # Fetch annual fundamentals
    # -------------------------
    annual_years_needed = max(lb_years, 5)  # because DA_VAR needs 5-year window
    df_annual_raw = fundamentals(assets, annual_fields, annual_years_needed, 'A', dt)
    df_annual = fundamentals_dict_to_df(df_annual_raw, keep_latest=False)

    # -------------------------
    # Fetch quarterly if needed
    # -------------------------
    if quarterly_fields:
        qperiods = 4
        df_quarter_raw = fundamentals(assets, quarterly_fields, qperiods, 'Q', dt)
        df_quarter = fundamentals_dict_to_df(df_quarter_raw, keep_latest=False)

        if not df_quarter.empty:
            for fld in quarterly_fields:
                agg = df_quarter.groupby(['asset','year'])[fld].sum()
                df_annual.sort_index(inplace=True)
                for (a,y), val in agg.items():
                    try:
                        df_annual.loc[(a,y), fld] = float(val)
                    except KeyError:
                        # create missing row
                        new_row = pd.Series({c: np.nan for c in df_annual.columns}, name=(a,y))
                        df_annual = pd.concat([df_annual, new_row.to_frame().T])
                        df_annual.loc[(a,y), fld] = float(val)
            df_annual.sort_index(inplace=True)

    # -------------------------
    # Clean numeric
    # -------------------------
    for c in df_annual.columns:
        df_annual[c] = pd.to_numeric(df_annual[c], errors='coerce')

    # -------------------------
    # Fetch market_cap only if BUYBACK_RATIO or EQ_ISS_GR needs price
    # -------------------------
    need_price = any(f in selected_factors for f in ["BUYBACK_RATIO"])
    if need_price:

        # only 2 snapshots needed: dt (T), dt - 1 year (T-1)
        pipe = make_marketcap_pipeline()
        snap_date = pd.to_datetime(dt)

        # FIRST snapshot
        for _ in range(7):
            try:
                result = run_pipeline(pipe, snap_date, snap_date)
                dfp = result.droplevel(0).dropna(subset=['market_cap'])
                break
            except:
                snap_date = snap_date - pd.Timedelta(days=1)

        # write into most recent fiscal year
        latest_year = None

        for a in assets:
            if a in dfp.index:
                mc = float(dfp.at[a,'market_cap'])
                try:
                    y_latest = int(df_annual.loc[a].index.max())
                    df_annual.loc[(a,y_latest),'market_cap'] = mc
                except:
                    pass

        # SECOND snapshot (previous year)
        try:
            snap_date = snap_date.replace(year=snap_date.year - 1)
        except ValueError:
            snap_date = snap_date.replace(month=2, day=28, year=snap_date.year-1)

        for _ in range(7):
            try:
                result = run_pipeline(pipe, snap_date, snap_date)
                dfp = result.droplevel(0).dropna(subset=['market_cap'])
                break
            except:
                snap_date = snap_date - pd.Timedelta(days=1)

        for a in assets:
            if a in dfp.index:
                mc = float(dfp.at[a,'market_cap'])
                try:
                    # previous year = latest_year - 1
                    y_latest = int(df_annual.loc[a].index.max())
                    y_prev = y_latest - 1
                    df_annual.loc[(a,y_prev),'market_cap'] = mc
                except:
                    pass

        # fill price from market cap / shares
        if 'market_cap' in df_annual.columns and 'number_of_shares' in df_annual.columns:
            df_annual['price'] = df_annual['market_cap'] / df_annual['number_of_shares'].replace(0,np.nan)

    # -------------------------
    # Helper
    # -------------------------
    def get_series(a, fld):
        if fld not in df_annual.columns:
            return pd.Series(dtype=float)
        try:
            s = df_annual.loc[a][fld].dropna().sort_index()
            return s
        except:
            return pd.Series(dtype=float)

    def compute_mgmt_raw_growth(series, lb_years):
        s = pd.to_numeric(series.dropna().sort_index(), errors="coerce").dropna()
        if len(s) < 2:
            return np.nan
        
        # restrict to last lb_years
        max_year = s.index.max()
        s2 = s.loc[s.index >= max_year - (lb_years - 1)]
        if len(s2) < 2:
            return np.nan
        
        return log_reg_or_cagr(s2)

    def log_reg_or_cagr(s, allow_zero_cagr_as_zero=False, prefer_index_years=True):
        """
        Growth via log-regression (if >=3 pts & mostly positive), else CAGR.
        - s: Series indexed by fiscal years (ints) or anything sortable.
        - allow_zero_cagr_as_zero: if True and both ends are 0, return 0 instead of NaN.
        - prefer_index_years: if True and index is numeric & strictly increasing, use year gaps for time;
                              otherwise use equal spacing (0..n-1).
        """
        s = pd.to_numeric(pd.Series(s).dropna(), errors="coerce").dropna().astype(float)
        if len(s) < 2:
            return np.nan
    
        # ----- Try log-regression when we have enough positive points
        pos_count = int(np.count_nonzero(s.values > 0))
        need_pos  = max(1, int(np.ceil(0.8 * len(s))))
        if len(s) >= 3 and pos_count >= need_pos:
            # x-axis
            idx_vals = np.asarray(s.index)
            use_year_axis = False
            if prefer_index_years and np.issubdtype(idx_vals.dtype, np.number):
                # strictly increasing?
                diffs = np.diff(idx_vals.astype(float))
                use_year_axis = np.all(diffs > 0)
    
            x = idx_vals.astype(float) if use_year_axis else np.arange(len(s), dtype=float)
    
            # y-axis (log), only if strictly positive
            y_vals = s.values
            if np.all(y_vals > 0):
                y = np.log(y_vals)
                x_mean = x.mean()
                y_mean = y.mean()
                denom = ((x - x_mean) ** 2).sum()
                if denom > 0:
                    slope = ((x - x_mean) * (y - y_mean)).sum() / denom
                    return float(np.exp(slope) - 1.0)
    
        # ----- CAGR fallback
        v0 = float(s.iloc[0])
        v1 = float(s.iloc[-1])
    
        # compute 'n' (time span)
        idx_vals = np.asarray(s.index)
        if prefer_index_years and np.issubdtype(idx_vals.dtype, np.number):
            n = float(idx_vals[-1] - idx_vals[0])
            if not np.isfinite(n) or n <= 0:
                n = float(len(s) - 1)
        else:
            n = float(len(s) - 1)
    
        if n <= 0:
            return np.nan
    
        if v0 <= 0 or v1 <= 0:
            if allow_zero_cagr_as_zero and v0 == 0.0 and v1 == 0.0:
                return 0.0
            return np.nan
    
        return float((v1 / v0) ** (1.0 / n) - 1.0)


    # -------------------------
    # Compute factors per asset
    # -------------------------
    all_results = {}

    for a in assets:
        row = {}
        if a not in df_annual.index.get_level_values(0):
            continue

        # common series
        total_assets_s = get_series(a,"total_assets")
        cfi_s = get_series(a,"cfi")
        lt_s  = get_series(a,"lt_debt")
        st_s  = get_series(a,"st_debt")
        shares_s = get_series(a,"number_of_shares")
        eps_s = get_series(a,"eps")
        pat_s = get_series(a,"pat")
        dep_s = get_series(a,"depreciation")
        rev_s = get_series(a,"total_revenue")
        cogs_s= get_series(a,"cogs")
        rd_s  = get_series(a,"rnd_expenses")
        fa_s  = get_series(a,"fixed_assets")
        ia_s  = get_series(a,"intangible_assets")
        price_s = get_series(a,"price")
        mcap_s  = get_series(a,"market_cap")

        for f in selected_factors:

            if f == "ASSET_GR":
                row[f] = compute_mgmt_raw_growth(total_assets_s, lb_years)
            
            elif f == "CAPEX_GR":
                capex = -cfi_s
                row[f] = compute_mgmt_raw_growth(capex, lb_years)
            
            elif f == "DEBT_GR":
                debt_s = lt_s.add(st_s, fill_value=0).sort_index()
                row[f] = compute_mgmt_raw_growth(debt_s, lb_years)
            
            elif f == "EQ_ISS_GR":
                row[f] = compute_mgmt_raw_growth(shares_s, lb_years)
            
            elif f == "EPS_MGMT":
                eps_gr = compute_mgmt_raw_growth(eps_s, lb_years)
                pat_gr = compute_mgmt_raw_growth(pat_s, lb_years)
                if pd.notna(eps_gr) and pd.notna(pat_gr):
                    row[f] = eps_gr - pat_gr
                else:
                    row[f] = np.nan

            elif f == "BUYBACK_RATIO":
                if len(shares_s)>=2 and len(price_s)>=1 and len(mcap_s)>=2:
                    try:
                        sh_prev = shares_s.iloc[-2]
                        sh_cur  = shares_s.iloc[-1]
                        p       = price_s.iloc[-1]
                        mc_prev = mcap_s.iloc[-2]
                        mc_cur  = mcap_s.iloc[-1]
                        avg_mcap = (mc_prev + mc_cur)/2.0 if mc_prev and mc_cur else np.nan
                        cash_buyback = (sh_prev - sh_cur) * p
                        row[f] = cash_buyback/avg_mcap if avg_mcap else np.nan
                    except:
                        row[f]=np.nan
                else:
                    row[f]=np.nan

            elif f == "CAPEX_DEP":
                if len(cfi_s)>=1 and len(dep_s)>=1:
                    capex = -cfi_s.iloc[-1]
                    dep = dep_s.iloc[-1]
                    if dep and dep!=0:
                        row[f] = capex/dep
                    else:
                        row[f]=np.nan
                else:
                    row[f]=np.nan

            elif f == "GP_RD":
                if len(rev_s)>=1 and len(cogs_s)>=1 and len(rd_s)>=1:
                    gp = rev_s.iloc[-1] - cogs_s.iloc[-1]
                    rd = rd_s.iloc[-1]
                    if rd and rd!=0:
                        row[f] = gp/rd
                    else:
                        row[f]=np.nan
                else:
                    row[f]=np.nan

            elif f == "DA_RATIO":
                if len(dep_s)>=1 and len(fa_s)>=1 and len(ia_s)>=1:
                    den = fa_s.iloc[-1] + ia_s.iloc[-1]
                    dep = dep_s.iloc[-1]
                    if den and den!=0:
                        row[f] = dep/den
                    else:
                        row[f]=np.nan
                else:
                    row[f]=np.nan

            elif f == "DA_VAR":
                # explicitly last 5 yrs
                s2 = dep_s.tail(5)
                if len(s2)>=2 and len(fa_s)>=1 and len(ia_s)>=1:
                    ratio = dep_s / ((fa_s + ia_s).replace(0,np.nan))
                    # take last 5 valid points
                    r2 = ratio.dropna().tail(5)
                    if len(r2)>=2:
                        row[f] = r2.std()
                    else:
                        row[f]=np.nan
                else:
                    row[f]=np.nan

        all_results[a] = row

    # -------------------------
    # Convert to DataFrame
    # -------------------------
    res = pd.DataFrame.from_dict(all_results, orient='index')

    # z-score normalize
    for c in res.columns:
        mean = res[c].mean(skipna=True)
        std  = res[c].std(skipna=True)
        if pd.notna(mean) and pd.notna(std) and std!=0:
            res[c+"-z"] = (res[c]-mean)/std
        else:
            res[c+"-z"] = np.nan

    # -------------------------
    # Apply sign (direction)
    # -------------------------
    NEGATIVE_FACTORS = ["EQ_ISS_GR", "DEBT_GR", "DA_VAR"]
    
    for f in NEGATIVE_FACTORS:
        zcol = f + "-z"
        if f in selected_factors and zcol in res.columns:
            res[zcol] = -res[zcol]

    # composite
    z_cols = [c+"-z" for c in selected_factors]
    res['composite_score'] = res[z_cols].mean(axis=1, skipna=True)

    # sort
    if not res['composite_score'].isna().all():
        res = res.sort_values('composite_score', ascending=False)
    else:
        res = None

    return res


# --------------------------------------------------------------------------------------------------------------------------------


def normalize_and_score_volatility(assets, selected_factors, lb_days, dt, hhmm="10:00"):

    prices = history(assets,'close',2*lb_days+5,'1d',dt)
    rets = prices.pct_change()

    # print(f"prices {prices} rets {rets}")

    if "RES_RET_VOL" in selected_factors:
        idx_prices = history(MARKET_TICKER,'close',lb_days+5,'1d',dt)
        idx_ret = idx_prices.pct_change().dropna().tail(lb_days)
    else:
        idx_ret = None

    # print(f"prices {prices} rets {rets} idx_prices {idx_prices} idx_ret {idx_ret}")

    res = pd.DataFrame(index=assets)

    # -------------------------
    # Compute raw factor values
    # -------------------------
    for a in assets:

        if a not in rets or rets[a].dropna().empty:
            continue

        r = rets[a].tail(lb_days)
        
        if len(r) < 5:
            continue

        if "RET_VOL" in selected_factors:
            res.at[a, "RET_VOL"] = r.std()

        if "RES_RET_VOL" in selected_factors:
            if idx_ret is not None:
                common = r.index.intersection(idx_ret.index)
                if len(common) > 5:
                    ra = r.loc[common]
                    ri = idx_ret.loc[common]
                    var_i = np.var(ri)
                    beta = np.cov(ra, ri)[0,1] / var_i if var_i != 0 else 0
                    resid = ra - beta * ri
                    res.at[a, "RES_RET_VOL"] = resid.std()
                else:
                    res.at[a, "RES_RET_VOL"] = np.nan
            else:
                res.at[a, "RES_RET_VOL"] = np.nan

        if "KURTOSIS" in selected_factors:
            res.at[a, "KURTOSIS"] = kurtosis(r, fisher=False, bias=False)

        if "SKEWNESS" in selected_factors:
            res.at[a, "SKEWNESS"] = skew(r, bias=False)

        if "SEMIVARIANCE" in selected_factors:
            neg = r[r < 0]
            res.at[a, "SEMIVARIANCE"] = np.mean((neg - 0)**2) if len(neg) > 0 else 0.0

        if "TURBULENCE" in selected_factors:
            full_r = rets[a].tail(2*lb_days)
            
            if len(full_r) >= 2*lb_days:
                rv = full_r.rolling(lb_days).std().dropna()
                res.at[a, "TURBULENCE"] = rv.std() if len(rv) > 1 else np.nan
            else:
                res.at[a, "TURBULENCE"] = np.nan

    # -------------------------
    # Create z-score columns
    # -------------------------
    for f in selected_factors:
        if f in res.columns:
            zname = f + "-z"
            col = res[f]
            if col.std() == 0 or col.std() != col.std():
                # all equal or NaN → assign 0
                res[zname] = 0.0
            else:
                res[zname] = (col - col.mean()) / col.std()

    # -------------------------
    # Apply sign (invert bad-high factors)
    # -------------------------
    NEGATIVE_FACTORS = ["RET_VOL", "RES_RET_VOL", "SEMIVARIANCE", "TURBULENCE", "KURTOSIS"]
    # SKEWNESS is positive-good → not inverted

    for f in NEGATIVE_FACTORS:
        zname = f + "-z"
        if f in selected_factors and zname in res.columns:
            res[zname] = -res[zname]

    # -------------------------
    # Composite score = mean of selected z-columns
    # -------------------------
    z_cols = [f + "-z" for f in selected_factors if f + "-z" in res.columns]
    res["composite_score"] = res[z_cols].mean(axis=1)

    return res

# --------------------------------------------------------------------------------------------------------------------------------



def normalize_and_score_technical(assets, selected_factors, lb_days, dt, hhmm="10:00"):

    # -----------------------------------
    # Fetch history for all required data
    # -----------------------------------
    hist = history(assets,['open','high','low','close','volume'],205,'1d',dt)

    close_px = hist['close']
    high_px  = hist['high']
    low_px   = hist['low']
    volume   = hist['volume']

    # returns for ALPHA and OBV logic
    rets = close_px.pct_change()

    # -----------------------------------
    # Fetch shares outstanding (one value)
    # -----------------------------------
    # You must replace this function with however you fetch shares:
    # Example: shares_out = get_shares_outstanding(assets)
    nos = fundamentals(assets,'number_of_shares',1,'A',dt)
    shares_out = fundamentals_dict_to_df(nos)['number_of_shares']

    # -----------------------------------
    # Fetch index prices if ALPHA requested
    # -----------------------------------
    if any(f.startswith("ALPHA") for f in selected_factors):
        idx_px = history(MARKET_TICKER, 'close', lb_days + 5, '1d', dt)
        idx_ret = idx_px.pct_change().dropna()
    else:
        idx_ret = None

    res = pd.DataFrame(index=assets)

    # -----------------------------------
    # Factor: Moving Average Spread + Crosses
    # Fixed sets: (10,50), (30,100), (50,200)
    # -----------------------------------
    MA_SETS = [(10,50), (30,100), (50,200)]

    for a in assets:
        if a not in close_px:
            continue

        px = close_px[a].dropna()

        # skip if too short
        if len(px) < 200:
            continue

        for short_n, long_n in MA_SETS:
            fspread = f"MAVG_SPREAD-{short_n}-{long_n}"
            fgold   = f"GOLD_CROSS-{short_n}-{long_n}"
            fdeath  = f"DEATH_CROSS-{short_n}-{long_n}"

            if any(f in selected_factors for f in [fspread, fgold, fdeath]):

                ma_short = px.rolling(short_n).mean()
                ma_long  = px.rolling(long_n).mean()

                spread = (ma_short - ma_long) / ma_long

                if fspread in selected_factors:
                    res.at[a, fspread] = spread.iloc[-1]

                if fgold in selected_factors:
                    # yesterday < 0 and today > 0
                    if len(spread.dropna()) >= 2:
                        prev = spread.dropna().iloc[-2]
                        cur  = spread.dropna().iloc[-1]
                        res.at[a, fgold] = 1.0 if (prev < 0 and cur > 0) else 0.0

                if fdeath in selected_factors:
                    # yesterday > 0 and today < 0
                    if len(spread.dropna()) >= 2:
                        prev = spread.dropna().iloc[-2]
                        cur  = spread.dropna().iloc[-1]
                        res.at[a, fdeath] = 1.0 if (prev > 0 and cur < 0) else 0.0

    # -----------------------------------
    # Now loop for all remaining factors
    # -----------------------------------
    for a in assets:
        if a not in close_px or a not in volume:
            continue

        px   = close_px[a].dropna().tail(lb_days)
        high = high_px[a].dropna().tail(lb_days)
        low  = low_px[a].dropna().tail(lb_days)
        vol  = volume[a].dropna().tail(lb_days)
        r    = rets[a].dropna().tail(lb_days)

        if len(px) < lb_days or len(r) < 5:
            continue

        # ------------ ALPHA ------------
        # ALPHA = sum of (ra - beta * ri)
        if any(f.startswith("ALPHA") for f in selected_factors):
            if idx_ret is not None:
                common = r.index.intersection(idx_ret.index)
                ra = r.loc[common]
                ri = idx_ret.loc[common]

                if len(ri) > 5:
                    var_i = np.var(ri)
                    beta = np.cov(ra, ri)[0,1] / var_i if var_i != 0 else 0
                    resid = ra - beta * ri
                    alpha_val = resid.sum()
                else:
                    alpha_val = np.nan

                for f in selected_factors:
                    if f.startswith("ALPHA"):
                        res.at[a, f] = alpha_val

        # ------------ ATR ------------
        # ATR = average( TR_i / prev_close )
        if "ATR" in selected_factors:
            tr_list = []
            for i in range(1, len(px)):
                c0 = px.iloc[i-1]
                h1 = high.iloc[i]
                l1 = low.iloc[i]
                c1 = px.iloc[i]

                tr = max(
                    h1 - l1,
                    abs(h1 - c0),
                    abs(l1 - c0)
                )
                tr_list.append(tr / c0 if c0 != 0 else np.nan)

            res.at[a, "ATR"] = np.nanmean(tr_list) if len(tr_list) else np.nan

        # ------------ ULCER ------------
        # ULCER = sqrt(mean(drawdown^2))
        if "ULCER" in selected_factors:
            cum = (px / px.iloc[0]) - 1
            running_max = np.maximum.accumulate(cum)
            dd = (running_max - cum)
            res.at[a, "ULCER"] = np.sqrt(np.mean(dd**2)) if len(dd) else np.nan

        # ------------ UPI ------------
        # UPI = total_return / ULCER
        if "UPI" in selected_factors:
            if a in res and "ULCER" in res.columns and not np.isnan(res.at[a,"ULCER"]):
                total_ret = (px.iloc[-1] / px.iloc[0]) - 1
                ulcer = res.at[a, "ULCER"]
                res.at[a, "UPI"] = total_ret / ulcer if ulcer != 0 else np.nan
            else:
                res.at[a, "UPI"] = np.nan

        # ------------ DRAWDOWN ------------
        if "DRAWDOWN" in selected_factors:
            cum = (px / px.iloc[0]) - 1
            running_max = np.maximum.accumulate(cum)
            dd = (running_max - cum)
            res.at[a, "DRAWDOWN"] = dd.max() if len(dd) else np.nan

        # ------------ MFV ------------
        if any(f in selected_factors for f in ["ADL","ADLR"]):
            mfv_list = []
            if a not in shares_out.index:
                continue
            sh = shares_out[a]
            for i in range(len(px)):
                h1 = high.iloc[i]
                l1 = low.iloc[i]
                c1 = px.iloc[i]
                v1 = vol.iloc[i]

                if h1 == l1:
                    mf = 0
                else:
                    mult = ((c1 - l1) - (h1 - c1)) / (h1 - l1)
                    mf = mult * (v1 / sh) if sh and sh != 0 else np.nan
                mfv_list.append(mf)

            # if "MFV" in selected_factors:
            #     res.at[a, "MFV"] = mfv_list[-1] if mfv_list else np.nan

            # ADL = cumulative MFV
            if "ADL" in selected_factors:
                adl_val = np.nansum(mfv_list)
                res.at[a, "ADL"] = adl_val

            # ADLR = slope of ADL trending
            if "ADLR" in selected_factors:
                if len(mfv_list) > 5:
                    adl_series = np.cumsum([v for v in mfv_list if v==v])
                    x = np.arange(len(adl_series))
                    slope,_,_,_,_ = linregress(x, adl_series)
                    res.at[a, "ADLR"] = slope
                else:
                    res.at[a, "ADLR"] = np.nan

        # ------------ OBV / OBVR ------------
        if any(f in selected_factors for f in ["OBV","OBVR"]):
            obv_series = []
            obv = 0
            prev_px = None
            for i in range(len(px)):
                c1 = px.iloc[i]
                v1 = vol.iloc[i]
                if prev_px is None:
                    obv += 0
                else:
                    if c1 > prev_px:
                        obv += v1
                    elif c1 < prev_px:
                        obv -= v1
                obv_series.append(obv)
                prev_px = c1

            if "OBV" in selected_factors:
                res.at[a, "OBV"] = obv_series[-1] if obv_series else np.nan

            if "OBVR" in selected_factors:
                if len(obv_series) > 5:
                    x = np.arange(len(obv_series))
                    slope,_,_,_,_ = linregress(x, obv_series)
                    res.at[a, "OBVR"] = slope
                else:
                    res.at[a, "OBVR"] = np.nan

    # -----------------------------------
    # Z-scores
    # -----------------------------------
    for f in selected_factors:
        if f in res.columns:
            z = f + "-z"
            col = res[f]
            if col.std() == 0 or col.std() != col.std():
                res[z] = 0.0
            else:
                res[z] = (col - col.mean()) / col.std()

    # -----------------------------------
    # Sign handling
    # -----------------------------------
    NEGATIVE_FACTORS = ["ATR", "ULCER", "DRAWDOWN"]
    # (higher ATR = more volatility = bad)
    # (higher ULCER = deeper drawdowns = bad)
    # (higher DRAWDOWN = worse)

    for f in NEGATIVE_FACTORS:
        z = f + "-z"
        if f in selected_factors and z in res.columns:
            res[z] = -res[z]

    # -----------------------------------
    # Composite score
    # -----------------------------------
    z_cols = [f + "-z" for f in selected_factors if f + "-z" in res.columns]
    res["composite_score"] = res[z_cols].mean(axis=1)

    return res

# --------------------------------------------------------------------------------------------------------------------------------


def normalize_and_score_market_sensitivity(assets, selected_factors, lb_days, dt, hhmm="10:00"):

    # 1) Fetch price history for all assets
    prices = history(assets, 'close', lb_days+5, '1d', dt)
    rets = prices.pct_change()

    # 2) Fetch index prices only if any BETA-family factor selected
    if any(f.startswith(("BETA","UPBETA","DOWNBETA")) for f in selected_factors):
        idx_px = history(MARKET_TICKER, 'close', lb_days+5, '1d', dt)
        idx_ret = idx_px.pct_change().dropna()
    else:
        idx_ret = None

    res = pd.DataFrame(index=assets)

    # ---------------------------------------
    # Compute raw values
    # ---------------------------------------
    for a in assets:
        if a not in rets:
            continue

        r = rets[a].dropna()
        if len(r) < 5:
            continue

        # ---------- Normal BETA regression ----------
        if any(f.startswith("BETA") and not f.startswith(("UPBETA","DOWNBETA")) for f in selected_factors):
            if idx_ret is not None:
                common = r.index.intersection(idx_ret.index)
                ra = r.loc[common]
                ri = idx_ret.loc[common]

                if len(ri) > 5:
                    # linear regression: ra = alpha + beta * ri
                    slope, intercept, r_value, _, _ = linregress(ri, ra)
                    beta_val  = slope
                    beta_r2   = r_value**2
                    beta_intc = intercept
                else:
                    beta_val, beta_r2, beta_intc = np.nan, np.nan, np.nan

                if "BETA" in selected_factors:
                    res.at[a, "BETA"] = beta_val
                if "BETA_R2" in selected_factors:
                    res.at[a, "BETA_R2"] = beta_r2
                if "BETA_INTCPT" in selected_factors:
                    res.at[a, "BETA_INTCPT"] = beta_intc

        # ---------- UPBETA (only when index up) ----------
        if any(f.startswith("UPBETA") for f in selected_factors):
            if idx_ret is not None:
                common = r.index.intersection(idx_ret.index)
                ra = r.loc[common]
                ri = idx_ret.loc[common]

                mask = (ri > 0)
                ra_up = ra[mask]
                ri_up = ri[mask]

                if len(ri_up) > 5:
                    slope, intercept, r_value, _, _ = linregress(ri_up, ra_up)
                    upb, upb_r2, upb_intc = slope, r_value**2, intercept
                else:
                    upb, upb_r2, upb_intc = np.nan, np.nan, np.nan

                if "UPBETA" in selected_factors:
                    res.at[a, "UPBETA"] = upb
                if "UPBETA_R2" in selected_factors:
                    res.at[a, "UPBETA_R2"] = upb_r2
                if "UPBETA_INTCPT" in selected_factors:
                    res.at[a, "UPBETA_INTCPT"] = upb_intc

        # ---------- DOWNBETA (only when index down) ----------
        if any(f.startswith("DOWNBETA") for f in selected_factors):
            if idx_ret is not None:
                common = r.index.intersection(idx_ret.index)
                ra = r.loc[common]
                ri = idx_ret.loc[common]

                mask = (ri < 0)
                ra_dn = ra[mask]
                ri_dn = ri[mask]

                if len(ri_dn) > 5:
                    slope, intercept, r_value, _, _ = linregress(ri_dn, ra_dn)
                    dnb, dnb_r2, dnb_intc = slope, r_value**2, intercept
                else:
                    dnb, dnb_r2, dnb_intc = np.nan, np.nan, np.nan

                if "DOWNBETA" in selected_factors:
                    res.at[a, "DOWNBETA"] = dnb
                if "DOWNBETA_R2" in selected_factors:
                    res.at[a, "DOWNBETA_R2"] = dnb_r2
                if "DOWNBETA_INTCPT" in selected_factors:
                    res.at[a, "DOWNBETA_INTCPT"] = dnb_intc

    # ---------------------------------------
    # Create z-scores
    # ---------------------------------------
    for f in selected_factors:
        if f in res.columns:
            zname = f + "-z"
            col = res[f]
            if col.std() == 0 or col.std() != col.std():
                res[zname] = 0.0
            else:
                res[zname] = (col - col.mean()) / col.std()

    # ---------------------------------------
    # Sign handling
    # ---------------------------------------
    # BAD when large: downbeta, downbeta_r2, downbeta_intcpt
    NEGATIVE_FACTORS = [
        "DOWNBETA", "DOWNBETA_R2", "DOWNBETA_INTCPT"
    ]

    for f in NEGATIVE_FACTORS:
        zname = f + "-z"
        if f in selected_factors and zname in res.columns:
            res[zname] = -res[zname]

    # You may choose to flip normal BETA too if low beta is desirable.
    # If you want: add "BETA" to NEGATIVE_FACTORS.

    # ---------------------------------------
    # Composite Score
    # ---------------------------------------
    z_cols = [f + "-z" for f in selected_factors if f + "-z" in res.columns]
    res["composite_score"] = res[z_cols].mean(axis=1)

    return res

# --------------------------------------------------------------------------------------------------------------------------------

def normalize_and_score_efficiency(assets, selected_factors, lb_years, dt):
    """
    Compute raw efficiency factors + growth equivalents, z-score normalize, composite ranking.
    Matches style of normalize_and_score_growth().
    """

    # -----------------------------------------
    # Required annual fields for each factor
    # -----------------------------------------
   

    # validate factors
    for f in selected_factors:
        if f not in EFFICIENCY_FACTOR_FIELDS:
            raise ValueError(f"Unknown efficiency factor: {f}")

    # collect all required annual fields
    annual_fields = sorted({fld for f in selected_factors for fld in EFFICIENCY_FACTOR_FIELDS[f]})

    # -----------------------------------------
    # Load annual fundamentals
    # -----------------------------------------
    df_annual_raw = fundamentals(assets, annual_fields, lb_years, "A", dt)
    df_annual = fundamentals_dict_to_df(df_annual_raw, keep_latest=False)

    # numeric cleanup
    for c in df_annual.columns:
        df_annual[c] = pd.to_numeric(df_annual[c], errors="coerce")

    # -----------------------------------------
    # get series helper
    # -----------------------------------------
    def get_series(a, fld):
        if fld not in df_annual.columns: 
            return pd.Series(dtype=float)
        try:
            s = df_annual.loc[a][fld].dropna()
        except KeyError:
            return pd.Series(dtype=float)
        return s.sort_index() if len(s) else pd.Series(dtype=float)

    def log_reg_or_cagr(s, allow_zero_cagr_as_zero=False, prefer_index_years=True):
        """
        Growth via log-regression (if >=3 pts & mostly positive), else CAGR.
        - s: Series indexed by fiscal years (ints) or anything sortable.
        - allow_zero_cagr_as_zero: if True and both ends are 0, return 0 instead of NaN.
        - prefer_index_years: if True and index is numeric & strictly increasing, use year gaps for time;
                              otherwise use equal spacing (0..n-1).
        """
        s = pd.to_numeric(pd.Series(s).dropna(), errors="coerce").dropna().astype(float)
        if len(s) < 2:
            return np.nan
    
        # ----- Try log-regression when we have enough positive points
        pos_count = int(np.count_nonzero(s.values > 0))
        need_pos  = max(1, int(np.ceil(0.8 * len(s))))
        if len(s) >= 3 and pos_count >= need_pos:
            # x-axis
            idx_vals = np.asarray(s.index)
            use_year_axis = False
            if prefer_index_years and np.issubdtype(idx_vals.dtype, np.number):
                # strictly increasing?
                diffs = np.diff(idx_vals.astype(float))
                use_year_axis = np.all(diffs > 0)
    
            x = idx_vals.astype(float) if use_year_axis else np.arange(len(s), dtype=float)
    
            # y-axis (log), only if strictly positive
            y_vals = s.values
            if np.all(y_vals > 0):
                y = np.log(y_vals)
                x_mean = x.mean()
                y_mean = y.mean()
                denom = ((x - x_mean) ** 2).sum()
                if denom > 0:
                    slope = ((x - x_mean) * (y - y_mean)).sum() / denom
                    return float(np.exp(slope) - 1.0)
    
        # ----- CAGR fallback
        v0 = float(s.iloc[0])
        v1 = float(s.iloc[-1])
    
        # compute 'n' (time span)
        idx_vals = np.asarray(s.index)
        if prefer_index_years and np.issubdtype(idx_vals.dtype, np.number):
            n = float(idx_vals[-1] - idx_vals[0])
            if not np.isfinite(n) or n <= 0:
                n = float(len(s) - 1)
        else:
            n = float(len(s) - 1)
    
        if n <= 0:
            return np.nan
    
        if v0 <= 0 or v1 <= 0:
            if allow_zero_cagr_as_zero and v0 == 0.0 and v1 == 0.0:
                return 0.0
            return np.nan
    
        return float((v1 / v0) ** (1.0 / n) - 1.0)


    # helper: growth from a constructed ratio series
    def compute_raw_growth_series(series, lb_years):
        s = pd.to_numeric(series.dropna(), errors="coerce").dropna().sort_index()
        if len(s) < 2:
            return np.nan
        max_y = s.index.max()
        s2 = s.loc[s.index >= max_y - (lb_years - 1)]
        return log_reg_or_cagr(s2) if len(s2)>=2 else np.nan

    # -----------------------------------------
    # Main compute loop
    # -----------------------------------------
    all_results = {}

    for a in assets:
        if a not in df_annual.index.get_level_values(0):
            continue

        row = {}

        for f in selected_factors:

            # ---------- RAW FACTORS ----------
            if f == "ASSET_TURN":
                s = get_series(a, "asset_turnover_ratio")
                row[f] = float(s.iloc[-1]) if len(s) else np.nan

            elif f == "INVEN_TURN":
                s = get_series(a, "inventory_turnover_ratio")
                row[f] = float(s.iloc[-1]) if len(s) else np.nan

            elif f == "FIXED_ASSET_TURN":
                r  = get_series(a, "total_revenue")
                fx = get_series(a, "fixed_assets")
                if len(r) and len(fx):
                    try:
                        den = float(fx.iloc[-1])
                        row[f] = float(r.iloc[-1]) / den if den != 0 else np.nan
                    except:
                        row[f] = np.nan
                else:
                    row[f] = np.nan

            elif f == "EQUITY_TURN":
                # equity = total_equity OR share_capital + reserves
                if "total_equity" in df_annual.columns:
                    se = get_series(a, "total_equity")
                else:
                    sc = get_series(a, "share_capital")
                    rs = get_series(a, "reservers_and_surpluses")
                    if len(sc)==0 or len(rs)==0:
                        se = pd.Series(dtype=float)
                    else:
                        se = (sc+rs).dropna().sort_index()

                r = get_series(a, "total_revenue")
                if len(se) and len(r):
                    try:
                        den = float(se.iloc[-1])
                        row[f] = float(r.iloc[-1]) / den if den != 0 else np.nan
                    except:
                        row[f] = np.nan
                else:
                    row[f] = np.nan

            elif f == "WORKCAP_TURN":
                r  = get_series(a, "total_revenue")
                ca = get_series(a, "current_assets")
                cl = get_series(a, "current_liabilities")
                if len(r) and len(ca) and len(cl):
                    try:
                        wc = float(ca.iloc[-1]) - float(cl.iloc[-1])
                        row[f] = float(r.iloc[-1]) / wc if wc != 0 else np.nan
                    except:
                        row[f] = np.nan
                else:
                    row[f] = np.nan

            elif f == "INV_SALES":
                inv = get_series(a, "inventories")
                r   = get_series(a, "total_revenue")
                if len(inv) and len(r):
                    try:
                        den = float(r.iloc[-1])
                        row[f] = float(inv.iloc[-1]) / den if den != 0 else np.nan
                    except:
                        row[f] = np.nan
                else:
                    row[f] = np.nan


            # ---------- GROWTH FACTORS ----------
            elif f == "ASSET_TURN_GR":
                s = get_series(a, "asset_turnover_ratio")
                row[f] = compute_raw_growth_series(s, lb_years)

            elif f == "INVEN_TURN_GR":
                s = get_series(a, "inventory_turnover_ratio")
                row[f] = compute_raw_growth_series(s, lb_years)

            elif f == "FIXED_ASSET_TURN_GR":
                r  = get_series(a, "total_revenue")
                fx = get_series(a, "fixed_assets")
                if len(r) and len(fx):
                    yrs = sorted(set(r.index).intersection(fx.index))
                    vals = {}
                    for y in yrs:
                        try:
                            den = float(fx.loc[y])
                            vals[y] = float(r.loc[y]) / den if den != 0 else np.nan
                        except:
                            vals[y] = np.nan
                    s = pd.Series(vals)
                    row[f] = compute_raw_growth_series(s, lb_years)
                else:
                    row[f] = np.nan

            elif f == "EQUITY_TURN_GR":

                if "total_equity" in df_annual.columns:
                    se = get_series(a,"total_equity")
                else:
                    sc = get_series(a,"share_capital")
                    rs = get_series(a,"reservers_and_surpluses")
                    if len(sc)==0 or len(rs)==0:
                        se = pd.Series(dtype=float)
                    else:
                        se = (sc+rs).dropna().sort_index()

                r = get_series(a,"total_revenue")

                if len(se) and len(r):
                    yrs = sorted(set(se.index).intersection(r.index))
                    vals = {}
                    for y in yrs:
                        try:
                            den = float(se.loc[y])
                            vals[y] = float(r.loc[y]) / den if den != 0 else np.nan
                        except:
                            vals[y] = np.nan

                    s = pd.Series(vals)
                    row[f] = compute_raw_growth_series(s, lb_years)
                else:
                    row[f] = np.nan

            elif f == "WORKCAP_TURN_GR":
                r  = get_series(a,"total_revenue")
                ca = get_series(a,"current_assets")
                cl = get_series(a,"current_liabilities")
                if len(r) and len(ca) and len(cl):
                    yrs = sorted(set(r.index).intersection(ca.index).intersection(cl.index))
                    vals = {}
                    for y in yrs:
                        try:
                            wc = float(ca.loc[y]) - float(cl.loc[y])
                            vals[y] = float(r.loc[y]) / wc if wc != 0 else np.nan
                        except:
                            vals[y] = np.nan

                    s = pd.Series(vals)
                    row[f] = compute_raw_growth_series(s, lb_years)
                else:
                    row[f] = np.nan

            elif f == "INV_SALES_GR":
                inv = get_series(a,"inventories")
                r   = get_series(a,"total_revenue")
                if len(inv) and len(r):
                    yrs = sorted(set(inv.index).intersection(r.index))
                    vals = {}
                    for y in yrs:
                        try:
                            vals[y] = float(inv.loc[y]) / float(r.loc[y]) if float(r.loc[y]) != 0 else np.nan
                        except:
                            vals[y] = np.nan

                    s = pd.Series(vals)
                    row[f] = compute_raw_growth_series(s, lb_years)
                else:
                    row[f] = np.nan

        # store
        all_results[a] = row
        # print(f"Asset: {a} row: {row}")

    # -----------------------------------------
    # Result DF + Z-score normalize
    # -----------------------------------------
    res = pd.DataFrame.from_dict(all_results, orient='index')

    for c in res.columns:
        m  = res[c].mean(skipna=True)
        sd = res[c].std(skipna=True)
        res[c+"-z"] = (res[c]-m)/sd if pd.notna(m) and pd.notna(sd) and sd!=0 else np.nan

    zcols = [c+"-z" for c in selected_factors]
    res["composite_score"] = res[zcols].mean(axis=1, skipna=True)
    

     # sort
    if not res['composite_score'].isna().all():
        res = res.sort_values('composite_score', ascending=False)
    else:
        res = None


    return res

# --------------------------------------------------------------------------------------------------------------------------------

def normalize_and_score_quality(assets, selected_factors, lb_years, dt):

    # -------------------------
    # Validate factors
    # -------------------------
    for f in selected_factors:
        if f not in QUALITY_FACTOR_FIELDS:
            raise ValueError(f"Unknown growth factor: {f}")

    # -------------------------
    # Decide fetch requirements
    # -------------------------
    annual_fields = set()
    quarterly_fields = set()
    annual_years_needed = max(lb_years, STABLE_YEARS)
    # stable needs up to STABLE_YEARS
    for f in selected_factors:
        # add annual fields
        for fld in QUALITY_FACTOR_FIELDS[f]["annual"]:
            annual_fields.add(fld)

        # add quarterly fields
        for fld in QUALITY_FACTOR_FIELDS[f]["quarterly"]:
            quarterly_fields.add(fld)

        # if stable, increase annual_years_needed
        if f.endswith("stability"):
            annual_years_needed = max(annual_years_needed, STABLE_YEARS)

    # Piotroski composite requires all sub-fields even if not selected individually
    if "piotroski_score" in selected_factors:
        for s in ["piotroski_roa","piotroski_roa_change","piotroski_cfo","piotroski_accrual",
                  "piotroski_margin_change","piotroski_turn_change","piotroski_leverage_change",
                  "piotroski_liquid_change","piotroski_eq_offer"]:
            for fld in QUALITY_FACTOR_FIELDS[s]["annual"]:
                annual_fields.add(fld)
            for fld in QUALITY_FACTOR_FIELDS[s]["quarterly"]:
                quarterly_fields.add(fld)
                

    # Altman Z composite same logic
    if "altman_z" in selected_factors:
        for s in ["altman_x1","altman_x2","altman_x3","altman_x4","altman_x5"]:
            for fld in QUALITY_FACTOR_FIELDS[s]["annual"]:
                annual_fields.add(fld)
            for fld in QUALITY_FACTOR_FIELDS[s]["quarterly"]:
                quarterly_fields.add(fld)

    # Beneish composite same logic
    if "beneish_m" in selected_factors:
        for s in ["beneish_gmi","beneish_aqi","beneish_sgi","beneish_sgai","beneish_lvgi","beneish_tata"]:
            for fld in QUALITY_FACTOR_FIELDS[s]["annual"]:
                annual_fields.add(fld)
            for fld in QUALITY_FACTOR_FIELDS[s]["quarterly"]:
                quarterly_fields.add(fld)


    annual_fields = list(annual_fields)
    quarterly_fields = list(quarterly_fields)

    # -------------------------
    # Fetch annual fundamentals
    # -------------------------
    # fetch for required years
    df_annual_raw = fundamentals(assets, annual_fields, annual_years_needed, 'A', dt)
    df_annual = fundamentals_dict_to_df(df_annual_raw, keep_latest=False)
    
    # -------------------------
    # Fetch quarterly and aggregate to annual if needed
    # ----------------------------------------------------------------------------------------------------------------
    # -------------------------
    if quarterly_fields:
        q_periods = 4*annual_years_needed
        df_quarter_raw = fundamentals(assets, quarterly_fields, q_periods, 'Q', dt)
        df_quarter = fundamentals_dict_to_df(df_quarter_raw, keep_latest=False)
    
        if not df_quarter.empty:
            # aggregate quarterly into annual
            for fld in quarterly_fields:
                agg = df_quarter.groupby(['asset', 'year'])[fld].sum()
    
                # Ensure df_annual is sorted once before assignment
                df_annual.sort_index(inplace=True)
    
                for (a, y), val in agg.items():
                    try:
                        df_annual.loc[(a, y), fld] = float(val)
                    except KeyError:
                        # Create a missing row safely
                        new_row = pd.Series({c: np.nan for c in df_annual.columns}, name=(a, y))
                        df_annual = pd.concat([df_annual, new_row.to_frame().T])
                        df_annual.loc[(a, y), fld] = float(val)
    
            # Sort again at the end (optional, to keep index clean)
            df_annual.sort_index(inplace=True)


    # convert everything numeric
    for c in df_annual.columns:
        df_annual[c] = pd.to_numeric(df_annual[c], errors='coerce')

    # ------------------------------------------------------------
    # HELPER: FETCH SERIES FOR ONE ASSET
    # ------------------------------------------------------------
    def get_series(a, fld):
        if fld not in df_annual.columns:
            return pd.Series(dtype=float)
        try:
            s = df_annual.loc[a][fld].dropna().sort_index()
            return s
        except:
            return pd.Series(dtype=float)

    # ------------------------------------------------------------
    # HELPER: stability = std of YoY % changes for last k years
    # ------------------------------------------------------------
    def stability_of_series(s, k=lb_years):
        s = pd.to_numeric(pd.Series(s).dropna().sort_index(), errors='coerce')
        if len(s) < 2:
            return np.nan
        max_year = int(max(s.index))
        s2 = s.loc[s.index >= max_year - k + 1]

        if len(s2) < 2:
            return np.nan

        years = list(s2.index)
        chg = []
        for i in range(1, len(years)):
            prev = float(s2.loc[years[i-1]]) 
            cur  = float(s2.loc[years[i]]) 
            if prev != 0 and not np.isnan(prev):
                chg.append((cur - prev) / abs(prev))

        if len(chg) < 2:
            return np.nan

        chg = pd.Series(chg)
        med = abs(chg.median())
        sd = chg.std()

        return med/sd
    
    def volatility_of_series(s):
        s = pd.to_numeric(pd.Series(s).dropna().sort_index(), errors='coerce')
        return s.std() if len(s) >= 4 else np.nan

    # ------------------------------------------------------------
    # HELPER: create 2-year ratio (current / previous)
    # ------------------------------------------------------------
    def ratio_2y(s):
        s = pd.to_numeric(s, errors="coerce").dropna().sort_index()
        if len(s) < 2:
            return np.nan
        try:
            return float(s.iloc[-1]) / float(s.iloc[-2]) if float(s.iloc[-2]) != 0 else np.nan
        except:
            return np.nan
        

    # ------------------------------------------------------------
    # RESULTS
    # ------------------------------------------------------------
    all_results = {}

    for a in assets:
        if a not in df_annual.index.get_level_values(0):
            continue

        row = {}

        # Preload common series
        roa_s     = get_series(a,"roa")
        pat_s     = get_series(a,"pat")
        cfo_s     = get_series(a,"cfo")
        cfi_s     = get_series(a,"cfi")
        rev_s     = get_series(a,"total_revenue")
        ta_s      = get_series(a,"total_assets")
        ca_s      = get_series(a,"current_assets")
        cl_s      = get_series(a,"current_liabilities")
        lt_s      = get_series(a,"lt_debt")
        st_s      = get_series(a,"st_debt")
        eps_s     = get_series(a,"eps")
        dep_s     = get_series(a,"depreciation")
        fa_s      = get_series(a,"fixed_assets")
        ia_s      = get_series(a,"intangible_assets")
        cogs_s    = get_series(a,"cogs")
        sgna_s    = get_series(a,"sgna_expenses")
        res_sur_s = get_series(a,"reservers_and_surpluses")
        ebit_s    = get_series(a,"ebit")
        npm_s     = get_series(a,"npm")
        ebd_s     = get_series(a,"ebitda")
        pbt_s     = get_series(a,"pbt")
        shares_s  = get_series(a,"number_of_shares")

        # ------------ BASIC & STABILITY FACTORS ------------
        for f in selected_factors:
            if f not in ["piotroski_score","altman_z","beneish_m"]:  # composites handled later
                if f == "cash_gen_power":
                    if len(cfo_s) and len(rev_s):
                        # (CFO - CFF) / Revenue -> but doc says (CFO + CFI?) -> using CFO - CFF
                        # simpler known variant: CFO / Revenue
                        y = sorted(set(cfo_s.index).intersection(rev_s.index))
                        if y:
                            try:
                                last = y[-1]
                                num = float(cfo_s.loc[last]) 
                                den = float(rev_s.loc[last]) 
                                row[f] = num/den if den else np.nan
                            except Exception as e:
                                
                                row[f] = np.nan
                        else:
                            row[f] = np.nan
                    else:
                        row[f] = np.nan

                elif f == "ocf_earnings":
                    if len(cfo_s) and len(pat_s):
                        y = sorted(set(cfo_s.index).intersection(pat_s.index))
                        if y:
                            try:
                                last = y[-1]
                                num = float(cfo_s.loc[last]) 
                                den = float(pat_s.loc[last]) 
                                row[f] = num/den if den else np.nan
                            except Exception as e:
                                
                                row[f] = np.nan
                        else:
                            row[f] = np.nan
                    else:
                        row[f] = np.nan

                elif f == "ocf_earnings_var":
                    s_diff = []
                    s1 = pd.to_numeric(cfo_s, errors='coerce').dropna().sort_index()
                    s2 = pd.to_numeric(pat_s, errors='coerce').dropna().sort_index()
                    try:
                        years = sorted(set(s1.index).intersection(s2.index))
                        if len(years) > lb_years:
                            years = years[-lb_years:]
                        for i in range(1, len(years)):
                            cfo_prev = s1.loc[years[i-1]]
                            pat_prev = s2.loc[years[i-1]]
                            cfo_cur  = s1.loc[years[i]]
                            pat_cur  = s2.loc[years[i]]
                            
                            if pat_prev != 0:
                                s_diff.append(((cfo_cur/pat_cur) - (cfo_prev/pat_prev)))
    
                        row[f] = np.std(s_diff) if len(s_diff) >= 2 else np.nan
                    except Exception as e:
                        
                        row[f] = np.nan

                elif f == "efr":  # (CFO - CFF) / TotalAssets
                    if len(cfo_s) and len(cfi_s) and len(ta_s):
                        y = sorted(set(cfo_s.index).intersection(cfi_s.index).intersection(ta_s.index))
                        if y:
                            try:
                                last = y[-1]
                                cfo = float(cfo_s.loc[last]) 
                                cfi = float(cfi_s.loc[last]) 
                                ta  = float(ta_s.loc[last]) 
                                # CFO + CFI = approx FCF
                                row[f] = (cfo + cfi)/ta if ta else np.nan
                            except Exception as e:
                                
                                row[f] = np.nan
                        else:
                            row[f]=np.nan
                    else:
                        row[f]=np.nan

                elif f == "efdr": # TotalAssets / CFO
                    if len(cfo_s) and len(ta_s):
                        y = sorted(set(cfo_s.index).intersection(ta_s.index))
                        if y:
                            try:
                                last = y[-1]
                                ta  = float(ta_s.loc[last])
                                cfo = float(cfo_s.loc[last]) 
                                row[f] = ta/cfo if cfo else np.nan
                            except Exception as e:
                                
                                row[f] = np.nan
                        else:
                            row[f]=np.nan
                    else:
                        row[f]=np.nan

                elif f == "accruals_bs":
                    # (Current assets + non-current assets - cash) - (current liab + non-current liab - debt) / total assets
                    # approximated NOA / total_assets
                    if len(ta_s):
                        y = ta_s.index.max()
                        try:
                            ta  = float(ta_s.loc[y])
                            cash= float(get_series(a,"cash").loc[y]) if len(get_series(a,"cash")) else 0
                            cl  = float(cl_s.loc[y]) if len(cl_s) else 0
                            ncl = float(get_series(a,"non_current_liabilities").loc[y]) if len(get_series(a,"non_current_liabilities")) else 0
                            l1  = float(lt_s.loc[y]) if len(lt_s) else 0
                            l2  = float(st_s.loc[y]) if len(st_s) else 0

                            # Approximated net operating assets
                            # TA - Cash - (CL + NCL - Debt)
                            debt = l1 + l2
                            noa = ta - cash - (cl + ncl - debt)
                            row[f] = noa/ta if ta else np.nan
                        except Exception as e:
                            
                            row[f] = np.nan
                    else:
                        row[f] = np.nan

                elif f == "accruals_cf":
                    # earnings - CFO divided by total assets
                    if len(pat_s) and len(cfo_s) and len(ta_s):
                        y = sorted(set(pat_s.index).intersection(cfo_s.index).intersection(ta_s.index))
                        if y:
                            try:
                                last = y[-1]
                                pat_val = float(pat_s.loc[last]) 
                                cfo_val = float(cfo_s.loc[last]) 
                                ta_val  = float(ta_s.loc[last]) 
                                row[f] = (pat_val - cfo_val)/ta_val if ta_val else np.nan
                            except Exception as e:
                                
                                row[f] = np.nan
                        else:
                            row[f] = np.nan
                    else:
                        row[f] = np.nan

                # -------- STABILITY FACTORS --------
                elif f == "sales_stability":
                    try:
                        row[f] = stability_of_series(rev_s, STABLE_YEARS)
                    except Exception as e:
                        
                        row[f] = np.nan

                elif f == "ebit_stability":
                    try:
                        row[f] = stability_of_series(ebit_s, STABLE_YEARS)
                    except Exception as e:
                        
                        row[f] = np.nan

                elif f == "ebitda_stability":
                    try:
                        row[f] = stability_of_series(ebd_s, STABLE_YEARS)
                    except Exception as e:
                        
                        row[f] = np.nan

                elif f == "net_income_stability":
                    try:
                        row[f] = stability_of_series(pat_s, STABLE_YEARS)
                    except Exception as e:
                        
                        row[f] = np.nan

                elif f == "eps_stability":
                    try:
                        row[f] = stability_of_series(eps_s, STABLE_YEARS)
                    except Exception as e:
                        
                        row[f] = np.nan

                elif f == "ocf_stability":
                    try:
                        row[f] = stability_of_series(cfo_s, STABLE_YEARS)
                    except Exception as e:
                        
                        row[f] = np.nan

                elif f == "fcf_stability":
                    # fcf = cfo + cfi
                    if len(cfo_s) and len(cfi_s):
                        try:
                            years = sorted(set(cfo_s.index).intersection(cfi_s.index))
                            fcf = {y: float(cfo_s.loc[y]) + float(cfi_s.loc[y]) for y in years}
                            sfcf = pd.Series(fcf).sort_index()
                            row[f] = stability_of_series(sfcf, STABLE_YEARS)
                        except Exception as e:
                            
                            row[f] = np.nan
                    else:
                        row[f] = np.nan

                elif f == "gross_margin_stability":
                    if len(rev_s) and len(cogs_s):
                        years = sorted(set(rev_s.index).intersection(cogs_s.index))
                        if years:
                            try:
                                gm = {y: (float(rev_s.loc[y]) - float(cogs_s.loc[y])) / float(rev_s.loc[y]) if float(rev_s.loc[y])!=0 else np.nan for y in years}
                                sgm = pd.Series(gm).sort_index()
                                row[f] = stability_of_series(sgm, STABLE_YEARS)
                            except Exception as e:
                                
                                row[f] = np.nan
                        else:
                            row[f]=np.nan
                    else:
                        row[f]=np.nan

                elif f == "ebit_margin_stability":
                    if len(ebit_s) and len(rev_s):
                        try:
                            years = sorted(set(ebit_s.index).intersection(rev_s.index))
                            mg = {y: float(ebit_s.loc[y]) / float(rev_s.loc[y]) if float(rev_s.loc[y])!=0 else np.nan for y in years}
                            row[f] = stability_of_series(pd.Series(mg), STABLE_YEARS)
                        except Exception as e:
                            
                            row[f] = np.nan
                    else:
                        row[f]=np.nan

                elif f == "ebitda_margin_stability":
                    if len(ebd_s) and len(rev_s):
                        try:
                            years = sorted(set(ebd_s.index).intersection(rev_s.index))
                            mg = {y: float(ebd_s.loc[y]) / float(rev_s.loc[y]) if float(rev_s.loc[y])!=0 else np.nan for y in years}
                            row[f] = stability_of_series(pd.Series(mg), STABLE_YEARS)
                        except Exception as e:
                            
                            row[f] = np.nan
                    else:
                        row[f]=np.nan

                elif f == "net_margin_stability":
                    if len(pat_s) and len(rev_s):
                        try:
                            years = sorted(set(pat_s.index).intersection(rev_s.index))
                            mg = {y: float(pat_s.loc[y]) / float(rev_s.loc[y]) if float(rev_s.loc[y])!=0 else np.nan for y in years}
                            row[f] = stability_of_series(pd.Series(mg), STABLE_YEARS)
                        except Exception as e:
                            
                            row[f] = np.nan
                    else:
                        row[f]=np.nan

                elif f == "ocf_margin_stability":
                    if len(cfo_s) and len(rev_s):
                        try:
                            years = sorted(set(cfo_s.index).intersection(rev_s.index))
                            mg = {y: float(cfo_s.loc[y]) / float(rev_s.loc[y]) if float(rev_s.loc[y])!=0 else np.nan for y in years}
                            row[f] = stability_of_series(pd.Series(mg), STABLE_YEARS)
                        except Exception as e:
                            
                            row[f] = np.nan
                    else:
                        row[f]=np.nan

                elif f == "fcf_margin_stability":
                    if len(cfo_s) and len(cfi_s) and len(rev_s):
                        try:
                            years = sorted(set(cfo_s.index).intersection(cfi_s.index).intersection(rev_s.index))
                            mg = {}
                            for y in years:
                                fcf = float(cfo_s.loc[y]) + float(cfi_s.loc[y])
                                rv  = float(rev_s.loc[y])
                                mg[y] = fcf/rv if rv else np.nan
                            row[f] = stability_of_series(pd.Series(mg), STABLE_YEARS)
                        except Exception as e:
                            
                            row[f] = np.nan
                    else:
                        row[f]=np.nan

                elif f == "ptx_margin_stability":
                    if len(pbt_s) and len(rev_s):
                        try:
                            years = sorted(set(pbt_s.index).intersection(rev_s.index))
                            mg = {y: float(pbt_s.loc[y])/float(rev_s.loc[y]) if float(rev_s.loc[y])!=0 else np.nan for y in years}
                            row[f] = stability_of_series(pd.Series(mg), STABLE_YEARS)
                        except Exception as e:
                            
                            row[f] = np.nan
                    else:
                        row[f] = np.nan

                elif f == "fcf_volatility":
                    if len(cfo_s)==0 or len(cfi_s)==0:
                        row[f] = np.nan
                    else:
                        # create fcf series
                        years = sorted(set(cfo_s.index).intersection(set(cfi_s.index)))
                        if not years:
                            row[f]=np.nan
                        else:
                            fcf = pd.Series({y: cfo_s.loc[y] - (-cfi_s.loc[y]) if 'capex' not in df_annual.columns else cfo_s.loc[y]-df_annual.at[(a,y),'capex'] for y in years})
                            fcf = fcf.sort_index()
                            if len(fcf)>=2:
                                row[f] = volatility_of_series(fcf)
                            else:
                                row[f]=np.nan
                        
                elif f == "roa_volatility":
                    if len(roa_s):
                        row[f] = volatility_of_series(roa_s)
                    else:
                        row[f] = np.nan
                    
                elif f == "asset_life":
                    if len(fa_s) and len(dep_s):
                        y = sorted(set(fa_s.index).intersection(dep_s.index))
                        if y:
                            try:
                                last = y[-1]
                                fa = float(fa_s.loc[last])
                                de = float(dep_s.loc[last])
                                row[f] = fa/de if de else np.nan
                            except Exception as e:
                                
                                row[f] = np.nan
                        else:
                            row[f]=np.nan
                    else:
                        row[f]=np.nan

                elif f == "intangible_sales":
                    if len(ia_s) and len(rev_s):
                        y = sorted(set(ia_s.index).intersection(rev_s.index))
                        if y:
                            try:
                                last = y[-1]
                                ia = float(ia_s.loc[last])
                                rv = float(rev_s.loc[last])
                                row[f] = ia/rv if rv else np.nan
                            except Exception as e:
                                
                                row[f] = np.nan
                        else:
                            row[f]=np.nan
                    else:
                        row[f]=np.nan

                elif f == "intangible_change_sales":
                    # (IA_t - IA_{t-1}) / rev_t
                    if len(ia_s) and len(rev_s):
                        if len(ia_s)>=2:
                            try:
                                last = ia_s.index.max()
                                prev = ia_s.loc[last-1] if (last-1) in ia_s.index else np.nan
                                cur  = float(ia_s.loc[last])
                                rv   = float(rev_s.loc[last]) if last in rev_s.index else np.nan
                            except Exception as e:
                                
                                row[f] = np.nan
                            if rv and rv!=0:
                                try:
                                    row[f] = (cur - float(prev)) / rv
                                except:
                                    row[f] = np.nan
                            else:
                                row[f]=np.nan
                        else:
                            row[f]=np.nan
                    else:
                        row[f]=np.nan

                # ------------ PIOTROSKI SUB-FACTORS (numeric outputs, not binary)
                elif f == "piotroski_roa":
                    if len(pat_s) and len(ta_s):
                        y = sorted(set(pat_s.index).intersection(ta_s.index))
                        if y:
                            try:
                                last = y[-1]
                                pat_val = float(pat_s.loc[last])
                                ta_val  = float(ta_s.loc[last])
                                row[f] = pat_val/ta_val if ta_val else np.nan
                            except Exception as e:
                                
                                row[f] = np.nan
                        else:
                            row[f]=np.nan
                    else:
                        row[f]=np.nan

                elif f == "piotroski_roa_change":
                    # ROA_t / ROA_{t-1}
                    roa = []
                    years = sorted(set(pat_s.index).intersection(ta_s.index))
                    if len(years) > lb_years:
                        years = years[-lb_years:]
                    try:
                        for yv in years:
                            ta = float(ta_s.loc[yv])
                            pat = float(pat_s.loc[yv])
                            roa.append((yv, pat/ta if ta else np.nan))
                        roa_s = pd.Series({yv: val for (yv,val) in roa}).dropna().sort_index()
                        row[f] = ratio_2y(roa_s)
                    except Exception as e:
                        
                        row[f] = np.nan

                elif f == "piotroski_cfo":
                    if len(cfo_s):
                        try:
                            last = cfo_s.index.max()
                            row[f] = float(cfo_s.loc[last])
                        except Exception as e:
                            
                            row[f] = np.nan
                    else:
                        row[f] = np.nan

                elif f == "piotroski_accrual":
                    # Net Income - CFO
                    if len(pat_s) and len(cfo_s):
                        y = sorted(set(pat_s.index).intersection(cfo_s.index))
                        if y:
                            try:
                                last = y[-1]
                                row[f] = float(pat_s.loc[last]) - float(cfo_s.loc[last])
                            except Exception as e:
                                
                                row[f] = np.nan
                        else:
                            row[f] = np.nan
                    else:
                        row[f] = np.nan

                elif f == "piotroski_margin_change":
                    # net margin t / net margin (t-1)
                    if len(pat_s) and len(rev_s):
                        try:
                            years = sorted(set(pat_s.index).intersection(rev_s.index))
                            if len(years) > lb_years:
                                years = years[-lb_years:]
                            nm = {y: float(pat_s.loc[y])/float(rev_s.loc[y]) if float(rev_s.loc[y])!=0 else np.nan for y in years}
                            row[f] = ratio_2y(pd.Series(nm))
                        except Exception as e:
                            
                            row[f] = np.nan
                    else:
                        row[f]=np.nan

                elif f == "piotroski_turn_change":
                    # revenue / total_assets (t) vs (t-1)
                    if len(rev_s) and len(ta_s):
                        try:
                            years = sorted(set(rev_s.index).intersection(ta_s.index))
                            if len(years) > lb_years:
                                years = years[-lb_years:]
                            turn = {y: float(rev_s.loc[y])/float(ta_s.loc[y]) if float(ta_s.loc[y])!=0 else np.nan for y in years}
                            row[f] = ratio_2y(pd.Series(turn))
                        except Exception as e:
                            
                            row[f] = np.nan
                    else:
                        row[f] = np.nan

                elif f == "piotroski_leverage_change":
                    # leverage = (lt+st) / total_assets
                    if len(lt_s) and len(st_s) and len(ta_s):
                        try:
                            years = sorted(set(lt_s.index).intersection(st_s.index).intersection(ta_s.index))
                            if len(years) > lb_years:
                                years = years[-lb_years:]
                            lev = {y: (float(lt_s.loc[y]) + float(st_s.loc[y])) / float(ta_s.loc[y]) if float(ta_s.loc[y])!=0 else np.nan for y in years}
                            row[f] = ratio_2y(pd.Series(lev))
                        except Exception as e:
                            
                            row[f] = np.nan
                    else:
                        row[f] = np.nan

                elif f == "piotroski_liquid_change":
                    # current ratio t / t-1
                    if len(ca_s) and len(cl_s):
                        try:
                            years = sorted(set(ca_s.index).intersection(cl_s.index))
                            if len(years) > lb_years:
                                years = years[-lb_years:]
                            cr = {y: float(ca_s.loc[y])/float(cl_s.loc[y]) if float(cl_s.loc[y])!=0 else np.nan for y in years}
                            row[f] = ratio_2y(pd.Series(cr))
                        except Exception as e:
                            
                            row[f] = np.nan
                    else:
                        row[f] = np.nan

                elif f == "piotroski_eq_offer":
                    # shares_t / shares_{t-1}
                    try:
                        row[f] = ratio_2y(shares_s)
                    except Exception as e:
                        
                        row[f] = np.nan

                # ------------ ALTMAN COMPONENTS ------------
                elif f == "altman_x1":
                    if len(ca_s) and len(cl_s) and len(ta_s):
                        y = sorted(set(ca_s.index).intersection(cl_s.index).intersection(ta_s.index))
                        if y:
                            try:
                                last = y[-1]
                                ca = float(ca_s.loc[last])
                                cl = float(cl_s.loc[last])
                                ta = float(ta_s.loc[last])
                                row[f] = (ca - cl)/ta if ta else np.nan
                            except Exception as e:
                                
                                row[f] = np.nan
                        else:
                            row[f] = np.nan
                    else:
                        row[f] = np.nan

                elif f == "altman_x2":
                    if len(res_sur_s) and len(ta_s):
                        y = sorted(set(res_sur_s.index).intersection(ta_s.index))
                        if y:
                            try:
                                last = y[-1]
                                rs = float(res_sur_s.loc[last])
                                ta = float(ta_s.loc[last])
                                row[f] = rs/ta if ta else np.nan
                            except Exception as e:
                                
                                row[f] = np.nan
                        else:
                            row[f] = np.nan
                    else:
                        row[f] = np.nan

                elif f == "altman_x3":
                    if len(ebit_s) and len(ta_s):
                        y = sorted(set(ebit_s.index).intersection(ta_s.index))
                        if y:
                            try:
                                last = y[-1]
                                e = float(ebit_s.loc[last])
                                ta = float(ta_s.loc[last])
                                row[f] = e/ta if ta else np.nan
                            except Exception as e:
                                
                                row[f] = np.nan
                        else:
                            row[f]=np.nan
                    else:
                        row[f]=np.nan

                elif f == "altman_x4":
                    ev_s = get_series(a,"ev")
                    tech_s = get_series(a,"total_capital_liabilities")
                    if len(ev_s) and len(tech_s):
                        y = sorted(set(ev_s.index).intersection(tech_s.index))
                        if y:
                            try:
                                last = y[-1]
                                evv  = float(ev_s.loc[last])
                                tl   = float(tech_s.loc[last])
                                row[f] = evv/tl if tl else np.nan
                            except Exception as e:
                                
                                row[f] = np.nan
                        else:
                            row[f] = np.nan
                    else:
                        row[f]=np.nan

                elif f == "altman_x5":
                    if len(rev_s) and len(ta_s):
                        y = sorted(set(rev_s.index).intersection(ta_s.index))
                        if y:
                            try:
                                last = y[-1]
                                rv = float(rev_s.loc[last])
                                ta = float(ta_s.loc[last])
                                row[f] = rv/ta if ta else np.nan
                            except Exception as e:
                                
                                row[f] = np.nan
                        else:
                            row[f]=np.nan
                    else:
                        row[f]=np.nan

                # ------------ BENEISH SUBS ------------
                elif f == "beneish_gmi":
                    # gross margin index = ( (rev - cogs)/rev )_t / ( (rev - cogs)/rev )_{t-1}
                    if len(rev_s) and len(cogs_s):
                        try:
                            years = sorted(set(rev_s.index).intersection(cogs_s.index))
                            if len(years) > lb_years:
                                years = years[-lb_years:]
                            mg = {y: (float(rev_s.loc[y]) - float(cogs_s.loc[y]))/float(rev_s.loc[y]) if float(rev_s.loc[y])!=0 else np.nan for y in years}
                            row[f] = ratio_2y(pd.Series(mg))
                        except Exception as e:
                            
                            row[f] = np.nan
                    else:
                        row[f]=np.nan

                elif f == "beneish_aqi":
                    # asset quality index
                    # (1 - ( (CA + FA)/TA ))_t / same (t-1)
                    if len(ca_s) and len(fa_s) and len(ta_s):
                        # Use fixed + current as tangible-ish
                        try:
                            years = sorted(set(ca_s.index).intersection(fa_s.index).intersection(ta_s.index))
                            if len(years) > lb_years:
                                years = years[-lb_years:]
                            aq = {}
                            for y in years:
                                ca = float(ca_s.loc[y])
                                fa = float(fa_s.loc[y])
                                ta = float(ta_s.loc[y])
                                aq[y] = 1 - (ca + fa)/ta if ta else np.nan
                            row[f] = ratio_2y(pd.Series(aq))
                        except Exception as e:
                            
                            row[f] = np.nan
                    else:
                        row[f] = np.nan

                elif f == "beneish_sgi":
                    try:
                        row[f] = ratio_2y(rev_s)
                    except Exception as e:
                        
                        row[f] = np.nan

                elif f == "beneish_sgai":
                    if len(sgna_s) and len(rev_s):
                        try:
                            years = sorted(set(sgna_s.index).intersection(rev_s.index))
                            if len(years) > lb_years:
                                years = years[-lb_years:]
                            sra = {y: float(sgna_s.loc[y])/float(rev_s.loc[y]) if float(rev_s.loc[y])!=0 else np.nan for y in years}
                            row[f] = ratio_2y(pd.Series(sra))
                        except Exception as e:
                            
                            row[f] = np.nan
                    else:
                        row[f]=np.nan

                elif f == "beneish_lvgi":
                    if len(lt_s) and len(st_s) and len(ta_s):
                        try:
                            years = sorted(set(lt_s.index).intersection(st_s.index).intersection(ta_s.index))
                            if len(years) > lb_years:
                                years = years[-lb_years:]
                            lev = {y: (float(lt_s.loc[y])+float(st_s.loc[y]))/float(ta_s.loc[y]) if float(ta_s.loc[y]) !=0 else np.nan for y in years}
                            row[f] = ratio_2y(pd.Series(lev))
                        except Exception as e:
                            
                            row[f] = np.nan
                    else:
                        row[f]=np.nan

                elif f == "beneish_tata":
                    # (NI - CFO)/TA
                    if len(pat_s) and len(cfo_s) and len(ta_s):
                        y = sorted(set(pat_s.index).intersection(cfo_s.index).intersection(ta_s.index))
                        if y:
                            try:
                                last = y[-1]
                                ni = float(pat_s.loc[last])
                                cf = float(cfo_s.loc[last])
                                ta = float(ta_s.loc[last])
                                row[f] = (ni - cf)/ta if ta else np.nan
                            except Exception as e:
                                
                                row[f] = np.nan
                        else:
                            row[f]=np.nan
                    else:
                        row[f]=np.nan

        # ------------------------------------------------------------
        # PIOTROSKI SCORE (only if selected)
        # binary scoring of the sub-factors
        # ------------------------------------------------------------
        if "piotroski_score" in selected_factors:
            subs = {}

            # ROA > 0
            subs["roa"] = 1 if row.get("piotroski_roa", 0) > 0 else 0

            # ROA change > 1 (i.e. ratio >1)
            rc = row.get("piotroski_roa_change", np.nan)
            subs["roa_change"] = 1 if (not np.isnan(rc) and rc > 1) else 0

            # CFO > 0
            subs["cfo"] = 1 if (row.get("piotroski_cfo", 0) > 0) else 0

            # Accrual = NI - CFO, here smaller better => CFO > NI => NI - CFO < 0
            acc = row.get("piotroski_accrual", np.nan)
            subs["accrual"] = 1 if (not np.isnan(acc) and acc < 0) else 0

            # Margin CHG > 1
            mc = row.get("piotroski_margin_change", np.nan)
            subs["margin_change"] = 1 if (not np.isnan(mc) and mc > 1) else 0

            # Turn CHG > 1
            tc = row.get("piotroski_turn_change", np.nan)
            subs["turn_change"] = 1 if (not np.isnan(tc) and tc > 1) else 0

            # Leverage CHG < 1
            lc = row.get("piotroski_leverage_change", np.nan)
            subs["leverage_change"] = 1 if (not np.isnan(lc) and lc < 1) else 0

            # Liquid CHG > 1
            lic = row.get("piotroski_liquid_change", np.nan)
            subs["liquid_change"] = 1 if (not np.isnan(lic) and lic > 1) else 0

            # No equity issued => shares_t/share_{t-1} <= 1
            eqo = row.get("piotroski_eq_offer", np.nan)
            subs["eq_offer"] = 1 if (not np.isnan(eqo) and eqo <= 1) else 0

            piot_score = sum(subs.values())
            row["piotroski_score"] = float(piot_score)

        # ------------------------------------------------------------
        # ALTMAN Z-SCORE
        # ------------------------------------------------------------
        if "altman_z" in selected_factors:
            x1 = row.get("altman_x1", 0)
            x2 = row.get("altman_x2", 0)
            x3 = row.get("altman_x3", 0)
            x4 = row.get("altman_x4", 0)
            x5 = row.get("altman_x5", 0)
        
            x1 = 0 if pd.isna(x1) else x1
            x2 = 0 if pd.isna(x2) else x2
            x3 = 0 if pd.isna(x3) else x3
            x4 = 0 if pd.isna(x4) else x4
            x5 = 0 if pd.isna(x5) else x5
        
            row["altman_z"] = (1.2 * x1) + (1.4 * x2) + (3.3 * x3) + (0.6 * x4) + x5
        
        # ------------------------------------------------------------
        # BENEISH M-SCORE (6-variable version)
        # ------------------------------------------------------------
        if "beneish_m" in selected_factors:
            g  = row.get("beneish_gmi", 0)
            al  = row.get("beneish_aqi", 0)
            s  = row.get("beneish_sgi", 0)
            ag = row.get("beneish_sgai", 0)
            l  = row.get("beneish_lvgi", 0)
            t  = row.get("beneish_tata", 0)
        
            g  = 0 if pd.isna(g)  else g
            al  = 0 if pd.isna(al)  else al
            s  = 0 if pd.isna(s)  else s
            ag = 0 if pd.isna(ag) else ag
            l  = 0 if pd.isna(l)  else l
            t  = 0 if pd.isna(t)  else t
        
            row["beneish_m"] = -4.84 + 0.92*g + 0.528*al + 0.404*s + 0.892*ag + 0.115*l + 4.679*t

        all_results[a] = row

    # ------------------------------------------------------------
    # CREATE RESULT DF
    # ------------------------------------------------------------
    res = pd.DataFrame.from_dict(all_results, orient='index')

    # Z-score normalize
    for c in res.columns:
        mean = res[c].mean(skipna=True)
        std  = res[c].std(skipna=True)
        if pd.notna(mean) and pd.notna(std) and std != 0:
            res[c+"-z"] = (res[c]-mean)/std
        else:
            res[c+"-z"] = np.nan

    NEGATIVE_FACTORS = [
        "fcf_volatility","roa_volatility","accruals_bs","accruals_cf","beneish_gmi", "beneish_aqi", "beneish_sgi", "beneish_sgai", "beneish_lvgi", "beneish_tata","altman_x4"
    ]

    for f in NEGATIVE_FACTORS:
        if f + "-z" in res.columns:
            res[f + "-z"] = -res[f + "-z"]

    if "piotroski_score" in selected_factors:
        selected_factors = [f for f in selected_factors
                            if not (f.startswith("piotroski_") and f != "piotroski_score")]
    
    if "beneish_m" in selected_factors:
        selected_factors = [f for f in selected_factors
                            if not (f.startswith("beneish_") and f != "beneish_m")]
    
    if "altman_z" in selected_factors:
        selected_factors = [f for f in selected_factors
                            if not (f.startswith("altman_") and f != "altman_z")]


    # Composite = mean z-scores of selected factors
    z_cols = [c+"-z" for c in selected_factors]
    res["composite_score"] = res[z_cols].mean(axis=1, skipna=True)

    # Sort
    if not res["composite_score"].isna().all():
        res = res.sort_values("composite_score", ascending=False)
    else:
        res = None

    return res

# --------------------------------------------------------------------------------------------------------------------------------

def normalize_and_score_solvency(assets, selected_factors, lb_years, dt):

    # -------------------------------------------------------
    # Validate
    # -------------------------------------------------------
    for f in selected_factors:
        base = f.replace("-CHG","")
        if base not in SOLVENCY_FACTOR_FIELDS:
            raise ValueError(f"Unknown solvency factor: {f}")

    # -------------------------------------------------------
    # Required annual fetch
    # -------------------------------------------------------
    annual_fields = set()
    for f in selected_factors:
        base = f.replace("-CHG","")
        for fld in SOLVENCY_FACTOR_FIELDS[base]:
            annual_fields.add(fld)
    annual_fields = list(annual_fields)

    df_annual_raw = fundamentals(assets, annual_fields, lb_years, 'A', dt)
    df_annual     = fundamentals_dict_to_df(df_annual_raw, keep_latest=False)

    for c in df_annual.columns:
        df_annual[c] = pd.to_numeric(df_annual[c], errors='coerce')

    # -------------------------------------------------------
    # helpers
    # -------------------------------------------------------
    def get_series(a, fld):
        if fld not in df_annual.columns:
            return pd.Series(dtype=float)
        try:
            s = df_annual.loc[a][fld].dropna().sort_index()
            return s
        except:
            return pd.Series(dtype=float)

    def log_reg_or_cagr(s, allow_zero_cagr_as_zero=False, prefer_index_years=True):
        s = pd.to_numeric(pd.Series(s).dropna(), errors="coerce").dropna().astype(float)
        if len(s) < 2:
            return np.nan

        pos_count = int(np.count_nonzero(s.values > 0))
        need_pos  = max(1, int(np.ceil(0.8 * len(s))))
        if len(s) >= 3 and pos_count >= need_pos:
            idx_vals = np.asarray(s.index)
            use_year_axis = False
            if prefer_index_years and np.issubdtype(idx_vals.dtype, np.number):
                diffs = np.diff(idx_vals.astype(float))
                use_year_axis = np.all(diffs > 0)
            x = idx_vals.astype(float) if use_year_axis else np.arange(len(s), dtype=float)
            y = np.log(s.values)
            x_mean, y_mean = x.mean(), y.mean()
            denom = ((x - x_mean)**2).sum()
            if denom > 0:
                slope = ((x - x_mean)*(y - y_mean)).sum()/denom
                return float(np.exp(slope) - 1.0)

        v0 = float(s.iloc[0])
        v1 = float(s.iloc[-1])
        if v0 <= 0 or v1 <= 0:
            if allow_zero_cagr_as_zero and v0 == 0.0 and v1 == 0.0:
                return 0.0
            return np.nan

        idx_vals = np.asarray(s.index)
        if prefer_index_years and np.issubdtype(idx_vals.dtype, np.number):
            n = float(idx_vals[-1] - idx_vals[0])
            if not np.isfinite(n) or n <= 0:
                n = float(len(s) - 1)
        else:
            n = float(len(s) - 1)

        if n <= 0:
            return np.nan

        return float((v1/v0)**(1.0/n) - 1.0)

    def compute_solvency_change(series, lb_years):
        s = pd.to_numeric(series.dropna().sort_index(), errors="coerce").dropna()
        if len(s) < 2:
            return np.nan
        max_year = s.index.max()
        s2 = s.loc[s.index >= max_year - (lb_years - 1)]
        if len(s2) < 2:
            return np.nan
        return log_reg_or_cagr(s2)

    def build_ratio(s1, s2):
        if len(s1)==0 or len(s2)==0:
            return pd.Series(dtype=float)
        yrs = sorted(set(s1.index).intersection(s2.index))
        vals = {}
        for y in yrs:
            try:
                num = float(s1.loc[y])
                den = float(s2.loc[y])
                vals[y] = num/den if den!=0 else np.nan
            except:
                vals[y] = np.nan
        return pd.Series(vals).dropna().sort_index()

    # For coverage series where numerator and denominator are multiple fields
    def build_series_manual(vals_dict):
        # vals_dict => {year: numeric_value}
        if not vals_dict:
            return pd.Series(dtype=float)
        return pd.Series(vals_dict).dropna().sort_index()

    # -------------------------------------------------------
    # compute per asset
    # -------------------------------------------------------
    all_results = {}

    for a in assets:
        if a not in df_annual.index.get_level_values(0):
            continue

        row = {}

        # series extracts
        cash_s       = get_series(a, "cash")
        cur_assets_s = get_series(a, "current_assets")
        cur_liab_s   = get_series(a, "current_liabilities")
        st_s         = get_series(a, "st_debt")
        lt_s         = get_series(a, "lt_debt")
        tot_assets_s = get_series(a, "total_assets")
        tot_equity_s = get_series(a, "total_equity")
        intang_s     = get_series(a, "intangible_assets")
        ebit_s       = get_series(a, "ebit")
        interest_s   = get_series(a, "interest")
        cfo_s        = get_series(a, "cfo")
        cfi_s        = get_series(a, "cfi")
        payout_s     = get_series(a, "dividend_payout_ratio")
        tot_liab_s   = get_series(a, "total_capital_liabilities")

        for fac in selected_factors:
            f = fac.replace("-CHG","")
            series = pd.Series(dtype=float)
            static_val = np.nan

            # -------- Liquidity --------
            if f == "CURRENT_RATIO":
                series = build_ratio(cur_assets_s, cur_liab_s)

            elif f == "CASH_RATIO":
                series = build_ratio(cash_s, cur_liab_s)

            elif f == "CURRENT_ASSET_LIQ":
                series = build_ratio(cash_s, cur_assets_s)

            # -------- ST Debt Structure --------
            elif f == "ST_DEBT_PCT":
                if len(st_s) and len(lt_s):
                    yrs = sorted(set(st_s.index).intersection(lt_s.index))
                    vals = {}
                    for y in yrs:
                        try:
                            stv = float(st_s.loc[y])
                            ltv = float(lt_s.loc[y])
                            den = stv + ltv
                            vals[y] = stv/den if den!=0 else np.nan
                        except:
                            vals[y] = np.nan
                    series = build_series_manual(vals)

            elif f == "ST_DEBT_TO_CAPITAL":
                if len(st_s) and len(lt_s) and len(tot_equity_s):
                    yrs = sorted(set(st_s.index).intersection(lt_s.index).intersection(tot_equity_s.index))
                    vals = {}
                    for y in yrs:
                        try:
                            stv = float(st_s.loc[y])
                            ltv = float(lt_s.loc[y])
                            eqv = float(tot_equity_s.loc[y])
                            den = stv + ltv + eqv
                            vals[y] = stv/den if den!=0 else np.nan
                        except:
                            vals[y]=np.nan
                    series = build_series_manual(vals)

            elif f == "ST_DEBT_TO_ASSETS":
                series = build_ratio(st_s, tot_assets_s)

            elif f == "ST_DEBT_TO_EQUITY":
                series = build_ratio(st_s, tot_equity_s)

            # -------- LT Debt Structure --------
            elif f == "LT_DEBT_TO_CAPITAL":
                if len(st_s) and len(lt_s) and len(tot_equity_s):
                    yrs = sorted(set(st_s.index).intersection(lt_s.index).intersection(tot_equity_s.index))
                    vals = {}
                    for y in yrs:
                        try:
                            stv = float(st_s.loc[y])
                            ltv = float(lt_s.loc[y])
                            eqv = float(tot_equity_s.loc[y])
                            den = stv + ltv + eqv
                            vals[y] = ltv/den if den!=0 else np.nan
                        except:
                            vals[y]=np.nan
                    series = build_series_manual(vals)

            elif f == "LT_DEBT_TO_ASSETS":
                series = build_ratio(lt_s, tot_assets_s)

            elif f == "LT_DEBT_TO_EQUITY":
                series = build_ratio(lt_s, tot_equity_s)

            # -------- Total Debt Structure --------
            elif f == "DEBT_TO_CAPITAL":
                if len(st_s) and len(lt_s) and len(tot_equity_s):
                    yrs = sorted(set(st_s.index).intersection(lt_s.index).intersection(tot_equity_s.index))
                    vals = {}
                    for y in yrs:
                        try:
                            stv = float(st_s.loc[y])
                            ltv = float(lt_s.loc[y])
                            eqv = float(tot_equity_s.loc[y])
                            den = stv + ltv + eqv
                            vals[y] = (stv + ltv)/den if den!=0 else np.nan
                        except:
                            vals[y]=np.nan
                    series = build_series_manual(vals)

            elif f == "DEBT_TO_ASSETS":
                if len(st_s) and len(lt_s) and len(tot_assets_s):
                    yrs = sorted(set(st_s.index).intersection(lt_s.index).intersection(tot_assets_s.index))
                    vals = {}
                    for y in yrs:
                        try:
                            stv = float(st_s.loc[y])
                            ltv = float(lt_s.loc[y])
                            den = float(tot_assets_s.loc[y])
                            vals[y] = (stv + ltv)/den if den!=0 else np.nan
                        except:
                            vals[y]=np.nan
                    series = build_series_manual(vals)

            elif f == "DEBT_TO_EQUITY":
                if len(st_s) and len(lt_s) and len(tot_equity_s):
                    yrs = sorted(set(st_s.index).intersection(lt_s.index).intersection(tot_equity_s.index))
                    vals = {}
                    for y in yrs:
                        try:
                            stv = float(st_s.loc[y])
                            ltv = float(lt_s.loc[y])
                            den = float(tot_equity_s.loc[y])
                            vals[y] = (stv + ltv)/den if den!=0 else np.nan
                        except:
                            vals[y]=np.nan
                    series = build_series_manual(vals)

            # -------- Leverage --------
            elif f == "FINANCIAL_LEVERAGE":
                series = build_ratio(tot_assets_s, tot_equity_s)

            # -------- Coverage --------
            elif f == "INTEREST_COVERAGE":
                series = build_ratio(ebit_s, interest_s)

            elif f == "CASH_COVERAGE":
                series = build_ratio(cash_s, interest_s)

            elif f == "DEBT_SERVICE_RATIO":
                if len(ebit_s) and len(interest_s) and len(st_s):
                    yrs = sorted(set(ebit_s.index).intersection(interest_s.index).intersection(st_s.index))
                    vals = {}
                    for y in yrs:
                        try:
                            e = float(ebit_s.loc[y])
                            i = float(interest_s.loc[y])
                            s = float(st_s.loc[y])
                            den = i + s
                            vals[y] = e/den if den!=0 else np.nan
                        except:
                            vals[y]=np.nan
                    series = build_series_manual(vals)

            elif f == "ASSET_COVERAGE_RATIO":
                if len(tot_assets_s):
                    yrs = sorted(list(set(tot_assets_s.index)
                                      .intersection(intang_s.index if len(intang_s) else tot_assets_s.index)
                                      .intersection(st_s.index if len(st_s) else tot_assets_s.index)
                                      .intersection(lt_s.index if len(lt_s) else tot_assets_s.index)))
                    vals = {}
                    for y in yrs:
                        try:
                            assets = float(tot_assets_s.loc[y])
                            intg   = float(intang_s.loc[y])   if y in intang_s.index else 0.0
                            stv    = float(st_s.loc[y])       if y in st_s.index else 0.0
                            ltv    = float(lt_s.loc[y])       if y in lt_s.index else 0.0
                            den    = stv + ltv
                            vals[y] = (assets - intg)/den if den!=0 else np.nan
                        except:
                            vals[y] = np.nan
                    series = build_series_manual(vals)

            # -------- CAPEX Coverage --------
            elif f == "CAPEX_COVERAGE_RATIO":
                if len(cfo_s) and len(cfi_s):
                    yrs = sorted(set(cfo_s.index).intersection(cfi_s.index))
                    vals = {}
                    for y in yrs:
                        try:
                            cfo = float(cfo_s.loc[y])
                            cap = -float(cfi_s.loc[y])
                            vals[y] = cfo/cap if cap!=0 else np.nan
                        except:
                            vals[y]=np.nan
                    series = build_series_manual(vals)

            # -------- Dividend Coverage --------
            elif f == "DIVIDEND_COVERAGE_RATIO":
                if len(payout_s):
                    yrs = payout_s.dropna().index
                    vals = {}
                    for y in yrs:
                        try:
                            p = float(payout_s.loc[y])
                            vals[y] = 1.0/p if p!=0 else np.nan
                        except:
                            vals[y]=np.nan
                    series = build_series_manual(vals)

            # -------- FCF Coverage --------
            elif f == "FCF_LIABILITY_COVERAGE":
                if len(cfo_s) and len(cfi_s) and len(tot_liab_s):
                    yrs = sorted(set(cfo_s.index).intersection(cfi_s.index).intersection(tot_liab_s.index))
                    vals = {}
                    for y in yrs:
                        try:
                            fcf = float(cfo_s.loc[y]) - (-float(cfi_s.loc[y]))
                            den = float(tot_liab_s.loc[y])
                            vals[y] = fcf/den if den!=0 else np.nan
                        except:
                            vals[y]=np.nan
                    series = build_series_manual(vals)

            elif f == "LIABILITY_COVERAGE_RATIO":
                series = build_ratio(ebit_s, tot_liab_s)

            elif f == "FCF_CURR_LIAB_COVERAGE":
                if len(cfo_s) and len(cfi_s) and len(cur_liab_s):
                    yrs = sorted(set(cfo_s.index).intersection(cfi_s.index).intersection(cur_liab_s.index))
                    vals = {}
                    for y in yrs:
                        try:
                            fcf = float(cfo_s.loc[y]) - (-float(cfi_s.loc[y]))
                            den = float(cur_liab_s.loc[y])
                            vals[y] = fcf/den if den!=0 else np.nan
                        except:
                            vals[y]=np.nan
                    series = build_series_manual(vals)

            elif f == "CURRENT_LIAB_COVERAGE":
                series = build_ratio(ebit_s, cur_liab_s)

            # -------- Fixed Charge Coverage --------
            elif f == "FIXED_CHARGE_COVERAGE":
                series = build_ratio(ebit_s, interest_s)

            # ---------- final static & CHG ----------
            if len(series):
                static_val = series.iloc[-1]
            else:
                static_val = np.nan

            if fac.endswith("-CHG"):
                row[fac] = compute_solvency_change(series, lb_years) if len(series)>=2 else np.nan
            else:
                row[f] = static_val
            

        all_results[a] = row

    # -------------------------------------------------------
    # DataFrame + z-score
    # -------------------------------------------------------
    res = pd.DataFrame.from_dict(all_results, orient='index')

    for c in res.columns:
        mean = res[c].mean(skipna=True)
        std  = res[c].std(skipna=True)
        if pd.notna(mean) and pd.notna(std) and std!=0:
            res[c+"-z"] = (res[c]-mean)/std
        else:
            res[c+"-z"] = np.nan

    NEGATIVE_SOLVENCY_FACTORS = [
        "ST_DEBT_PCT","ST_DEBT_TO_CAPITAL","ST_DEBT_TO_ASSETS","ST_DEBT_TO_EQUITY",
        "LT_DEBT_TO_CAPITAL","LT_DEBT_TO_ASSETS","LT_DEBT_TO_EQUITY",
        "DEBT_TO_CAPITAL","DEBT_TO_ASSETS","DEBT_TO_EQUITY","FINANCIAL_LEVERAGE"
    ]
    
    for f in NEGATIVE_SOLVENCY_FACTORS:
        if f + "-z" in res.columns:
            res[f + "-z"] = -res[f + "-z"]
        if f + "-CHG-z" in res.columns:
            res[f + "-CHG-z"] = -res[f + "-CHG-z"]

    z_cols = [f+"-z" for f in selected_factors]
    if any(col in res.columns for col in z_cols):
        res['composite_score'] = res[z_cols].mean(axis=1, skipna=True)
        res = res.sort_values('composite_score', ascending=False)
    else:
        res['composite_score'] = np.nan


    return res

# --------------------------------------------------------------------------------------------------------------------------------

def normalize_and_score_profitability(assets, selected_factors, lb_years, dt):

    # -------------------------
    # Validate factors
    # -------------------------
    for f in selected_factors:
        base = f.replace("-CHG","")
        if base not in PROFITABILITY_FACTOR_FIELDS:
            raise ValueError(f"Unknown profitability factor: {f}")

    # -------------------------
    # Decide fetch requirements
    # -------------------------
    annual_fields = set()
    quarterly_fields = set()

    for f in selected_factors:
        base = f.replace("-CHG","")
        for fld in PROFITABILITY_FACTOR_FIELDS[base]["annual"]:
            annual_fields.add(fld)
        for fld in PROFITABILITY_FACTOR_FIELDS[base]["quarterly"]:
            quarterly_fields.add(fld)

    annual_fields = list(annual_fields)
    quarterly_fields = list(quarterly_fields)

    # -------------------------
    # Fetch annual fundamentals
    # -------------------------
    annual_years_needed = lb_years  
    df_annual_raw = fundamentals(assets, annual_fields, annual_years_needed, 'A', dt)
    df_annual = fundamentals_dict_to_df(df_annual_raw, keep_latest=False)

    # -------------------------
    # Fetch quarterly if needed
    # -------------------------
    if quarterly_fields:
        q_periods = 4*annual_years_needed
        df_quarter_raw = fundamentals(assets, quarterly_fields, q_periods, 'Q', dt)
        df_quarter = fundamentals_dict_to_df(df_quarter_raw, keep_latest=False)
    
        if not df_quarter.empty:
            # aggregate quarterly into annual
            for fld in quarterly_fields:
                agg = df_quarter.groupby(['asset', 'year'])[fld].sum()
    
                # Ensure df_annual is sorted once before assignment
                df_annual.sort_index(inplace=True)
    
                for (a, y), val in agg.items():
                    try:
                        df_annual.loc[(a, y), fld] = float(val)
                    except KeyError:
                        # Create a missing row safely
                        new_row = pd.Series({c: np.nan for c in df_annual.columns}, name=(a, y))
                        df_annual = pd.concat([df_annual, new_row.to_frame().T])
                        df_annual.loc[(a, y), fld] = float(val)
    
            # Sort again at the end (optional, to keep index clean)
            df_annual.sort_index(inplace=True)

    for c in df_annual.columns:
        df_annual[c] = pd.to_numeric(df_annual[c], errors='coerce')

    # -------------------------------------------------------
    # helpers
    # -------------------------------------------------------
    def get_series(a, fld):
        if fld not in df_annual.columns:
            return pd.Series(dtype=float)
        try:
            return df_annual.loc[a][fld].dropna().sort_index()
        except:
            return pd.Series(dtype=float)

    def log_reg_or_cagr(s, allow_zero_cagr_as_zero=False, prefer_index_years=True):
        s = pd.to_numeric(pd.Series(s).dropna(), errors="coerce").dropna().astype(float)
        if len(s) < 2:
            return np.nan

        pos_count = int(np.count_nonzero(s.values > 0))
        need_pos  = max(1, int(np.ceil(0.8 * len(s))))
        if len(s) >= 3 and pos_count >= need_pos:
            idx_vals = np.asarray(s.index)
            use_year_axis = False
            if prefer_index_years and np.issubdtype(idx_vals.dtype, np.number):
                diffs = np.diff(idx_vals.astype(float))
                use_year_axis = np.all(diffs > 0)
            x = idx_vals.astype(float) if use_year_axis else np.arange(len(s), dtype=float)
            y = np.log(s.values)
            x_mean, y_mean = x.mean(), y.mean()
            denom = ((x - x_mean)**2).sum()
            if denom > 0:
                slope = ((x - x_mean)*(y - y_mean)).sum()/denom
                return float(np.exp(slope) - 1.0)

        v0 = float(s.iloc[0])
        v1 = float(s.iloc[-1])
        if v0 <= 0 or v1 <= 0:
            if allow_zero_cagr_as_zero and v0 == 0.0 and v1 == 0.0:
                return 0.0
            return np.nan

        idx_vals = np.asarray(s.index)
        if prefer_index_years and np.issubdtype(idx_vals.dtype, np.number):
            n = float(idx_vals[-1] - idx_vals[0])
            if not np.isfinite(n) or n <= 0:
                n = float(len(s) - 1)
        else:
            n = float(len(s) - 1)

        if n <= 0:
            return np.nan

        return float((v1/v0)**(1.0/n) - 1.0)

    def compute_prof_change(series, lb_years):
        s = pd.to_numeric(series.dropna()).sort_index()
        if len(s) < 2:
            return np.nan
        max_year = s.index.max()
        s2 = s.loc[s.index >= max_year - (lb_years - 1)]
        if len(s2) < 2:
            return np.nan
        return log_reg_or_cagr(s2)

    def build_ratio(s1, s2):
        if len(s1)==0 or len(s2)==0:
            return pd.Series(dtype=float)
        yrs = sorted(set(s1.index).intersection(s2.index))
        vals = {}
        for y in yrs:
            try:
                num = float(s1.loc[y])
                den = float(s2.loc[y])
                vals[y] = num/den if den!=0 else np.nan
            except:
                vals[y] = np.nan
        return pd.Series(vals).dropna().sort_index()

    def build_series_manual(vals_dict):
        if not vals_dict:
            return pd.Series(dtype=float)
        return pd.Series(vals_dict).dropna().sort_index()

    all_results = {}

    # -------------------------------------------------------
    # per asset
    # -------------------------------------------------------
    for a in assets:
        if a not in df_annual.index.get_level_values(0):
            continue

        row = {}

        # pull once
        pat_s   = get_series(a, "pat")
        teq_s   = get_series(a, "total_equity")
        tas_s   = get_series(a, "total_assets")
        lt_s    = get_series(a, "lt_debt")
        ebit_s  = get_series(a, "ebit")
        cfo_s   = get_series(a, "cfo")
        cfi_s   = get_series(a, "cfi")
        rev_s   = get_series(a, "total_revenue")
        pbt_s   = get_series(a, "pbt")
        intang_s= get_series(a, "intangible_assets")
        fa_s    = get_series(a, "fixed_assets")
        op_s    = get_series(a, "operating_profit")
        cogs_s  = get_series(a, "cogs")
        sgna_s  = get_series(a, "sgna_expenses")
        cl_s    = get_series(a, "current_liabilities")

        # ratios come the same way
        roa_s        = get_series(a, "roa")
        roe_s        = get_series(a, "roe")
        roce_s       = get_series(a, "roce")
        npm_s        = get_series(a, "npm")
        opm_s        = get_series(a, "opm")
        ebitda_m_s   = get_series(a, "ebitda_margin")

        for fac in selected_factors:
            base = fac.replace("-CHG", "")
            series = pd.Series(dtype=float)

            # -------- Use ratios directly for these --------
            if base == "ROA" and len(roa_s): series = roa_s
            elif base == "ROE" and len(roe_s): series = roe_s
            elif base == "ROCE" and len(roce_s): series = roce_s
            elif base == "OPER_MGN" and len(opm_s): series = opm_s
            elif base == "EBITDA_MGN" and len(ebitda_m_s): series = ebitda_m_s
            elif base == "NET_MGN" and len(npm_s): series = npm_s

            # -------- fallback to manual if ratio empty --------
            if len(series)==0:
                if base == "ROA":
                    series = build_ratio(pat_s, tas_s)

                elif base == "ROIC":
                    if len(pat_s) and len(teq_s) and len(lt_s):
                        try:
                            yrs = sorted(set(pat_s.index).intersection(teq_s.index).intersection(lt_s.index))
                            vals = {}
                            for y in yrs:
                                den = float(teq_s.loc[y]) + float(lt_s.loc[y])
                                vals[y] = float(pat_s.loc[y]) / den if den!=0 else np.nan
                            series = build_series_manual(vals)
                        except Exception:
                            pass

                elif base == "ROTC":
                    if len(ebit_s) and len(teq_s) and len(lt_s):
                        try:
                            yrs = sorted(set(ebit_s.index).intersection(teq_s.index).intersection(lt_s.index))
                            vals = {}
                            for y in yrs:
                                den = float(teq_s.loc[y]) + float(lt_s.loc[y])
                                vals[y] = float(ebit_s.loc[y]) / den if den!=0 else np.nan
                            series = build_series_manual(vals)
                        except Exception:
                            pass

                elif base == "ROCEQ":
                    series = build_ratio(pat_s, teq_s)

                elif base == "ROTE":
                    if len(pat_s) and len(teq_s):
                        try:
                            yrs = sorted(set(pat_s.index).intersection(teq_s.index))
                            vals = {}
                            for y in yrs:
                                eqv = float(teq_s.loc[y])
                                intg= float(intang_s.loc[y]) if y in intang_s.index else 0.0
                                den = eqv - intg
                                vals[y] = float(pat_s.loc[y]) / den if den!=0 else np.nan
                            series = build_series_manual(vals)
                        except Exception:
                            pass

                elif base == "CFROA":
                    series = build_ratio(cfo_s, tas_s)

                elif base == "CFROE":
                    series = build_ratio(cfo_s, teq_s)

                elif base == "CFROIC":
                    if len(cfo_s) and len(teq_s) and len(lt_s):
                        try:
                            yrs = sorted(set(cfo_s.index).intersection(teq_s.index).intersection(lt_s.index))
                            vals = {}
                            for y in yrs:
                                den = float(teq_s.loc[y]) + float(lt_s.loc[y])
                                vals[y] = float(cfo_s.loc[y]) / den if den!=0 else np.nan
                            series = build_series_manual(vals)
                        except Exception:
                            pass

                elif base == "CFPPE":
                    series = build_ratio(cfo_s, fa_s)

                elif base == "GROSS_MGN":
                    if len(rev_s) and len(cogs_s):
                        try:
                            yrs = sorted(set(rev_s.index).intersection(cogs_s.index))
                            vals = {}
                            for y in yrs:
                                gp = float(rev_s.loc[y]) - float(cogs_s.loc[y])
                                den= float(rev_s.loc[y])
                                vals[y] = gp/den if den!=0 else np.nan
                            series = build_series_manual(vals)
                        except Exception:
                            pass

                elif base == "OPER_MGN":
                    series = build_ratio(op_s, rev_s)

                elif base == "EBIT_MGN":
                    series = build_ratio(ebit_s, rev_s)

                elif base == "PTX_MGN":
                    series = build_ratio(pbt_s, rev_s)

                elif base == "OCF_MGN":
                    series = build_ratio(cfo_s, rev_s)

                elif base == "FCF_MGN":
                    if len(cfo_s) and len(cfi_s) and len(rev_s):
                        try:
                            yrs = sorted(set(cfo_s.index).intersection(cfi_s.index).intersection(rev_s.index))
                            vals = {}
                            for y in yrs:
                                fcf = float(cfo_s.loc[y]) - (-float(cfi_s.loc[y]))
                                vals[y] = fcf/float(rev_s.loc[y]) if float(rev_s.loc[y])!=0 else np.nan
                            series = build_series_manual(vals)
                        except Exception:
                            pass

                elif base == "NET_MGN":
                    series = build_ratio(pat_s, rev_s)

                elif base == "TAX_BURDEN":
                    series = build_ratio(pat_s, pbt_s)

                elif base == "INT_BURDEN":
                    series = build_ratio(pbt_s, ebit_s)

                elif base == "SGA_SALES":
                    series = build_ratio(sgna_s, rev_s)

                elif base == "GPROA":
                    if len(rev_s) and len(cogs_s) and len(tas_s):
                        try:
                            yrs = sorted(set(rev_s.index).intersection(cogs_s.index).intersection(tas_s.index))
                            vals = {}
                            for y in yrs:
                                gp = float(rev_s.loc[y]) - float(cogs_s.loc[y])
                                den= float(tas_s.loc[y])
                                vals[y] = gp/den if den!=0 else np.nan
                            series = build_series_manual(vals)
                        except Exception:
                            pass

                elif base == "GPROE":
                    if len(rev_s) and len(cogs_s) and len(teq_s):
                        try:
                            yrs = sorted(set(rev_s.index).intersection(cogs_s.index).intersection(teq_s.index))
                            vals = {}
                            for y in yrs:
                                gp = float(rev_s.loc[y]) - float(cogs_s.loc[y])
                                den= float(teq_s.loc[y])
                                vals[y] = gp/den if den!=0 else np.nan
                            series = build_series_manual(vals)
                        except Exception:
                            pass

                elif base == "GPROIC":
                    if len(rev_s) and len(cogs_s) and len(teq_s) and len(lt_s):
                        try:
                            yrs = sorted(set(rev_s.index).intersection(cogs_s.index).intersection(teq_s.index).intersection(lt_s.index))
                            vals = {}
                            for y in yrs:
                                gp  = float(rev_s.loc[y]) - float(cogs_s.loc[y])
                                den = float(teq_s.loc[y]) + float(lt_s.loc[y])
                                vals[y] = gp/den if den!=0 else np.nan
                            series = build_series_manual(vals)
                        except Exception:
                            pass

            # static latest
            static_val = series.iloc[-1] if len(series) else np.nan

            if fac.endswith("-CHG"):
                row[fac] = compute_prof_change(series, lb_years) if len(series)>=2 else np.nan
            else:
                row[base] = static_val

        all_results[a] = row

    # z-score & composite
    res = pd.DataFrame.from_dict(all_results, orient='index')

    for c in res.columns:
        mean = res[c].mean(skipna=True)
        std  = res[c].std(skipna=True)
        if pd.notna(mean) and pd.notna(std) and std!=0:
            res[c+"-z"] = (res[c]-mean)/std
        else:
            res[c+"-z"] = np.nan

    NEGATIVE_PROBABILITY_FACTORS = [
        "SGA_SALES"
    ]
    
    for f in NEGATIVE_PROBABILITY_FACTORS:
        if f + "-z" in res.columns:
            res[f + "-z"] = -res[f + "-z"]
        if f + "-CHG-z" in res.columns:
            res[f + "-CHG-z"] = -res[f + "-CHG-z"]

    z_cols = [f+"-z" for f in selected_factors if (f+"-z" in res.columns)]
    if len(z_cols):
        res["composite_score"] = res[z_cols].mean(axis=1, skipna=True)
        res = res.sort_values("composite_score", ascending=False)
    else:
        res["composite_score"] = np.nan

    return res


# --------------------------------------------------------------------------------------------------------------------------------

def trim_by_winsor_rank(score_series: pd.Series | pd.DataFrame, pct=0.01):
    """
    Drop tickers whose score is in top pct or bottom pct. Returns pruned index list.
    """
    # If it's a DataFrame with one column, flatten it
    if isinstance(score_series, pd.DataFrame):
        score_series = score_series.iloc[:, 0]

    score_series = score_series.dropna()

    if pct <= 0 or len(score_series) < 3:
        return score_series.index.tolist()

    low_q = score_series.quantile(pct)
    high_q = score_series.quantile(1 - pct)

    if low_q == high_q:
        return score_series.index.tolist()

    keep = score_series[(score_series > low_q) & (score_series < high_q)].index.tolist()

    if len(keep) < 3:
        return score_series.index.tolist()

    return keep


def enter_positions(weights, date_ts):
    """
    weights: series indexed by tickers, can be positive (long) or negative (short). Sum of longs typically 1 or 0.5 etc.
    portfolio_capital: scalar used to size positions for weight*portfolio_capital (if None use self.capital)
    Execution: use 10:00 price; buy integer shares floor(dollars/price). For shorts we sell qty and add proceeds to capital.
    """
    # We will allocate per-ticker capital = abs(weight)*portfolio_capital for both longs and shorts
    tickers = weights.index.tolist()
    entries = []
    for t in tickers:
        w = float(weights.loc[t]) if t in weights.index else 0.0
        if abs(w) < 1e-12:
            continue
        price = get_price_at_time(t, date_ts, hhmm="10:00")
        if price is not None:
            price = price.item()
        if price is None or math.isnan(price) or price <= 0:
            continue
        entries.append((t, float(w), float(price)))
    return entries

def square_off(portfolio, date_ts, hhmm="10:00"):
    """
    Square off a portfolio of entries stored as a list of (ticker, weight, entry_price).
    Compute fractional portfolio return at the given timestamp.

    Returns:
        (portfolio_return, indiv_rets)
        where indiv_rets = [(ticker, weight, realized_return)]
    """
    total = 0.0
    wsum = 0.0
    indiv_rets = []

    for item in portfolio:
        # each item: (ticker, weight, entry_price)
        if len(item) < 3:
            continue

        t, w, entry_price = item
        if abs(w) < 1e-12 or pd.isna(entry_price) or entry_price <= 0:
            continue

        cur_price = get_price_at_time(t, date_ts, hhmm=hhmm)
        if cur_price is not None:
            cur_price = cur_price.item()
        if cur_price is None or math.isnan(cur_price) or cur_price <= 0:
            cur_price = entry_price  # fallback

        # realized return for this ticker
        indiv_ret = (cur_price / entry_price - 1.0) * (1 if w > 0 else -1)

        # store (ticker, weight, realized_return)
        indiv_rets.append((t, float(w), float(indiv_ret)))

        # weighted contribution to portfolio return
        total += abs(w) * indiv_ret
        wsum += abs(w)

    port_ret = total / wsum if wsum > 0 else 0.0
    return port_ret, indiv_rets


import pandas as pd
import numpy as np

def compute_ic(date_ts, indiv_rets, min_n=3, return_diag=False):
    """
    Robust IC computation between weights and realized returns.

    Args:
        date_ts: date/timestamp for the IC record
        indiv_rets: list of (ticker, weight, realized_return) tuples
        min_n: minimum number of non-NaN pairs required
        return_diag: if True, include a 'diag' key with diagnostic info when IC is None

    Returns:
        dict {'date','pearson','spearman','n'} or None if IC cannot be computed.
        If return_diag True, returns {'date', 'pearson','spearman','n','diag'} where diag explains failure.
    """
    if not indiv_rets or len(indiv_rets) == 0:
        if return_diag:
            return {"date": date_ts, "pearson": None, "spearman": None, "n": 0,
                    "diag": "empty_indiv_rets"}
        return None

    tickers = []
    weights = []
    rets = []
    for item in indiv_rets:
        try:
            t = item[0]; w = item[1]; r = item[2]
        except Exception:
            continue
        try:
            wv = abs(float(w)); rv = float(r)
        except Exception:
            continue
        if pd.isna(wv) or pd.isna(rv):
            continue
        tickers.append(str(t))
        weights.append(wv)
        rets.append(rv)

    n = len(weights)
    if n < min_n:
        if return_diag:
            return {"date": date_ts, "pearson": None, "spearman": None, "n": n,
                    "diag": f"n_lt_min_n ({n} < {min_n})", "tickers": tickers}
        return None

    w_s = pd.Series(weights, index=tickers, dtype=float)
    r_s = pd.Series(rets, index=tickers, dtype=float)

    # check for constant inputs (no variance) which make correlation undefined
    def is_constant(series):
        try:
            # require at least two distinct numeric values
            uniq = series.dropna().unique()
            return len(uniq) <= 1
        except Exception:
            # fallback to std check
            try:
                return float(series.std(ddof=0)) == 0.0
            except Exception:
                return True

    if is_constant(w_s) or is_constant(r_s):
        if return_diag:
            reason = "weights_constant" if is_constant(w_s) else ("returns_constant" if is_constant(r_s) else "constant_input")
            return {"date": date_ts, "pearson": None, "spearman": None, "n": n,
                    "diag": reason, "tickers": tickers}
        return None

    # safe correlation calls (pandas), wrapped in try/except to avoid noisy numpy warnings
    try:
        pearson = float(w_s.corr(r_s, method='pearson'))
    except Exception:
        pearson = float('nan')
    try:
        spearman = float(w_s.corr(r_s, method='spearman'))
    except Exception:
        spearman = float('nan')

    res = {"date": date_ts, "pearson": pearson, "spearman": spearman, "n": n}
    if return_diag:
        res["diag"] = None
        res["tickers"] = tickers
    return res



def to_naive(dt):
    t = pd.Timestamp(dt)
    # if it has tz info, drop it
    try:
        if t.tz is not None:
            try:
                return t.tz_convert(None)
            except Exception:
                return t.tz_localize(None)
    except Exception:
        pass
    return t

def run_simulation(sectors, factors, params):
    market_series = fetch_history_for_assets([MARKET_TICKER], START_DATE, END_DATE)
    market_dates = market_series.index.sort_values()
    
    trading_dates = pd.DatetimeIndex(market_dates)
    print(f"Found {len(trading_dates)} trading days between {trading_dates[0].date()} and {trading_dates[-1].date()}")

    TIMES = params
    variants = ["long_equal", "long_score", "ls_equal", "ls_score"]
    portfolio = {}

    for lb_days, reb_days in TIMES:
        for var in variants:
            key = (reb_days, var)
    
            portfolio[key] = {
                "stocks": None,        # previously portfolios[key]
                "dtr": 1,              # previously portfolio_dtr[key]
                "returns": [],         # previously portfolio_returns[key]
                "ic": [],              # previously portfolio_ic[key]
                "reb_days": None   # optional: store rebalance period too
            }

    for trig_date in trading_dates:
        # print(f"--- date {trig_date.date()} ---")

        for lb_days, reb_days in TIMES:
            for var in variants:
                key = (reb_days, var)
                portfolio[key]['dtr'] -= 1
                holdings = portfolio[key]['stocks']

                if holdings is None:
                    continue
                    
                if portfolio[key]['dtr'] <= 0:
                    port_ret, indiv_rets = square_off(holdings, trig_date.date())
                    # print(f"square off done")
                    ret = (trig_date.date(), port_ret)
                    portfolio[key]['returns'].append(ret)

                    ic = compute_ic(trig_date.date(), indiv_rets)
                    portfolio[key]['ic'].append(ic)
                    portfolio[key]['stocks'] = None
            
            need_build = any([portfolio[(reb_days,v)]['dtr'] == 0 for v in variants])

            if need_build:
                assets = get_top100_by_marketcap(trig_date.strftime("%Y-%m-%d"), sectors)
                
                if not assets:
                    print(f"Pipeline returned no assets for {trig_date.date()}, skipping this trigger.")
                    for var in variants:
                        key = (reb_days, var)
                        portfolio[key]['dtr'] = 1
                    continue

                # === Momentum Factors calc (optional) ===
                final_scores_mom = None
                if 'Momentum' in factors:
                    end_dt = pd.Timestamp(trig_date)
                    hist = history(assets, ['close', 'high', 'low'], lb_days+50, '1d', end_dt.strftime("%Y-%m-%d"))
                    market_hist = history([MARKET_TICKER], 'close', lb_days+50, '1d', end_dt.strftime("%Y-%m-%d"))
                    market_close = market_hist.get("close", market_hist)
                
                    ft_raw, last_dates = compute_momentum_factors_timeseries(hist, market_close, lb_days, MONO_WINDOW)
                    mom_factors_to_use = factors['Momentum']
                
                    final_scores_mom, diag = normalize_and_score_momentum_timeseries_by_slope_z(
                        ft_raw, last_dates, mom_factors_to_use,
                        slope_pass=SLOPE_PASS,
                        slope_r2_min=SLOPE_R2_MIN,
                        slope_weight=SLOPE_WEIGHT,
                        slope_clip=SLOPE_CLIP,
                        today_z_clip=TODAY_Z_CLIP,
                        min_valid_frac=MIN_VALID_FRAC,
                        min_factors_frac=MIN_FACTORS_FRAC
                    )
                
                # === Value Factors calc (optional) ===
                final_scores_val = None
                if 'Value' in factors:
                    val_factors_to_use = factors['Value']
                    final_scores_val = normalize_and_score_value(assets, val_factors_to_use, trig_date.date())

                # === Growth Factors calc (optional) ===
                final_scores_growth = None
                if 'Growth' in factors:
                    growth_factors_to_use = factors['Growth']
                    # lb_days is our lb_years
                    final_scores_growth = normalize_and_score_growth(
                        assets=assets,
                        sectors=sectors,
                        selected_factors=growth_factors_to_use,
                        lb_years=lb_days,                    # <= as requested
                        dt=trig_date.date(),
                        hhmm="10:00"                         # adjust if you use a different snapshot time
                    )

                # === Liquidity Factors calc (optional) ===
                final_scores_liq = None
                if 'Liquidity' in factors:
                    liq_factors_to_use = factors['Liquidity']
                    final_scores_liq = normalise_and_score_liquidity(
                        assets=assets,
                        selected_factors=liq_factors_to_use,
                        lb_days=lb_days,
                        dt=trig_date.date()
                    )

                # === Management Factors calc (optional) ===
                final_scores_management = None
                if 'Management' in factors:
                    management_factors_to_use = factors['Management']
                    final_scores_management = normalize_and_score_management(
                        assets=assets,
                        selected_factors=management_factors_to_use,
                        lb_years=lb_days,                    # <= as requested
                        dt=trig_date.date(),
                        hhmm="10:00"                         # adjust if you use a different snapshot time
                    )

                # === Volatility Factors calc (optional) ===
                final_scores_volatility = None
                if 'Volatility' in factors:
                    volatility_factors_to_use = factors['Volatility']
                    final_scores_volatility = normalize_and_score_volatility(
                        assets=assets,
                        selected_factors=volatility_factors_to_use,
                        lb_days=lb_days,                    # <= as requested
                        dt=trig_date.date(),
                        hhmm="10:00"                         # adjust if you use a different snapshot time
                    )

                # === Technical Factors calc (optional) ===
                final_scores_technical = None
                if 'Technical' in factors:
                    technical_factors_to_use = factors['Technical']
                    final_scores_technical = normalize_and_score_technical(
                        assets=assets,
                        selected_factors=technical_factors_to_use,
                        lb_days=lb_days,                    # <= as requested
                        dt=trig_date.date(),
                        hhmm="10:00"                         # adjust if you use a different snapshot time
                    )

                # === Market Sensitivity Factors calc (optional) ===
                final_scores_market_sensitivity = None
                if 'Market_Sensitivity' in factors:
                    market_sensitivity_factors_to_use = factors['Market_Sensitivity']
                    final_scores_market_sensitivity = normalize_and_score_market_sensitivity(
                        assets=assets,
                        selected_factors=market_sensitivity_factors_to_use,
                        lb_days=lb_days,                    # <= as requested
                        dt=trig_date.date(),
                        hhmm="10:00"                         # adjust if you use a different snapshot time
                    )

                # === Efficiency Factors calc (optional) ===
                final_scores_efficiency = None
                if 'Efficiency' in factors:
                    efficiency_factors_to_use = factors['Efficiency']
                    final_scores_efficiency = normalize_and_score_efficiency(
                        assets=assets,
                        selected_factors=efficiency_factors_to_use,
                        lb_years=lb_days,                    # <= as requested
                        dt=trig_date.date(),
                    )

                # === Quality Factors calc (optional) ===
                final_scores_quality = None
                if 'Quality' in factors:
                    quality_factors_to_use = factors['Quality']
                    final_scores_quality = normalize_and_score_quality(
                        assets=assets,
                        selected_factors=quality_factors_to_use,
                        lb_years=lb_days,                    # <= as requested
                        dt=trig_date.date(),
                    )

                # === Solvency Factors calc (optional) ===
                final_scores_solvency = None
                if 'Solvency' in factors:
                    solvency_factors_to_use = factors['Solvency']
                    final_scores_solvency = normalize_and_score_solvency(
                        assets=assets,
                        selected_factors=solvency_factors_to_use,
                        lb_years=lb_days,                    # <= as requested
                        dt=trig_date.date(),
                    )

                # === Profitability Factors calc (optional) ===
                final_scores_profitability = None
                if 'Profitability' in factors:
                    profitability_factors_to_use = factors['Profitability']
                    final_scores_profitability = normalize_and_score_profitability(
                        assets=assets,
                        selected_factors=profitability_factors_to_use,
                        lb_years=lb_days,                    # <= as requested
                        dt=trig_date.date(),
                    )



                # === Combine whatever factor scores exist ===
                score_blocks = {}

                if isinstance(final_scores_mom, pd.DataFrame) and 'composite_score' in final_scores_mom.columns:
                    score_blocks['Momentum'] = final_scores_mom['composite_score']

                if isinstance(final_scores_val, pd.DataFrame) and 'composite_score' in final_scores_val.columns:
                    score_blocks['Value'] = final_scores_val['composite_score']

                if isinstance(final_scores_growth, pd.DataFrame) and 'composite_score' in final_scores_growth.columns:
                    score_blocks['Growth'] = final_scores_growth['composite_score']

                if isinstance(final_scores_liq, pd.DataFrame) and 'composite_score' in final_scores_liq.columns:
                    score_blocks['Liquidity'] = final_scores_liq['composite_score']

                if isinstance(final_scores_management, pd.DataFrame) and 'composite_score' in final_scores_management.columns:
                    score_blocks['Management'] = final_scores_management['composite_score']

                if isinstance(final_scores_volatility, pd.DataFrame) and 'composite_score' in final_scores_volatility.columns:
                    score_blocks['Volatility'] = final_scores_volatility['composite_score']

                if isinstance(final_scores_technical, pd.DataFrame) and 'composite_score' in final_scores_technical.columns:
                    score_blocks['Technical'] = final_scores_technical['composite_score']

                if isinstance(final_scores_market_sensitivity, pd.DataFrame) and 'composite_score' in final_scores_market_sensitivity.columns:
                    score_blocks['Market_Sensitivity'] = final_scores_market_sensitivity['composite_score']

                if isinstance(final_scores_efficiency, pd.DataFrame) and 'composite_score' in final_scores_efficiency.columns:
                    score_blocks['Efficiency'] = final_scores_efficiency['composite_score']

                if isinstance(final_scores_quality, pd.DataFrame) and 'composite_score' in final_scores_quality.columns:
                    score_blocks['Quality'] = final_scores_quality['composite_score']

                if isinstance(final_scores_solvency, pd.DataFrame) and 'composite_score' in final_scores_solvency.columns:
                    score_blocks['Solvency'] = final_scores_solvency['composite_score']

                if isinstance(final_scores_profitability, pd.DataFrame) and 'composite_score' in final_scores_profitability.columns:
                    score_blocks['Profitability'] = final_scores_profitability['composite_score']

                if len(score_blocks) == 0:
                    print("⚠️ No factor groups (Momentum/Value/Growth/Liquidity/Management/Volatility/Technical) available — skipping combination.")
                    final_scores = pd.DataFrame(index=assets, columns=['combined_score'])
                    final_scores['combined_score'] = np.nan
                    continue
                else:
                    combined = pd.DataFrame(score_blocks, index=assets)
                    combined['combined_score'] = combined.mean(axis=1, skipna=True)
                    combined = combined[['combined_score']]  # keep only the final combined column
                    combined = combined.sort_values('combined_score', ascending=False)

                    keep_tickers = trim_by_winsor_rank(combined, pct=WINSORIZE_PCT)
                    final_scores = combined.loc[combined.index.intersection(keep_tickers)].copy()
                    final_scores = final_scores.sort_values('combined_score', ascending=False)

                final_scores = final_scores.fillna(0)

                n_univ = final_scores.shape[0]
                if n_univ == 0:
                    print(f"{trig_date.date()}: No tickers after trimming")
                    return

                # === Final df from which top and bottom n are being picked ===

                top_ticks = final_scores.index[:FIXED_N_SELECTION].tolist()
                bottom_ticks = final_scores.index[-FIXED_N_SELECTION:].tolist()
                
                # top and bottom score values (as lists, if needed)
                ts = (
                    final_scores.loc[top_ticks, 'combined_score']
                    .fillna(0)
                    .tolist()
                    if top_ticks else []
                )
                
                bs = (
                    final_scores.loc[bottom_ticks, 'combined_score']
                    .fillna(0)
                    .tolist()
                    if bottom_ticks else []
                )
                
                # === Equal-weight Long ===
                w_long_equal = pd.Series(0.0, index=final_scores.index)
                if top_ticks:
                    w_long_equal.loc[top_ticks] = 1.0 / len(top_ticks)
                
                # === Score-weighted Long ===
                w_long_score = pd.Series(0.0, index=final_scores.index)
                if top_ticks:
                    top_scores = final_scores.loc[top_ticks, 'combined_score']
                    total_top = top_scores.sum()
                    if total_top > 0:
                        w_long_score.loc[top_scores.index] = top_scores / total_top
                    else:
                        w_long_score.loc[top_ticks] = 1.0 / len(top_ticks)
                
                # === Long-Short Equal-weight (0.5 long, -0.5 short) ===
                w_ls_equal = pd.Series(0.0, index=final_scores.index)
                if top_ticks:
                    w_ls_equal.loc[top_ticks] = 0.5 / len(top_ticks)
                if bottom_ticks:
                    w_ls_equal.loc[bottom_ticks] = -0.5 / len(bottom_ticks)
                
                # === Long-Short Score-weighted ===
                w_ls_score = pd.Series(0.0, index=final_scores.index)
                if top_ticks:
                    top_scores = final_scores.loc[top_ticks, 'combined_score']
                    total_top = top_scores.sum()
                    if total_top > 0:
                        w_ls_score.loc[top_scores.index] = 0.5 * (top_scores / total_top)
                    else:
                        w_ls_score.loc[top_ticks] = 0.5 / len(top_ticks)
                
                if bottom_ticks:
                    bottom_scores = final_scores.loc[bottom_ticks, 'combined_score']
                    # treat lower scores as worse → larger short weight
                    max_score = final_scores['combined_score'].max()
                    bottom_magnitudes = (max_score - bottom_scores).clip(lower=0.0)
                    total_bottom = bottom_magnitudes.sum()
                    if total_bottom > 0:
                        w_ls_score.loc[bottom_magnitudes.index] = -0.5 * (bottom_magnitudes / total_bottom)
                    else:
                        w_ls_score.loc[bottom_ticks] = -0.5 / len(bottom_ticks)
                
                # === Store all portfolios ===
                for var, weights, scores in [
                    ("long_equal", w_long_equal, ts),
                    ("long_score", w_long_score, ts),
                    ("ls_equal", w_ls_equal, ts + bs),
                    ("ls_score", w_ls_score, ts + bs)
                ]:
                    key = (reb_days, var)
                    port = enter_positions(weights, trig_date.date())
                    portfolio[key]['stocks'] = port
                    portfolio[key]['dtr'] = reb_days
                    # print(f"Built portfolio {port}")


    # Step 21: After loop over monthly triggers, square off all remaining portfolios
    final_results = {}
    final_date = trading_dates[-1] if len(trading_dates) else trading_dates[-1]
    for key, port in list(portfolio.items()):
        if port['stocks'] is None:
            # if it's None it means it was just marked for rebuild and not yet rebuilt; skip
            continue
        port_ret, indiv_rets = square_off(port['stocks'], final_date.date())
        # print(f"Final square-off {key} at {final_date.date()}")
        ret = (trig_date.date(), port_ret)
        portfolio[key]['returns'].append(ret)

        ic = compute_ic(final_date.date(), indiv_rets)
        portfolio[key]['ic'].append(ic)
        portfolio[key]['stocks'] = None

    
    # Return results dictionary (unchanged keys)
    return {
        "portfolio": portfolio,
        "trading_dates": trading_dates,
        "market_series": market_series,
        "variants": variants,
    }

print("Done")

# --------------------------------------------------------------------------------------------------------------------------------




# -------------------- Cleaned output & plotting helpers --------------------
import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

KOLKATA_TZ = "Asia/Kolkata"

def ensure_ts_kolkata(ts):
    """
    Ensure a pd.Timestamp `ts` is timezone-aware in Asia/Kolkata.
    If ts already tz-aware -> convert to KOLKATA_TZ.
    If tz-naive -> localize to KOLKATA_TZ.
    """
    t = pd.Timestamp(ts)
    # pd.Timestamp always has .tz attribute, but guard just in case
    try:
        tzinfo = t.tz
    except Exception:
        tzinfo = None

    if tzinfo is None:
        try:
            return t.tz_localize(KOLKATA_TZ)
        except Exception:
            # fallback: return naive timestamp (should rarely happen)
            return t
    else:
        try:
            return t.tz_convert(KOLKATA_TZ)
        except Exception:
            # if conversion fails, attempt to localize (last-resort)
            try:
                return t.tz_localize(KOLKATA_TZ)
            except Exception:
                return t

def ensure_index_kolkata(idx):
    """
    Ensure a DatetimeIndex (or list-like) becomes tz-aware Asia/Kolkata.
    Returns pd.DatetimeIndex with tz=KOLKATA_TZ.
    """
    out = []
    for d in idx:
        try:
            out.append(ensure_ts_kolkata(d))
        except Exception:
            # last-resort: coerce via pandas to_datetime then localize/convert
            try:
                tt = pd.to_datetime(d)
                try:
                    if tt.tz is None:
                        tt = tt.tz_localize(KOLKATA_TZ)
                    else:
                        tt = tt.tz_convert(KOLKATA_TZ)
                except Exception:
                    # if conversion/localize fails, just attempt to localize
                    try:
                        tt = tt.tz_localize(KOLKATA_TZ)
                    except Exception:
                        pass
                out.append(tt)
            except Exception:
                out.append(pd.Timestamp(d))
    return pd.DatetimeIndex(out)

def naive_index_to_kolkata(s):
    """
    Convert Series/DataFrame index to tz-aware Asia/Kolkata.
    Returns a copy if index exists; otherwise returns original object.
    """
    try:
        idx = s.index
    except Exception:
        # object has no index attribute
        return s

    try:
        new_idx = ensure_index_kolkata(idx)
        s_copy = s.copy()
        s_copy.index = new_idx
        return s_copy
    except Exception:
        try:
            s_copy = s.copy()
            s_copy.index = pd.to_datetime(s_copy.index)
            s_copy.index = ensure_index_kolkata(s_copy.index)
            return s_copy
        except Exception:
            return s


def to_naive(dt):
    
    """
    Convert a timestamp to tz-naive (drop tz). Avoids getattr.
    """
    t = pd.Timestamp(dt)
    try:
        if t.tz is not None:
            try:
                # convert to naive by removing tz info, keeping the same wall time
                return t.tz_convert(None)
            except Exception:
                try:
                    return t.tz_localize(None)
                except Exception:
                    # best-effort fallback
                    return pd.Timestamp(t.replace(tzinfo=None))
    except Exception:
        pass
    return t

# normalize index to tz-naive datetimes
def naive_index(s: pd.Series) -> pd.Series:
    idx = []
    for d in s.index:
        t = pd.Timestamp(d)
        try:
            if t.tz is not None:
                t = t.tz_convert(None)
        except Exception:
            try:
                t = t.tz_localize(None)
            except Exception:
                pass
        idx.append(t)
    s.index = pd.DatetimeIndex(idx)
    return s

def fmt_abs_pct(abs_val, pct_val):
    """
    Format absolute and percent values into a readable string.
    Example: 1,234,567 (+2.45%)
    """
    try:
        if abs_val is None or pd.isna(abs_val):
            return ""
        return f"{abs_val:,.0f} ({pct_val:+.2f}%)"
    except Exception:
        return ""

def qfmt(qdict):
    """
    Format quantiles nicely for IC summary.
    """
    if not qdict:
        return ""
    parts = []
    for k, v in qdict.items():
        try:
            parts.append(f"{int(k*100)}%:{v:.4f}")
        except Exception:
            pass
    return ", ".join(parts)

def market_values_for_dates(market_close, dates_index, start_capital):
    """
    market_close: pd.Series of raw prices (index may be tz-naive or tz-aware)
    dates_index: pd.DatetimeIndex (may be tz-naive or tz-aware) -> will be converted to Kolkata
    """
    # ensure market_close is a Series and tz-aware
    if isinstance(market_close, (pd.DataFrame, dict)):
        # try to extract a single column/series
        try:
            market_close = market_close['close'] if 'close' in market_close else next(iter(market_close.values()))
        except Exception:
            market_close = pd.Series(market_close)

    if not isinstance(market_close, pd.Series):
        market_close = pd.Series(market_close)

    mc = naive_index_to_kolkata(market_close)

    # ensure dates_index is Kolkata tz-aware
    dates_index_k = ensure_index_kolkata(dates_index)

    if mc is None or mc.empty:
        return pd.Series([start_capital]*len(dates_index_k), index=dates_index_k)

    # find base price at or before first_date
    first_date = dates_index_k[0]
    mask_base = mc.index <= first_date
    if mask_base.any():
        base_price = mc.loc[mask_base].iloc[-1]
    else:
        base_price = mc.iloc[0]

    vals = []
    for dt in dates_index_k:
        mask = mc.index <= dt
        if mask.any():
            p = mc.loc[mask].iloc[-1]
        else:
            p = base_price
        vals.append(start_capital * (p / base_price))
    return pd.Series(vals, index=dates_index_k)

def build_series_from_portfolio(portfolio, first_trigger, initial_capital):
    """
    Build tz-aware Asia/Kolkata cumulative capital series per portfolio key.
    Ensures all created timestamps are tz-aware in Kolkata.
    """
    series_by_key = {}
    for key, port in portfolio.items():
        ret_list = port.get('returns', [])
        if not ret_list:
            # single-point series at first_trigger localized to Kolkata
            ft = ensure_ts_kolkata(first_trigger)
            series_by_key[key] = pd.Series([initial_capital], index=pd.DatetimeIndex([ft]))
            continue

        # Normalize and sort
        norm = [(ensure_ts_kolkata(d), float(r)) for (d, r) in ret_list]
        norm.sort(key=lambda x: x[0])

        dates = [ensure_ts_kolkata(first_trigger)] + [d for (d, _) in norm]
        vals = [float(initial_capital)]
        cur = float(initial_capital)
        for (d, r) in norm:
            cur = cur * (1.0 + r)
            vals.append(cur)

        # Now dates are tz-aware; safe to build DatetimeIndex
        try:
            ser = pd.Series(vals, index=pd.DatetimeIndex(dates)).sort_index()
        except Exception:
            # if something weird, coerce via ensure_index_kolkata
            idx = ensure_index_kolkata(dates)
            ser = pd.Series(vals, index=idx).sort_index()

        series_by_key[key] = ser
    return series_by_key

def build_table_df_for_lookback(series_by_key, reb_days, table_vars, market_close, first_trigger, initial_capital):
    """
    Same as earlier helper but ensures the returned DataFrame index is tz-aware (Asia/Kolkata)
    """
    # collect union of dates across variants
    all_dates = pd.DatetimeIndex([])
    for v in table_vars:
        ser = series_by_key.get((reb_days, v))
        if ser is not None:
            all_dates = all_dates.union(ser.index)
    if all_dates.empty:
        all_dates = pd.DatetimeIndex([ensure_ts_kolkata(first_trigger)])
    all_dates = ensure_index_kolkata(all_dates.sort_values())

    table_df = pd.DataFrame(index=all_dates)
    for v in table_vars:
        ser = series_by_key.get((reb_days, v))
        if ser is None:
            table_df[v] = pd.NA
        else:
            # align and forward-fill
            ser2 = ser.reindex(all_dates).ffill()
            # ensure ser2 index is tz-aware Kolkata
            ser2.index = ensure_index_kolkata(ser2.index)
            table_df[v] = ser2

    # add NIFTY column aligned to same dates (market_close may be naive/aware)
    nifty_series = market_values_for_dates(market_close, all_dates, start_capital=initial_capital)
    table_df["NIFTY"] = nifty_series
    return table_df

# Robust IC summarizer (keeps same stats as you used)
def summarize_ic_records(records):
    if not records:
        return None
    clean = []
    for r in records:
        if not isinstance(r, dict):
            continue
        if ('pearson' not in r) and ('spearman' not in r):
            continue
        clean.append(r)
    if not clean:
        return None
    df = pd.DataFrame(clean)
    if 'date' in df.columns:
        try:
            df['date'] = pd.to_datetime(df['date'])
        except Exception:
            pass
    mask_usable = df[['pearson','spearman']].notna().any(axis=1) if {'pearson','spearman'}.issubset(df.columns) else df.notna().any(axis=1)
    df = df[mask_usable].copy()
    if df.empty:
        return None

    def stats_from_series_col(colname):
        if colname not in df.columns:
            return {"n": 0, "mean": None, "std": None, "tstat": None, "q": {}}
        s = df[colname].dropna().astype(float)
        if s.empty:
            return {"n": 0, "mean": None, "std": None, "tstat": None, "q": {}}
        n = len(s)
        mean = s.mean()
        std = s.std(ddof=1) if n > 1 else 0.0
        tstat = mean / (std / math.sqrt(n)) if (n > 1 and std > 0) else (float('nan') if n>0 else None)
        q = s.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).to_dict()
        return {"n": n, "mean": mean, "std": std, "tstat": tstat, "q": q}

    p_stats = stats_from_series_col('pearson')
    s_stats = stats_from_series_col('spearman')
    return {"pearson": p_stats, "spearman": s_stats, "raw_df": df}

# Collect percent-return series (since start) for heatmap from per-variant series
def collect_heatmap_series(series_by_key, reb_days: int, table_vars, all_dates: pd.DatetimeIndex):
    collected = {}
    for v in table_vars:
        ser = series_by_key.get((reb_days, v))
        if ser is None or ser.empty:
            continue
        aligned = ser.reindex(all_dates).ffill()
        pct = (aligned / aligned.iloc[0] - 1.0).rename(f"Reb{reb_days}-{v}")
        collected[pct.name] = pct
    return collected

# Plot heatmap using matplotlib (no seaborn)
def plot_heatmap_from_series_dict(series_dict, title="Returns Correlation Heatmap"):
    """
    Plot correlation heatmap from multiple return series.
    Green = high correlation (+1), Red = low/negative (-1).
    """
    if not series_dict:
        print("No series for heatmap.")
        return

    # union of all date indices
    all_dates_union = pd.DatetimeIndex(sorted(set().union(*[s.index for s in series_dict.values()])))
    aligned = {}
    for name, s in series_dict.items():
        try:
            aligned[name] = s.reindex(all_dates_union).ffill().values
        except Exception:
            aligned[name] = np.full(len(all_dates_union), np.nan)

    aligned_df = pd.DataFrame(aligned, index=all_dates_union)
    corr = aligned_df.corr(method="pearson")

    plt.figure(figsize=(max(6, len(corr)/2), max(6, len(corr)/2)))
    # RdYlGn_r means reversed — green is high, red is low
    im = plt.imshow(corr.values, cmap="RdYlGn", aspect="equal",
                    interpolation="nearest", vmin=-1, vmax=1)
    plt.colorbar(im, fraction=0.046, pad=0.04, label="Correlation")
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
    plt.yticks(range(len(corr.index)), corr.index)
    plt.title(title, pad=10)
    plt.tight_layout()
    plt.show()

    print("\nCorrelation matrix (rounded):")
    print(corr.round(4))


# -------------------- Main printing/plotting loop (uses helpers) --------------------
def print_and_plot_all(PORTFOLIO_TYPES, run_simulation_func, INITIAL_CAPITAL, PLOT=True):
    heatmap_series_dict = {}  # collector across all portfolio types

    for type_idx, (sectors, factors, params) in enumerate(PORTFOLIO_TYPES):
        print(f"\n\n===== Portfolio Type #{type_idx} >>> Sectors: {sectors}, Factors: {factors}, Params: {params} =====\n")

        results = run_simulation_func(sectors, factors, params)

        portfolio = results["portfolio"]
        trading_dates = results["trading_dates"]
        market_series = results["market_series"]
        variants = results["variants"]

        if len(trading_dates) == 0:
            raise ValueError("monthly_triggers is empty; cannot plot.")
        first_trigger = pd.Timestamp(trading_dates.min())

        # canonicalize market_close into a pd.Series of closes (if possible)
        market_close = None
        try:
            if isinstance(market_series, pd.DataFrame):
                market_close = market_series['close'] if 'close' in market_series.columns else market_series.iloc[:, 0]
            elif isinstance(market_series, pd.Series):
                market_close = market_series
            elif isinstance(market_series, dict):
                market_close = market_series.get('close') or next(iter(market_series.values()))
            else:
                market_close = pd.Series(market_series)
        except Exception:
            market_close = pd.Series(market_series)

        try:
            market_close.index = pd.to_datetime(market_close.index)
        except Exception:
            pass

        try:
            market_close = naive_index(market_close.copy())
        except Exception:
            pass

        # build series
        series_by_key = build_series_from_portfolio(portfolio, first_trigger, INITIAL_CAPITAL)

        # For each lookback/rebalance pair:
        for lb_days, reb_days in params:
            table_vars = ["long_equal", "long_score", "ls_equal", "ls_score"]
            table_df = build_table_df_for_lookback(series_by_key, reb_days, table_vars, market_close, first_trigger, INITIAL_CAPITAL)

            # percent returns since start
            pct_df = (table_df / table_df.iloc[0] - 1.0) * 100.0

            # pretty formatted table (Date + cols)
            pretty = pd.DataFrame(index=table_df.index, columns=table_df.columns, dtype="O")
            for col in table_df.columns:
                for idx in table_df.index:
                    a = table_df.loc[idx, col]
                    p = pct_df.loc[idx, col]
                    pretty.loc[idx, col] = fmt_abs_pct(a, p) if pd.notna(a) else ""

            # Print header
            print(f"\n--- Reb {reb_days} days | Lookback {lb_days} days | Rows: {len(table_df.index)} ---")
            header = ["Date"] + list(pretty.columns)
            print(" | ".join(header))
            for idx, row in pretty.iterrows():
                row_vals = [str(idx.date())] + [row[c] if (row[c] is not None) else "" for c in pretty.columns]
                print(" | ".join(row_vals))

            # ---- Performance metrics for this lookback-rebalance ----
            print(f"\n=== Performance (Beta, Alpha, Sharpe) for Reb {reb_days} days ===")
            
            # NIFTY % since start
            nifty_pct = (table_df["NIFTY"] / table_df["NIFTY"].iloc[0] - 1.0)
            
            for v in table_vars:
                ser = table_df[v]
                if ser.isna().all():
                    print(f"  {v:12s}: no data")
                    continue
            
                pct = (ser / ser.iloc[0] - 1.0)          # cumulative %
                daily_ret = pct.diff().dropna()          # daily returns
                nifty_daily = nifty_pct.diff().dropna()
            
                # Sharpe
                if daily_ret.std() > 0:
                    sharpe = daily_ret.mean() / daily_ret.std() * np.sqrt(252)
                else:
                    sharpe = float("nan")
            
                # Beta
                if nifty_daily.std() > 0:
                    beta = np.cov(daily_ret, nifty_daily)[0][1] / (nifty_daily.var())
                else:
                    beta = float("nan")
            
                # Alpha (annualized Jensen’s alpha) assuming rf=0
                if beta == beta:     # not NaN
                    # portfolio daily – beta*NIFTY daily
                    alpha_daily = (daily_ret - beta * nifty_daily).mean()
                    alpha_annual = alpha_daily * 252
                else:
                    alpha_annual = float("nan")
            
                print(f"  {v:12s} | Beta={beta:.3f} | Alpha={alpha_annual:.3f} | Sharpe={sharpe:.3f}")


            # Print IC summaries
            print(f"\n=== IC summary for Reb {reb_days} days ===")
            for v in table_vars:
                key = (reb_days, v)
                recs = portfolio.get(key, {}).get('ic', [])
                if not recs:
                    print(f"  {v:12s}: no IC records")
                    continue
                summary = summarize_ic_records(recs)
                if summary is None:
                    print(f"  {v:12s}: no usable IC data")
                    continue
                p = summary['pearson']; s = summary['spearman']
                def qfmt(qdict):
                    if not qdict:
                        return ""
                    return ", ".join([f"{int(k*100)}%:{v:.4f}" for k, v in qdict.items()])
                mean_s = "" if s["mean"] is None else f"{s['mean']:.4f}"
                std_s  = "" if s["std"] is None else f"{s['std']:.4f}"
                t_s    = "" if s["tstat"] is None else f"{s['tstat']:.2f}"
                print(f"  {v:12s} | N={p['n']:3d} | Pearson mean={p['mean']:.4f} std={p['std']:.4f} t={p['tstat']:.2f} | quantiles: {qfmt(p['q'])} | Spearman mean={mean_s} std={std_s} t={t_s}")

            # plotting section (portfolio values + NIFTY)
            if PLOT:
                plt.figure(figsize=(9,5))
                plotted = False
                for v in table_vars:
                    key = (reb_days, v)
                    s = series_by_key.get(key)
                    if s is None or len(s) == 0:
                        continue
                    # plot cumulative capital
                    plt.plot(s.index, s.values, marker='o', label=f"{v}")
                    plotted = True

                    # collect percent series for heatmap
                    pct_series = (s.reindex(table_df.index).ffill() / s.reindex(table_df.index).ffill().iloc[0] - 1.0).rename(f"Type{type_idx}-Reb{reb_days}-{v}")
                    heatmap_series_dict[pct_series.name] = pct_series

                if plotted:
                    market_ser = market_values_for_dates(market_close, table_df.index, start_capital=INITIAL_CAPITAL)
                    plt.plot(market_ser.index, market_ser.values, linestyle=':', marker='s', label="NIFTY")
                    plt.title(f"Reb {reb_days}d : variants (start={INITIAL_CAPITAL:,} on {first_trigger.date()})")
                    plt.ylabel("Portfolio value")
                    plt.grid(True); plt.legend(); plt.tight_layout(); plt.show()

    # After finishing all portfolio types: heatmap
    if heatmap_series_dict:
        print("\n\n=== Building cross-portfolio returns correlation heatmap ===")
        plot_heatmap_from_series_dict(heatmap_series_dict, title="Cross-Portfolio Percent-Return Correlation Heatmap")
    else:
        print("No portfolio series collected for heatmap.")

# -------------------- Usage --------------------
# Call print_and_plot_all(PORTFOLIO_TYPES, run_simulation, INITIAL_CAPITAL, PLOT=True)
# Example:
print_and_plot_all(PORTFOLIO_TYPES, run_simulation, INITIAL_CAPITAL, PLOT=True)
