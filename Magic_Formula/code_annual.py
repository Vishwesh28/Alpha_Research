from blueshift.pipeline import Pipeline
from blueshift.pipeline.data import AnnualFundamental, EquityPricing
from blueshift.api import (
    order_target_percent, schedule_function, square_off, get_open_positions,
    symbol, date_rules, time_rules, get_datetime, attach_pipeline, pipeline_output, record
)
from blueshift.protocol import FundamentalColumns as fc
import pandas as pd
import numpy as np

# ----------------- SCHEDULING -----------------
def initialize(context):
    # all config on context
    context.TOP_UNIVERSE = 200        
    context.TOP_N = 25                 # final portfolio size
    context.PE_MIN = 5                 # filter: PE > 5 (strict)
    context.ROC_MIN = 0.25
    context.REBAL_HOUR_AFTER_OPEN = 1  # schedule gate time

    context.MON_Entered = None

    attach_pipeline(make_screener(context), name='my_screener')

    schedule_function(
        exiting,
        date_rules.month_start(days_offset=0),                          # first market day of month
        time_rules.market_open(hours=context.REBAL_HOUR_AFTER_OPEN)
    )

    # first trading day of every month, run at (open + Xh); gate to June inside the function
    schedule_function(
        run_magic_formula_annual,
        date_rules.month_start(days_offset=1),                          # first market day of month
        time_rules.market_open(hours=context.REBAL_HOUR_AFTER_OPEN)
    )
    # Scheduling per Blueshift/TARK date_rules & time_rules. (See docs.) :contentReference[oaicite:0]{index=0}

# ----------------- PIPELINE -----------------
def make_screener(context):
    pipe = Pipeline()
    shares = AnnualFundamental.number_of_shares.latest
    pipe.add(shares, 'shares')
    pipe.set_screen(shares.notnull())
    return pipe

def screener(context, data):
    df = pipeline_output('my_screener').dropna()
    df['close'] = [ data.current(asset, 'close') for asset in df.index ]
    df['market_cap'] = pd.to_numeric(df['shares'] * df['close'], errors='coerce')
    df = df.dropna(subset=['market_cap', 'close'])
    top = df.nlargest(context.TOP_UNIVERSE, 'market_cap')
    return top

def compute_magic_formula_ranking(context, data):
    # 1) Universe
    uni_df = screener(context, data)
    universe = uni_df.index.tolist()
    print(f"Universe after market cap filter {len(universe)}")
    if not universe:
        return

    # 2) Pull ANNUAL fundamentals (latest) + price
    metrics = [
        fc.Annual.ebit,
        fc.Annual.ev,
        fc.Annual.current_assets,
        fc.Annual.current_liabilities,
        fc.Annual.cash,
        fc.Annual.fixed_assets,
        fc.Ratios.eps
    ]
    fdict = data.fundamentals(universe, metrics, 1, 'A')  # dict[asset] -> DataFrame(1 x cols)
    # Data API can return missing/partial frames — always check. :contentReference[oaicite:1]{index=1}
    prices = uni_df['close']

    # 3) Build raw table
    rows = []
    for asset in universe:
        df = fdict.get(asset)
        if df is None or df.empty:
            continue
        r = df.iloc[-1]
        rows.append({
            'asset': asset,
            'ebit': float(r.get('ebit', np.nan)),
            'ev': float(r.get('ev', np.nan)),
            'current_assets': float(r.get('current_assets', np.nan)),
            'current_liabilities': float(r.get('current_liabilities', np.nan)),
            'cash': float(r.get('cash', np.nan)),
            'fixed_assets': float(r.get('fixed_assets', np.nan)),
            'eps': float(r.get('eps', np.nan)),
            'price': float(prices.get(asset, np.nan)),
        })
    raw = pd.DataFrame(rows).set_index('asset')
    print(f"raw table {len(raw)}")

    # 4) STRICT NaN hygiene — drop any row with missing inputs BEFORE calculations
    need_cols = ['ebit','ev','current_assets','current_liabilities','cash','fixed_assets','eps','price']
    raw = raw.dropna(subset=need_cols, how='any')
    print(f"raw after droping na {len(raw)}")
    if raw.empty:
        return

    # 5) PE first (annual EPS proxy; TTM if your feed exposes it)
    raw['pe'] = raw['price'] / raw['eps']
    # keep only PE > threshold BEFORE ranking (your requirement)
    raw = raw[raw['pe'] > context.PE_MIN]
    print(f"raw after PE filter {len(raw)}")
    if raw.empty:
        return

    # 6) Magic Formula metrics
    nwc = (raw['current_assets'] - raw['cash']) - raw['current_liabilities']
    cap_employed = nwc + raw['fixed_assets']

    # Avoid divide-by-zero; since NaNs were purged, just require positive denominators
    cap_employed = cap_employed.replace([np.inf, -np.inf], np.nan)
    raw = raw[(cap_employed > 0) & (raw['ev'] > 0)]
    if raw.empty:
        return

    raw['ey']  = raw['ebit'] / raw['ev']             # Earnings Yield
    raw['roc'] = raw['ebit'] / cap_employed          # Return on Capital

    raw = raw[raw['roc'] > 0.25]
    print(f"raw after ROC filter {len(raw)}")
    if raw.empty:
        return

    # 7) Ranking (desc on EY, desc on ROC)
    raw['rank_ey']  = (-raw['ey']).rank(method='min')
    raw['rank_roc'] = (-raw['roc']).rank(method='min')
    raw['comb_rank'] = raw['rank_ey'] + raw['rank_roc']

    picks = raw.sort_values('comb_rank').head(context.TOP_N)
    target_assets = picks.index.tolist()
    print(f"Assets final ({len(target_assets)}): {target_assets}")

    return target_assets

# ----------------- Exit -----------------

def exiting(context, data):
    now = get_datetime()

    if context.MON_Entered is None:
        context.MON_Entered = now.month
        return

    
    if now.month != context.MON_Entered:
        return  # only act on June
        
    for asset, pos in get_open_positions().items():
        order_target_percent(asset, 0)

# ----------------- STRATEGY -----------------
def run_magic_formula_annual(context, data):
    now = get_datetime()
    if now.month != context.MON_Entered:
        return  # only act on June

    target_assets = compute_magic_formula_ranking(context, data)
    if not target_assets:
        return

    w = 1.0 / len(target_assets)

    for a in target_assets:
        order_target_percent(a, w)






        