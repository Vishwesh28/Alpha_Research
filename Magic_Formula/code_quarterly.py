
from blueshift.pipeline import Pipeline
from blueshift.pipeline.data import AnnualFundamental, EquityPricing
from blueshift.api import (
    order_target_percent, order_target_value, schedule_function, get_open_positions,
    symbol, date_rules, time_rules, get_datetime, attach_pipeline, pipeline_output, record
)
from blueshift.protocol import FundamentalColumns as fc
import pandas as pd
import numpy as np

# ----------------- CONFIG & SCHEDULING -----------------
def initialize(context):
    # Universe / MF config
    context.TOP_UNIVERSE = 200
    context.TOP_N = 24
    context.SLEEVES = 4
    context.SLEEVE_SIZE = context.TOP_N // context.SLEEVES      # 6 per sleeve
    context.SLEEVE_FREQ_M = 3                                    # every 3 months
    context.PE_MIN = 5
    context.ROC_MIN = 0.25
    context.REBAL_HOUR_AFTER_OPEN = 1

    # State
    context.initial_capital = float(context.account.available_funds)  # used for quarterly cap
    context.anchor_date = None                 # set on first run (start date)
    context.current_ranking = []               # Top-N list for the active 12M cycle
    context.cycle_index = None                 # 0,1,2,...
    context.initial_c = 0
    context.sleeve_budget = None               # = initial_capital / 4 (reused each cycle for sleeves 0/1/2 cap)
                      # {(cycle_index, sleeve_pos): amount}
    context.hold_log = {}                      # asset -> {'cycle': int, 'sleeve_pos': int, 'buy_date': date}

    attach_pipeline(make_screener(context), name='my_screener')

    # Monthly cadence: exit on 1st market day, buy on 2nd
    schedule_function(exit_due_sleeve, date_rules.month_start(),              time_rules.market_open(hours=context.REBAL_HOUR_AFTER_OPEN))
    schedule_function(buy_sleeve,      date_rules.month_start(days_offset=1), time_rules.market_open(hours=context.REBAL_HOUR_AFTER_OPEN))

# ----------------- PIPELINE -----------------
def make_screener(context):
    pipe = Pipeline()
    shares = AnnualFundamental.number_of_shares.latest
    pipe.add(shares, 'shares')
    pipe.set_screen(shares.notnull())
    return pipe

def screener(context, data):
    df = pipeline_output('my_screener').dropna()
    # per-asset close fetch to avoid vector cap
    closes = []
    for asset in df.index:
        try:
            px = data.current(asset, 'close')
        except Exception:
            px = np.nan
        closes.append(px)
    df['close'] = closes
    df['market_cap'] = pd.to_numeric(df['shares'] * df['close'], errors='coerce')
    df = df.dropna(subset=['market_cap', 'close'])
    top = df.nlargest(context.TOP_UNIVERSE, 'market_cap')
    return top

# ----------------- HELPERS -----------------
def months_between(d1, d2):
    return (d2.year - d1.year) * 12 + (d2.month - d1.month)

def ensure_anchor(context):
    if context.anchor_date is None:
        context.anchor_date = get_datetime().date()
        # cap per sleeve for first 3 sleeves of each cycle
        context.sleeve_budget = float(context.initial_capital) / float(context.SLEEVES)

def is_sleeve_month(context, today):
    ensure_anchor(context)
    msince = months_between(context.anchor_date, today.date())
    return (msince % context.SLEEVE_FREQ_M) == 0, msince

def compute_magic_formula_ranking(context, data):
    # 1) Universe
    uni_df = screener(context, data)
    universe = uni_df.index.tolist()
    print(f"Universe after market cap filter {len(universe)}")
    if not universe:
        return []

    # 2) Fundamentals
    metrics = [
        fc.Annual.ebit, fc.Annual.ev,
        fc.Annual.current_assets, fc.Annual.current_liabilities,
        fc.Annual.cash, fc.Annual.fixed_assets,
        fc.Ratios.eps
    ]
    fdict = data.fundamentals(universe, metrics, 1, 'A')
    prices = uni_df['close']

    # 3) Build table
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
    if raw.empty:
        return []

    # 4) NaN hygiene
    need = ['ebit','ev','current_assets','current_liabilities','cash','fixed_assets','eps','price']
    raw = raw.dropna(subset=need, how='any')
    print(f"raw after droping na {len(raw)}")
    if raw.empty:
        return []

    # 5) PE filter first
    raw['pe'] = raw['price'] / raw['eps']
    raw = raw[raw['pe'] > context.PE_MIN]
    print(f"raw after PE filter {len(raw)}")
    if raw.empty:
        return []

    # 6) EY & ROC
    nwc = (raw['current_assets'] - raw['cash']) - raw['current_liabilities']
    cap_emp = (nwc + raw['fixed_assets']).replace([np.inf, -np.inf], np.nan)
    raw = raw[(cap_emp > 0) & (raw['ev'] > 0)]
    if raw.empty:
        return []

    raw['ey']  = raw['ebit'] / raw['ev']
    raw['roc'] = raw['ebit'] / cap_emp

    # 7) ROC cutoff
    raw = raw[raw['roc'] > context.ROC_MIN]
    print(f"raw after ROC filter {len(raw)}")
    if raw.empty:
        return []

    # 8) Ranks & Top-N
    raw['rank_ey']  = (-raw['ey']).rank(method='min')
    raw['rank_roc'] = (-raw['roc']).rank(method='min')
    raw['comb_rank'] = raw['rank_ey'] + raw['rank_roc']

    picks = raw.sort_values('comb_rank').head(context.TOP_N)
    target_assets = list(picks.index)
    print(f"Assets final ({len(target_assets)}): {target_assets}")
    return target_assets

def intended_slice(context, ranking, sleeve_pos):
    if not ranking:
        return []
    s = sleeve_pos * context.SLEEVE_SIZE
    e = s + context.SLEEVE_SIZE
    return ranking[s:e]

# ----------------- EXIT & BUY (rolling every 3 months) -----------------
def exit_due_sleeve(context, data):
    """1st market day: if sleeve month, exit the sleeve from previous cycle (12 months old).
       If sleeve_pos == 0 (new cycle), recompute ranking and reset budgets."""
    now = get_datetime()
    is_sleeve, msince = is_sleeve_month(context, now)
    if not is_sleeve:
        return

    sleeve_pos = (msince // context.SLEEVE_FREQ_M) % context.SLEEVES      # 0..3 within the 12M cycle
    cycle_idx  = (msince // context.SLEEVE_FREQ_M) // context.SLEEVES      # which 12M cycle we’re in

    # If new cycle begins, refresh ranking & reset per-cycle spend tracker
    if sleeve_pos == 0:
        context.current_ranking = compute_magic_formula_ranking(context, data)
        context.cycle_index = cycle_idx
          # reset spend tracking for this cycle

    # Exit holdings from previous cycle with same sleeve_pos
    prev_cycle = cycle_idx - 1
    if prev_cycle < 0:
        return
    positions = get_open_positions()
    to_exit = []
    for a in positions.keys():
        meta = context.hold_log.get(a)
        if meta and meta.get('cycle') == prev_cycle and meta.get('sleeve_pos') == sleeve_pos:
            to_exit.append(a)
    print(f"Exiting due sleeve (cycle {prev_cycle}, pos {sleeve_pos}): {to_exit}")
    for a in to_exit:
        try:
            order_target_percent(a, 0)
        except Exception:
            pass
        context.hold_log.pop(a, None)

def buy_sleeve(context, data):
    """2nd market day: if sleeve month, buy the next 1/4th from stored ranking.
       Sleeves 0/1/2 capped to 1/4 initial capital; sleeve 3 uncapped."""
    now = get_datetime()
    is_sleeve, msince = is_sleeve_month(context, now)
    if not is_sleeve:
        return

    sleeve_pos = (msince // context.SLEEVE_FREQ_M) % context.SLEEVES
    cycle_idx  = (msince // context.SLEEVE_FREQ_M) // context.SLEEVES

    # Safety: ensure ranking exists for this cycle
    if context.cycle_index != cycle_idx or not context.current_ranking:
        context.current_ranking = compute_magic_formula_ranking(context, data)
        context.cycle_index = cycle_idx
        

    ranked = context.current_ranking
    intended = intended_slice(context, ranked, sleeve_pos)
    print(f"Intended buys (cycle {cycle_idx}, pos {sleeve_pos}): {intended}")
    if not intended:
        return

    held = set(get_open_positions().keys())
    to_buy = [a for a in intended if a not in held]
    if not to_buy:
        return

    # Budgeting: sleeves 0/1/2 capped to 1/4 of initial capital; sleeve 3 uncapped
    avail_cash = float(context.account.available_funds)
    holding_cash = float(context.account.total_positions_value)
    # buying_power = min(avail_cash, (avail_cash+holding_cash) / context.SLEEVES)
    if context.initial_c < context.SLEEVES - 1:
        avail_cash = float(context.initial_capital) / float(context.SLEEVES)
        context.initial_c += 1
    if avail_cash <= 0:
        return

    buying_power = avail_cash
    print(f"Available cash: {avail_cash:.2f} | Buying power {buying_power:.2f}")
    
    per_name = buying_power / len(to_buy)
    allocated = 0.0
    for a in to_buy:
        try:
            order_target_value(a, per_name)
            allocated += per_name
            context.hold_log[a] = {'cycle': cycle_idx, 'sleeve_pos': sleeve_pos, 'buy_date': now.date()}
        except Exception:
            pass

    




    
