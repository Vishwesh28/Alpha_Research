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
    # config
    context.TOP_UNIVERSE = 200
    context.TOP_N = 10
    context.REBAL_HOUR_AFTER_OPEN = 1

    # track the "entered month" anchor
    context.MON_Entered = None

    attach_pipeline(make_screener(context), name='my_screener')

    # keep both schedules; the functions themselves gate by modulo=0 (quarterly from entered month)
    schedule_function(
        exiting,
        date_rules.month_start(days_offset=3),
        time_rules.market_open(hours=context.REBAL_HOUR_AFTER_OPEN)
    )
    schedule_function(
        run_piotroski_quarterly,
        date_rules.month_start(days_offset=4),
        time_rules.market_open(hours=context.REBAL_HOUR_AFTER_OPEN)
    )

# ----------------- PIPELINE -----------------
def make_screener(context):
    pipe = Pipeline()
    shares = AnnualFundamental.number_of_shares.latest
    pipe.add(shares, 'shares')
    pipe.set_screen(shares.notnull())
    return pipe

def screener(context, data):
    df = pipeline_output('my_screener')
    df = df.dropna()
    df['close'] = [data.current(asset, 'close') for asset in df.index]
    df['market_cap'] = pd.to_numeric(df['shares'] * df['close'], errors='coerce')
    df = df.dropna(subset=['market_cap', 'close'])
    top = df.nlargest(context.TOP_UNIVERSE, 'market_cap')
    return top

# ----------------- P-SCORE CORE -----------------

def compute_piotroski_ranking(context, data):
    """
    Compute Piotroski F-score (0-9) using ANNUAL fundamentals/ratios.
    Uses two years of annual frames to compute deltas and equity issuance.
    """
    dtm = get_datetime()
    def log_print(msg):
        print(f"[{dtm}]: {msg}")


    # 1) Universe by mcap
    uni_df = screener(context, data)
    universe = uni_df.index.tolist()
    print("=="*25)
 
    print(f"Universe after market cap filter {len(universe)}")
    # print(f"Universe: {universe}")
    if not universe:
        return

    # 2) Pull TWO most recent annual rows for needed metrics (current & previous)
    metrics = [
        # Annual fundamentals
        fc.Annual.cfo,
        fc.Annual.pat,
        fc.Annual.total_assets,
        fc.Annual.lt_debt,
        fc.Annual.current_assets,
        fc.Annual.current_liabilities,
        fc.Annual.total_revenue,
        fc.Annual.cogs,
        fc.Annual.number_of_shares,
        # Ratios (use directly if present)
        fc.Ratios.ebitda_margin,
        fc.Ratios.roa,
        fc.Ratios.current_ratio,
        fc.Ratios.asset_turnover_ratio,
    ]
    # fetch 2 years
    fdict = data.fundamentals(universe, metrics, 2, 'A')  # dict[asset] -> DataFrame(<=2 x cols)
    fdict = {k:v for k,v in fdict.items() if not v.empty}
    
    if not fdict:
        # print(f"[{get_datetime()}] Fundamental: {fdict}")
        log_print("Fundamental: {fdict}")
        return
    rows = []
    for asset in universe:
        df = fdict.get(asset)
        if df is None or df.empty:
            log_print(f"{asset} Dateframe is empty")
            continue
        # ensure sorted by time; assume index ascending; take last two
        df = df.tail(2).copy()
        # pad previous if only one row
        if len(df) == 1:
            # need previous to compute deltas; skip
            continue

        cur = df.iloc[-1]
        prv = df.iloc[-2]

        # pull with .get to avoid KeyErrors
        def f(x, k): 
            v = x.get(k, np.nan)
            try:
                return float(v)
            except Exception:
                return np.nan

        # current
        cfo_c   = f(cur, 'cfo')
        pat_c   = f(cur, 'pat')
        ta_c    = f(cur, 'total_assets')
        ltd_c   = f(cur, 'lt_debt')
        ca_c    = f(cur, 'current_assets')
        cl_c    = f(cur, 'current_liabilities')
        rev_c   = f(cur, 'total_revenue')
        cogs_c  = f(cur, 'cogs')
        sh_c    = f(cur, 'number_of_shares')
        
        em_c    = f(cur, 'ebitda_margin')
        roa_c   = f(cur, 'roa')
        cr_c    = f(cur, 'current_ratio')
        at_c    = f(cur, 'asset_turnover_ratio')

        # previous
        cfo_p   = f(prv, 'cfo')
        pat_p   = f(prv, 'pat')
        ta_p    = f(prv, 'total_assets')
        ltd_p   = f(prv, 'lt_debt')
        ca_p    = f(prv, 'current_assets')
        cl_p    = f(prv, 'current_liabilities')
        rev_p   = f(prv, 'total_revenue')
        cogs_p  = f(prv, 'cogs')
        sh_p    = f(prv, 'number_of_shares')

        em_p    = f(prv, 'ebitda_margin')
        roa_p   = f(prv, 'roa')
        cr_p    = f(prv, 'current_ratio')
        at_p    = f(prv, 'asset_turnover_ratio')

        # derive if ratios missing
        if np.isnan(roa_c) and not np.isnan(pat_c) and not np.isnan(ta_c) and ta_c != 0:
            roa_c = pat_c / ta_c
        if np.isnan(roa_p) and not np.isnan(pat_p) and not np.isnan(ta_p) and ta_p != 0:
            roa_p = pat_p / ta_p

        if np.isnan(cr_c) and not np.isnan(ca_c) and not np.isnan(cl_c) and cl_c != 0:
            cr_c = ca_c / cl_c
        if np.isnan(cr_p) and not np.isnan(ca_p) and not np.isnan(cl_p) and cl_p != 0:
            cr_p = ca_p / cl_p

        gm_c = np.nan
        gm_p = np.nan
        if not np.isnan(em_c):
            gm_c = em_c
        if not np.isnan(em_p):
            gm_p = em_p

        if np.isnan(at_c) and not np.isnan(rev_c) and not np.isnan(ta_c) and ta_c != 0:
            at_c = rev_c / ta_c
        if np.isnan(at_p) and not np.isnan(rev_p) and not np.isnan(ta_p) and ta_p != 0:
            at_p = rev_p / ta_p

        # leverage ratios (LT Debt / Total Assets)
        lev_c = np.nan
        lev_p = np.nan
        if not np.isnan(ltd_c) and not np.isnan(ta_c) and ta_c != 0:
            lev_c = ltd_c / ta_c
        if not np.isnan(ltd_p) and not np.isnan(ta_p) and ta_p != 0:
            lev_p = ltd_p / ta_p

        # 3) Strict NaN hygiene: we need current values for all 9 tests, and previous for the delta tests
        needed_now  = [roa_c, cfo_c, pat_c, ta_c, lev_c, cr_c, gm_c, at_c, sh_c]
        needed_prev = [roa_p, lev_p, cr_p, gm_p, at_p, sh_p]

        if any(np.isnan(x) for x in needed_now) or any(np.isnan(x) for x in needed_prev):
            continue

        # 4) Compute 9 binary signals
        s_roa_pos        = 1 if roa_c > 0 else 0
        s_cfo_pos        = 1 if cfo_c > 0 else 0
        s_d_roa_pos      = 1 if (roa_c - roa_p) > 0 else 0
        s_accruals       = 1 if cfo_c > pat_c else 0          # Quality: cash > earnings
        s_d_leverage     = 1 if (lev_c - lev_p) < 0 else 0    # leverage decreased
        s_d_liquidity    = 1 if (cr_c - cr_p) > 0 else 0      # current ratio increased
        s_no_equity_iss  = 1 if sh_c <= sh_p else 0           # no new shares issued
        s_d_gmargin      = 1 if (gm_c - gm_p) > 0 else 0      # gross margin increased
        s_d_aturn        = 1 if (at_c - at_p) > 0 else 0      # asset turnover increased

        fscore = (
            s_roa_pos + s_cfo_pos + s_d_roa_pos + s_accruals +
            s_d_leverage + s_d_liquidity + s_no_equity_iss +
            s_d_aturn
        )

        rows.append({
            'asset': asset,
            'F': int(fscore),
            # include tie-breakers
            'roa_now': roa_c,
            'gm_now': gm_c,
            'at_now': at_c,
        })

    if not rows:
        print("No valid rows found — skipping this cycle.")
        return
    score = pd.DataFrame(rows).set_index('asset')
    print(f"score table {len(score)}")
    if score.empty:
        return

    # 5) Join market cap for tie-breaking, pick top-N by F desc, then mcap desc, then ROA
    out = score.join(uni_df[['market_cap']], how='left')
    out = out.dropna(subset=['market_cap'])
    out = out.sort_values(['F', 'market_cap', 'roa_now'], ascending=[False, False, False])
    picks = out.head(context.TOP_N)
    target_assets = picks.index.tolist()
    print(f"Assets final ({len(target_assets)}): {target_assets}")
    return target_assets

# ----------------- EXITING (quarterly gating) -----------------
def is_quarter_rebal_due(context):
    now = get_datetime()
    if context.MON_Entered is None:
        context.MON_Entered = now.month
        # first call sets anchor but does NOT trigger rebalance the same minute
        return False
    # every 3 months from entered month
    return ((now.month - context.MON_Entered) % 3) == 0

def exiting(context, data):
    # only exit positions on a scheduled quarterly month
    if not is_quarter_rebal_due(context):
        return
    for asset, pos in get_open_positions().items():
        print(f"{get_datetime()} Exiting {asset}")
        if pos.quantity != 0:
            order_target_percent(asset, 0)

# ----------------- STRATEGY (quarterly) -----------------
def run_piotroski_quarterly(context, data):
    if not is_quarter_rebal_due(context):
        return

    try:
        target_assets = compute_piotroski_ranking(context, data)
    except:
        return
    if not target_assets:
        return

    w = 1.0 / len(target_assets)
    for a in target_assets:
        print(f"{get_datetime()} Entering {a}")
        order_target_percent(a, w)














