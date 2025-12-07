"""
TARK Protective Put Strategy (Production-Ready Version)
-------------------------------------------------------

This strategy accumulates units of SETFNIF50 ETF in a staggered manner and
activates a Protective Put (PP) overlay once the full ETF exposure is built.

Core Features
-------------
1. **Staggered ETF Accumulation**
   - Buys a fixed quantity (750) of SETFNIF50 daily until the target size (7500) is reached.

2. **Drawdown-Based Protective Put Entry**
   - Tracks rolling portfolio highs (last `rolling_lb` values).
   - Enters a put when portfolio falls by `put_entry` (dynamic if enabled).

3. **Dynamic Threshold Calculation (Optional)**
   - Computes put entry & exit thresholds based on historical clusters of negative NIFTY returns.

4. **Trailing Stop-Loss for Put**
   - A profit-booking trigger (`pb_trigger`) adjusts dynamically as drawdown deepens.
   - Exits put when DD recovers back above the trigger.
   - Clean handling of rolling expiries.

5. **Put Exit Conditions**
   - Exit-down (fall beyond threshold)
   - Exit-up (recovery)
   - Rolling expiry handling

"""

from blueshift.api import (
    symbol, get_datetime,
    order, order_target,
    schedule_function, date_rules, time_rules, set_algo_parameters, set_initial_positions
)
from blueshift.library.algos.executions import IcebergOrder
import numpy as np


def parse_initial_positions(raw_str):
    """
    Converts a string like:
    [
      {"asset": "NSE:SETFNIF50","entry_price": 226.21,"quantity": 7500},
      {"asset": "NSE:HDFCBANK","entry_price": 1530.5,"quantity": -200}
    ]
    into a list usable by set_initial_positions().
    """

    s = raw_str.strip()

    # Remove outer list brackets [ ... ]
    if s.startswith("["):
        s = s[1:]
    if s.endswith("]"):
        s = s[:-1]

    positions = []
    current = ""

    brace_level = 0
    # Split manually into individual { ... } objects
    for ch in s:
        if ch == "{":
            brace_level += 1
        if brace_level > 0:
            current += ch
        if ch == "}":
            brace_level -= 1
            if brace_level == 0:
                # One full dict captured
                positions.append(current)
                current = ""

    parsed_list = []

    for item in positions:
        # item is like: {"asset":"NSE:SETFNIF50","entry_price":226.21,"quantity":7500}

        # Strip outer braces
        t = item.strip()
        if t.startswith("{"):
            t = t[1:]
        if t.endswith("}"):
            t = t[:-1]

        # Split key/value pairs
        parts = t.split(",")

        asset_str = None
        entry_price = None
        quantity = None

        for part in parts:
            if ":" not in part:
                continue
            k, v = part.split(":", 1)

            k = k.strip().replace('"', '').replace("'", "")
            v = v.strip().replace('"', '').replace("'", "")

            if k == "asset":
                asset_str = v
            elif k == "entry_price":
                entry_price = float(v)
            elif k == "quantity":
                quantity = int(float(v))

        if asset_str is None or entry_price is None or quantity is None:
            raise ValueError("Invalid position format detected.")

        # Convert asset string → Asset object
        asset_obj = symbol(asset_str)

        parsed_list.append({
            "asset": asset_obj,
            "entry_price": entry_price,
            "quantity": quantity
        })

    return parsed_list



# ============================================================
#                 INITIALIZATION
# ============================================================

def initialize(context):
    """
    Main strategy initialization.

    Called once at the start of the algo lifecycle.
    Sets parameters, variables, and schedules daily & intraday events.
    """

    context.params = {
            'ASSET': [{'symbol': 'NSE:SETFNIF50'}],
            'PUT ASSET': 'NIFTY-IIPE-50',
            'TOTAL QUANTITY': 7500,
            'SLICING QUANTITY': 50,
            'DELAY': 10,
            'PROTECTIVE PUT': {'value': 'True'},
            'ROLLING LOOKBACK': 7,
            'AUTO CALCULATE THRESHOLDS': {'value': 'True'},
            'THRESHOLD LOOKBACK': 63,
            'THRESHOLD ENTRY FRACTION': 0.35,
            'THRESHOLD EXIT FRACTION': 0.10,
            'PUT ENTRY THRESHOLD': 0.015,
            'PUT EXIT THRESHOLD': 0.04,
            'PROFIT BOOKING': {'value': 'True'},
            'PROFIT BOOKING STEP': 0.005,
            'NIFTY PROPORTIONAL PUTS': {'value': 'True'},
            'PUTS QUANTITY': 1,
            'SET INITIAL POSITIONS': "",
            }
    # 226.21074144763026
    # [{'asset': 'NSE:SETFNIF50','entry_price': 125.96063096249593,'quantity': 7500}]
    set_algo_parameters('params')

    # ----------------- ASSETS -----------------
    context.asset = symbol(context.params['ASSET'][0]['symbol'])
    context.put_asset = context.params['PUT ASSET']  # rolling put template

    # ----------------- POSITION CONTROL -----------------
    context.total_qty = context.params['TOTAL QUANTITY']     # target ETF position
    context.slicing_qty = context.params['SLICING QUANTITY']      # daily stagger buy
    context.delay = context.params['DELAY']
    context.bought_qty = 0

    # ----------------- PUT PARAMETERS -----------------
    context.rolling_lb = context.params['ROLLING LOOKBACK']
    context.put_entry = context.params['PUT ENTRY THRESHOLD']
    context.put_exit_down = context.params['PUT EXIT THRESHOLD']
    context.put_exit_up = 0
    context.dd_step = context.params['PROFIT BOOKING STEP']
    context.puts_qty = context.params['PUTS QUANTITY']

    context.nifty_prop_puts = True if context.params['NIFTY PROPORTIONAL PUTS']['value'] == 'True' else False
    context.PP = True if context.params['PROTECTIVE PUT']['value'] == 'True' else False              # enable protective puts
    context.Trailing_SL = True if context.params['PROFIT BOOKING']['value'] == 'True' else False       # enable trailing SL for put
    context.Cal_thresholds = True if context.params['AUTO CALCULATE THRESHOLDS']['value'] == 'True' else False    # dynamically compute thresholds

    # dynamic threshold parameters
    context.threshold_cal_lb = context.params['THRESHOLD LOOKBACK']
    context.threshold_cal_top_frac = context.params['THRESHOLD ENTRY FRACTION']
    context.threshold_cal_top10_frac = context.params['THRESHOLD EXIT FRACTION']

    # ----------------- STATE TRACKING -----------------
    context.portfolio_vals = []      # rolling window of last N values
    context.start_pp = False         # start PP after full ETF build
    context.current_put = None
    context.in_put = False
    context.put_check_val = None
    context.put_entry_val = None
    context.pb_trigger = None

    # counters (for analysis)
    context.pp_entry_count = 0
    context.pp_exitup_count = 0
    context.pp_exitdown_count = 0

    context.initial_positions = context.params['SET INITIAL POSITIONS']

    if context.initial_positions:
        given_pos = parse_initial_positions(context.initial_positions)
        set_initial_positions(given_pos)

    print(
        f"Backtest Parameters: Asset={context.asset} Qty={context.total_qty} SlicingQty={context.slicing_qty} delay={context.delay} Put={context.put_asset}"
        f" LB={context.rolling_lb}, Entry={context.put_entry}, "
        f"ExitDown={context.put_exit_down}, ExitUp={context.put_exit_up}, "
        f"PP={context.PP}, DynThresholds={context.Cal_thresholds}, "
        f"TrailingSL={context.Trailing_SL}, ThreshLB={context.threshold_cal_lb} "
        f"ThreshEntry={context.threshold_cal_top_frac}, ThreshExit={context.threshold_cal_top10_frac}, NiftyPropPuts={context.nifty_prop_puts}, PutQty={context.puts_qty} "
        f"InitialPos={context.initial_positions}"
    )

    # ----------------- SCHEDULING -----------------
    # stagger ETF buy once a day at open
    schedule_function(staggered_rebalance,
                      date_rules.every_day(),
                      time_rules.market_open(minutes=30))

    # protective put check every 5 minutes
    if context.PP:
        schedule_function(protective_put,
                          date_rules.every_day(),
                          time_rules.every_nth_minute(5))



# ============================================================
#         DYNAMIC PP ENTRY/EXIT THRESHOLD CALCULATION
# ============================================================

def compute_pp_thresholds_pure(context, data, lookback_days=100, top_frac=0.35, top10_frac=0.10):
    """
    Compute drawdown clusters on NIFTY and derive dynamic
    put-entry and put-exit thresholds.

    This follows the concept of negative-return clustering:
    - A cluster is a sequence of consecutive negative days.
    - Extract drawdowns and compute percentiles.

    If thresholds become degenerate, the entry is disabled.
    """

    closes = data.history(symbol('NIFTY'), 'close',
                          lookback_days+5, '1d').dropna()
    rets = closes.pct_change().dropna()

    drops = []
    cum = 1.0
    in_run = False

    # ---- build negative clusters ----
    for r in rets:
        if r < 0:
            cum = cum*(1+r) if in_run else (1+r)
            in_run = True
        else:
            if in_run:
                drops.append(1 - cum)
            in_run = False

    if in_run:
        drops.append(1 - cum)

    if not drops:
        return

    arr = np.array(drops)

    # dynamic thresholds
    entry_pct = np.percentile(arr, 100 - 100*top_frac)
    exit_pct = np.percentile(arr, 100 - 100*top10_frac)

    # assign to context
    if entry_pct == 0 or exit_pct - entry_pct < 0.005:
        context.put_entry = None
    else:
        context.put_entry = float(entry_pct)

    context.put_exit_down = float(exit_pct)



# ============================================================
#               DAILY PRE-MARKET PREPARATION
# ============================================================

def before_trading_start(context, data):
    """
    Called once every trading day before the market opens.

    Tasks:
    • Maintain rolling portfolio value window.
    • Recompute PP thresholds (if enabled)
    • Log current positions & thresholds.
    """
    
    # rolling window maintenance
    if len(context.portfolio_vals) >= context.rolling_lb:
        context.portfolio_vals.pop(0)

    if context.Cal_thresholds:
        compute_pp_thresholds_pure(context, data,
                                   context.threshold_cal_lb,
                                   context.threshold_cal_top_frac,
                                   context.threshold_cal_top10_frac)

    context.bought_qty = context.portfolio.positions[context.asset].quantity
    if context.bought_qty >= context.total_qty:
        context.start_pp = True
    
    context.portfolio_vals.append(context.portfolio.positions[context.asset].value)

    print(f"{get_datetime()} Positions: {context.portfolio.positions} "
          f"Funds={context.account.available_funds} "
          f"ETF_Value={context.portfolio.positions[context.asset].value} ETF_ENTRY_PRICE={context.portfolio.positions[context.asset].buy_price}")

    try:
        print(f"PUT_ENTRY_PRICE={context.portfolio.positions[context.current_put].buy_price}")
    except:
        pass

    print(f"{get_datetime()} Thresholds: Entry={context.put_entry}, "
          f"ExitDown={context.put_exit_down} | "
          f"Counts: Entry={context.pp_entry_count}, "
          f"ExitUp={context.pp_exitup_count}, "
          f"ExitDown={context.pp_exitdown_count}")



# ============================================================
#                   DAILY ETF BUY (STAGGERED)
# ============================================================

def staggered_rebalance(context, data):
    """
    Buy a fixed quantity of ETF daily until the total desired position
    is reached. Protective Put logic starts thereafter.
    """

    dt = get_datetime()

    if context.bought_qty >= context.total_qty:
        return

    qty_left = context.total_qty - context.bought_qty
    s = int(qty_left/context.slicing_qty)

    iceberg_order = IcebergOrder(context.asset, qty_left, slices=s, slicing_quantity=context.slicing_qty, order_type='market', delay=context.delay)
    order(iceberg_order)
    # order(context.asset, qty_to_buy)
    price = data.current(context.asset, 'close')

    print(f"{dt} BUY ETF ICEBERG ORDER {context.asset} | @ {price}")



# ============================================================
#                  PROTECTIVE PUT CORE LOGIC
# ============================================================

def protective_put(context, data):
    """
    Core PP logic executed every 5 minutes.

    Handles:
    • Put entry trigger
    • Trailing SL updates
    • Exit-down (loss)
    • Exit-up (recovery)
    • Rolling expiry replacement
    """

    if not context.start_pp:
        return

    dt = get_datetime()
    portfolio_val_now = context.portfolio.positions[context.asset].value

    # --------------------------------------------------------
    #               IF ALREADY IN PUT
    # --------------------------------------------------------
    if context.in_put:

        # ---------------- TRAILING STOP LOGIC ----------------
        if context.Trailing_SL:
            dd = (context.put_entry_val - portfolio_val_now) / context.put_entry_val
            E = context.put_exit_down
            S = context.dd_step

            # update trailing trigger
            if dd >= E:
                level = int((dd - E) / S)
                new_trigger = E - S + level*S

                if context.pb_trigger:
                    if new_trigger > context.pb_trigger:
                        context.pb_trigger = new_trigger
                        print(f"{dt} TRAIL Update | DD={dd:.4%}, Trigger={context.pb_trigger:.4%}")
                else:
                    context.pb_trigger = new_trigger
                    print(f"{dt} TRAIL Init | DD={dd:.4%}, Trigger={context.pb_trigger:.4%}")

            # exit when recovery crosses trigger
            if context.pb_trigger and dd < context.pb_trigger:
                order_target(context.current_put, 0)
                print(f"{dt} PUT EXIT (TRAIL PB) | DD={dd:.4%} < Trigger={context.pb_trigger:.4%}")
                context.in_put = False
                context.current_put = None
                context.put_check_val = None
                context.put_entry_val = None
                context.pb_trigger = None
                context.pp_exitdown_count += 1
                return

        else:
            # ---------------- SIMPLE EXIT DOWN ----------------
            if portfolio_val_now <= context.put_entry_val * (1 - context.put_exit_down):
                order_target(context.current_put, 0)
                print(f"{dt} PUT EXIT (DOWN) | {context.current_put} | Val={portfolio_val_now}")

                context.in_put = False
                context.current_put = None
                context.put_check_val = None
                context.put_entry_val = None
                context.pp_exitdown_count += 1
                return

        # ---------------- EXIT UP RECOVERY ----------------
        if portfolio_val_now >= context.put_check_val * (1 - context.put_exit_up):
            order_target(context.current_put, 0)
            print(f"{dt} PUT EXIT (UP) | {context.current_put} | Val={portfolio_val_now}")

            context.in_put = False
            context.current_put = None
            context.put_check_val = None
            context.put_entry_val = None
            context.pp_exitup_count += 1
            return

        # ---------------- ROLLING EXPIRY ----------------
        if context.current_put.expiry_date == symbol('NIFTY-ICE+0', dt).expiry_date:
            # exit old put
            order_target(context.current_put, 0)

            # build new put
            new_template = symbol(context.put_asset, dt)
            NVAL = data.current(symbol('NIFTY'), 'close')

            if context.nifty_prop_puts:
                try:
                    val = new_template.mult * NVAL
                    buy_qty = int((portfolio_val_now / val) + 0.5)
                except:
                    buy_qty = context.puts_qty
            else:
                buy_qty = context.puts_qty

            strike = int(context.current_put.strike)
            expiry = new_template.expiry_date.strftime("%Y%m%d")
            new_symbol = f"NIFTY{expiry}PE{strike}"

            put_buy = symbol(new_symbol)
            order(put_buy, buy_qty * put_buy.mult)

            context.current_put = put_buy

            print(f"{dt} PUT ROLL | New={put_buy} qty={buy_qty} | NIFTY={NVAL}")
        return

    # --------------------------------------------------------
    #                IF **NOT** CURRENTLY IN PUT
    # --------------------------------------------------------
    if not context.portfolio_vals:
        return
    if not context.put_entry:
        return

    x = max(max(context.portfolio_vals), portfolio_val_now)  # rolling high

    # ENTRY condition
    if portfolio_val_now <= x * (1 - context.put_entry):

        put_buy = symbol(context.put_asset, dt)
        NVAL = data.current(symbol('NIFTY'), 'close')

        if context.nifty_prop_puts:
            try:
                ran = put_buy.mult * NVAL
                buy_qty = int((portfolio_val_now / ran) + 0.5)
            except:
                buy_qty = context.puts_qty
        else:
            buy_qty = context.puts_qty

        order(put_buy, buy_qty * put_buy.mult)

        context.in_put = True
        context.current_put = put_buy
        context.put_check_val = x
        context.put_entry_val = portfolio_val_now
        context.pp_entry_count += 1

        p = data.current(put_buy, 'close')
        print(
            f"{dt} PUT ENTRY | {put_buy} @ {p} qty={buy_qty} | "
            f"Val={portfolio_val_now} High={context.put_check_val}"
        )

    return



    