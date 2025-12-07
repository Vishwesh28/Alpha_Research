
from blueshift.api import (
    symbol, order, order_target, get_datetime, set_benchmark, get_open_positions, square_off, set_cooloff_period,
    schedule_function, date_rules, time_rules, schedule_later, order_target_percent
)
from blueshift.api import log_info
import pandas as pd
import numpy as np


def initialize(context):
    # --------- CONFIG ----------
    context.UNDERLYING        = "NIFTY"
    context.WEEKLY_ROLL_CODE  = "W0"
    context.STEP              = 50
    context.ENTRY_THR         = 0.06
    context.EXIT_THR          = 0.03
    context.TIMEOUT_MIN       = 120      
    context.STOP_LOSS_PCT     = 0.20    
    context.SPREADS           = 1
    context.LOT_SIZE          = 75
    context.MIN_FUNDS_TO_ADD  = 450000
    context.ADD_ON            = True
    context.POSITIONAL        = True
    context.SAFETY             = True
    context.STRIKE_OFFSETS   = [0] 
    # ---------------------------

    # State
    context.MAX_HITS_SEEN   = 0
    context.stoploss_hits   = 0

    context.Trades          = {}
    context.trades_done     = 0
    context.Total_trades    = 0
    context.addon_trades_done = 0
    context.addon_Total_trades = 0

    context.iv_rev_squareoff = 0
    context.sl_hit_ra_delta  = 0
    context.sl_hit_arb_wid   = 0
    context.timeout_sqoff_arb_t = 0
    context.timeout_sqoff_arb_f = 0
    context.dayend_sqoff_arb_t = 0
    context.dayend_sqoff_arb_f = 0
    context.underlying_chng_stp = 0

    context.outcomes_today = []
    context.dayend_minheld = []
    context.Trade_days        = set()

    # FIXED contracts + entry prices (set at entry)
    context.active_pairs    = {}
    context.underlying_val  = None
    context.can_enter       = True

    schedule_function(
        iv_pairtrade,
        date_rules.every_day(),
        time_rules.market_open(minutes=1,hours=0)
    )

    schedule_function(
        day_end_square_off,
        date_rules.every_day(),
        time_rules.market_close(minutes=2)
    )

    set_cooloff_period(period=0)


def before_trading_start(context, data):
    context.stoploss_hits   = 0
    context.trades_done     = 0
    context.addon_trades_done = 0
    context.can_enter       = True
    context.outcomes_today = []
    if not get_open_positions():
        context.active_pairs = {}
    if not context.POSITIONAL:
        context.active_pairs = {}

def off_str(context, k):
    """
    Return strike offset string based on underlying step size.
    Example: off_str("NIFTY", +2, context.UNDERLYINGS) -> "+100"
    """
    step = context.STEP
    val = k * step
    return f"{val:+d}"

def iv_pairtrade(context, data):

    if len(context.outcomes_today) == 3 and all(x == "IV_SL_DEL" for x in context.outcomes_today[:3]):
        return

    now = get_datetime()
    if not context.POSITIONAL:
        if now.time() >= pd.Timestamp("15:27").time():
            return

    schedule_later(iv_pairtrade, 1)

    # ------- If IN position: check exits (fixed ΔIV, SL, timeout) -------
    if get_open_positions():

        for pair_key, pair in list(context.active_pairs.items()):

            cfix = pair["call_fix"]
            pfix = pair["put_fix"]
            side = pair["side"]
            entry_times = pair["entry_times"]

            # current fixed IVs
            try:
                cfix_iv = data.current(cfix, 'implied_vol')
                pfix_iv = data.current(pfix,  'implied_vol')
            except Exception:
                return
            if any(pd.isna([cfix_iv, pfix_iv])):
                return

            dIV_fix_now = float(pfix_iv - cfix_iv)
            print(f"{now} In position Call Contract: {cfix}, Call IV: {cfix_iv}, Put Contract: {pfix} , Put IV: {pfix_iv}, DeltaIV_Now: {abs(dIV_fix_now)}") 
            log_info(f"{now} In position Call Contract: {cfix}, Call IV: {cfix_iv}, Put Contract: {pfix} , Put IV: {pfix_iv}, DeltaIV_Now: {abs(dIV_fix_now)}") 
        

            # 1) Reversion on FIXED ΔIV 
            if abs(dIV_fix_now) <= context.EXIT_THR:
                print(f"{now} EXIT (fixed reversion) side={side}, ΔIV_fix_now={dIV_fix_now:.2%}")
                log_info(f"{now} EXIT (fixed reversion) side={side}, ΔIV_fix_now={dIV_fix_now:.2%}")
                context.iv_rev_squareoff += 1
                context.outcomes_today.append("IV_REV")
                square_off_all(context, data, pair_key)
                return

            # 2) Per-minute combined spread SL (equal notionals 1x + 1x)
            #    side "P> C": long CALL, short PUT
            #    side "C> P": long PUT,  short CALL
            pos = context.portfolio.positions
            try:
                if side == "P> C":
                    ret_long  = ((pos[cfix].unrealized_pnl+pos[cfix].realized_pnl)/ (pos[cfix].buy_price*abs(pos[cfix].quantity)))
                    ret_short = ((pos[pfix].unrealized_pnl+pos[pfix].realized_pnl) / (pos[pfix].sell_price*abs(pos[pfix].quantity)))
                else:  # "C> P"
                    ret_long  = ((pos[pfix].unrealized_pnl+pos[pfix].realized_pnl) / (pos[pfix].buy_price*abs(pos[pfix].quantity)))
                    ret_short = ((pos[cfix].unrealized_pnl+pos[cfix].realized_pnl) / (pos[cfix].sell_price*abs(pos[cfix].quantity)))
            except Exception:
                return


            ret_spread = ret_long + ret_short
            
            if ret_spread <= -context.STOP_LOSS_PCT:
                if context.SAFETY:
                    now_underlying_val = data.current(symbol(context.UNDERLYING))
                    if abs((now_underlying_val - context.underlying_val) / context.underlying_val) >= 0.015:
                        print(f"{now} Underlying Change ≥ 1.5%")
                        square_off()
                        context.active_pairs = {}
                        context.underlying_chng_stp += 1
                        context.can_enter = False
                        return

                # Arbitrage widening
                if (abs(dIV_fix_now) >= context.ENTRY_THR):
                    context.sl_hit_arb_wid   += 1
                    if context.ADD_ON and context.can_enter:
                        if context.account.available_funds >= context.MIN_FUNDS_TO_ADD:
                            pair["entry_times"].append(now)
                            # Adding one more
                            qty_spreads = context.SPREADS
                            long_qty  =  qty_spreads * context.LOT_SIZE
                            short_qty = -qty_spreads * context.LOT_SIZE

                            if side == "P> C":
                                order(pfix,  short_qty)
                                order(cfix,  long_qty)
                            else:
                                order(cfix, short_qty)
                                order(pfix,  long_qty)

                            print(f"{now} SL ARB WID and Margin available so ENTER add on")
                            log_info(f"{now} SL ARB WID and Margin available so ENTER add on")
                            context.addon_trades_done     += 1
                # Delta Runaway
                else:
                    context.sl_hit_ra_delta  += 1
                    print(f"{now} EXIT (SL DELTA RUNAWAY) side={side}, ret_spread={ret_spread:.2%} -> clip {-context.STOP_LOSS_PCT:.2%}")
                    log_info(f"{now} EXIT (SL DELTA RUNAWAY) side={side}, ret_spread={ret_spread:.2%} -> clip {-context.STOP_LOSS_PCT:.2%}")
                    context.stoploss_hits += 1
                    context.outcomes_today.append("IV_SL_DEL")
                    square_off_all(context, data, pair_key)
                    return

            if not context.POSITIONAL:
                # 3) Timeout
                mins_held = int((now - entry_times[0]).total_seconds() // 60)
                if mins_held >= context.TIMEOUT_MIN:
                    if (abs(dIV_fix_now) >= context.ENTRY_THR):
                        context.timeout_sqoff_arb_t += 1
                        context.outcomes_today.append("IV_TIMEOUT_ARB_T")
                    else:
                        context.timeout_sqoff_arb_f += 1
                        context.outcomes_today.append("IV_TIMEOUT_ARB_F")
                    print(f"{now} EXIT (timeout {context.TIMEOUT_MIN}m) side={side}, ΔIV_fix_now={dIV_fix_now:.2%}")
                    log_info(f"{now} EXIT (timeout {context.TIMEOUT_MIN}m) side={side}, ΔIV_fix_now={dIV_fix_now:.2%}")
                    square_off_one(context, data, pair_key)
                    return

    now = get_datetime()
    if not context.POSITIONAL:
        if now.time() > pd.Timestamp("15:10").time():
            return

    if not context.can_enter:
        return

    # ------- If FLAT: look for entry with ROLLING IVs -------
    for k in context.STRIKE_OFFSETS:
        key = off_str(context, k)  # e.g., '-50', '+0', '+50'
        if key in context.active_pairs:
            pair = context.active_pairs[key]          # exists
            continue
        else:
            pair = {"side": None, "entry_div": None,
                    "call_fix": None, "put_fix": None,
                    "entry_times": []}                # new local

        try:
            cfix   = symbol(f"{context.UNDERLYING}-{context.WEEKLY_ROLL_CODE}CE{key}", dt=str(now))
            pfix    = symbol(f"{context.UNDERLYING}-{context.WEEKLY_ROLL_CODE}PE{key}", dt=str(now))
        except Exception:
            return   
        try:
            call_iv = data.current(cfix, 'implied_vol')
            put_iv  = data.current(pfix,  'implied_vol')
        except Exception:
            return
        if any(pd.isna([call_iv, put_iv])):
            return

        dIV = float(put_iv - call_iv)  # +ve => puts richer

        print(f"{now} No position Call Contract: {cfix}, Call IV: {call_iv}, Put Contract: {pfix} Put IV: {put_iv}, DeltaIV: {abs(dIV)}")
        log_info(f"{now} No position Call Contract: {cfix}, Call IV: {call_iv}, Put Contract: {pfix} Put IV: {put_iv}, DeltaIV: {abs(dIV)}")

        if abs(dIV) >= context.ENTRY_THR:
            qty_spreads = context.SPREADS
            long_qty  =  qty_spreads * context.LOT_SIZE
            short_qty = -qty_spreads * context.LOT_SIZE

            # place orders on the **rolling** symbols (your broker route),
            # but all logic afterwards uses the FIXED symbols for measurement.
            if dIV > 0:
                # puts richer -> short put, long call
                order(pfix,  short_qty)
                order(cfix,  long_qty)
                pair['side'] = "P> C"
            else:
                # calls richer -> short call, long put
                order(cfix, short_qty)
                order(pfix,  long_qty)
                pair['side'] = "C> P"

            pair['call_fix'] = cfix
            pair['put_fix'] = pfix
            pair['entry_div'] = dIV
            pair['entry_times'].append(now)
            context.active_pairs[key] = pair
            context.trades_done     += 1
            context.underlying_val = data.current(symbol(context.UNDERLYING))

            context.Trade_days.add(now.date())
            print(f"{now} ENTER side={pair['side']}, ΔIV_entry(rolling)={dIV:.2%}, spreads={qty_spreads}")
            log_info(f"{now} ENTER side={pair['side']}, ΔIV_entry(rolling)={dIV:.2%}, spreads={qty_spreads}")


def square_off_one(context, data, pair_key):
    pair = context.active_pairs.get(pair_key)
    pos = get_open_positions()
    # print(pos)

    long_exit  = -context.SPREADS*context.LOT_SIZE
    short_exit =  context.SPREADS*context.LOT_SIZE
    cfix = pair['call_fix']
    pfix = pair['put_fix']
    side = pair['side']

    if side == "P> C":
        order(cfix, long_exit)
        order(pfix,  short_exit)
    else:
        order(pfix,  long_exit)
        order(cfix, short_exit)

    # clear fixed state
    pair['entry_times'].pop(0)

    # If no more layers left, delete the pair entirely
    if not pair['entry_times']:
        context.active_pairs.pop(pair_key, None)

    print("Square Off one done")
    log_info("Square Off one done")
 

def square_off_all(context, data, pair_key):
    pair = context.active_pairs.get(pair_key)
    pos = get_open_positions()
    # print(pos)

    cfix = pair['call_fix']
    pfix = pair['put_fix']

    order_target_percent(cfix, 0)
    order_target_percent(pfix, 0)

    context.active_pairs.pop(pair_key, None)

    print("Square Off all done")
    log_info("Square Off all done")

    
def day_end_square_off(context, data):
    now = get_datetime()
    pos = get_open_positions()
    # print(pos)

    if not context.POSITIONAL:
        square_off()
        context.active_pairs = {}

    print("Day end Square Off done")
    log_info("Day end Square Off done")

    context.MAX_HITS_SEEN   = max(context.MAX_HITS_SEEN, context.stoploss_hits)
    context.Total_trades   += context.trades_done 

    context.addon_Total_trades += context.addon_trades_done

    # print(f"Total trades today: {context.trades_done}, SL hits today: {context.stoploss_hits}, Max SL hits as of today: {context.MAX_HITS_SEEN}")
    print(f"{get_datetime()} Total trades till today: {context.Total_trades}, IV Rev: {context.iv_rev_squareoff}, SL Hit delta runaway: {context.sl_hit_ra_delta}, SL Hit Arb Wid: {context.sl_hit_arb_wid}, Timeout arb t: {context.timeout_sqoff_arb_t}, Timeout arb f: {context.timeout_sqoff_arb_f}, Dayend sqoff arb t: {context.dayend_sqoff_arb_t}, Dayend sqoff arb f: {context.dayend_sqoff_arb_f}, Addon trades: {context.addon_Total_trades}, Stopped coz underlying chng: {context.underlying_chng_stp}")
    log_info(f"{get_datetime()} Total trades till today: {context.Total_trades}, IV Rev: {context.iv_rev_squareoff}, SL Hit delta runaway: {context.sl_hit_ra_delta}, SL Hit Arb Wid: {context.sl_hit_arb_wid}, Timeout arb t: {context.timeout_sqoff_arb_t}, Timeout arb f: {context.timeout_sqoff_arb_f}, Dayend sqoff arb t: {context.dayend_sqoff_arb_t}, Dayend sqoff arb f: {context.dayend_sqoff_arb_f}, Addon trades: {context.addon_Total_trades}, Stopped coz underlying chng: {context.underlying_chng_stp}")










