"""Handle corporate actions the price data does not adjust for.

The price data adjusts splits and bonuses, but not demergers, schemes of arrangement or
special dividends. On those ex-dates the close jumps (-56% to +173%) for reasons that have
nothing to do with returns, and any target, feature or P&L whose window spans the ex-date
carries the fake jump.

Two ways to deal with it; use one, not both:

adjust_prices (fixes the prices with exact factors; use for backtests, and for research)
    1. load + clean
    2. adjust_prices(...)
    3. target + features + backtest as usual, on the adjusted prices

remove_corporate_action_windows (keeps raw prices, blanks the affected values)
    1. load + clean + target
    2. create every feature on the full, unbroken history
    3. remove_corporate_action_windows(...)
    4. analyse
    Never compute new shift-based columns after step 3; raw close still has the jumps.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

# Events checked by hand in section_1_data_pipeline/step_3_corporate_actions.ipynb.
CA_FILE = Path(__file__).resolve().parents[1] / "section_1_data_pipeline" / "corporate_actions_20pct_checked.csv"


def load_corporate_actions(path=CA_FILE):
    """Events whose price jump is not adjusted in the data: columns ticker, ex_date, action_type, purpose."""
    ca = pd.read_csv(path, parse_dates=["ex_date"])
    ca = ca[ca["distorts_price"].astype(bool)]
    cols = ["ticker", "ex_date", "action_type", "purpose"]
    return ca[cols].sort_values(["ticker", "ex_date"]).reset_index(drop=True)


def _dividend_amount(purpose):
    """Rupees per share in a purpose like 'Special Dividend - Rs 118 Per Share' (summed if several)."""
    amounts = re.findall(r"(?:Rs|Re)\.?\s*([\d.]+)", str(purpose), flags=re.IGNORECASE)
    return sum(float(a) for a in amounts) if amounts else None


def adjust_prices(df, events=None, price_cols=("open", "high", "low", "close"),
                  date_col="datetime", ticker_col="ticker", keep_raw=False, verbose=True):
    """Back-adjust prices for each corporate action, the same way splits are adjusted.

    For each event, with e = the ticker's first row on or after the ex-date, the factor is:
        cash dividend         1 - D / close[e-1]           D = rupees per share, parsed from `purpose`
        demerger / scheme     open[e] / close[e-1]         open[e] = price found by NSE's special
                                                           pre-open session on the ex-date
    Every price column on rows before e is multiplied by the factor, so close[e-1] lines up
    with the ex-date open: the fake gap is removed and the real move during the ex-date is kept.
    Volume is left alone: a demerger or dividend does not change the share count.

    The demerger factor is read from this data's own ex-date open rather than from a spinco
    price, so it stays right even where the data vendor scaled history before the event
    inconsistently (e.g. NMDC 2022, GFLLIMITED 2021, where the factor comes out above 1).

    Events on the same ticker compound, and the result does not depend on their order.
    Run it once on the full raw history (never on already-adjusted data), before building
    targets or features.

    keep_raw : also keep the unadjusted prices as <col>_raw (e.g. close_raw), for anything tied
               to the traded price: share counts, price filters, lot sizes, circuits, costs.
    """
    events = load_corporate_actions() if events is None else events
    out = df.copy()
    dates = np.asarray(out.index if out.index.name == date_col else out[date_col], dtype="datetime64[ns]")
    tickers = out[ticker_col].to_numpy()
    close = out["close"].to_numpy(dtype=float)
    opens = out["open"].to_numpy(dtype=float)

    factor = np.ones(len(out))
    log = []
    for ev in events.itertuples(index=False):
        rows = np.flatnonzero(tickers == ev.ticker)
        if rows.size == 0:
            continue                                              # ticker not in this data
        rows = rows[np.argsort(dates[rows], kind="stable")]
        e = np.searchsorted(dates[rows], np.datetime64(ev.ex_date, "ns"))
        if e == 0 or e == rows.size:
            continue                                              # jump falls outside the data
        label = f"{ev.ticker} {pd.Timestamp(ev.ex_date):%Y-%m-%d}"
        prev, open_e = close[rows[e - 1]], opens[rows[e]]
        if not (prev > 0 and open_e > 0):
            raise ValueError(f"{label}: non-positive price around the ex-date; run clean() first")
        gap = open_e / prev                                       # ex-date opening gap in this data

        if str(getattr(ev, "action_type", "")).upper() == "DIVIDEND":
            amount = _dividend_amount(ev.purpose)
            if amount is None:
                raise ValueError(f"{label}: no rupee amount found in purpose {ev.purpose!r}")
            f, method = 1 - amount / prev, f"dividend Rs {amount:g}"
            if not 0 < f < 1:
                raise ValueError(f"{label}: dividend Rs {amount:g} vs previous close {prev:.2f} gives factor {f:.3f}")
            if abs(f - gap) > 0.05:                               # amount and price in different units?
                print(f"  warning {label}: dividend factor {f:.3f} differs from the opening gap {gap:.3f}")
        else:
            f, method = gap, "ex-date open"

        factor[rows[:e]] *= f
        log.append({"ticker": ev.ticker, "ex_date": pd.Timestamp(ev.ex_date).date(), "method": method,
                    "prev_close": prev, "ex_open": open_e, "factor": f})

    for col in price_cols:
        if col in out.columns:
            if keep_raw:
                out[f"{col}_raw"] = out[col]
            out[col] = out[col].to_numpy(dtype=float) * factor

    if verbose:
        print(f"adjust_prices: adjusted {len(log)} of {len(events)} events "
              f"({int((factor != 1).sum())} rows rescaled, columns: {', '.join(c for c in price_cols if c in out.columns)})")
        if log:
            print(pd.DataFrame(log).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return out


def remove_corporate_action_windows(df, horizon, lookbacks, target_col="target", events=None,
                                    date_col="datetime", ticker_col="ticker", verbose=True):
    """Set target and feature values to NaN where their window spans a corporate-action ex-date.

    Windows are counted in rows (trading days) per ticker, like the shifts that built them.
    With e = the ticker's first row on or after the ex-date:
      - target looks forward `horizon` rows -> NaN on the `horizon` rows before e
      - a feature looking back k rows      -> NaN on rows e .. e + k - 1

    Values are blanked rather than rows dropped, so each column loses only its own window
    and the row-based history stays intact.

    df        : long panel, one row per (date, ticker); dates in the index or in `date_col`
    horizon   : rows the target looks ahead
    lookbacks : {feature_column: rows it looks back}, e.g. {"momentum_63d": 63}
    events    : DataFrame with ticker, ex_date; default load_corporate_actions()
    """
    events = load_corporate_actions() if events is None else events
    out = df.copy()
    dates = np.asarray(out.index if out.index.name == date_col else out[date_col], dtype="datetime64[ns]")
    tickers = out[ticker_col].to_numpy()

    windows = {target_col: (-horizon, 0)} if target_col else {}   # (start, stop) relative to e
    windows.update({col: (0, k) for col, k in lookbacks.items()})
    blanked = {col: 0 for col in windows}

    for ev in events.itertuples(index=False):
        rows = np.flatnonzero(tickers == ev.ticker)
        if rows.size == 0:
            continue                                              # ticker not in this data
        rows = rows[np.argsort(dates[rows], kind="stable")]
        e = np.searchsorted(dates[rows], np.datetime64(ev.ex_date, "ns"))
        if e == 0 or e == rows.size:
            continue                                              # jump falls outside the data
        for col, (start, stop) in windows.items():
            idx = rows[max(e + start, 0):e + stop]
            j = out.columns.get_loc(col)
            blanked[col] += int(out.iloc[idx, j].notna().sum())
            out.iloc[idx, j] = np.nan

    if verbose:
        hit = events["ticker"].isin(set(tickers)).sum()
        print(f"corporate_actions: {hit} of {len(events)} events fall on tickers in this data; "
              f"values set to NaN per column:")
        for col, n in blanked.items():
            print(f"  {col:<20} {n:>5}")
    return out
