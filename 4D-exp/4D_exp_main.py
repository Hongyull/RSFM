# =============================================================================
# Compound Hawkes Processes for Limit Order Book Events
# MSc Mini-Project Notebook
#
# This notebook is self-contained. It walks you through:
#   1. What a Limit Order Book (LOB) is and how to read LOBSTER data
#   2. Visualising the LOB for 5 stocks: AMZN, AAPL, GOOG, MSFT, TSLA
#   3. Computing stylised facts (inter-arrivals, autocorrelation)
#   4. Fitting a Hawkes process model to order-flow event timestamps
#
# Required packages:
#   pip install numpy pandas matplotlib scipy statsmodels
#
# LOBSTER data format:
#   https://lobsterdata.com/info/DataStructure.php
#   Each stock-day has two files:
#     <TICKER>_<DATE>_34200000_57600000_message_10.csv
#     <TICKER>_<DATE>_34200000_57600000_orderbook_10.csv
#
# Set DATA_PATH below to the folder containing all your LOBSTER CSV files.
# =============================================================================

from cProfile import label
import time
import os
import datetime as dt
import warnings
warnings.filterwarnings("ignore")

from matplotlib.pylab import beta
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
from matplotlib.patches import FancyArrowPatch
from scipy.optimize import minimize
from statsmodels.tsa.api import VAR
from scipy import stats

# ---------------------------------------------------------------------------
# Global display settings
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "figure.figsize"  : (12, 5),
    "axes.spines.top" : False,
    "axes.spines.right": False,
    "axes.grid"       : True,
    "grid.alpha"      : 0.3,
    "font.size"       : 11,
})

STOCKS   = ["AMZN", "AAPL", "GOOG", "MSFT", "INTC"]
COLORS   = {"AMZN": "#FF9900", "AAPL": "#555555", "GOOG": "#4285F4",
            "MSFT": "#00A4EF", "INTC": "#CC0000"}

# ─────────────────────────────────────────────────────────────────────────────
# 0.  CONFIGURE PATHS  (edit these two lines)
# ─────────────────────────────────────────────────────────────────────────────
DATA_PATH  = "data/"          # folder containing all LOBSTER CSV files from https://data.lobsterdata.com/info/DataSamples.php
START_DATE = "2012-06-21"     # first date to load (YYYY-MM-DD)
END_DATE   = "2012-06-21"     # last  date to load (YYYY-MM-DD)


# =============================================================================
# SECTION 1 — LOBSTER DATA LOADER
# =============================================================================
# ─────────────────────────────────────────────────────────────────────────────
# 1.1  Background: what does a Limit Order Book look like?
# ─────────────────────────────────────────────────────────────────────────────
"""
A Limit Order Book (LOB) records every buy and sell order that has been
submitted but not yet filled.  Think of it as two sorted queues:

   BID SIDE (buyers)            ASK SIDE (sellers)
   ─────────────────            ─────────────────
   Best bid  ← $ 99.98  ...  $ 100.02 →  Best ask
             ← $ 99.96  ...  $ 100.04 →
             ← $ 99.94  ...  $ 100.06 →

   • Spread  = Best ask − Best bid  (the cost of immediately trading)
   • Mid-price = (Best ask + Best bid) / 2

LOBSTER records *every* event that changes this book:
   Type 1 → New limit order arrives         (adds liquidity)
   Type 2 → Partial cancellation            (removes some volume)
   Type 3 → Full deletion                   (order withdrawn)
   Type 4 → Visible limit order executed    (a market order hit it)
   Type 5 → Hidden limit order executed
   Type 7 → Trading halt
"""

class Loader:
    """
    Loads and pre-processes LOBSTER message + order-book files.

    Parameters
    ----------
    ric       : str   Ticker symbol, e.g. "AMZN" or "AMZN.O"
    sDate     : str   Start date "YYYY-MM-DD"
    eDate     : str   End  date  "YYYY-MM-DD"
    nlevels   : int   Number of price levels to retain (default 10)
    dataPath  : str   Folder containing the LOBSTER CSV files
    """

    # ── Event-type labels (for plots and printed output) ──────────────────
    EVENT_LABELS = {
        1: "New Limit Order",
        2: "Partial Cancel",
        3: "Full Delete",
        4: "Market Order (visible)",
        5: "Market Order (hidden)",
        7: "Trading Halt",
    }

    def __init__(self, ric, sDate, eDate, **kwargs):
        self.ric      = ric.split(".")[0]   # strip exchange suffix if present
        self.sDate    = sDate
        self.eDate    = eDate
        self.nlevels  = kwargs.get("nlevels",  10)
        self.dataPath = kwargs.get("dataPath", DATA_PATH)

    # ── Internal helpers ──────────────────────────────────────────────────
    def _col_names(self):
        """Return column names for the order-book file (up to nlevels)."""
        sides   = ["Ask Price", "Ask Size", "Bid Price", "Bid Size"]
        all_names, keep = [], []
        for lvl in range(1, 11):
            for s in sides:
                col = f"{s} {lvl}"
                all_names.append(col)
                if lvl <= self.nlevels:
                    keep.append(col)
        return all_names, keep

    def _find_file(self, date_str, kind):
        """
        Locate a LOBSTER file.  Handles the two most common naming schemes:
          <TICKER>_<DATE>_34200000_57600000_<kind>_10.csv
          <TICKER>_<DATE>_34200000_57600000_<kind>_5.csv
        """
        for levels_tag in ["10", "5"]:
            fname = f"{self.ric}_{date_str}_34200000_57600000_{kind}_{levels_tag}.csv"
            if os.path.exists(os.path.join(self.dataPath, fname)):
                return os.path.join(self.dataPath, fname)
        return None

    # ── Public API ────────────────────────────────────────────────────────
    def load(self):
        """
        Load and clean all available trading days.

        Returns
        -------
        list of pd.DataFrame
            One DataFrame per trading day.  Each DataFrame contains the
            LOBSTER message columns plus the order-book columns, restricted
            to the continuous-trading session.
        """
        data = []
        all_names, keep_cols = self._col_names()

        for d in pd.date_range(self.sDate, self.eDate, freq="B"):  # business days
            date_str = d.strftime("%Y-%m-%d")
            msg_path = self._find_file(date_str, "message")
            ob_path  = self._find_file(date_str, "orderbook")

            if msg_path is None or ob_path is None:
                continue

            print(f"  Loading {self.ric}  {date_str} …")

            # ── Message book ──────────────────────────────────────────────
            msg = pd.read_csv(
                msg_path,
                names=["Time", "Type", "OrderID", "Size", "Price", "TradeDirection", "tmp"],
            )

            # Restrict to 09:30 – 16:00 (in seconds after midnight)
            t_open  = 9.5 * 3600   # 34200 s
            t_close = 16.0 * 3600  # 57600 s
            msg = msg[(msg.Time >= t_open) & (msg.Time <= t_close)].copy()

            # Identify the opening auction (first Type==6 event) and any
            # closing auction (second Type==6 event, or end-of-day).
            type6 = msg[msg.Type == 6]
            if type6.empty:
                # No auction markers → use full session
                t_start, t_end = t_open, t_close
            else:
                t_start = type6.iloc[0].Time
                t_end   = type6.iloc[1].Time if len(type6) > 1 else t_close

            msg = msg[(msg.Time >= t_start) & (msg.Time <= t_end)].copy()

            # ── Order book ────────────────────────────────────────────────
            ob = pd.read_csv(ob_path, names=all_names)[keep_cols]

            # Align to the same rows as the filtered message book
            row_idx = ob.index[
                (msg.index[0] <= ob.index) & (ob.index <= msg.index[-1])
                ]
            # Safer: use positional iloc based on original message index
            ob_idx = msg.index  # same row numbers as the original file
            ob_aligned = ob.loc[ob_idx]

            # Convert prices from integer ticks (×10 000) to USD
            price_cols = [c for c in ob_aligned.columns if "Price" in c]
            ob_aligned = ob_aligned.copy()
            ob_aligned[price_cols] = ob_aligned[price_cols] / 10_000.0
            msg["Price"] = msg["Price"] / 10_000.0

            # ── Combine & tag ─────────────────────────────────────────────
            combined = pd.concat([msg.reset_index(drop=True),
                                  ob_aligned.reset_index(drop=True)], axis=1)
            combined["Date"] = date_str
            combined["Ticker"] = self.ric
            # Zero-based time (seconds from open)
            combined["TimeSinceOpen"] = combined["Time"] - t_start

            data.append(combined)

        if not data:
            print(f"  ⚠  No data found for {self.ric} between {self.sDate} and {self.eDate}.")
            print(f"     Expected files in: {os.path.abspath(self.dataPath)}")

        return data

    def load12DTimestamps(self):
        """
        Return event-time arrays for the 12-dimensional Hawkes model:
          [lo_deep_Bid, co_deep_Bid, lo_top_Bid, co_top_Bid, mo_Bid,
           lo_inspread_Bid,
           lo_inspread_Ask, mo_Ask, co_top_Ask, lo_top_Ask,
           co_deep_Ask, lo_deep_Ask]

        (Bid-side list is reversed so that the ordering is symmetric.)

        Returns
        -------
        dict  {date_string : list of 12 np.ndarray of timestamps}
        """
        data = self.load()
        if not data:
            return {}

        offset = 9.5 * 3600
        order_types = {"limit": [1], "cancel": [2, 3], "market": [4]}
        res = {}

        for df in data:
            df = df.copy()
            df["Time"] -= offset
            df["BidDiff"]  = df["Bid Price 1"].diff()
            df["AskDiff"]  = df["Ask Price 1"].diff()
            df["BidDiff2"] = df["Bid Price 2"].diff()
            df["AskDiff2"] = df["Ask Price 2"].diff()

            arr, df_res_l = [], []

            for s in [1, -1]:
                side = "Bid" if s == 1 else "Ask"
                lo = df[(df.Type.isin(order_types["limit"]))  & (df.TradeDirection == s)]
                co = df[(df.Type.isin(order_types["cancel"])) & (df.TradeDirection == s)]
                mo = df[(df.Type.isin(order_types["market"])) & (df.TradeDirection == s)]

                at_top = lambda x: (
                        (x["Price"] <= x["Ask Price 1"] + 1e-3) and
                        (x["Price"] >= x["Bid Price 1"] - 1e-3)
                )
                at_lvl2 = lambda x, sd: np.isclose(x.Price, x[f"{sd} Price 2"])

                lo_deep     = lo[lo.apply(at_lvl2, sd=side, axis=1)].copy()
                lo_deep["event"] = f"lo_deep_{side}"

                co_deep     = co[co.apply(at_lvl2, sd=side, axis=1) |
                                 (((co["BidDiff2"] < 0) & (co["BidDiff"] == 0)) |
                                  ((co["AskDiff2"] > 0) & (co["AskDiff"] == 0)))].copy()
                co_deep["event"] = f"co_deep_{side}"

                lo_inspread = lo[((lo["BidDiff"] > 0) | (lo["AskDiff"] < 0))].copy()
                lo_inspread["event"] = f"lo_inspread_{side}"

                lo_top = lo[lo.apply(at_top, axis=1)].copy()
                lo_top = lo_top[lo_top[f"{side}Diff"] == 0].copy()
                lo_top["event"] = f"lo_top_{side}"

                co_top = co[co.apply(at_top, axis=1)].copy()
                co_top["event"] = f"co_top_{side}"

                mo["event"] = f"mo_{side}"

                df_res_l.append(pd.concat([lo_deep, co_deep, lo_top, co_top, mo, lo_inspread]))

                l = [lo_deep.Time.values, co_deep.Time.values, lo_top.Time.values,
                     co_top.Time.values, mo.Time.values, lo_inspread.Time.values]
                if s == 1:
                    l.reverse()
                arr += l

            res[df.Date.iloc[0]] = arr

        return res

    def load8DTimestamps_Bacry(self):
        """
        Return event-time arrays for the 8-dimensional Hawkes model of
        Bacry et al. (2016):
          [P_Bid, mo_Bid, lo_top_Bid, co_top_Bid,
           co_top_Ask, lo_top_Ask, mo_Ask, P_Ask]
        where P_* = price-change events on that side.

        Returns
        -------
        dict  {date_string : list of 8 np.ndarray of timestamps}
        """
        data = self.load()
        if not data:
            return {}

        offset = 9.5 * 3600
        order_types = {"limit": [1], "cancel": [2, 3], "market": [4]}
        res = {}

        for df in data:
            df = df.copy()
            df["Time"] -= offset
            df["BidDiff"] = df["Bid Price 1"].diff()
            df["AskDiff"] = df["Ask Price 1"].diff()

            arr, df_res_l = [], []

            for s in [1, -1]:
                side = "Bid" if s == 1 else "Ask"
                at_top = lambda x: (
                        (x["Price"] <= x["Ask Price 1"] + 1e-3) and
                        (x["Price"] >= x["Bid Price 1"] - 1e-3)
                )

                P  = df[df[f"{side}Diff"] != 0].copy()
                P["event"] = f"pc_{side}"

                mo = df[(df.Type.isin(order_types["market"])) &
                        (df.TradeDirection == s) &
                        (df[f"{side}Diff"] == 0)].copy()
                mo["event"] = f"mo_{side}"

                lo = df[(df.Type.isin(order_types["limit"]))  &
                        (df.TradeDirection == s) & (df[f"{side}Diff"] == 0)]
                co = df[(df.Type.isin(order_types["cancel"])) &
                        (df.TradeDirection == s) & (df[f"{side}Diff"] == 0)]

                lo_top = lo[lo.apply(at_top, axis=1)].copy()
                lo_top["event"] = f"lo_top_{side}"

                co_top = co[co.apply(at_top, axis=1)].copy()
                co_top["event"] = f"co_top_{side}"

                df_res_l.append(pd.concat([P, mo, lo_top, co_top]))

                l = [P.Time.values, mo.Time.values, lo_top.Time.values, co_top.Time.values]
                if s == 1:
                    l.reverse()
                arr += l

            res[df.Date.iloc[0]] = arr

        return res
    def load4DTimestamps(self, include_hidden=False, data=None):
        """
    Return event-time arrays for a simple 4-dimensional Hawkes model:
      [limit_buy, limit_sell, market_buy, market_sell]

    Definitions
    -----------
    limit_buy   : Type 1 & TradeDirection ==  1
    limit_sell  : Type 1 & TradeDirection == -1
    market_buy  : Type 4 (& 5 if include_hidden=True) & TradeDirection ==  1
    market_sell : Type 4 (& 5 if include_hidden=True) & TradeDirection == -1

    Returns
    -------
    dict {date_string : list of 4 np.ndarray of timestamps}
        """
        if data is None:
            data = self.load()
        if not data:
            return {}
        
        offset = 9.5 * 3600
        market_types = [4, 5] if include_hidden else [4]
        res = {}

        for df in data:
            x = df.copy()
            x["Time"] -= offset

            limit_buy = x[
                (x["Type"] == 1) & (x["TradeDirection"] == 1)
            ]["Time"].values

            limit_sell = x[
                (x["Type"] == 1) & (x["TradeDirection"] == -1)
            ]["Time"].values

            market_buy = x[
                (x["Type"].isin(market_types)) & (x["TradeDirection"] == 1)
            ]["Time"].values

            market_sell = x[
                (x["Type"].isin(market_types)) & (x["TradeDirection"] == -1)
            ]["Time"].values

            arr = [
                np.sort(limit_buy[np.isfinite(limit_buy)]),
                np.sort(limit_sell[np.isfinite(limit_sell)]),
                np.sort(market_buy[np.isfinite(market_buy)]),
                np.sort(market_sell[np.isfinite(market_sell)]),
            ]

            res[x["Date"].iloc[0]] = arr

        return res

    def loadBinned(self, binLength=1, filterTop=False):
        """
        Bin events into fixed-length intervals of `binLength` seconds.

        Returns
        -------
        dict  {date_string : {event_key : DataFrame with columns count, Size}}
        """
        data = self.load()
        order_types = {"limit": [1], "cancel": [2, 3], "market": [4]}
        binnedData = {}

        for df in data:
            binnedL = {}
            for k, v in order_types.items():
                for s in [1, -1]:
                    side = "bid" if s == 1 else "ask"
                    l = df[(df.Type.isin(v)) & (df.TradeDirection == s)].copy()
                    if filterTop:
                        l = l[l.apply(
                            lambda x: (x["Price"] <= x["Ask Price 1"] + 1e-3) and
                                      (x["Price"] >= x["Bid Price 1"] - 1e-3), axis=1
                        )]
                    l["count"] = 1
                    bins   = np.arange(df.Time.min() - 1e-3, df.Time.max(), binLength)
                    labels = np.arange(0, len(bins) - 1)
                    l["binIndex"] = pd.cut(l["Time"], bins=bins, labels=labels)
                    binL = l.groupby("binIndex").sum()[["count", "Size"]]
                    binL.reset_index(inplace=True)
                    binnedL[f"{k}_{side}"] = binL
            binnedData[df.Date.iloc[0]] = binnedL

        return binnedData


# =============================================================================
# SECTION 5 — 1-D HAWKES PROCESS (exponential kernel)
# =============================================================================
"""
The Hawkes process is a *self-exciting* point process.  Each event raises
the future intensity (rate of arrivals), which then decays exponentially.

Intensity:
  λ(t) = μ  +  Σ_{tᵢ < t}  α · exp(−β (t − tᵢ))
            ↑               ↑
      baseline rate      self-excitation

Parameters:
  μ (mu)    — background (unconditional) intensity  [events/sec]
  α (alpha) — jump in intensity after each event
  β (beta)  — decay rate of the excitation

Branching ratio:  n = α/β
  n < 1  →  process is stationary (does not explode)
  n ≈ 0  →  close to a Poisson process (no memory)
  n → 1  →  near-critical, heavy clustering

Log-likelihood:
  ℓ(μ,α,β) = Σᵢ log λ(tᵢ)  −  ∫₀ᵀ λ(t) dt
"""


def multi_hawkes_intensity(t, dim, histories, mu, alpha, beta):
    """
    4D Hawkes intensity for dimension `dim`.

    Parameters
    ----------
    t : float
        evaluation time
    dim : int
        which component intensity to evaluate (0,1,2,3)
    histories : list of np.ndarray
        [T_lb, T_ls, T_mb, T_ms]
    mu : np.ndarray shape (4,)
    alpha : np.ndarray shape (4, 4)
    beta : float
        shared decay parameter
    """
    lam = mu[dim]
    for j in range(4):
        past = histories[j][histories[j] < t]
        if len(past) > 0:
            lam += np.sum(alpha[dim, j] * np.exp(-beta * (t - past)))
    return lam


def multi_hawkes_loglik(params, Ts, T_end):
    """
    Negative log-likelihood for 4D Hawkes with shared beta.

    params layout:
      mu[0:4], alpha[4:20] reshaped to (4,4), beta[-1]
    """
    d = 4
    mu = params[:d]
    alpha = params[d:d + d*d].reshape(d, d)
    beta = params[-1]

    if np.any(mu <= 0) or np.any(alpha < 0) or beta <= 0:
        return np.inf

    ll = 0.0

    # log intensity term
    for i in range(d):
        for t in Ts[i]:
            lam = mu[i]
            for j in range(d):
                past = Ts[j][Ts[j] < t]
                if len(past) > 0:
                    lam += np.sum(alpha[i, j] * np.exp(-beta * (t - past)))
            if lam <= 0:
                return np.inf
            ll += np.log(lam)

    # compensator term
    compensator = 0.0
    for i in range(d):
        compensator += mu[i] * T_end
        for j in range(d):
            if len(Ts[j]) > 0:
                compensator += (alpha[i, j] / beta) * np.sum(
                    1.0 - np.exp(-beta * (T_end - Ts[j]))
                )

    return -(ll - compensator)

def flatten_4d_events(Ts):
    events = []
    for dim, T in enumerate(Ts):
        for t in T:
            events.append((float(t), dim))
    events.sort(key=lambda x: x[0])

    times = np.array([e[0] for e in events], dtype=float)
    dims  = np.array([e[1] for e in events], dtype=int)
    return times, dims

def multi_hawkes_loglik_fast(params, Ts, T_end):
    """
    Fast negative log-likelihood for 4D Hawkes with shared beta.
    Uses recursive state updates instead of rescanning all past events.
    """
    d = 4
    mu = params[:d]
    alpha = params[d:d + d*d].reshape(d, d)
    beta = params[-1]

    if np.any(mu <= 0) or np.any(alpha < 0) or beta <= 0:
        return np.inf

    times, dims = flatten_4d_events(Ts)
    if len(times) == 0:
        return np.inf

    # g[j] = accumulated decayed contribution from source dimension j
    g = np.zeros(d, dtype=float)

    ll = 0.0
    t_prev = 0.0

    for n in range(len(times)):
        t = times[n]
        dt = t - t_prev

        # decay all source states
        if dt > 0:
            decay = np.exp(-beta * dt)
            g *= decay

        # intensity vector just BEFORE current event happens
        lam_vec = mu + alpha @ g
        dim = dims[n]
        lam = lam_vec[dim]

        if lam <= 0 or not np.isfinite(lam):
            return np.inf

        ll += np.log(lam)

        # after the event, update the source state of its own dimension
        g[dim] += 1.0
        t_prev = t

    # compensator
    compensator = np.sum(mu) * T_end
    for j in range(d):
        if len(Ts[j]) > 0:
            compensator += np.sum(alpha[:, j]) / beta * np.sum(
                1.0 - np.exp(-beta * (T_end - Ts[j]))
            )

    return -(ll - compensator)

def fit_hawkes_4d(Ts, label="4D Hawkes"):
    """
    Fit a 4D Hawkes model with shared beta.

    Ts = [T_lb, T_ls, T_mb, T_ms]
    """
    d = 4
    Ts = [np.sort(np.asarray(T, dtype=float)) for T in Ts]
    Ts = [T[np.isfinite(T)] for T in Ts]

    nonempty = [T for T in Ts if len(T) > 0]
    if len(nonempty) == 0:
        print(f"  ⚠  No events found for {label}.")
        return None

    # shift all times so earliest event is at 0
    t0 = min(T[0] for T in nonempty)
    Ts = [T - t0 for T in Ts]

    nonempty = [T for T in Ts if len(T) > 0]
    T_end = max(T[-1] for T in nonempty)

    # basic sanity: each dimension should have at least a few events
    counts = [len(T) for T in Ts]
    if min(counts) < 10:
        print(f"  ⚠  Too few events in at least one dimension for {label}: {counts}")
        return None

    mu0 = np.array([max(len(T) / T_end * 0.3, 1e-4) for T in Ts])
    alpha0 = 0.05 * np.ones((d, d))
    beta0 = 1.0

    x0 = np.concatenate([mu0, alpha0.ravel(), [beta0]])

    bounds = (
        [(1e-6, None)] * d +
        [(0.0, None)] * (d * d) +
        [(1e-4, None)]
    )

    t0 = time.time()
    test = multi_hawkes_loglik_fast(x0, Ts, T_end)
    print("LL eval time:", time.time() - t0)

    res = minimize(
        multi_hawkes_loglik_fast,
        x0,
        args=(Ts, T_end),
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 100}
    )

    if not res.success:
        print(f"  ⚠  4D fit did not fully converge: {res.message}")

    mu = res.x[:d]
    alpha = res.x[d:d + d*d].reshape(d, d)
    beta = res.x[-1]

    rho, M, eigvals = compute_multivariate_branching_ratio(alpha, beta)

    print(f"\n{'─'*60}")
    print(f"  4D Hawkes fit — {label}")
    print(f"  mu = {mu}")
    print(f"  beta = {beta:.5f}")
    print("  alpha matrix:")
    print(alpha)
    print("  branching matrix M = alpha / beta:")
    print(M)
    print(f"  Spectral radius rho(M) = {rho:.5f}")

    if rho >= 1:
        print("  ⚠  rho(M) >= 1 → non-stationary / unstable multivariate Hawkes.")
    else:
        print(f"  ✓ rho(M) < 1 → stable multivariate Hawkes.")
    print(f"{'─'*60}\n")

    return {
    "mu": mu,
    "alpha": alpha,
    "beta": beta,
    "branching_matrix": M,
    "branching_ratio": rho,
    "eigvals": eigvals,
    "result": res}

def compute_multivariate_branching_ratio(alpha, beta):
    """
    Multivariate branching ratio for shared-beta Hawkes:
        M = alpha / beta
        branching ratio = spectral radius rho(M)

    Returns
    -------
    rho : float
        spectral radius of M
    M : np.ndarray
        branching matrix
    eigvals : np.ndarray
        eigenvalues of M
    """
    M = alpha / beta
    eigvals = np.linalg.eigvals(M)
    rho = np.max(np.abs(eigvals))
    return float(np.real(rho)), M, eigvals


def compute_4d_residuals(Ts, mu, alpha, beta, dim, n_steps=25):
    """
    Compute time-changed residual increments for dimension `dim`
    in a 4D Hawkes model using simple numerical integration.
    """
    T_dim = np.sort(np.asarray(Ts[dim], dtype=float))
    if len(T_dim) < 2:
        return np.array([])

    residuals = []

    for k in range(1, len(T_dim)):
        t0 = T_dim[k - 1]
        t1 = T_dim[k]

        grid = np.linspace(t0, t1, n_steps)
        lam_vals = np.array([
            multi_hawkes_intensity(t, dim, Ts, mu, alpha, beta)
            for t in grid
        ])

        tau = np.trapz(lam_vals, grid)
        residuals.append(tau)

    return np.array(residuals)

def plot_residual_qqplot_4d(
    Ts,
    mu,
    alpha,
    beta,
    ticker,
    max_events_per_dim=1500,
    n_steps=25
):
    """
    4D Hawkes goodness-of-fit via per-dimension QQ plots against Exp(1).

    Because full-sample QQ plots can be extremely slow for large datasets,
    this function uses at most `max_events_per_dim` events from each dimension.
    """

    dim_names = ["limit buy", "limit sell", "market buy", "market sell"]

    # Subsample for speed
    Ts_small = []
    for T in Ts:
        T = np.sort(np.asarray(T, dtype=float))
        if len(T) > max_events_per_dim:
            Ts_small.append(T[:max_events_per_dim])
        else:
            Ts_small.append(T)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.flatten()

    for dim, ax in enumerate(axes):
        print(f"Computing 4D QQ residuals for dim {dim} ({dim_names[dim]}) ...")

        resids = compute_4d_residuals(
            Ts_small, mu, alpha, beta, dim, n_steps=n_steps
        )

        if len(resids) < 10:
            ax.text(0.5, 0.5, "Too few residuals", ha="center", va="center")
            ax.set_title(dim_names[dim])
            ax.set_xlabel("Theoretical Exp(1) quantiles")
            ax.set_ylabel("Empirical quantiles")
            continue

        quantiles_emp = np.sort(resids)
        quantiles_th = -np.log(
            1 - np.linspace(0.01, 0.99, len(quantiles_emp))
        )

        ax.plot(
            quantiles_th,
            quantiles_emp,
            ".",
            alpha=0.5,
            ms=3
        )

        lim = max(quantiles_th.max(), quantiles_emp.max())
        ax.plot([0, lim], [0, lim], "r--", lw=1.2)

        ax.set_title(dim_names[dim])
        ax.set_xlabel("Theoretical Exp(1) quantiles")
        ax.set_ylabel("Empirical quantiles")
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        f"{ticker} — 4D Hawkes residual QQ plots",
        fontweight="bold"
    )
    plt.tight_layout()

    fname = f"hawkes_qq_4d_{ticker}.png"
    plt.savefig(fname, dpi=120, bbox_inches="tight")
    plt.show()
    print(f"Saved: {fname}")

def plot_branching_matrix(M, ticker, dim_names=None):
    if dim_names is None:
        dim_names = ["LB", "LS", "MB", "MS"]

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(M, aspect="auto")
    plt.colorbar(im, ax=ax, shrink=0.85)

    ax.set_xticks(range(len(dim_names)))
    ax.set_yticks(range(len(dim_names)))
    ax.set_xticklabels(dim_names)
    ax.set_yticklabels(dim_names)

    ax.set_xlabel("Source event type")
    ax.set_ylabel("Triggered event type")
    ax.set_title(f"{ticker} — Branching Matrix M = alpha / beta", fontweight="bold")

    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=9)

    plt.tight_layout()
    fname = f"branching_matrix_{ticker}.png"
    plt.savefig(fname, dpi=120, bbox_inches="tight")
    plt.show(block=False)
    print(f"Saved: {fname}")

# =============================================================================
# SECTION 6 — MAIN PIPELINE
# =============================================================================

def run_pipeline(tickers=None, start=START_DATE, end=END_DATE, data_path=DATA_PATH):
    """
    End-to-end pipeline: load → visualise LOB → stylised facts → Hawkes fit.

    Parameters
    ----------
    tickers   : list of str   Ticker symbols (default: STOCKS = the 5 stocks)
    start     : str            "YYYY-MM-DD"
    end       : str            "YYYY-MM-DD"
    data_path : str            Folder with LOBSTER files
    """
    if tickers is None:
        tickers = STOCKS



    # ── 2.1  Per-stock loading and LOB plots ────────────────────────────────
    summaries = {}
    hawkes_params = {}

    for ticker in tickers:
        print(f"\n{'='*65}")
        print(f"  Loading {ticker} …")
        print(f"{'='*65}")

        loader = Loader(ticker, start, end, dataPath=data_path, nlevels=10)
        daily  = loader.load()

        if not daily:
            print(f"  ⚠  Skipping {ticker} (no data found).")
            continue

        df = daily[0]
        t_open_buffer  = df["Time"].min() + 3600   # drop first hour
        t_close_buffer = df["Time"].max() - 3600   # drop last  hour
        df = df[(df["Time"] >= t_open_buffer) & (df["Time"] <= t_close_buffer)].copy()
        summaries[ticker] = df


        # ── 4D Hawkes fit on order-flow timestamps ───────────────────────
        ts_dict = loader.load4DTimestamps(include_hidden=False, data=[df])

        if ts_dict:
            date_key = list(ts_dict.keys())[0]
            Ts = ts_dict[date_key]

            counts = [len(T) for T in Ts]
            print(f"\n  ── 4D Hawkes ({ticker}) ──")
            print(f"  Event counts [LB, LS, MB, MS] = {counts}")

            if min(counts) >= 10:
                fit4d = fit_hawkes_4d(Ts, label=f"{ticker} 4D order flow")
                if fit4d is not None:
                    hawkes_params[ticker] = fit4d
                    plot_branching_matrix(fit4d["branching_matrix"], ticker)
                    Ts_small = [T[:2000] for T in Ts]
                    plot_residual_qqplot_4d(Ts_small, fit4d["mu"], fit4d["alpha"], fit4d["beta"], ticker)
            else:
                print(f"  ⚠  Not enough events in at least one dimension for 4D fit ({ticker}).")
        else:
            print(f"  ⚠  No 4D timestamps available for {ticker}.")



    # ── Hawkes parameter comparison ────────────────────────────────────────
    '''
    if hawkes_params:
        tks      = list(hawkes_params.keys())
        mu_vals  = [hawkes_params[t][0] for t in tks]
        br_vals  = [hawkes_params[t][1] / hawkes_params[t][2] for t in tks]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
        fig.suptitle("Hawkes Parameters — Cross-stock Comparison", fontweight="bold")

        ax1.bar(tks, mu_vals,  color=[COLORS.get(t, "grey") for t in tks])
        ax1.set_title("Background Rate μ (events/sec)")
        ax1.set_ylabel("μ")

        ax2.bar(tks, br_vals, color=[COLORS.get(t, "grey") for t in tks])
        ax2.axhline(1, color="red", ls="--", lw=1, label="Stationarity boundary")
        ax2.set_title("Branching Ratio α/β")
        ax2.set_ylabel("α/β")
        ax2.legend(fontsize=9)

        for ax in [ax1, ax2]:
            for bar in ax.patches:
                ax.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() * 1.01,
                        f"{bar.get_height():.3f}",
                        ha="center", va="bottom", fontsize=8)

        plt.tight_layout()
        plt.savefig("hawkes_comparison.png", dpi=120, bbox_inches="tight")
        plt.show()
        print("Saved: hawkes_comparison.png")

    print("\n✓  Pipeline complete.")
    return summaries, hawkes_params
'''

# =============================================================================
# SECTION 7 — STUDENT EXPERIMENTS
# =============================================================================
"""
Once you have run run_pipeline() above, try the following extensions:

─────────────────────────────────────────────────────────────────────────────
Experiment 1 — Bin-size sensitivity
─────────────────────────────────────────────────────────────────────────────
  for bin_length in [0.5, 1.0, 5.0, 30.0]:
      var_memory_test(df_AMZN, "AMZN", bin_length=bin_length)

  Does the selected VAR lag change?  What does this tell you about the
  time-scale of order-flow memory?

─────────────────────────────────────────────────────────────────────────────
Experiment 2 — Directional asymmetry
─────────────────────────────────────────────────────────────────────────────
  Fit separate Hawkes models to buy-initiated and sell-initiated trades:

  mo_buy  = df[(df.Type == 4) & (df.TradeDirection ==  1)].Time.values
  mo_sell = df[(df.Type == 4) & (df.TradeDirection == -1)].Time.values

  fit_hawkes(mo_buy,  "AMZN buy-side")
  fit_hawkes(mo_sell, "AMZN sell-side")

  Compare branching ratios.  Are buy and sell flows equally self-exciting?

─────────────────────────────────────────────────────────────────────────────
Experiment 3 — Power-law vs exponential kernel
─────────────────────────────────────────────────────────────────────────────
  Replace the exponential kernel  α·exp(−β·Δt)  with a power-law:
    h(Δt) = c / (1 + Δt/τ)^η

  Fit by adding a power_law_loglik() function and compare AIC values
  against the exponential model.

─────────────────────────────────────────────────────────────────────────────
Experiment 4 — De-drift the Hawkes  
─────────────────────────────────────────────────────────────────────────────
There seems to be a negative drift on this date for all the stocks, perhaps better
Hawkes would be  λ(t) = (μ_0 + μ_1 * t) + Σ α·exp(-β·(t - tᵢ))

Modify the code to add this new parameter and see if it improves your QQ plots.
"""

# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    # ── Quick-start ────────────────────────────────────────────────────────
    # Edit DATA_PATH, START_DATE, END_DATE at the top of the file, then run:
    #
    #   python main.py
    #
    # or, to run only a subset of stocks:
    #   summaries, params = run_pipeline(
    #       tickers=["AMZN", "AAPL"],
    #       data_path="my_data/"
    #   )
    # ──────────────────────────────────────────────────────────────────────

    summaries, hawkes_params = run_pipeline()
