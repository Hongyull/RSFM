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

import os
import datetime as dt
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
from matplotlib.patches import FancyArrowPatch
from scipy.optimize import minimize
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import acf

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
RESULTS_DIR = "results"       # all charts / CSV outputs are saved here
os.makedirs(RESULTS_DIR, exist_ok=True)


def out_path(filename):
    """Return a path inside the results folder."""
    return os.path.join(RESULTS_DIR, filename)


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
# SECTION 4 — Simulation
# =============================================================================
def simulate_hawkes_2d_powerlaw(mu, alpha, c, p, T, seed=None,
                                max_events=100000, lookback=None):
    """
    Simulate a 2D Hawkes process with shared power-law kernel

        phi(u) = (c + u)^(-p),   c > 0, p > 1

    using Ogata's thinning algorithm.

    Parameters
    ----------
    mu : array-like, shape (2,)
        Baseline intensities [mu1, mu2]
    alpha : array-like, shape (2,2)
        Excitation matrix
        [[a11, a12],
         [a21, a22]]
    c : float
        Power-law shift parameter, must be > 0
    p : float
        Power-law exponent, must be > 1
    T : float
        Simulation horizon
    seed : int or None
        Random seed
    max_events : int
        Safety cap on the total number of simulated events
    lookback : float or None
        Optional truncation window. If set, only events in the last
        `lookback` seconds are used when evaluating intensity.
        This speeds up simulation but is approximate.

    Returns
    -------
    T1 : np.ndarray
        Simulated times for type 1 events
    T2 : np.ndarray
        Simulated times for type 2 events
    events : np.ndarray
        Array of shape (n_events, 2), columns = [time, type]
        type = 0 for type 1, type = 1 for type 2
    """
    rng = np.random.default_rng(seed)

    mu = np.asarray(mu, dtype=float)
    alpha = np.asarray(alpha, dtype=float)

    if mu.shape != (2,):
        raise ValueError("mu must have shape (2,)")
    if alpha.shape != (2, 2):
        raise ValueError("alpha must have shape (2,2)")
    if c <= 0:
        raise ValueError("c must be positive")
    if p <= 1:
        raise ValueError("p must be > 1")
    if T <= 0:
        raise ValueError("T must be positive")
    if np.any(mu < 0) or np.any(alpha < 0):
        raise ValueError("mu and alpha must be nonnegative")

    # Stability check:
    # integral_0^inf (c + u)^(-p) du = c^(1-p)/(p-1)
    kernel_mass = (c ** (1.0 - p)) / (p - 1.0)
    G = alpha * kernel_mass
    rho = np.max(np.abs(np.linalg.eigvals(G)))
    if rho >= 1:
        print("⚠ Warning: spectral radius >= 1, process may be non-stationary.")

    T1 = []
    T2 = []
    events = []

    def _recent_events(arr, t_now):
        arr = np.asarray(arr, dtype=float)
        if arr.size == 0:
            return arr
        if lookback is None:
            return arr[arr < t_now]
        return arr[(arr < t_now) & (arr >= t_now - lookback)]

    def intensity_at(t_now):
        """
        Exact 2D intensity at time t_now under power-law kernel.
        """
        past1 = _recent_events(T1, t_now)
        past2 = _recent_events(T2, t_now)

        if len(past1):
            h1 = np.sum((c + (t_now - past1)) ** (-p))
        else:
            h1 = 0.0

        if len(past2):
            h2 = np.sum((c + (t_now - past2)) ** (-p))
        else:
            h2 = 0.0

        lam = mu + alpha @ np.array([h1, h2])

        # numerical safety
        lam = np.maximum(lam, 0.0)
        return lam

    t = 0.0

    while t < T and len(events) < max_events:
        # Since the kernel is decreasing in time, lambda(t) is an upper bound
        # until the next accepted event.
        lam_now = intensity_at(t)
        lam_sum = lam_now.sum()

        if lam_sum <= 0:
            break

        # Candidate jump time from dominating Poisson process
        u = rng.uniform()
        w = -np.log(u) / lam_sum
        t_candidate = t + w

        if t_candidate > T:
            break

        lam_candidate = intensity_at(t_candidate)
        lam_candidate_sum = lam_candidate.sum()

        # Thinning step
        v = rng.uniform()
        if v <= lam_candidate_sum / lam_sum:
            # Accept event
            if lam_candidate_sum <= 0:
                t = t_candidate
                continue

            p_type1 = lam_candidate[0] / lam_candidate_sum
            z = rng.uniform()

            if z <= p_type1:
                event_type = 0
                T1.append(t_candidate)
            else:
                event_type = 1
                T2.append(t_candidate)

            events.append([t_candidate, event_type])

        t = t_candidate

    return np.asarray(T1), np.asarray(T2), np.asarray(events)


def compare_stylized_facts(T_up, T_down, T_sim_up, T_sim_down, ticker):
    """
    Compare empirical vs simulated stylized facts.

    Stylized facts examined:
    1) Inter-arrival distribution
    2) Event clustering (ACF)
    3) Direction imbalance
    """

    real_all = np.sort(np.concatenate([T_up, T_down]))
    sim_all  = np.sort(np.concatenate([T_sim_up, T_sim_down]))

    real_ia = np.diff(real_all)
    sim_ia  = np.diff(sim_all)

    # Event direction series
    real_dir = np.concatenate([np.ones(len(T_up)), -np.ones(len(T_down))])
    sim_dir  = np.concatenate([np.ones(len(T_sim_up)), -np.ones(len(T_sim_down))])

    fig, axes = plt.subplots(1, 3, figsize=(15,4))
    fig.suptitle(f"{ticker} — Stylized Facts: Empirical vs Simulated", fontweight="bold")

    # -------------------------
    # 1 Inter-arrival distribution
    # -------------------------

    axes[0].hist(real_ia, bins=50, density=True, alpha=0.5, label="Real")
    axes[0].hist(sim_ia, bins=50, density=True, alpha=0.5, label="Simulated")

    axes[0].set_title("Inter-arrival distribution")
    axes[0].set_xlabel("Time between events")
    axes[0].set_ylabel("Density")
    axes[0].legend()

    # -------------------------
    # 2 Event clustering (ACF)
    # -------------------------

    max_lag = min(20, len(real_ia) - 1, len(sim_ia) - 1)

    if max_lag >= 1:
        real_acf = acf(real_ia, nlags=max_lag, fft=False)
        sim_acf  = acf(sim_ia,  nlags=max_lag, fft=False)

        lags = np.arange(len(real_acf))

        m1, s1, b1 = axes[1].stem(
            lags - 0.08, real_acf,
            linefmt="C0-",
            markerfmt="C0o",
            basefmt=" "
        )
        m2, s2, b2 = axes[1].stem(
            lags + 0.08, sim_acf,
            linefmt="C1-",
            markerfmt="C1o",
            basefmt=" "
        )

        axes[1].set_title("Inter-arrival ACF")
        axes[1].set_xlabel("Lag")
        axes[1].set_ylabel("ACF")
        axes[1].legend([m1, m2], ["Real", "Simulated"])
    else:
        axes[1].text(0.5, 0.5, "Not enough data for ACF",
                     ha="center", va="center", transform=axes[1].transAxes)
        axes[1].set_title("Inter-arrival ACF")

    # -------------------------
    # 3 Direction imbalance
    # -------------------------

    real_up_ratio = len(T_up) / (len(T_up) + len(T_down))
    sim_up_ratio  = len(T_sim_up) / (len(T_sim_up) + len(T_sim_down))

    axes[2].bar(["Real","Simulated"], [real_up_ratio, sim_up_ratio])

    axes[2].set_title("Up-event ratio")
    axes[2].set_ylabel("Fraction of price-up events")

    plt.tight_layout()

    fname = f"hawkes_stylized_facts_{ticker}.png"
    plt.savefig(fname, dpi=120, bbox_inches="tight")

    plt.show()

    print(f"Saved: {fname}")

# =============================================================================
# SECTION 5 — 2-D HAWKES PROCESS (exponential kernel, shared decay)
# =============================================================================

"""
2D Hawkes process with two event types and a shared exponential decay beta.

Intensity:
    λ1(t) = μ1 + a11 * Σ_{t_k^(1) < t} exp(-β (t - t_k^(1)))
               + α12 * Σ_{t_k^(2) < t} exp(-β (t - t_k^(2)))

    λ2(t) = μ2 + α21 * Σ_{t_k^(1) < t} exp(-β (t - t_k^(1)))
               + α22 * Σ_{t_k^(2) < t} exp(-β (t - t_k^(2)))

Parameters:
    μ1, μ2              baseline intensities
    α11, α22            self-excitation within each type
    α12, α21            cross-excitation across types
    β                   common exponential decay rate

Branching matrix:
    G = A / β = [[α11/β, α12/β],
                 [α21/β, α22/β]]

Stability:
    spectral_radius(G) < 1
"""

def _prepare_2d_events(T1, T2):
    """
    Clean and zero-index the two event streams, then merge them into one
    time-ordered array with labels.

    Returns
    -------
    T1z, T2z : np.ndarray
        Zero-indexed event times for type 1 and type 2
    events : np.ndarray, shape (n_events, 2)
        Column 0 = event time, Column 1 = event type label {0,1}
    """
    T1 = np.sort(np.asarray(T1, dtype=float))
    T2 = np.sort(np.asarray(T2, dtype=float))

    T1 = T1[np.isfinite(T1)]
    T2 = T2[np.isfinite(T2)]

    if len(T1) == 0 or len(T2) == 0:
        return T1, T2, np.empty((0, 2))

    t0 = min(T1[0], T2[0])
    T1z = T1 - t0
    T2z = T2 - t0

    events = np.concatenate([
        np.column_stack([T1z, np.zeros(len(T1z), dtype=int)]),
        np.column_stack([T2z, np.ones(len(T2z), dtype=int)]),
    ], axis=0)

    events = events[np.argsort(events[:, 0])]
    return T1z, T2z, events

def hawkes_intensity_2d_powerlaw(t, T1_history, T2_history, mu, alpha, c, p):
    """
    Evaluate the 2D Hawkes intensity vector with shared power-law kernel:

        phi(u) = (c + u)^(-p),   c > 0, p > 1

    so
        lambda_i(t) = mu_i + sum_j alpha[i,j] * sum_{t_k^(j) < t} (c + t - t_k^(j))^(-p)
    """
    T1_history = np.asarray(T1_history, dtype=float)
    T2_history = np.asarray(T2_history, dtype=float)

    past1 = T1_history[T1_history < t]
    past2 = T2_history[T2_history < t]

    h1 = np.sum((c + (t - past1)) ** (-p)) if len(past1) else 0.0
    h2 = np.sum((c + (t - past2)) ** (-p)) if len(past2) else 0.0

    lam1 = mu[0] + alpha[0, 0] * h1 + alpha[0, 1] * h2
    lam2 = mu[1] + alpha[1, 0] * h1 + alpha[1, 1] * h2
    return np.array([lam1, lam2])


def hawkes2d_loglik_powerlaw(params, T1, T2):
    """
    Negative log-likelihood for 2D Hawkes with shared power-law kernel.

    Kernel:
        phi(u) = (c + u)^(-p),  c > 0, p > 1

    Intensity:
        lambda_i(t) = mu_i + sum_j alpha[i,j] * sum_{t_k^(j) < t} (c + t - t_k^(j))^(-p)

    params = [mu1, mu2, a11, a12, a21, a22, c, p]
    """
    mu1, mu2, a11, a12, a21, a22, c, p = params

    if min(mu1, mu2, a11, a12, a21, a22, c) <= 0 or p <= 1:
        return np.inf

    mu = np.array([mu1, mu2], dtype=float)
    A  = np.array([[a11, a12],
                   [a21, a22]], dtype=float)

    # Stability check:
    # integral_0^inf (c+u)^(-p) du = c^(1-p)/(p-1)
    kernel_mass = (c ** (1.0 - p)) / (p - 1.0)
    M = A * kernel_mass
    rho = np.max(np.abs(np.linalg.eigvals(M)))
    if rho >= 0.999:
        return np.inf

    T1z, T2z, events = _prepare_2d_events(T1, T2)
    if len(events) == 0:
        return np.inf

    T_end = max(T1z[-1], T2z[-1])

    ll = 0.0

    for t, typ in events:
        typ = int(typ)

        past1 = T1z[T1z < t]
        past2 = T2z[T2z < t]

        h1 = np.sum((c + (t - past1)) ** (-p)) if len(past1) else 0.0
        h2 = np.sum((c + (t - past2)) ** (-p)) if len(past2) else 0.0

        lam = mu + A @ np.array([h1, h2])

        if np.any(lam <= 0):
            return np.inf

        ll += np.log(lam[typ])

    # Compensator
    # ∫_{t_k}^{T_end} (c + t - t_k)^(-p) dt
    # = [ (c + T_end - t_k)^(1-p) - c^(1-p) ] / (1-p)
    def kernel_integral(delta):
        return ((c + delta) ** (1.0 - p) - c ** (1.0 - p)) / (1.0 - p)

    S1 = np.sum(kernel_integral(T_end - T1z))
    S2 = np.sum(kernel_integral(T_end - T2z))

    compensator = (
        (mu1 + mu2) * T_end
        + (a11 + a21) * S1
        + (a12 + a22) * S2
    )

    return -(ll - compensator)

def hawkes2d_loglik_grad_powerlaw(params, T1, T2, eps=1e-6):
    """
    Returns (negative log-likelihood, gradient) for 2D power-law Hawkes.
    Numerical gradient for robustness.
    """
    f0 = hawkes2d_loglik_powerlaw(params, T1, T2)
    if not np.isfinite(f0):
        return np.inf, np.zeros_like(params)

    grad = np.zeros_like(params, dtype=float)

    for k in range(len(params)):
        step = eps * max(1.0, abs(params[k]))

        p_plus = np.array(params, dtype=float)
        p_minus = np.array(params, dtype=float)

        p_plus[k] += step
        p_minus[k] -= step

        f_plus = hawkes2d_loglik_powerlaw(p_plus, T1, T2)
        f_minus = hawkes2d_loglik_powerlaw(p_minus, T1, T2)

        if not np.isfinite(f_minus):
            p_minus[k] = params[k]
            f_minus = f0
        if not np.isfinite(f_plus):
            p_plus[k] = params[k]
            f_plus = f0

        denom = p_plus[k] - p_minus[k]
        grad[k] = 0.0 if denom == 0 else (f_plus - f_minus) / denom

    return f0, grad

def _make_inits_2d_powerlaw(T1, T2, n_starts=4):
    """
    Empirical starting values for 2D Hawkes with power-law kernel.

    params = [mu1, mu2, a11, a12, a21, a22, c, p]
    """
    T1z, T2z, events = _prepare_2d_events(T1, T2)
    if len(events) < 2:
        return []

    T_end = max(T1z[-1], T2z[-1])

    rate1 = len(T1z) / T_end if T_end > 0 else 1.0
    rate2 = len(T2z) / T_end if T_end > 0 else 1.0

    all_T = np.sort(np.concatenate([T1z, T2z]))
    mean_ia = np.mean(np.diff(all_T)) if len(all_T) > 1 else 1.0

    inits = []
    for scale in np.linspace(0.15, 0.9, n_starts):
        c0 = max(1e-3, 0.5 * mean_ia * scale)
        p0 = 1.2 + 1.5 * scale   # > 1
        a_scale = scale * (mean_ia ** (p0 - 1.0))

        inits.append(np.array([
            max(1e-3, rate1 * scale),   # mu1
            max(1e-3, rate2 * scale),   # mu2
            0.20 * a_scale,             # a11
            0.08 * a_scale,             # a12
            0.08 * a_scale,             # a21
            0.20 * a_scale,             # a22
            c0,                         # c
            p0,                         # p
        ]))
    return inits

def fit_hawkes_2d_powerlaw(T1, T2, label1="type-1", label2="type-2"):
    """
    Fit a 2D Hawkes process with shared power-law kernel.

    Returns
    -------
    result : dict or None
    """
    T1 = np.sort(np.asarray(T1, dtype=float))
    T2 = np.sort(np.asarray(T2, dtype=float))
    T1 = T1[np.isfinite(T1)]
    T2 = T2[np.isfinite(T2)]

    if len(T1) < 20 or len(T2) < 20:
        print(f"  ⚠  Not enough events to fit 2D power-law Hawkes ({label1}, {label2}).")
        return None

    T1z, T2z, events = _prepare_2d_events(T1, T2)
    if len(events) < 2:
        print(f"  ⚠  Not enough merged events to fit 2D power-law Hawkes ({label1}, {label2}).")
        return None

    bounds = [
        (1e-6, None),   # mu1
        (1e-6, None),   # mu2
        (1e-6, None),   # a11
        (1e-6, None),   # a12
        (1e-6, None),   # a21
        (1e-6, None),   # a22
        (1e-4, None),   # c
        (1.01, 5.0),    # p
    ]

    best_res = None
    best_val = np.inf

    for init in _make_inits_2d_powerlaw(T1, T2):
        res = minimize(
            hawkes2d_loglik_grad_powerlaw,
            init,
            args=(T1, T2),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 200},
        )
        if res.success and res.fun < best_val:
            best_val = res.fun
            best_res = res

    if best_res is None:
        candidates = []
        for init in _make_inits_2d_powerlaw(T1, T2):
            res = minimize(
                hawkes2d_loglik_grad_powerlaw,
                init,
                args=(T1, T2),
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
            )
            candidates.append(res)
        if len(candidates) == 0:
            return None
        best_res = min(candidates, key=lambda r: r.fun)

    mu1, mu2, a11, a12, a21, a22, c, p = best_res.x
    A = np.array([[a11, a12],
                  [a21, a22]])

    kernel_mass = (c ** (1.0 - p)) / (p - 1.0)
    M = A * kernel_mass
    rho = np.max(np.abs(np.linalg.eigvals(M)))

    print(f"\n{'─'*60}")
    print(f"  2D Hawkes fit (power-law) — {label1} / {label2}")
    print(f"  μ = [{mu1:.5f}, {mu2:.5f}] events/sec")
    print("  α =")
    print(f"      [[{a11:.5f}, {a12:.5f}],")
    print(f"       [{a21:.5f}, {a22:.5f}]]")
    print(f"  c = {c:.5f}")
    print(f"  p = {p:.5f}")
    print(f"  Kernel mass = {kernel_mass:.5f}")
    print("  Branching matrix M = A * ∫phi =")
    print(f"      [[{M[0,0]:.4f}, {M[0,1]:.4f}],")
    print(f"       [{M[1,0]:.4f}, {M[1,1]:.4f}]]")
    print(f"  Spectral radius = {rho:.4f}")

    if rho >= 1:
        print("  ⚠  Spectral radius ≥ 1 → non-stationary; check data quality.")
    else:
        print("  → stationary 2D power-law Hawkes fit.")
    print(f"{'─'*60}\n")

    return {
        "mu": np.array([mu1, mu2]),
        "alpha": A,
        "c": c,
        "p": p,
        "branching_matrix": M,
        "spectral_radius": rho,
        "opt_result": best_res,
    }

def plot_hawkes_intensity_2d_powerlaw(T1, T2, mu, alpha, c, p, ticker,
                                      label1="type-1", label2="type-2", n_grid=2000):
    """
    Plot fitted 2D Hawkes intensities λ1(t) and λ2(t) for power-law kernel.
    """
    T1z, T2z, events = _prepare_2d_events(T1, T2)
    if len(events) == 0:
        print(f"  ⚠  Cannot plot 2D intensity for {ticker}: no events.")
        return

    T_end = max(T1z[-1], T2z[-1])
    t_grid = np.linspace(0.0, T_end, n_grid)

    lam1 = np.zeros_like(t_grid)
    lam2 = np.zeros_like(t_grid)

    for i, t in enumerate(t_grid):
        lam = hawkes_intensity_2d_powerlaw(t, T1z, T2z, mu, alpha, c, p)
        lam1[i], lam2[i] = lam[0], lam[1]


    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    # λ1
    axes[0].plot(t_grid, lam1, lw=1.2, label=f"λ₁(t): {label1}")
    axes[0].axhline(mu[0], color="red", ls="--", lw=1, label=f"Baseline μ₁ = {mu[0]:.4f}")
    axes[0].plot(T1z, np.zeros_like(T1z) - 0.02 * max(lam1.max(), 1e-8), "|",
                 color="black", alpha=0.35, ms=6, label=label1 + " events")
    axes[0].set_ylabel("Intensity")
    axes[0].set_title(f"{ticker} — 2D Hawkes Intensity (power-law): {label1}", fontweight="bold")
    axes[0].legend(fontsize=9)

    # λ2
    axes[1].plot(t_grid, lam2, lw=1.2, label=f"λ₂(t): {label2}")
    axes[1].axhline(mu[1], color="red", ls="--", lw=1, label=f"Baseline μ₂ = {mu[1]:.4f}")
    axes[1].plot(T2z, np.zeros_like(T2z) - 0.02 * max(lam2.max(), 1e-8), "|",
                 color="black", alpha=0.35, ms=6, label=label2 + " events")
    axes[1].set_xlabel("Time (s from first event)")
    axes[1].set_ylabel("Intensity")
    axes[1].set_title(f"{ticker} — 2D Hawkes Intensity (power-law): {label2}", fontweight="bold")
    axes[1].legend(fontsize=9)

    plt.tight_layout()
    fname = f"hawkes2d_powerlaw_intensity_{ticker}.png"
    plt.savefig(fname, dpi=120, bbox_inches="tight")
    plt.show()
    print(f"Saved: {fname}")

def _compute_compensated_times_2d_powerlaw(T1, T2, mu, alpha, c, p):
    """
    Compute compensator residuals for each stream under 2D Hawkes with power-law kernel.

    For each event of type i, accumulate:
        ΔΛ_i = ∫_{t_prev}^{t_curr} λ_i(s) ds
    over intervals ending at arrivals of type i.

    Returns
    -------
    res1, res2 : np.ndarray
        Residual increments for type-1 and type-2 streams.
        Under a correct model, each should be approximately Exp(1).
    """
    T1z, T2z, events = _prepare_2d_events(T1, T2)
    if len(events) == 0:
        return np.array([]), np.array([])

    res1 = []
    res2 = []

    last_time = 0.0
    Lambda = np.zeros(2)

    T1z = np.asarray(T1z, dtype=float)
    T2z = np.asarray(T2z, dtype=float)

    def kernel_integral_over_interval(u, a, b, c, p):
        """
        ∫_a^b (c + s - u)^(-p) ds, for u < a <= b
        """
        return ((c + b - u) ** (1.0 - p) - (c + a - u) ** (1.0 - p)) / (1.0 - p)

    for t, typ in events:
        typ = int(typ)
        a = last_time
        b = t

        past1 = T1z[T1z < a]
        past2 = T2z[T2z < a]

        incr = mu * (b - a)

        # contribution from type-1 past events
        if len(past1):
            k1 = np.array([kernel_integral_over_interval(u, a, b, c, p) for u in past1])
            incr += alpha @ np.array([np.sum(k1), 0.0])

        # contribution from type-2 past events
        if len(past2):
            k2 = np.array([kernel_integral_over_interval(u, a, b, c, p) for u in past2])
            incr += alpha @ np.array([0.0, np.sum(k2)])

        Lambda += incr

        if typ == 0:
            res1.append(Lambda[0])
            Lambda[0] = 0.0
        else:
            res2.append(Lambda[1])
            Lambda[1] = 0.0

        last_time = t

    return np.asarray(res1), np.asarray(res2)

def plot_residual_qqplot_2d_powerlaw(T1, T2, mu, alpha, c, p, ticker,
                                     label1="type-1", label2="type-2"):
    """
    Goodness-of-fit check for 2D Hawkes with power-law kernel
    using separate residual streams.
    """
    res1, res2 = _compute_compensated_times_2d_powerlaw(T1, T2, mu, alpha, c, p)

    if len(res1) < 5 or len(res2) < 5:
        print(f"  ⚠  Not enough residuals to draw 2D Q-Q plots for {ticker}.")
        return

    def theoretical_exp_quantiles(n):
        p_grid = np.linspace(0.01, 0.99, n)
        return -np.log(1.0 - p_grid)

    q1_emp = np.sort(res1)
    q1_th  = theoretical_exp_quantiles(len(res1))

    q2_emp = np.sort(res2)
    q2_th  = theoretical_exp_quantiles(len(res2))

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(f"{ticker} — 2D Hawkes Goodness-of-Fit (power-law)", fontweight="bold")

    # type 1 QQ
    ax = axes[0, 0]
    ax.plot(q1_th, q1_emp, ".", alpha=0.5, ms=3)
    lim = max(q1_th.max(), q1_emp.max())
    ax.plot([0, lim], [0, lim], "r--", lw=1.5)
    ax.set_title(f"Q-Q Plot: {label1}")
    ax.set_xlabel("Theoretical Exp(1) quantiles")
    ax.set_ylabel("Empirical quantiles")

    # type 1 histogram
    ax = axes[0, 1]
    ax.hist(res1, bins=35, density=True, alpha=0.7, edgecolor="white")
    xs = np.linspace(0, max(res1.max(), 1e-6), 200)
    ax.plot(xs, np.exp(-xs), "r--", lw=2)
    ax.set_title(f"Residuals: {label1}")
    ax.set_xlabel("Residual inter-arrival")
    ax.set_ylabel("Density")

    # type 2 QQ
    ax = axes[1, 0]
    ax.plot(q2_th, q2_emp, ".", alpha=0.5, ms=3)
    lim = max(q2_th.max(), q2_emp.max())
    ax.plot([0, lim], [0, lim], "r--", lw=1.5)
    ax.set_title(f"Q-Q Plot: {label2}")
    ax.set_xlabel("Theoretical Exp(1) quantiles")
    ax.set_ylabel("Empirical quantiles")

    # type 2 histogram
    ax = axes[1, 1]
    ax.hist(res2, bins=35, density=True, alpha=0.7, edgecolor="white")
    xs = np.linspace(0, max(res2.max(), 1e-6), 200)
    ax.plot(xs, np.exp(-xs), "r--", lw=2)
    ax.set_title(f"Residuals: {label2}")
    ax.set_xlabel("Residual inter-arrival")
    ax.set_ylabel("Density")

    plt.tight_layout()
    fname = f"hawkes2d_powerlaw_qqplot_{ticker}.png"
    plt.savefig(fname, dpi=120, bbox_inches="tight")
    plt.show()
    print(f"Saved: {fname}")

def qq_rmse(residuals):
    """
    Compute RMSE between empirical quantiles and theoretical Exp(1) quantiles.
    Smaller value = better Q-Q fit.
    """
    r = np.sort(residuals)
    n = len(r)

    p = (np.arange(1, n + 1) - 0.5) / n
    q_theoretical = -np.log(1 - p)

    rmse = np.sqrt(np.mean((r - q_theoretical) ** 2))
    return rmse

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

    # ── 2.0  Static LOB diagram ────────────────────────────────────────────
    print("\n" + "="*65)
    print("  STEP 0 — LOB Structure Diagram")
    print("="*65)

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



    # ── Hawkes fit on price-change timestamps ─────────────────────────
        x = df.copy()
        x["mid"] = (x["Bid Price 1"] + x["Ask Price 1"]) / 2
        x["mid_diff"] = x["mid"].diff()

        x["move_dir"] = np.where(
            x["mid_diff"] > 0, "up",
            np.where(x["mid_diff"] < 0, "down", "flat")
        )

        price_events = x[x["move_dir"] != "flat"].copy()

        T_up = price_events.loc[price_events["move_dir"] == "up", "Time"].values
        T_down = price_events.loc[price_events["move_dir"] == "down", "Time"].values

        T_up = np.sort(T_up[np.isfinite(T_up)])
        T_down = np.sort(T_down[np.isfinite(T_down)])

        if len(T_up) >= 20 and len(T_down) >= 20:
            print(f"\n  ── 2D Hawkes Process Fit ({ticker}) ──")
            params2d = fit_hawkes_2d_powerlaw(T_up, T_down, label1=f"{ticker} price-up", label2=f"{ticker} price-down")
            if params2d is not None:
                hawkes_params[ticker] = params2d
                plot_residual_qqplot_2d_powerlaw(
    T_up, T_down,
    params2d["mu"],
    params2d["alpha"],
    params2d["c"],
    params2d["p"],
    ticker,
    label1="price-up",
    label2="price-down"
)
            T_end = max(T_up.max(), T_down.max())
            T_sim_up, T_sim_down, events_sim = simulate_hawkes_2d_powerlaw(
    mu=params2d["mu"],
    alpha=params2d["alpha"],
    c=params2d["c"],
    p=params2d["p"],
    T=T_end,
    seed=42
)
            compare_stylized_facts(T_up, T_down, T_sim_up, T_sim_down, ticker)

            print("\nReal events:")
            print("up:", len(T_up))
            print("down:", len(T_down))
            print("\nSimulated events:")
            print("up:", len(T_sim_up))
            print("down:", len(T_sim_down))
            real_all = np.sort(np.concatenate([T_up, T_down]))
            sim_all  = np.sort(np.concatenate([T_sim_up, T_sim_down]))
            real_ia = np.diff(real_all)
            sim_ia  = np.diff(sim_all)
            plt.figure(figsize=(8,4))
            plt.hist(real_ia, bins=50, density=True, alpha=0.5, label="Real")
            plt.hist(sim_ia, bins=50, density=True, alpha=0.5, label="Simulated")
            plt.legend()
            plt.title(f"{ticker} — Inter-arrival Comparison")
            plt.xlabel("Inter-arrival time")
            plt.ylabel("Density")
            plt.tight_layout()
            fname = f"hawkes_simulation_interarrival_{ticker}.png"
            plt.savefig(fname, dpi=120, bbox_inches="tight")
            plt.show()
            print(f"Saved: {fname}")
            res_up, res_down = _compute_compensated_times_2d_powerlaw(
    T_up, T_down,
    params2d["mu"],
    params2d["alpha"],
    params2d["c"],
    params2d["p"]
)
            rmse_up = qq_rmse(res_up)
            rmse_down = qq_rmse(res_down)
            print(f"Q-Q RMSE ({ticker} price-up)   = {rmse_up:.4f}")
            print(f"Q-Q RMSE ({ticker} price-down) = {rmse_down:.4f}")
        else:
            print(f"  ⚠  Not enough UP/DOWN price changes for 2D Hawkes fit ({ticker}).")


    # ── 2.2  Cross-stock comparison ────────────────────────────────────────
    if len(summaries) > 1:
        print(f"\n{'='*65}")
        print("  STEP FINAL — Cross-stock Comparison")
        print(f"{'='*65}")


    # ── Hawkes parameter comparison ────────────────────────────────────────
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
