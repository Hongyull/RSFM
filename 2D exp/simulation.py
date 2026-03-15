import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import acf

def simulate_hawkes_2d(mu, alpha, beta, T, seed=None):
    """
    Simulate a 2D Hawkes process with shared exponential decay beta
    using Ogata's thinning algorithm.

    Parameters
    ----------
    mu : array-like, shape (2,)
        Baseline intensities [mu1, mu2]
    alpha : array-like, shape (2,2)
        Excitation matrix
        [[a11, a12],
         [a21, a22]]
    beta : float
        Shared exponential decay
    T : float
        Simulation horizon
    seed : int or None
        Random seed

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
    if beta <= 0:
        raise ValueError("beta must be positive")
    if np.any(mu < 0) or np.any(alpha < 0):
        raise ValueError("mu and alpha must be nonnegative")

    # Stability check
    G = alpha / beta
    rho = max(np.abs(np.linalg.eigvals(G)))
    if rho >= 1:
        print("⚠ Warning: spectral radius >= 1, process may be non-stationary.")

    t = 0.0
    H = np.zeros(2)   # H[j] = sum exp(-beta*(t - t_k^j)) over past events of type j

    T1 = []
    T2 = []
    events = []

    while t < T:
        # Current intensity upper bound at current time
        lam = mu + alpha @ H
        lam_sum = lam.sum()

        if lam_sum <= 0:
            break

        # Candidate jump time
        u = rng.uniform()
        w = -np.log(u) / lam_sum
        t_candidate = t + w

        if t_candidate > T:
            break

        # Decay excitation state to candidate time
        decay = np.exp(-beta * (t_candidate - t))
        H_candidate = H * decay

        # True intensity at candidate time
        lam_candidate = mu + alpha @ H_candidate
        lam_candidate_sum = lam_candidate.sum()

        # Thinning acceptance
        v = rng.uniform()
        if v <= lam_candidate_sum / lam_sum:
            # Accept event
            p_type1 = lam_candidate[0] / lam_candidate_sum
            z = rng.uniform()

            if z <= p_type1:
                event_type = 0
                T1.append(t_candidate)
            else:
                event_type = 1
                T2.append(t_candidate)

            events.append([t_candidate, event_type])

            # Update state after accepted event
            H = H_candidate.copy()
            H[event_type] += 1.0
            t = t_candidate
        else:
            # Reject candidate, only decay state
            H = H_candidate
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

    real_acf = acf(real_ia, nlags=20)
    sim_acf  = acf(sim_ia, nlags=20)

    axes[1].plot(real_acf, marker="o", label="Real")
    axes[1].plot(sim_acf, marker="o", label="Simulated")

    axes[1].set_title("Inter-arrival ACF")
    axes[1].set_xlabel("Lag")
    axes[1].set_ylabel("ACF")
    axes[1].legend()

    # -------------------------
    # 3 Direction imbalance
    # -------------------------

    real_up_ratio = len(T_up) / (len(T_up) + len(T_down))
    sim_up_ratio  = len(T_sim_up) / (len(T_sim_up) + len(T_sim_down))

    axes[2].bar(["Real","Simulated"], [real_up_ratio, sim_up_ratio])

    axes[2].set_title("Up-event ratio")
    axes[2].set_ylabel("Fraction of price-up events")

    plt.tight_layout()
    plt.show()