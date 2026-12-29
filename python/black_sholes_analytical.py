import numpy as np
from scipy.special import ndtr


def black_sholes_analytical(sigma, r, q, K, S, tau):
    """Price a European call at one spot price or an array of spot prices.

    S and K are the spot and strike prices. tau is the time to expiry in
    years. sigma, r, and q are annual volatility, interest rate, and
    continuous dividend yield, expressed as decimals.
    """
    spot = np.asarray(S, dtype=float)
    if np.any(spot < 0) or K < 0 or sigma < 0 or tau < 0:
        raise ValueError("Spot, strike, volatility, and time to expiry must be nonnegative.")
    if tau == 0:
        return np.maximum(spot - K, 0.0)

    discounted_spot = spot * np.exp(-q * tau)
    discounted_strike = K * np.exp(-r * tau)
    if sigma == 0 or K == 0:
        return np.maximum(discounted_spot - discounted_strike, 0.0)

    # At zero spot, log(S/K) has limit -infinity and both normal CDFs are zero.
    log_moneyness = np.full_like(spot, -np.inf)
    np.log(spot / K, out=log_moneyness, where=spot > 0)
    vol_sqrt_tau = sigma * np.sqrt(tau)
    d1 = (log_moneyness + (r - q + 0.5 * sigma**2) * tau) / vol_sqrt_tau
    d2 = d1 - vol_sqrt_tau
    return discounted_spot * ndtr(d1) - discounted_strike * ndtr(d2)


if __name__ == "__main__":
    # Same 50-point grid and contract as the numerical example.
    S = np.linspace(0, 200, 50)
    prices = black_sholes_analytical(sigma=0.2, r=0.05, q=0.01, K=100, S=S, tau=1)
    print(prices)
