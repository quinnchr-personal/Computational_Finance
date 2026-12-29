import math
import numpy as np
from scipy.linalg.lapack import dgttrf, dgttrs

def black_sholes_numerical(sigma=0.2, r=0.05, q=0.01, K=100, Smax=200, N=50, n_steps=100, tau_max=1):
    """Price a European call on a uniform spot grid using finite differences.

    sigma is annualized volatility, r is the continuously compounded annual
    risk-free rate, and q is the continuous annual dividend yield. Express
    all three as decimals. K is the strike and Smax is the upper spot price.

    tau_max is the time to expiry in years. Use at least two time intervals
    (n_steps). The first two intervals use backward Euler half-steps to smooth
    the payoff kink. The remaining intervals use Crank-Nicolson.

    Return a NumPy array of shape (N,) with one price per spot in
    np.linspace(0, Smax, N), including both endpoints.
    """

    d_tau = tau_max / n_steps

    # On the uniform spot grid, S_i = i * dS, so dS cancels in the centered
    # differences. The spatial operator L weights the left, center, and right
    # prices at each interior node by a, b, and c, respectively.
    i = np.arange(1, N - 1, dtype=float)

    a = 0.5*((sigma**2)*(i**2)-(r-q)*i)
    b = -r-(sigma**2)*(i**2)
    c = 0.5*((sigma**2)*(i**2)+(r-q)*i)

    S = np.linspace(0, Smax, N)
    # Time to expiry tau starts at zero, where the call is worth its payoff.
    u0 = np.maximum(S-K, 0)

    # Both step types use A = I - (d_tau / 2) * L, so one LU factorization
    # serves every solve. Identity rows at the endpoints impose the boundary values.
    lower=np.concatenate((-0.5*d_tau*a,[0.0]))
    diag=np.concatenate(([1.0],1-0.5*d_tau*b,[1.0]))
    upper=np.concatenate(([0.0],-0.5*d_tau*c))
    *factors, info = dgttrf(lower, diag, upper)

    rhs = u0.copy()
    u_next = u0.copy()

    tau = 0
    # With at least two time intervals, four backward Euler half-steps span
    # the first two intervals and damp oscillations from the payoff kink at K.
    for step in range(1, n_steps+1+2):
        # At interior nodes, A * new = old at startup and A * midpoint = old on full steps.
        # LAPACK can overwrite rhs, so preserve the old prices for midpoint recovery.
        rhs = u_next.copy()
        if step <= 4:
            tau += d_tau/2
            # At Smax, approximate the call by discounted spot minus discounted strike.
            gnew = Smax*math.exp(-q*tau) - K*math.exp(-r*tau)
        else:
            tau += d_tau    
            # The full step solves for the midpoint price, so its upper boundary
            # is the average of the old and new upper boundary prices.
            gnew = 0.5*(Smax*math.exp(-q*tau) - K*math.exp(-r*tau)+u_next[-1])
        rhs[-1] = gnew
        solution, info = dgttrs(*factors, rhs[:, None], overwrite_b=True)
        if step <= 4:
            u_next = solution[:, 0]
        else:
            # For Crank-Nicolson, midpoint = (old + new) / 2. Recover the new
            # prices, including the upper endpoint. The price at S = 0 stays zero.
            u_next[1:] = 2*solution[1:, 0] - u_next[1:]
    return u_next


if __name__ == "__main__":
    u_last = black_sholes_numerical()
    