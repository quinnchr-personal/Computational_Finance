import math

import numpy as np
from scipy.linalg.lapack import dgttrf, dgttrs

def black_sholes_numerical(sigma=0.2, r=0.05, q=0.01, K=100, Smax=200, N=50, n_steps=100, tau_max=1):

    d_tau = tau_max / n_steps

    i = np.arange(1, N - 1, dtype=float)

    a = 0.5*((sigma**2)*(i**2)-(r-q)*i)
    b = -r-(sigma**2)*(i**2)
    c = 0.5*((sigma**2)*(i**2)+(r-q)*i)

    S = np.linspace(0, Smax, N)
    u0 = np.maximum(S-K, 0)

    lower=np.concatenate((-0.5*d_tau*a,[0.0]))
    diag=np.concatenate(([1.0],1-0.5*d_tau*b,[1.0]))
    upper=np.concatenate(([0.0],-0.5*d_tau*c))
    *factors, info = dgttrf(lower, diag, upper)

    rhs = u0.copy()
    u_next = u0.copy()

    tau = 0
    for step in range(1, n_steps+1+2):
        rhs = u_next.copy()
        if step <= 4:
            tau += d_tau/2
            gnew = Smax*math.exp(-q*tau) - K*math.exp(-r*tau)
        else:
            tau += d_tau    
            gnew = 0.5*(Smax*math.exp(-q*tau) - K*math.exp(-r*tau)+u_next[-1])
        rhs[-1] = gnew
        solution, info = dgttrs(*factors, rhs[:, None], overwrite_b=True)
        if step <= 4:
            u_next = solution[:, 0]
        else:
            u_next[1:] = 2*solution[1:, 0] - u_next[1:]
    return u_next


if __name__ == "__main__":
    u_last = black_sholes_numerical()
    