"""Compare European call prices on the finite-difference solver's spot grid."""

import argparse
from inspect import signature
from pathlib import Path

import numpy as np

from black_sholes_analytical import black_sholes_analytical
from black_sholes_numerical import black_sholes_numerical


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", type=Path, metavar="FILE",
                        help="save a chart of the prices and their difference")
    args = parser.parse_args()

    defaults = signature(black_sholes_numerical).bind()
    defaults.apply_defaults()
    params = defaults.arguments
    spot = np.linspace(0, params["Smax"], params["N"])
    n_steps, tau_max = params["n_steps"], params["tau_max"]
    if n_steps <= 0:
        parser.error("The numerical step count n_steps must be positive.")

    numerical = black_sholes_numerical(**params)
    contract = {name: params[name] for name in ("sigma", "r", "q", "K")}
    analytical = black_sholes_analytical(**contract, S=spot, tau=tau_max)
    error = numerical - analytical

    print("European call   K={K:g}   sigma={sigma:g}   r={r:g}   q={q:g}".format(**contract))
    print(f"Time to expiry (years): {tau_max:g}")
    print(f"{'Spot':>10} {'Numerical':>14} {'Analytical':>14} {'Num - exact':>14}")
    for s, num, exact, err in zip(spot, numerical, analytical, error):
        print(f"{s:10.4f} {num:14.8f} {exact:14.8f} {err:+14.8f}")

    worst = np.argmax(np.abs(error))
    print(f"\nMaximum absolute error: {abs(error[worst]):.8f} at S={spot[worst]:.4f}")
    print(f"Root mean square error: {np.sqrt(np.mean(error**2)):.8f}")

    if args.plot:
        from matplotlib.figure import Figure

        fig = Figure(figsize=(8, 6), layout="constrained")
        prices, errors = fig.subplots(2, 1, sharex=True, height_ratios=[2, 1])
        prices.plot(spot, analytical, color="#174b66", label="Analytical")
        prices.plot(spot, numerical, "o", markersize=4, markerfacecolor="none",
                    color="#ae4828", label="Numerical")
        prices.set(title=f"European call prices (time to expiry: {tau_max:g} yr)", ylabel="Call price ($)")
        prices.legend()
        errors.axhline(0, color="0.5", linewidth=0.8)
        errors.plot(spot, error, color="#ae4828")
        errors.set(xlabel="Stock price ($ per share)", ylabel="Numerical − analytical ($)")
        fig.savefig(args.plot, dpi=160)
        print(f"Saved chart to {args.plot}")


if __name__ == "__main__":
    main()
