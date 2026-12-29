#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <vector>
#include <lapack.hh>
#include <cstdint>
#include <stdexcept>
#include <string>


/**
 * @brief Price a European call on a uniform spot grid using the Black-Scholes PDE.
 *
 * Starting from the payoff at expiry (tau = 0), advance to tau_max years
 * before expiry. The first min(2, n_steps) intervals each use two backward
 * Euler half-steps to damp oscillations near the strike. The remaining
 * intervals use the midpoint form of Crank-Nicolson.
 *
 * @param sigma Annualized volatility, expressed as a decimal.
 * @param r Continuously compounded annual risk-free rate, expressed as a decimal.
 * @param q Continuous annual dividend yield, expressed as a decimal.
 * @param K Strike price.
 * @param Smax Upper spot price, in the same units as K.
 * @param N Number of equally spaced spot nodes, including both endpoints (N >= 2).
 * @param n_steps Number of full time intervals spanning tau_max (at least one).
 * @param tau_max Time to expiry in years.
 * @return N call prices at tau_max. Entry i corresponds to spot i * Smax / (N - 1).
 * @throws std::invalid_argument If n_steps is less than one.
 * @throws std::runtime_error If LAPACK reports a factorization or solve failure.
 */
std::vector<double> black_scholes_numerical(double sigma, double r, double q, double K, double Smax, int N, int n_steps, double tau_max) {

    if (n_steps < 1) {
        throw std::invalid_argument("n_steps must be positive");
    }
    const double d_tau = tau_max/n_steps;

    std::vector<double> lower_diag(N-1);
    std::vector<double> upper_diag(N-1);
    std::vector<double> diag(N);

    // Assemble A = I - (d_tau / 2) * L, where L is the centered spatial operator.
    // On this grid S_i = i * dS, so the diffusion and drift weights depend on i.
    const double half_sigma_sq = 0.25*sigma*sigma*d_tau;
    const double half_r_minus_q = 0.25*(r-q)*d_tau;
    const double half_r = 0.5*r*d_tau;

    for (int i = 1; i <N-1; i++){
        const double i_d = i;
        const double diffusion = half_sigma_sq*i_d*i_d;
        const double drift = half_r_minus_q*i_d;

        // In row i, the coupling to i-1 uses lower slot i-1 and to i+1 uses upper slot i.
        lower_diag[i-1] = drift - diffusion;
        upper_diag[i] = - diffusion - drift;
        diag[i] = 1.0 + half_r + 2.0*diffusion;
    }

    // Identity rows impose the endpoint values supplied on the right-hand side.
    diag[0] = 1.0;
    diag[N-1] = 1.0;

    std::vector<double> upper2(N - 2);    // Second upper diagonal created by pivoting
    std::vector<std::int64_t> pivots(N);  // Row pivots

    // Both step types use A. Factor it once in place and reuse the factors at every step.
    const auto info = lapack::gttrf(N, lower_diag.data(), diag.data(), upper_diag.data(), upper2.data(), pivots.data());

    if (info != 0) {
        throw std::runtime_error("Tridiagonal LU factorization failed");
    }

    std::vector<double> u0(N);
    std::vector<double> u_next(N);
    std::vector<double> rhs(N);

    for (int i = 0; i < N; i++){
        u0[i] = std::max(0.0, i*Smax/(N-1) - K);
        u_next[i] = u0[i];
        rhs[i] = u0[i];
    }

    // At Smax, approximate the call by discounted spot minus discounted strike.
    const auto upper_boundary = [&](double tau) {
        return Smax * std::exp(-q*tau) - K * std::exp(-r*tau);
    };
    const auto solve_with_boundary = [&](double boundary, std::int64_t step) {
        // gttrs overwrites rhs with the solution. Preserve u_next for midpoint recovery.
        std::copy(u_next.begin(), u_next.end(), rhs.begin());
        rhs.back() = boundary;
        const auto solve_info = lapack::gttrs(lapack::Op::NoTrans, N, 1, lower_diag.data(), diag.data(), upper_diag.data(), upper2.data(), pivots.data(), rhs.data(), N);
        if (solve_info != 0) {
            throw std::runtime_error("Tridiagonal solve failed at step " + std::to_string(step)
                                     + " (info=" + std::to_string(solve_info) + ")");
        }
    };

    double tau = 0.0;
    const int startup_intervals = std::min(2, n_steps);
    // Backward Euler returns the new price at the end of each half-step.
    for (int step = 1; step <= 2 * startup_intervals; ++step) {
        tau += d_tau / 2.0;
        solve_with_boundary(upper_boundary(tau), step);
        std::copy(rhs.begin(), rhs.end(), u_next.begin());
    }

    // The full-step solve gives w = (old + new) / 2, including at the upper boundary.
    // Average the boundary prices for the solve, then recover new = 2*w - old.
    for (std::int64_t interval = startup_intervals + 1; interval <= n_steps; ++interval) {
        tau += d_tau;
        const double midpoint_boundary = 0.5 * (upper_boundary(tau) + u_next.back());
        solve_with_boundary(midpoint_boundary, startup_intervals + interval);
        for (std::size_t i = 1; i < u_next.size(); ++i) {
            u_next[i] = 2.0 * rhs[i] - u_next[i];
        }
    }
    return u_next;
}

int main() {
    
    std::vector<double> result = black_scholes_numerical(0.2, 0.05, 0.02, 100.0, 200.0, 100, 1000, 1.0);

    for (double val : result) {
        std::cout << val << std::endl;
    }

    return 0;
}












