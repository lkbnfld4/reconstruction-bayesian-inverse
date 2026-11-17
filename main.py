from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from scipy.optimize import least_squares

from plot import plot_pairwise, plot_probability_map, plot_traces
from sim import ThermalSolver


def log_prior(parameters, solver, center_prior_std):
    if not solver.feasible(parameters):
        return -np.inf
    x, y = parameters[1:]
    return -0.5 * (x**2 + y**2) / center_prior_std**2


def log_posterior(parameters, solver, observations, noise_std, center_prior_std):
    log_p = log_prior(parameters, solver, center_prior_std)
    if log_p == -np.inf:
        return -np.inf
    residual = observations - solver.predict(parameters)
    return log_p - 0.5 * (residual @ residual) / noise_std**2


def find_map(solver, observations, noise_std, start, center_prior_std):
    # Maximum a posteriori estimate

    def residual(parameters):
        radius, x, y = parameters
        data = (observations - solver.predict(parameters)) / noise_std
        prior = np.array([x, y]) / center_prior_std
        # Soft barrier for feasibility that bounds cannot express
        violation = max(
            0, (abs(x) + radius) - (solver.upper[0] - solver.sensor_margin)
        ) + max(0, (abs(y) + radius) - (solver.upper[1] - solver.sensor_margin))
        return np.concatenate([data, prior, [1e6 * violation]])

    # bounds on (r, x_c, y_c)
    lower = [solver.radius_bounds[0], -0.55, -0.55]  # 0.55 = 1 - 0.45
    upper = [solver.radius_bounds[1], 0.55, 0.55]
    result = least_squares(
        residual, start, bounds=(lower, upper), x_scale=[0.05, 0.2, 0.2]
    )
    # Gauss-Newton Hessian of data + prior only (exclude artificial barrier row)
    jac = result.jac[:-1]
    hessian = jac.T @ jac
    covariance = np.linalg.inv(hessian + 1e-12 * np.eye(hessian.shape[0]))

    x_map = result.x.copy()
    if not solver.feasible(x_map):
        # Keep strictly inside feasible()
        limit = min(solver.upper) - solver.sensor_margin - 1e-6
        for idx in (1, 2):
            excess = abs(x_map[idx]) + x_map[0] - limit
            if excess > 0:
                x_map[idx] -= np.sign(x_map[idx]) * excess

    return x_map, covariance


def run_chain(
    log_density, start, proposal_covariance, n_burn, n_keep, rng, target_acceptance=0.3
):
    # Random-walk Metropolis
    # covariance/scale adaptation during burn-in, frozen afterwards
    current = np.array(start, dtype=float)
    current_log_density = log_density(current)
    if not np.isfinite(current_log_density):
        raise ValueError("initial state is outside the posterior support")

    covariance = np.array(proposal_covariance, dtype=float)
    scale = 1.0
    chol = np.linalg.cholesky(covariance)

    total = n_burn + n_keep
    samples = np.empty((total, current.size))

    accepted = 0
    accepted_burn = 0
    accepted_block = 0

    for i in range(total):
        if (i + 1) % 500 == 0:
            print(f"sample {i + 1}/{total}")

        proposal = current + scale * (chol @ rng.normal(size=current.size))
        proposal_log_density = log_density(proposal)
        if np.log(rng.uniform()) < proposal_log_density - current_log_density:
            current, current_log_density = proposal, proposal_log_density
            if i < n_burn:
                accepted_burn += 1
                accepted_block += 1
            else:
                accepted += 1

        samples[i] = current

        if i < n_burn and (i + 1) % 100 == 0:
            # Adapt only during burn-in so the production chain preserves detailed balance.
            rate = accepted_block / 100
            accepted_block = 0
            scale *= np.exp(2.0 * (rate - target_acceptance))
            if i + 1 >= 500:
                # Wait for enough samples so empirical covariance is well-conditioned.
                empirical = np.cov(samples[: i + 1], rowvar=False)
                covariance = 0.5 * covariance + 0.5 * empirical
                covariance += 1e-12 * np.eye(current.size)
                chol = np.linalg.cholesky(covariance)

    return samples, accepted, accepted_burn


def main():
    solver = ThermalSolver()

    rng = np.random.default_rng()

    truth = np.array([0.3, 0.45, 0.25])
    clean_observations = solver.predict(truth)
    solver.solution.plot()

    # Sensor noise as a fraction of the RMS, 5% is a realistic instrument accuracy.
    noise_fraction = 0.05
    noise_std = noise_fraction * np.sqrt(np.mean(clean_observations**2))
    observations = clean_observations + rng.normal(
        0, noise_std, clean_observations.size
    )
    print(
        f"noise std = {noise_std:.4} "
        f"(signal rms = {np.sqrt(np.mean(clean_observations**2)):.4})"
    )

    # Prior: uniform radius, Gaussian centre.
    prior_mean = np.array([0.2, 0.0, 0.0])
    center_prior_std = 0.4
    log_density = lambda parms: log_posterior(
        parameters=parms,
        solver=solver,
        observations=observations,
        noise_std=noise_std,
        center_prior_std=center_prior_std,
    )

    map_estimate, laplace_covariance = find_map(
        solver, observations, noise_std, prior_mean, center_prior_std
    )
    print("MAP estimate:", np.round(map_estimate, 4))
    laplace_std = np.sqrt(np.diag(laplace_covariance))
    laplace_corr = laplace_covariance / np.outer(laplace_std, laplace_std)
    print("Laplace std dev:", np.round(laplace_std, 4))
    print("Laplace corr:", np.round(laplace_corr, 3))

    # Roberts-Rosenthal optimal proposal scaling for d-dimensional Random-Walk Metropolis.
    initial_covariance = 2.38**2 / truth.size * laplace_covariance
    n_burn, n_samples = 1500, 5000
    samples, accepted, accepted_burn = run_chain(
        log_density, map_estimate, initial_covariance, n_burn, n_samples, rng
    )
    posterior_samples = samples[n_burn:]
    ci_low, ci_high = np.percentile(posterior_samples, [2.5, 97.5], axis=0)

    print("True parameters :", truth)
    print("Posterior mean :", np.round(posterior_samples.mean(axis=0), 4))
    print("Posterior std dev :", np.round(posterior_samples.std(axis=0), 4))
    print(
        f"Acceptance rate: {accepted / n_samples:.3f} "
        f"(burn-in {accepted_burn / n_burn:.3f})"
    )

    print("95% CI (low) :", np.round(ci_low, 4))
    print("95% CI (high):", np.round(ci_high, 4))
    for i, name in enumerate(solver.parameter_names):
        inside = ci_low[i] <= truth[i] <= ci_high[i]
        print(f" {name} = {truth[i]:.2f} inside CI: {inside}")

    out_dir = Path("assets")
    out_dir.mkdir(exist_ok=True)
    laplace = (map_estimate, laplace_covariance)
    figs = {
        "traces.png": plot_traces(
            solver.parameter_names,
            posterior_samples,
            truth,
            (ci_low, ci_high),
            laplace=laplace,
        ),
        "pairwise.png": plot_pairwise(
            solver.parameter_names, posterior_samples, truth, laplace=laplace
        ),
    }
    for filename, fig in figs.items():
        fig.savefig(out_dir / filename, dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
