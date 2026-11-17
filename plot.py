from itertools import combinations

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Circle
from scipy.stats import chi2


def plot_traces(names, samples, truth, bounds, laplace=None):
    ci_low, ci_high = bounds
    fig, axes = plt.subplots(
        len(names), 2, figsize=(11, 7), gridspec_kw={"width_ratios": [2, 1]}
    )
    for i, (name, (trace, histogram)) in enumerate(zip(names, axes)):
        values = samples[:, i]
        trace.plot(values, lw=0.8)
        trace.axhline(truth[i], color="r", ls="--", label="truth")
        trace.set_ylabel(name)

        histogram.hist(values, bins=30, density=True, alpha=0.7, label="MCMC")
        histogram.axvline(truth[i], color="r", ls="--", label="truth")
        histogram.axvline(ci_low[i], color="k", ls=":", label="95% CI")
        histogram.axvline(ci_high[i], color="k", ls=":")

        if laplace is not None:
            map_estimate, laplace_covariance = laplace
            mean = map_estimate[i]
            std = np.sqrt(laplace_covariance[i, i])
            lo = min(values.min(), mean - 3.5 * std)
            hi = max(values.max(), mean + 3.5 * std)
            grid = np.linspace(lo, hi, 200)
            pdf = np.exp(-0.5 * ((grid - mean) / std) ** 2) / (std * np.sqrt(2 * np.pi))
            histogram.plot(grid, pdf, color="C1", lw=1.8, label="Laplace")

    axes[0, 0].legend()
    axes[0, 1].legend(fontsize="small")
    axes[-1, 0].set_xlabel("iteration (post burn-in)")
    axes[-1, 1].set_xlabel("value")
    fig.tight_layout()
    return fig


def plot_pairwise(names, samples, truth, laplace=None):
    pairs = list(combinations(range(samples.shape[1]), 2))
    fig, axes = plt.subplots(1, len(pairs), figsize=(4 * len(pairs), 4), squeeze=False)
    angles = np.linspace(0, 2 * np.pi, 200)
    unit_circle = np.vstack([np.cos(angles), np.sin(angles)])

    for ax, (j, i) in zip(axes[0], pairs):
        ax.plot(samples[:, j], samples[:, i], ".", ms=1.5, alpha=0.15, label="MCMC")
        ax.axvline(truth[j], color="r", ls="--", label="truth")
        ax.axhline(truth[i], color="r", ls="--")

        if laplace is not None:
            map_estimate, laplace_covariance = laplace
            mu = map_estimate[[j, i]]
            cov = laplace_covariance[np.ix_([j, i], [j, i])]
            eigvals, eigvecs = np.linalg.eigh(cov)
            radii = np.sqrt(chi2.ppf(0.95, df=2) * np.maximum(eigvals, 0.0))
            ellipse = mu[:, None] + eigvecs @ (radii[:, None] * unit_circle)
            ax.plot(ellipse[0], ellipse[1], color="C1", lw=1.8, label="Laplace 95%")
            ax.plot(mu[0], mu[1], "o", color="C1", ms=4, label="MAP")

        ax.set_xlabel(names[j])
        ax.set_ylabel(names[i])

    axes[0, 0].legend(fontsize="small")
    fig.tight_layout()
    return fig
    