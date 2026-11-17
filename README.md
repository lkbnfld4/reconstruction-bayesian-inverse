# Thermal Sink Reconstruction (Bayesian Inverse Problem)

Reconstructs the radius and center $\theta = (r, x_c, y_c)$ of
a hidden circular heat sink in a 2D plate
from 12 measurements around the perimeter.

## Forward Model (`sim.py`)

Solves the 2D screened Poisson equation
(steady-state heat conduction with linear ambient cooling)
with uniform heating $f = 10$ on $\Omega \subset [-1, 1]^2$:
$$
\begin{aligned}
  -\Delta u + \lambda u &= f & \text{in }& \Omega, \\
  u &= 0 & \text{on }& \Gamma_{\text{sink}}, \\
  \partial_n u + \alpha u &= 0 & \text{on }& \Gamma_{\text{outer}},
\end{aligned}
$$
with $\lambda = 2$, and $\alpha = 1$.

Using
[dune-fem](https://www.dune-project.org/modules/dune-fem/)
and
[ddfem](https://ddfem.readthedocs.io/en/latest/index.html),
the circular sink is represented by an unfitted level set on a fixed mesh,
so moving or resizing it updates two `Constant` variables without remeshing or recompiling.

## Bayesian Inference (`main.py`)

Let $\mathcal{F}(\theta) \in \mathbb{R}^{12}$ denote the temperature predictions
at the sensor locations (3 per side at $\pm 0.8$).

- **Likelihood:**
  Gaussian sensor noise with $\sigma$ set to 5% of the clean RMS:
  $$
    \begin{aligned}
      y =& \mathcal{F}(\theta) + \varepsilon, &
      \varepsilon \sim& \mathcal{N}(0, \sigma^2 I).
    \end{aligned}
  $$

- **Prior:**
  Uniform radius and independent Gaussian center coordinates,
  restricted to feasible inside the sensor ring:
  $$
    \begin{aligned}
      r \sim& \; \mathcal{U}(0.1, 0.45), \\
      x_c, y_c \stackrel{\text{i.i.d.}}{\sim}& \mathcal{N}(0, \sigma_c^2),
    \end{aligned}
  $$
  with $\sigma_c = 0.4$.

- **Posterior:**
  Inside the feasible region,
  $$
    p(\theta \mid y)
    \propto
    \exp\left(
      -\frac{1}{2\sigma^2}\|y - \mathcal{F}(\theta)\|^2
      - \frac{x_c^2 + y_c^2}{2\sigma_c^2}
    \right)
  $$

- **MAP & Laplace Approximation (`find_map`):**
  Stacks the standardized data and prior residuals into `scipy.optimize.least_squares`
  to find the posterior mode and approximates the local covariance
  via the Gauss–Newton Hessian:
  $$
    \hat{\theta}_{\text{MAP}} = \arg\min_\theta \tfrac{1}{2}\|r(\theta)\|^2,
    \qquad
    \Sigma_{\text{Laplace}} \approx (J^T J)^{-1}.
  $$
  Since `least_squares` only supports box bounds,
  a heavily weighted barrier penalty is appended to $r(\theta)$ during optimization
  to keep the sink inside the sensor margin.
  This artificial penalty row is excluded from $J$ when computing $\Sigma_{\text{Laplace}}$.

- **Adaptive MCMC (`run_chain`):**
  Runs Random-Walk Metropolis from
  $\hat{\theta}_{\text{MAP}}$ with initial proposal covariance
  $$
    \Sigma_0 = \frac{2.38^2}{d}\Sigma_{\text{Laplace}}.
  $$
  Scale and covariance adapt during burn-in (1,500 steps) and
  are frozen afterward (5,000 samples) to preserve detailed balance.

## Results `main.py`

```bash
h=0.02, epsilon=0.07
noise std = 0.08806 (signal rms = 1.761)
MAP estimate: [0.2983 0.4419 0.2535]
Laplace std dev: [0.0101 0.0195 0.0167]
Laplace corr: [[ 1.    -0.243 -0.119]
 [-0.243  1.     0.226]
 [-0.119  0.226  1.   ]]
sample 500/6500
...
sample 6500/6500
True parameters : [0.3  0.45 0.25]
Posterior mean : [0.298  0.4424 0.2535]
Posterior std dev : [0.0103 0.0196 0.017 ]
Acceptance rate: 0.277 (burn-in 0.315)
95% CI (low) : [0.2787 0.4051 0.2204]
95% CI (high): [0.3187 0.4806 0.2854]
 r = 0.30 inside CI: True
 x_c = 0.45 inside CI: True
 y_c = 0.25 inside CI: True
```

![](assets/traces.png)
![](assets/pairwise.png)
