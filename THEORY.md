# Amortised Schrödinger Bridges via Joint Hierarchical Dirichlet Inference

**Liam Douglas Giles**  
*Industry backing · Pandora AI Proprietary Ltd.*

---

## Abstract

We develop a tractable amortisation framework for a conditional closed-form Schrödinger-bridge solver, conditional on deterministic reparameterisation noise bundles derived through Langevin Monte Carlo sampling. A single hierarchical-Dirichlet-process posterior — approximated by Kumaraswamy stick-breaking with closed-form KL — simultaneously parameterises (i) a stochastic linear coregionalisation matrix, (ii) the atomic spectral frequencies of a random-Fourier-feature Gaussian-process kernel, (iii) the input features of a Sinkhorn-coupling cost geometry, and (iv) the source/target mixture weights of a closed-form Gaussian-mixture Schrödinger bridge. The architecture uses a single Bayesian posterior whose inducing-point geometry is shared simultaneously between the multitask Gaussian process and the closed-form Schrödinger bridge, coupling prediction and transport gradients through the same parameter manifold.

---

## 1. Theory

### 1.1 Schrödinger bridge formulation

In continuous time, entropic optimal transport (OT) maps to the dynamic Schrödinger bridge problem (Schrödinger, 1931; Léonard, 2014): given a reference Brownian diffusion with law $\gamma$, and prescribed initial and terminal distributions $\mu, \nu \in \mathcal{P}(\mathbb{R}^d)$, the bridge characterises the most likely path measure connecting the marginals while maintaining absolute continuity with respect to $\gamma$.

Let $\mu \in \mathcal{P}(\mathbb{R}^d)$ denote a Gaussian-mixture representation of the volume-weighted portfolio exposures of $K$ lender archetypes under the prevailing regulatory regime $\theta_0$, and let $\nu \propto \exp(-\beta \cdot L(x; \theta_T))$ denote the Gibbs relaxation of the Pareto-admissible allocation set under regulator-set policy $\theta_T$, where $L$ scalarises the multi-objective trade-off between expected return, systemic risk, and ESG compliance, and $\beta > 0$ indexes regulatory commitment ($\beta \to \infty$ recovers strict Pareto enforcement; finite $\beta$ admits partial-credibility regimes). The entropic Schrödinger bridge $\pi^\ast$ between $\mu$ and $\nu$, taken with respect to a reference diffusion $\gamma$, characterises the minimum-distortion stochastic transition policy from the current market state to ESG-compliant equilibrium.

The Aitchison log-ratio map sends the open simplex to $\mathbb{R}^{K-1}$, lifting the bridge problem from a constrained mass-preserving setting to a Euclidean one.

### 1.2 Closed-form Gaussian-mixture bridge

Let $\mu(\zeta)$ and $\nu(\zeta)$ denote the source and target Gaussian-mixture representations extracted from the amortised posterior at noise bundle $\zeta$, with $K$ and $L$ mixture components respectively. In the pairwise mixture formulation, the entropic coupling $\Pi \in \mathbb{R}^{K \times L}$ on the mixture weights gives a mixture of $KL$ pairwise Gaussian bridges (Delon and Desolneux, 2020):

$$

\pi^\ast(x, t) = \sum_{k,l} \Pi_{kl}\,\pi^\ast_{kl}(x, t). \qquad \text{(1)}

$$

Here $\pi^\ast_{kl}$ is the pairwise bridge between mixture component $k$ of $\mu$ and component $l$ of $\nu$.

**Closed-form pairwise drift.** Each pairwise bridge $\pi^\ast_{kl}$ admits a closed-form drift via the Janati primitive (Janati et al., 2020). Under a Brownian reference $dX_t = \sigma\,dW_t$, the drift takes the standard Bures-entropic form. Under a model-endogenous Langevin-like reference,

$$

dX_t = b_{\mathrm{ref}}(X_t, t; \phi)\,dt + \sigma_{\mathrm{endog}}(X_t, t)\,dW_t, \qquad \text{(2)}

$$

where $b_{\mathrm{ref}}$ is the gradient of a learned evidence lower bound (ELBO) potential and $\sigma_{\mathrm{endog}}$ is the state-dependent diffusion coefficient, the same primitive applies after the $Z$-coordinate transformation $Z_t = \Phi(t)^{-1} X_t - \psi(t)$, with per-pair Riccati propagation governed by the controllability Gramian

$$

G(T) = \int_0^T \Phi(s)^{-1} \sigma_{\mathrm{endog}}(X_s, s)^2 \Phi(s)^{-\top}\,ds. \qquad \text{(3)}

$$

The closed-form recovery is exact under a Brownian reference and exact up to local linearisation under the model-endogenous reference. An Ornstein–Uhlenbeck reference $dX_t = -\Theta(X_t - \bar{\mu})\,dt + \sigma\,dW_t$ admits an exact closed form in the transformed coordinates $Z_t = \Phi(t)^{-1} X_t - \psi(t)$. Conjecture 1 states the proposed linearisation error bound for the model-endogenous reference.

**State-conditional mixture extraction.** A spectral mixture extractor re-fits the source Gaussian mixture model (GMM) at every drift evaluation through the `AmortisedDirichlet` forward, producing a state- and time-conditional Gaussian mixture that the bridge consumes on the fly. This converts the bridge from a one-shot transport between fixed mixtures into a state-feedback policy on top of a learned mixture posterior: the source mixture itself updates as the current state $x_t$ evolves, and the bridge drift adapts accordingly.

**Dual recovery of the regulatory shadow price.** The converged dual Sinkhorn potential $\psi \in \mathbb{R}^L$ on the $(K \times L)$ mixture coupling is, by the Fenchel–Rockafellar duality of entropic OT, the discrete analogue of the Schrödinger potential at the terminal marginal. Under the regulatory framing of Section 1.1, $\psi$ constitutes the implied shadow price of regulatory enforcement evaluated at target policy $\theta_T$: the marginal welfare cost per unit of forced reallocation into the $l$-th component of the welfare-optimal target.

### 1.3 Joint variational amortisation

The central architectural contribution is a single posterior — variational hierarchical Dirichlet process (HDP) with Kumaraswamy stick-breaking, global concentration $\gamma$ and per-sample local concentration $\alpha$ — whose forward pass jointly parameterises five downstream objects:

1. Global and local stick-breaking weights $\pi$ via Kumaraswamy reparameterisation (Nalisnick and Smyth, 2017), with closed-form KL against the $\mathrm{Beta}(1, \gamma)$ prior expressed as a truncated Taylor series over $M$ terms. Both global and local KL contributions enter the ELBO as additive loss terms registered with the GPyTorch variational machinery.
2. A stochastic linear coregionalisation matrix $B = L L^\top \cdot \pi \pi^\top + \operatorname{diag}(v)$, where $L$ is a learnable $K \times n_{\mathrm{lat}}$ factor and $v$ is per-atom diagonal noise. The associated mixing-weight tensor $W = \operatorname{softmax}(\pi \cdot L / \tau)$ is generated per sample from the variational HDP posterior, providing a Bayesian-nonparametric generalisation of the classical fixed-LMC scheme (Bonilla et al., 2007). An inverse-Wishart prior $\operatorname{IW}(\Psi, \nu = K + 2)$ regularises the dynamic $B$ against a diffuse isotropic baseline.
3. Spectral atomic frequencies $\omega_{b,k,m,d} = \mathrm{bw}_{\mathrm{learned}}[b, k, d] \cdot \mathrm{noise}_w[k, m, d] + (h_\mu + \mathrm{atomloc})[k, d]$ for a random-Fourier-feature decomposition (Rahimi and Recht, 2007), with per-atom amplitude scaling $\sqrt{\pi_{b,k}}$ in the cosine/sine projection. This generalises the spectral mixture kernel of Wilson and Adams (2013) to a hierarchical-Dirichlet posterior over the spectral components.
4. Compressed, gated feature embeddings through a spectral-norm-regularised linear head, conditioned on FiLM modulation from the time embedding (Perez et al., 2018).
5. Source/target mixture weights, means, and covariances for the downstream Schrödinger bridge, exposed through a `StateSpaceOutput` named tuple consumed by the bridge orchestrator.

A noise-bundle reparameterisation interface makes the entire forward a deterministic function of $(x, t, \mathrm{state}, \zeta)$, where $\zeta$ is an injectable dictionary of pre-drawn noise tensors keyed by reparameterisation site (`global_stick`, `local_stick`, `local_evidence`, `lengthscale`).

### 1.4 Shared-geometry GP–OT kernel

The Gaussian-process kernel that consumes the amortised features is restricted to Matérn-5/2, RBF, and rational-quadratic primitives, all $C^2$ or smoother. These primitives are composed in a four-node Neural Kernel Network (Sun et al., 2018) with multiplicative interactions and additive jitter, and combined multiplicatively with a separable Matérn-5/2 temporal sub-kernel.

The kernel’s distinctive property is that its covariance forward and an embedded Sinkhorn potentials machinery share hyperparameters: `atom_coords` (default $K = 30$ learnable simplex support points), `inv_bandwidth` (a `KERNEL_DIM`-vector), and `gate_w` (gate-mismatch weight) appear in both the kernel evaluation and the Sinkhorn cost matrix. Consequently, training the GP and training the OT geometry update the same parameters: prediction and transport gradients are coupled. The Sinkhorn loop itself uses KeOps LazyTensors with symbolic log-sum-exp reductions, supporting the KL-debiased divergence of Feydy et al. (2019) and the KL-unbalanced extension of Séjourné et al. (2019). A `BaryCenterMixtureMean` module computes a Séjourné unbalanced Sinkhorn barycentre over a configurable temporal history (default $T = 12$) of simplex marginals as the GP mean function, with learnable atom coordinates and KL-relaxation hyperparameters.

### 1.5 Noise-bundle reparameterisation and dual coupling

**Discretised forward.** Fix a noise bundle $\zeta = (u_{\mathrm{global}}, u_{\mathrm{local}}, \eta_d, \eta_f, \eta_\ell)$ drawn from a strictly stratified Sobol or Latin-hypercube design over the unit cube of total dimension $d_\zeta$. Given current state $x_t$, the amortised pipeline produces a deterministic mapping

$$

(x_t, t, \zeta) \longmapsto \bigl(\pi(\zeta), B(\zeta), W(\zeta), \omega(\zeta), \mu_{\mathrm{GMM}}(\zeta), \Sigma_{\mathrm{GMM}}(\zeta)\bigr), \qquad \text{(4)}

$$

and a state-conditional Langevin temperature $\varepsilon_t = \mathbb{E}_{\mathrm{GMM}}[\sigma^2 \mid x_t]$ computed in closed form from the temperature module’s three-component prior over past-$T$ Itô variances. The discretised SDE step is

$$

x_{t+\Delta t} = x_t + b_\theta(x_t, t \mid \zeta)\,\Delta t + \sqrt{2}\,\varepsilon_t\,\Delta W_t, \qquad \Delta W_t = \sqrt{\Delta t}\,\eta_d, \qquad \text{(5)}

$$

where $b_\theta$ is the closed-form bridge drift projected through the inducing-point subspace.

**Lagrangian and dual coupling.** The training objective couples the variational evidence lower bound to a denoising score-matching constraint via a Lagrange multiplier $\lambda \in \mathbb{R}_{\ge 0}$:

$$

\mathcal{L}(\theta, \lambda) = -\operatorname{ELBO}(\theta) + \lambda \bigl(\mathcal{L}_{\mathrm{score}}(\theta) - \tau\bigr), \qquad \text{(6)}

$$

where $\tau > 0$ is a fixed score-matching budget and $\mathcal{L}_{\mathrm{score}}$ is the squared error between the score head’s prediction and the analytic Gaussian-noise score target. The primal update is gradient descent on $\theta$ with $\lambda$ detached. The dual update is projected gradient ascent on $\lambda$:

$$

\lambda^{(k+1)} = \Bigl[\lambda^{(k)} + \eta_{\mathrm{dual}}\bigl(\mathcal{L}_{\mathrm{score}}(\theta^{(k)}) - \tau\bigr)\Bigr]_+. \qquad \text{(7)}

$$

#### Assumptions

- **(A1) Drift regularity.** The closed-form bridge drift $b_\theta(x, t \mid \zeta)$ is $C^2$ in $x$, $C^1$ in $\theta$, and locally Lipschitz in $\zeta$, uniformly on compact subsets of the state space.
- **(A2) Bounded noise support.** $\zeta$ lies in $[0, 1]^{d_\zeta}$, transformed pointwise by inverse-Gaussian CDF; the resulting Gaussian factors $(\eta_d, \eta_f, \eta_\ell)$ are effectively truncated to a compact ball by the smooth saturation enforced at every reparameterisation site.
- **(A3) Endogenous-diffusion regularity.** The state-dependent diffusion coefficient $\varepsilon_t = \varepsilon(x_t; \phi)$ is bounded below by a strictly positive floor and $C^1$ in $x$; its derivative satisfies a Lipschitz bound that is uniform in the GMM parameters $\phi$.
- **(A4) Slater-type dual feasibility.** There exists $\theta^\dagger$ in the parameter manifold such that $\mathcal{L}_{\mathrm{score}}(\theta^\dagger) < \tau$.

> **Conjecture 1 (Closed-Form Marginalised Drift Under Dual Coupling).** Under assumptions (A1)–(A4), the saddle point $(\theta^\star, \lambda^\star)$ of the Lagrangian $\mathcal{L}(\theta, \lambda)$ exists and is reached by alternating primal–dual updates with appropriate step-size schedules. At the saddle point, the noise-marginalised drift
>
> $$

> \bar{b}_{\theta^\star}(x, t) = \mathbb{E}_\zeta\bigl[b_{\theta^\star}(x, t \mid \zeta)\bigr]
> $$

>
> recovers the closed-form Gaussian-entropic optimal-control bridge drift of Section 1.2 in expectation, with reparameterisation-gradient bias zero by construction (Kingma and Welling, 2014; Figurnov et al., 2018) and Monte Carlo variance decaying at rate $O(N_{\mathrm{MC}}^{-1})$ for Sobol bundles under (A1) and at rate $O(N_{\mathrm{MC}}^{-1/2})$ for Gaussian-IID bundles. The endogenous diffusion $\varepsilon_t$ enters the closed form through a local linearisation around the current GMM mean, with residual error bounded by $O(\lVert\nabla\varepsilon\rVert_\infty \cdot \Delta t^2)$ per integration step.

---

## References

- Bonilla, E. V., Chai, K. M. A., & Williams, C. K. I. (2007). Multi-task Gaussian process prediction. In *Advances in Neural Information Processing Systems 20 (NeurIPS)* (pp. 153–160).
- Delon, J., & Desolneux, A. (2020). A Wasserstein-type distance in the space of Gaussian mixture models. *SIAM Journal on Imaging Sciences*, 13(2), 936–970. https://doi.org/10.1137/19M1301047
- Feydy, J., Séjourné, T., Vialard, F.-X., Amari, S.-I., Trouvé, A., & Peyré, G. (2019). Interpolating between optimal transport and MMD using Sinkhorn divergences. In *Proceedings of the 22nd International Conference on Artificial Intelligence and Statistics (AISTATS)* (pp. 2681–2690).
- Figurnov, M., Mohamed, S., & Mnih, A. (2018). Implicit reparameterization gradients. In *Advances in Neural Information Processing Systems 31 (NeurIPS)* (pp. 441–452).
- Janati, H., Muzellec, B., Peyré, G., & Cuturi, M. (2020). Entropic optimal transport between unbalanced Gaussian measures has a closed form. In *Advances in Neural Information Processing Systems 33 (NeurIPS)* (pp. 10468–10479).
- Kingma, D. P., & Welling, M. (2014). Auto-encoding variational Bayes. In *Proceedings of the 2nd International Conference on Learning Representations (ICLR)*.
- Léonard, C. (2014). A survey of the Schrödinger problem and some of its connections with optimal transport. *Discrete and Continuous Dynamical Systems*, 34(4), 1533–1574. https://doi.org/10.3934/dcds.2014.34.1533
- Nalisnick, E., & Smyth, P. (2017). Stick-breaking variational autoencoders. In *Proceedings of the 5th International Conference on Learning Representations (ICLR)*.
- Perez, E., Strub, F., de Vries, H., Dumoulin, V., & Courville, A. (2018). FiLM: Visual reasoning with a general conditioning layer. In *Proceedings of the 32nd AAAI Conference on Artificial Intelligence* (pp. 3942–3951).
- Rahimi, A., & Recht, B. (2007). Random features for large-scale kernel machines. In *Advances in Neural Information Processing Systems 20 (NeurIPS)* (pp. 1177–1184).
- Schrödinger, E. (1931). Über die Umkehrung der Naturgesetze. *Sitzungsberichte der Preußischen Akademie der Wissenschaften, Physikalisch-Mathematische Klasse*, 144–153.
- Séjourné, T., Feydy, J., Vialard, F.-X., Trouvé, A., & Peyré, G. (2019). Sinkhorn divergences for unbalanced optimal transport. *arXiv preprint arXiv:1910.12958*.
- Sun, S., Zhang, G., Wang, C., Zeng, W., Li, J., & Grosse, R. (2018). Differentiable compositional kernel learning for Gaussian processes. In *Proceedings of the 35th International Conference on Machine Learning (ICML)* (pp. 4828–4837).
- Wilson, A. G., & Adams, R. P. (2013). Gaussian process kernels for pattern discovery and extrapolation. In *Proceedings of the 30th International Conference on Machine Learning (ICML)* (pp. 1067–1075).