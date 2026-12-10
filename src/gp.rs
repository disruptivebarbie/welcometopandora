//! Raw-z Gibbs covariance and whitened inducing posterior mean, adapted
//! from RustySecrets gp/coupling_kernel.rs, gp/svgp.rs and gp/strategy.rs.
use inferno::candle::{Device, Result, Tensor, D};
use inferno::linalg_diff::{cholesky_diff, tri_solve_diff};
use inferno::nn::{init::Init, VarBuilder};

const GIBBS_L_FLOOR: f64 = 0.01;

fn softplus(x: &Tensor) -> Result<Tensor> {
    x.relu()?
        .add(&x.abs()?.neg()?.exp()?.affine(1.0, 1.0)?.log()?)
}

pub struct RawLatentGp {
    latents: usize,
    raw_gibbs_head_weight: Tensor,
    raw_gibbs_head_bias: Tensor,
    raw_outputscale: Tensor,
    raw_latent_amplitude: Tensor,
    inducing_points: Tensor,
    variational_mean: Tensor,
    w_base: Tensor,
    w_score: Tensor,
}

impl RawLatentGp {
    pub fn new(vb: VarBuilder, dim: usize, latents: usize, inducing: usize) -> Result<Self> {
        use inferno::model::parametrize::sobol_randn;
        let cov = vb.pp("covar_module");
        let zs = vb
            .pp("variational_strategy")
            .pp("z_base_variational_strategy");
        Ok(Self {
            latents,
            raw_gibbs_head_weight: sobol_randn(
                &cov,
                "raw_gibbs_head_weight",
                (dim, dim),
                0.0,
                0.001,
            )?,
            raw_gibbs_head_bias: cov.get_with_hints(
                dim,
                "raw_gibbs_head_bias",
                Init::Const(0.5413),
            )?,
            raw_outputscale: sobol_randn(&cov, "raw_outputscale", latents, 0.0, 0.1)?,
            raw_latent_amplitude: sobol_randn(&cov, "raw_latent_amplitude", latents, 0.0, 0.1)?,
            inducing_points: sobol_randn(
                &zs,
                "inducing_points",
                (latents, inducing, dim),
                0.0,
                1.0,
            )?,
            variational_mean: zs.pp("_variational_distribution").get_with_hints(
                (latents, inducing),
                "variational_mean",
                Init::Const(0.0),
            )?,
            w_base: sobol_randn(
                &vb,
                "W_base",
                (dim, latents),
                0.0,
                1.0 / (latents as f64).sqrt(),
            )?,
            w_score: sobol_randn(&vb, "W_score", (dim, latents), 0.0, 0.01)?,
        })
    }

    fn amplitude(&self) -> Result<Tensor> {
        softplus(&self.raw_outputscale)?
            .affine(1.0, 1e-4)?
            .mul(&softplus(&self.raw_latent_amplitude)?.affine(1.0, 1e-4)?)?
            .reshape((self.latents, 1, 1))
    }

    pub fn whitening(&self) -> Result<Tensor> {
        let z = &self.inducing_points;
        let gram = self
            .gibbs_covar_dense(z, z)?
            .broadcast_mul(&self.amplitude()?)?;
        // Inferno's differentiable factorizations have CPU kernels. Candle
        // preserves the gradient through these device transfers.
        cholesky_diff(&gram.to_device(&Device::Cpu)?, 1e-4)?.to_device(z.device())
    }

    pub fn mean(&self, x: &Tensor, sigma_sq: &Tensor, whitening: &Tensor) -> Result<Tensor> {
        let (n, dim) = x.dims2()?;
        let x = x
            .unsqueeze(0)?
            .broadcast_as((self.latents, n, dim))?
            .contiguous()?;
        let kmx = self
            .gibbs_covar_dense(&self.inducing_points, &x)?
            .broadcast_mul(&self.amplitude()?)?;
        let projection = tri_solve_diff(
            &whitening.to_device(&Device::Cpu)?,
            &kmx.to_device(&Device::Cpu)?,
        )?
        .to_device(x.device())?;
        let latent = self
            .variational_mean
            .unsqueeze(1)?
            .matmul(&projection)?
            .squeeze(1)?;
        let lower = softplus(&latent.affine(1.0, 30.0)?)?.affine(1.0, -30.0)?;
        let latent = softplus(&lower.affine(-1.0, 30.0)?)?.affine(-1.0, 30.0)?;
        let base = self.w_base.detach().matmul(&latent)?.t()?;
        let score = self.w_score.detach().matmul(&latent)?.t()?;
        base.sub(&score.broadcast_mul(sigma_sq)?)
    }

    fn gibbs_ell(&self, z: &Tensor) -> Result<Tensor> {
        let w = self.raw_gibbs_head_weight.to_dtype(z.dtype())?;
        let b = self.raw_gibbs_head_bias.to_dtype(z.dtype())?;
        let h = z.broadcast_matmul(&w)?.broadcast_add(&b)?;
        softplus(&h)?.affine(1.0, GIBBS_L_FLOOR)
    }

    /// Paciorek–Schervish diagonal Gibbs over `z`, SPATIAL ONLY.
    ///
    /// `x1 [L, M, Z]`, `x2 [L, N, Z]` → `[L, M, N]`:
    ///
    /// ```text
    ///   s        = l₁² + l₂²                                   [L, M, N, Z]
    ///   log_pref = Σ_d ½(log 2 + log l₁_d + log l₂_d − log s_d)
    ///   quad     = Σ_d Δz_d² / s_d
    ///   k        = exp(log_pref − quad)
    /// ```
    ///
    /// # Why it is PSD, and why the prefactor is written in logs
    ///
    /// This is the Gibbs (1997) nonstationary kernel; PSD by construction for
    /// any positive `l(·)`, which the softplus floor guarantees. The prefactor
    /// is `≤ 0` in logs by AM–GM (`2l₁l₂ ≤ l₁² + l₂²`), so the kernel is bounded
    /// by 1 with equality iff the two lengthscales agree — writing it in logs
    /// keeps that bound exact instead of accumulating a product of `Z` ratios
    /// that each round toward it.
    ///
    /// The kernel consumes spatial features.
    fn gibbs_covar_dense(&self, x1: &Tensor, x2: &Tensor) -> Result<Tensor> {
        let l1 = self.gibbs_ell(x1)?; // [L, M, Z]
        let l2 = self.gibbs_ell(x2)?; // [L, N, Z]

        // Literal axes, not `D::Minus*`: the inputs are rank 3 by contract
        // (`fan_inputs`), and the two insertions are at DIFFERENT ends of the
        // pair grid — 2 makes the M side a column, 1 makes the N side a row.
        let l1_e = l1.unsqueeze(2)?; // [L, M, 1, Z]
        let l2_e = l2.unsqueeze(1)?; // [L, 1, N, Z]
        let s = l1_e.sqr()?.broadcast_add(&l2_e.sqr()?)?; // [L, M, N, Z]

        let log_pref = l1_e
            .log()?
            .broadcast_add(&l2_e.log()?)?
            .affine(1.0, std::f64::consts::LN_2)?
            .broadcast_sub(&s.log()?)?
            .affine(0.5, 0.0)?
            .sum(D::Minus1)?; // [L, M, N]

        let dz = x1.unsqueeze(2)?.broadcast_sub(&x2.unsqueeze(1)?)?; // [L, M, N, Z]
        let quad = dz.sqr()?.broadcast_div(&s)?.sum(D::Minus1)?; // [L, M, N]

        log_pref.sub(&quad)?.exp()
    }
}
