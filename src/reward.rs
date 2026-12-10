//! Adapted from RustySecrets stochastics/dsb.rs and model/sota.rs.
use inferno::candle::{Result, Tensor, D};
use inferno::nn::{init::Init, VarBuilder};
const LOGP_CAP: f64 = 10.0;

pub struct GaussianReference {
    weights: Tensor,
    mean: Tensor,
    log_var: Tensor,
}

impl GaussianReference {
    pub fn fit(vm: &mut inferno::nn::VarMap, receiver: &Tensor) -> Result<Self> {
        let (n, dim) = receiver.dims2()?;
        let mean = receiver.mean_keepdim(0)?;
        let log_var = receiver
            .broadcast_sub(&mean)?
            .sqr()?
            .sum_keepdim(0)?
            .affine(1.0 / (n - 1) as f64, 0.0)?
            .clamp(0.01, f64::INFINITY)?
            .log()?;
        let vb = VarBuilder::from_varmap(vm, receiver.dtype(), receiver.device()).pp("reference");
        let weights = vb.get_with_hints(1, "raw_weights", Init::Const(0.0))?;
        let stored_mean = vb.get_with_hints((1, dim), "means", Init::Const(0.0))?;
        let stored_var = vb.get_with_hints((1, dim), "raw_log_var", Init::Const(0.0))?;
        vm.set_one("reference.means", &mean)?;
        vm.set_one("reference.raw_log_var", &log_var)?;
        Ok(Self {
            weights,
            mean: stored_mean,
            log_var: stored_var,
        })
    }

    fn gmm(&self) -> Result<(Tensor, Tensor, Tensor)> {
        Ok((
            inferno::nn::ops::softmax(&self.weights, 0)?,
            self.mean.clone(),
            self.log_var.exp()?,
        ))
    }
}
pub struct MaxMarginRewardHead {
    reference: GaussianReference,
    /// `[2K + D]`, the only trainable tensor (`irl_reward_head.psi`).
    pub psi: Tensor,
    pub l2: f64,
}

impl MaxMarginRewardHead {
    pub fn new(vb: inferno::nn::VarBuilder, reference: GaussianReference, l2: f64) -> Result<Self> {
        let (_, m, _) = reference.gmm()?;
        let (k, d) = m.dims2()?;
        let psi = vb.get_with_hints(2 * k + d, "psi", inferno::nn::init::Init::Const(0.0))?;
        Ok(Self { reference, psi, l2 })
    }

    /// `f(z): [., D] → [., 2K+D]`. Gradient flows through `z` ONLY.
    pub fn features(&self, z: &Tensor) -> Result<Tensor> {
        let (w, m, v) = self.reference.gmm()?;
        let (w, m, v) = (
            w.detach().to_dtype(z.dtype())?,
            m.detach().to_dtype(z.dtype())?,
            v.detach().to_dtype(z.dtype())?,
        );
        let d = m.dim(1)?;
        let diff = z.unsqueeze(D::Minus2)?.broadcast_sub(&m)?; // [., K, D]
        let logp = diff
            .sqr()?
            .broadcast_div(&v)?
            .sum(D::Minus1)?
            .broadcast_add(&v.log()?.sum(D::Minus1)?)?
            .affine(-0.5, -0.5 * d as f64 * (2.0 * std::f64::consts::PI).ln())?; // [., K]
        let resp = inferno::nn::ops::softmax(
            &logp.broadcast_add(&w.clamp(1e-12, f64::INFINITY)?.log()?)?,
            D::Minus1,
        )?;
        let logp_capped = logp.affine(1.0 / LOGP_CAP, 0.0)?.tanh()?;
        let m_bar = w.unsqueeze(1)?.broadcast_mul(&m)?.sum(0)?; // [D]
        let var_bar = w
            .unsqueeze(1)?
            .broadcast_mul(&v.add(&m.sqr()?)?)?
            .sum(0)?
            .sub(&m_bar.sqr()?)?
            .clamp(1e-6, f64::INFINITY)?;
        let whitened = z.broadcast_sub(&m_bar)?.broadcast_div(&var_bar.sqrt()?)?;
        let f = Tensor::cat(&[&resp, &logp_capped, &whitened], D::Minus1)?;
        Ok(f)
    }

    /// `R_ψ(z) = ψᵀ f(z) → [.]`. `detach_psi` freezes the reward and routes
    /// gradient through `z` only — the policy-improvement half of the
    /// max-margin alternation.
    pub fn reward(&self, z: &Tensor, detach_psi: bool) -> Result<Tensor> {
        let psi = if detach_psi {
            self.psi.detach()
        } else {
            self.psi.clone()
        };
        self.features(z)?
            .broadcast_mul(&psi.to_dtype(z.dtype())?)?
            .sum(D::Minus1)
    }

    /// `relu(1 − ψᵀ(μ⋆ − μ_π)) + ½·l2·‖ψ‖²` — the SVM dual step.
    ///
    /// Pass `mu_pi` DETACHED: this piece trains ψ, not the policy.
    pub fn hinge(&self, mu_star: &Tensor, mu_pi: &Tensor) -> Result<Tensor> {
        let margin = self
            .psi
            .mul(&mu_star.sub(mu_pi)?.to_dtype(self.psi.dtype())?)?
            .sum_all()?;
        let relu = margin
            .affine(-1.0, 1.0)?
            .maximum(&margin.affine(0.0, 0.0)?)?;
        relu.add(&self.psi.sqr()?.sum_all()?.affine(0.5 * self.l2, 0.0)?)
    }
}
