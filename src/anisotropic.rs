//! Low-rank + diagonal anisotropic bridge diffusion — Candle port of
//! `models/anisotropic.py`.
//!
//! [`AnisotropicVPSchedule`] models the bridge diffusion as a time-varying
//! low-rank + diagonal covariance
//! `Σ(t) = D(t) + U(t)U(t)ᵀ` (`D(t)` diagonal > 0, `U(t) ∈ R^{dim×rank}`),
//! generalising the scalar VP schedule ([`crate::vp::VpNoiseSchedule`]).
//! Identity at init: `log_diag_scale = 0` (D = σ_VP(t)²·I) and the U-net output
//! layer zero-initialised (U = 0) — Σ(t) collapses exactly to the scalar VP
//! schedule until trained.
//!
//! Parameter tree (matches the Python `state_dict` under `noise_schedule.`):
//! `log_diag_scale [dim]`, `u_net.0.{weight,bias}` Linear(1 → hidden),
//! `u_net.2.{weight,bias}` Linear(hidden → dim·rank).

use inferno::candle::{Result, Tensor, D};
use inferno::nn::init::Init;
use inferno::nn::ops::silu;
use inferno::nn::{Linear, Module, VarBuilder};

use crate::vp::VpNoiseSchedule;

fn clamp_min(t: &Tensor, v: f64) -> Result<Tensor> {
    t.maximum(&t.affine(0.0, v)?)
}

/// Numerically-stable `softplus`.
fn softplus(x: &Tensor) -> Result<Tensor> {
    let relu = x.relu()?;
    let neg_abs = x.abs()?.neg()?;
    relu.add(&neg_abs.exp()?.affine(1.0, 1.0)?.log()?)
}

// ---------------------------------------------------------------------------
// Low-rank + diagonal Gaussian primitives:  Σ = diag(d) + F Fᵀ
// ---------------------------------------------------------------------------

/// `Σ⁻¹ v` for `Σ = diag(d) + F Fᵀ` via Woodbury.
/// `d: [B, n]` (> 0), `factor: [B, n, r]`, `v: [B, n]` → `[B, n]`.
pub fn woodbury_solve(diag: &Tensor, factor: &Tensor, v: &Tensor) -> Result<Tensor> {
    let d = clamp_min(diag, 1e-12)?;
    let v_ = v.unsqueeze(D::Minus1)?; // [B, n, 1]
    let d_col = d.unsqueeze(D::Minus1)?; // [B, n, 1]
    let d_inv_v = v_.broadcast_div(&d_col)?; // D⁻¹ v
    let f_d_inv = factor.broadcast_div(&d_col)?; // D⁻¹ F
    let r = factor.dim(D::Minus1)?;
    let eye = Tensor::eye(r, factor.dtype(), factor.device())?;
    // capacitance I_r + Fᵀ D⁻¹ F : [B, r, r]
    let cap = factor
        .transpose(D::Minus2, D::Minus1)?
        .matmul(&f_d_inv)?
        .broadcast_add(&eye)?;
    let rhs = factor.transpose(D::Minus2, D::Minus1)?.matmul(&d_inv_v)?; // [B, r, 1]
    let y = batched_solve(&cap, &rhs)?; // [B, r, 1]
    d_inv_v.sub(&f_d_inv.matmul(&y)?)?.squeeze(D::Minus1)
}

/// `log det Σ` for `Σ = diag(d) + F Fᵀ` (matrix-determinant lemma).
/// `d: [B, n]`, `factor: [B, n, r]` → `[B]`.
pub fn lowrank_logdet(diag: &Tensor, factor: &Tensor) -> Result<Tensor> {
    let d = clamp_min(diag, 1e-12)?;
    let f_d_inv = factor.broadcast_div(&d.unsqueeze(D::Minus1)?)?;
    let r = factor.dim(D::Minus1)?;
    let eye = Tensor::eye(r, factor.dtype(), factor.device())?;
    let cap = factor
        .transpose(D::Minus2, D::Minus1)?
        .matmul(&f_d_inv)?
        .broadcast_add(&eye)?; // [B, r, r]
    let logdet_cap = batched_logdet(&cap)?; // [B]
    d.log()?.sum(D::Minus1)?.add(&logdet_cap)
}

/// `x = μ + √d ⊙ η_d + F η_f` → `Cov(x) = diag(d) + F Fᵀ`.
pub fn lowrank_sample(
    mu: &Tensor,
    diag: &Tensor,
    factor: &Tensor,
    eta_d: Option<&Tensor>,
    eta_f: Option<&Tensor>,
) -> Result<Tensor> {
    let eta_d = match eta_d {
        Some(e) => e.clone(),
        None => mu.randn_like(0.0, 1.0)?,
    };
    let r = factor.dim(D::Minus1)?;
    let eta_f = match eta_f {
        Some(e) => e.clone(),
        None => {
            let mut dims = mu.dims().to_vec();
            let last = dims.len() - 1;
            dims[last] = r;
            Tensor::randn(0f32, 1f32, dims, mu.device())?.to_dtype(mu.dtype())?
        }
    };
    let sd = clamp_min(diag, 1e-12)?.sqrt()?;
    let fz = factor
        .matmul(&eta_f.unsqueeze(D::Minus1)?)?
        .squeeze(D::Minus1)?;
    mu.add(&sd.mul(&eta_d)?)?.add(&fz)
}

/// `∇_x log N(x; μ, diag(d)+FFᵀ) = −Σ⁻¹(x − μ)` (Woodbury).
pub fn lowrank_score(x: &Tensor, mu: &Tensor, diag: &Tensor, factor: &Tensor) -> Result<Tensor> {
    woodbury_solve(diag, factor, &x.sub(mu)?)?.affine(-1.0, 0.0)
}

/// Batched dense solve `A y = b` for small `A: [B, r, r]`, `b: [B, r, 1]` via
/// per-sample Cholesky on the CPU-side linalg layer (r is the factor rank, ≤ 8).
fn batched_solve(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let bsz = a.dim(0)?;
    let mut out = Vec::with_capacity(bsz);
    for i in 0..bsz {
        let ai = a.get(i)?;
        let bi = b.get(i)?;
        let yi = inferno::linalg::cholesky_solve(&ai, &bi, 1e-10)
            .map_err(|e| inferno::candle::Error::Msg(format!("woodbury capacitance solve: {e}")))?;
        out.push(yi);
    }
    Tensor::stack(&out, 0)
}

/// Batched `log det A` for SPD `A: [B, r, r]`.
fn batched_logdet(a: &Tensor) -> Result<Tensor> {
    let bsz = a.dim(0)?;
    let mut out = Vec::with_capacity(bsz);
    for i in 0..bsz {
        let ai = a.get(i)?;
        let f = inferno::linalg::CholeskyFactor::new(&ai, 1e-10).map_err(|e| {
            inferno::candle::Error::Msg(format!("woodbury capacitance logdet: {e}"))
        })?;
        out.push(
            f.logdet()
                .map_err(|e| inferno::candle::Error::Msg(e.to_string()))?,
        );
    }
    Tensor::stack(&out, 0)
}

// ---------------------------------------------------------------------------
// AnisotropicVPSchedule:  Σ(t) = D(t) + U(t) U(t)ᵀ
// ---------------------------------------------------------------------------

pub struct AnisotropicVPSchedule {
    pub dim: usize,
    pub rank: usize,
    pub base: VpNoiseSchedule,
    log_diag_scale: Tensor, // [dim]
    u0: Linear,             // u_net.0: Linear(1, hidden)
    u2: Linear,             // u_net.2: Linear(hidden, dim·rank)
}

impl AnisotropicVPSchedule {
    pub fn new(vb: VarBuilder, dim: usize, rank: usize, hidden: usize) -> Result<Self> {
        Self::with_base(vb, dim, rank, hidden, VpNoiseSchedule::default())
    }

    pub fn with_base(
        vb: VarBuilder,
        dim: usize,
        rank: usize,
        hidden: usize,
        base: VpNoiseSchedule,
    ) -> Result<Self> {
        let log_diag_scale = vb.get_with_hints(dim, "log_diag_scale", Init::Const(0.0))?;
        let u0 = inferno::model::parametrize::sobol_linear(&vb.pp("u_net").pp("0"), 1, hidden)?;
        // Output layer zero-init → U = 0 at init (identity to the scalar VP).
        let vb2 = vb.pp("u_net").pp("2");
        let u2 = Linear::new(
            vb2.get_with_hints((dim * rank, hidden), "weight", Init::Const(0.0))?,
            Some(vb2.get_with_hints(dim * rank, "bias", Init::Const(0.0))?),
        );
        Ok(Self {
            dim,
            rank,
            base,
            log_diag_scale,
            u0,
            u2,
        })
    }

    // -- scalar VP views (drop-in for consumers of .sigma/.beta/.alpha) -------

    pub fn alpha(&self, t: &Tensor) -> Result<Tensor> {
        self.base.alpha(t)
    }
    pub fn sigma_vp(&self, t: &Tensor) -> Result<Tensor> {
        self.base.sigma(t)
    }
    pub fn sigma(&self, t: &Tensor) -> Result<Tensor> {
        self.base.sigma(t)
    }
    pub fn beta(&self, t: &Tensor) -> Result<Tensor> {
        self.base.beta(t)
    }
    /// Max diffusion time — delegates to the wrapped scalar VP base.
    pub fn t_max(&self) -> f64 {
        self.base.t
    }

    // -- Σ(t) components -------------------------------------------------------

    /// `D(t): [B, dim]`, smoothly floored/capped in log-space so the Woodbury
    /// `v/d` gradient stays finite while leaving a restoring gradient toward
    /// `log_diag_scale` (a hard clamp would zero it at the rail).
    /// The anisotropy, ZERO-MEAN IN LOG: `s̃ = s − mean(s)`, so `exp(s̃)` has
    /// geometric mean 1 and carries no overall level.
    ///
    /// # Why the raw parameter cannot carry a level
    ///
    /// `D(t) = σ_vp(t)²·exp(s)` made the OVERALL noise magnitude a free
    /// parameter, and `ito_diffusion` — the only term with a gradient on it —
    /// pulled that magnitude toward the empirical per-step increment variance
    /// `E[(Δz)²]` of the encoder's latent trajectory. That is a property of how
    /// smooth the latents are, not of the noising kernel, and it is orders of
    /// magnitude below 1, so `s` was driven to ≈ −7 and parked there. The
    /// observable consequence: the forward process stopped landing at
    /// `N(0, I)` while every reverse rollout still starts from `randn`.
    ///
    /// Centring removes the level from the parameterisation entirely. `s` can
    /// say "more noise on dim 3 than dim 7" and cannot say "less noise
    /// overall" — the only sense in which an anisotropic VP schedule is still
    /// variance-PRESERVING. Geometric rather than arithmetic normalisation,
    /// because it is the natural pairing for a log-parameterised scale and it
    /// makes `ito_diffusion`'s shape residual exactly a centred log-variance
    /// distance.
    ///
    /// # CENTRE → CLAMP → RE-CENTRE, and the order is load-bearing
    ///
    /// The loss depends on `s` only through `s − mean(s)`, so the mean has
    /// EXACTLY zero gradient. Adam still walks it — per-coordinate
    /// normalisation does not preserve a zero-sum update — and a 300-step probe
    /// drifted the raw mean to ≈ −7 with the shape unaffected. That drift is
    /// inert until it reaches the ±20 rail, at which point clamping BEFORE
    /// centring would flatten every entry onto the same rail, silently zeroing
    /// `s̃` and killing the anisotropy with no error anywhere.
    ///
    /// Re-centring AFTER the clamp matters too: clamping is not
    /// mean-preserving, so when it binds asymmetrically the level leaks back in
    /// through `exp(α²·mean(s̃))` — measured at 2.1% before the second centring.
    pub fn log_diag_shape(&self) -> Result<Tensor> {
        let s = &self.log_diag_scale;
        let s = clamp_scalar(&s.broadcast_sub(&s.mean_all()?)?, -20.0, 20.0)?;
        s.broadcast_sub(&s.mean_all()?)
    }

    /// `D(t) = σ_vp(t)² · exp( α(t)² · s̃ )`, `[B, dim]`.
    ///
    /// The `α(t)²` GATE is what preserves `x_T ~ N(0, I)`. Anisotropy and the
    /// terminal condition are in direct conflict: `Σ(T)` must be the identity
    /// for the reverse process to start from `randn`, so ANY surviving
    /// per-dimension structure at `t = T` is a train/sample mismatch — a
    /// constant `exp(s̃)` leaves `Σ(T) = diag(exp(s̃)) ≠ I` however `s̃` is
    /// normalised. Gating by `α²` anneals the anisotropy out exactly as the
    /// prior takes over: `α² → 1` at `t → 0` (full anisotropy, where the data
    /// structure is), `α² → 0` at `t → T`. `α² = 1 − σ_vp²` is already the
    /// schedule's own signal-vs-noise split, so this adds no new knob.
    pub fn diag(&self, t: &Tensor) -> Result<Tensor> {
        let s2 = self.sigma_vp(t)?.reshape(((), 1))?.sqr()?; // [B, 1]
        let a2 = self.alpha(t)?.reshape(((), 1))?.sqr()?; // [B, 1]
        let scale = a2
            .broadcast_mul(&self.log_diag_shape()?.unsqueeze(0)?)?
            .exp()?; // [B, dim]
        let d = s2.broadcast_mul(&scale)?; // [B, dim]

        let (d_floor, d_cap) = (1e-4f64, 4.8e8f64);
        let ln_d = clamp_min(&d, 1e-12)?.log()?;
        // smooth max(D, d_floor): ln(d_floor) + softplus(lnD − ln(d_floor))
        let ln_d = softplus(&ln_d.affine(1.0, -d_floor.ln())?)?.affine(1.0, d_floor.ln())?;
        // smooth min(D, d_cap):   ln(d_cap) − softplus(ln(d_cap) − lnD)
        let ln_d = softplus(&ln_d.affine(-1.0, d_cap.ln())?)?.affine(-1.0, d_cap.ln())?;
        ln_d.exp()
    }

    /// `U(t) = σ_vp(t)·α(t)·u_net(t)`, `[B, dim, rank]`.
    ///
    /// Carries the SAME `α(t)` gate as [`diag`](Self::diag), for the same
    /// reason: `diag(UUᵀ)` ADDS to `Σ(t)`, so an ungated low-rank term leaves
    /// `Σ(T) = I + U(T)U(T)ᵀ` and the terminal condition is broken by the
    /// correlated part instead of the diagonal one. With the gate
    /// `diag(UUᵀ) ∝ σ_vp²α² → 0` as `t → T`.
    pub fn factor(&self, t: &Tensor) -> Result<Tensor> {
        let tc = t.reshape(((), 1))?.to_dtype(self.log_diag_scale.dtype())?; // [B, 1]
        let s = self.sigma_vp(t)?.reshape(((), 1, 1))?; // [B, 1, 1]
        let a = self.alpha(t)?.reshape(((), 1, 1))?; // [B, 1, 1]
        let u = self.u2.forward(&silu(&self.u0.forward(&tc)?)?)?; // [B, dim·rank]
        let u = u.reshape(((), self.dim, self.rank))?;
        u.broadcast_mul(&s)?.broadcast_mul(&a)
    }

    // -- forward perturbation kernel (DSM, simulation-free) --------------------

    /// `x_t = α(t) x0 + L(t) η`, `Cov = Σ(t)`. Returns `(x_t, η_d, η_f)`.
    pub fn sample_x_t(
        &self,
        x0: &Tensor,
        t: &Tensor,
        eta_d: Option<&Tensor>,
        eta_f: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let a = self.alpha(t)?.reshape(((), 1))?;
        let (d, fac) = (self.diag(t)?, self.factor(t)?);
        let eta_d = match eta_d {
            Some(e) => e.clone(),
            None => x0.randn_like(0.0, 1.0)?,
        };
        let eta_f = match eta_f {
            Some(e) => e.clone(),
            None => Tensor::randn(0f32, 1f32, (x0.dim(0)?, self.rank), x0.device())?
                .to_dtype(x0.dtype())?,
        };
        let noise = lowrank_sample(&x0.zeros_like()?, &d, &fac, Some(&eta_d), Some(&eta_f))?;
        let x_t = x0.broadcast_mul(&a)?.add(&noise)?;
        Ok((x_t, eta_d, eta_f))
    }

    /// `∇_{x_t} log p_t(x_t|x_0) = −Σ(t)⁻¹(x_t − α(t) x0)` — the Woodbury DSM target.
    pub fn conditional_score(&self, x_t: &Tensor, x0: &Tensor, t: &Tensor) -> Result<Tensor> {
        let a = self.alpha(t)?.reshape(((), 1))?;
        lowrank_score(
            x_t,
            &x0.broadcast_mul(&a)?,
            &self.diag(t)?,
            &self.factor(t)?,
        )
    }

    /// `Σ(t) v` — e.g. for the Anderson reverse drift `W_base − Σ(t) W_score`.
    pub fn sigma_apply(&self, v: &Tensor, t: &Tensor) -> Result<Tensor> {
        let (d, fac) = (self.diag(t)?, self.factor(t)?);
        let ftv = fac
            .transpose(D::Minus2, D::Minus1)?
            .matmul(&v.unsqueeze(D::Minus1)?)?;
        d.mul(v)?.add(&fac.matmul(&ftv)?.squeeze(D::Minus1)?)
    }

    pub fn sigma_inv_apply(&self, v: &Tensor, t: &Tensor) -> Result<Tensor> {
        woodbury_solve(&self.diag(t)?, &self.factor(t)?, v)
    }
}

fn clamp_scalar(t: &Tensor, lo: f64, hi: f64) -> Result<Tensor> {
    t.maximum(&t.affine(0.0, lo)?)?.minimum(&t.affine(0.0, hi)?)
}
