//! Variance-Preserving SDE noise schedule — Candle port of `models/vp.py`.
//!
//! ```text
//!     dx = −½ β(t) x dt + √β(t) dW,   β(t) = β_min + t·(β_max − β_min)/T
//!     α_t = exp(−½ ∫₀ᵗ β),  σ_t² = 1 − α_t²
//!     p_t(x_t | x_0) = N(α_t x_0, σ_t² I)
//!     ∇ log p_t(x_t|x_0) = −(x_t − α_t x_0)/σ_t²
//! ```
//!
//! `t` is a `[B]` tensor; the last state axis broadcasts against it.

use inferno::candle::{Result, Tensor};

#[derive(Clone, Copy, Debug)]
pub struct VpNoiseSchedule {
    pub beta_min: f64,
    pub beta_max: f64,
    pub t: f64,
}

impl Default for VpNoiseSchedule {
    fn default() -> Self {
        Self {
            beta_min: 0.1,
            beta_max: 20.0,
            t: 1.0,
        }
    }
}

fn clamp_min(t: &Tensor, v: f64) -> Result<Tensor> {
    t.maximum(&t.affine(0.0, v)?)
}

impl VpNoiseSchedule {
    pub fn beta(&self, t: &Tensor) -> Result<Tensor> {
        t.affine((self.beta_max - self.beta_min) / self.t, self.beta_min)
    }

    /// `α_t = exp(−½(β_min t + ½ t²(β_max−β_min)/T))`.
    pub fn alpha(&self, t: &Tensor) -> Result<Tensor> {
        let lin = t.affine(self.beta_min, 0.0)?;
        let quad = t
            .sqr()?
            .affine(0.5 * (self.beta_max - self.beta_min) / self.t, 0.0)?;
        (lin + quad)?.affine(-0.5, 0.0)?.exp()
    }

    /// `σ_t = √(1 − α_t²)`.
    pub fn sigma(&self, t: &Tensor) -> Result<Tensor> {
        let one_minus = self.alpha(t)?.sqr()?.affine(-1.0, 1.0)?; // 1 − α²
        clamp_min(&one_minus, 1e-12)?.sqrt()
    }

    /// `(x_t, noise)` with `x_t = α_t x_0 + σ_t ε`. `x0: [B, D]`, `t: [B]`.
    pub fn sample_x_t(
        &self,
        x0: &Tensor,
        t: &Tensor,
        noise: Option<Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        let noise = match noise {
            Some(n) => n,
            None => x0.randn_like(0.0, 1.0)?,
        };
        let a = self.alpha(t)?.unsqueeze(1)?; // [B, 1]
        let s = self.sigma(t)?.unsqueeze(1)?;
        let x_t = (x0.broadcast_mul(&a)? + noise.broadcast_mul(&s)?)?;
        Ok((x_t, noise))
    }

    /// `∇_{x_t} log p_t(x_t | x_0)` — the DSM regression target.
    pub fn conditional_score(&self, x_t: &Tensor, x0: &Tensor, t: &Tensor) -> Result<Tensor> {
        let a = self.alpha(t)?.unsqueeze(1)?;
        let s2 = self.sigma(t)?.unsqueeze(1)?.sqr()?.affine(1.0, 1e-12)?;
        x_t.broadcast_sub(&x0.broadcast_mul(&a)?)?
            .broadcast_div(&s2)?
            .affine(-1.0, 0.0)
    }
}
