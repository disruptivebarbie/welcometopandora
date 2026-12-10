//! Adapted from RustySecrets train/optim.rs.
use std::collections::HashMap;

use inferno::candle::backprop::GradStore;
use inferno::candle::{DType, Result, Tensor, Var};

/// SGLD noise configuration — `flow/langevin.py::LangevinNoiseInjector`'s
/// constructor arguments. Production (`--tempered_sgld --sgld_base_temp 1e-2
/// --sgld_score_scale 0.135`) is [`SgldConfig::tempered`].
#[derive(Clone, Copy, Debug)]
pub struct SgldConfig {
    /// `base_temp` — the SGLD temperature before the module factor.
    pub base_temp: f64,
    /// Live module temperature / its construction-time snapshot
    /// (`temperature_factor()`); 1.0 when no Langevin module is bound.
    pub temp_factor: f64,
    /// 1.0 = TEMPERED/exploration; `n_data` = true-posterior scale.
    pub posterior_scale: f64,
    pub group_scale: f64,
    /// Cap on the preconditioner gain `G^{1/2}`. 0 disables.
    pub precond_clamp: f64,
    /// Hard relative per-step bound `‖noise‖ ≤ ratio·‖θ‖`. 0 disables.
    pub max_noise_ratio: f64,
    /// Skip params that received no gradient this window (Python's
    /// `p.grad is None → skip`).
    pub only_with_grad: bool,
}

impl SgldConfig {
    /// Production: tempered (posterior_scale 1.0), `base_temp` from
    /// `--sgld_base_temp`, both bounds live.
    pub fn tempered(base_temp: f64) -> Self {
        Self {
            base_temp,
            temp_factor: 1.0,
            posterior_scale: 1.0,
            group_scale: 1.0,
            precond_clamp: 10.0,
            max_noise_ratio: 0.05,
            only_with_grad: true,
        }
    }

    /// True-posterior scale (`posterior_scale = n_data`) — the legacy tiny
    /// noise the pre-`--tempered_sgld` runs used.
    pub fn legacy(base_temp: f64, n_data: f64) -> Self {
        Self {
            posterior_scale: n_data.max(1.0),
            ..Self::tempered(base_temp)
        }
    }
}

pub struct GroupOptimizer {
    weight_decay: f64,
    pub lr: f64,
    pub clip: f64,
    /// `(param_name, var)` — names drive routing, scrub forensics, telemetry.
    pub params: Vec<(String, Var)>,
    /// Accumulated grads (aligned to `params`); None = no grad this window.
    acc: Vec<Option<Tensor>>,
    m: Vec<Option<Tensor>>,
    v: Vec<Option<Tensor>>,
    t: usize,
    /// Which params received a grad at the LAST step boundary (SGLD mask —
    /// the Python `p.grad is None → skip`).
    pub last_had_grad: Vec<bool>,
}

impl GroupOptimizer {
    pub fn new(weight_decay: f64, lr: f64, clip: f64, params: Vec<(String, Var)>) -> Self {
        let n = params.len();
        Self {
            weight_decay,
            lr,
            clip,
            params,
            acc: vec![None; n],
            m: vec![None; n],
            v: vec![None; n],
            t: 0,
            last_had_grad: vec![false; n],
        }
    }

    /// Fold one backward's grads into the accumulation buffers, scaled by
    /// `1/grad_accum`.
    pub fn absorb(&mut self, grads: &GradStore, scale: f64) -> Result<()> {
        for (i, (_, p)) in self.params.iter().enumerate() {
            if let Some(g) = grads.get(p.as_tensor()) {
                let g = g.affine(scale, 0.0)?;
                self.acc[i] = Some(match self.acc[i].take() {
                    Some(a) => a.add(&g)?,
                    None => g,
                });
            }
        }
        Ok(())
    }

    /// Global-norm clip over the whole group (frozen/absent grads count 0).
    pub fn clip_global(&mut self) -> Result<f64> {
        let mut total_sq = 0f64;
        for g in self.acc.iter().flatten() {
            total_sq += g
                .sqr()?
                .sum_all()?
                .to_dtype(DType::F64)?
                .to_scalar::<f64>()?;
        }
        let norm = total_sq.sqrt();
        if norm > self.clip && norm.is_finite() {
            let s = self.clip / (norm + 1e-6);
            for g in self.acc.iter_mut().flatten() {
                *g = g.affine(s, 0.0)?;
            }
        }
        Ok(norm)
    }

    /// One optimizer step off the accumulated grads; clears the buffers.
    pub fn step(&mut self) -> Result<()> {
        self.t += 1;
        let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8f64);
        for (i, (_, p)) in self.params.iter().enumerate() {
            self.last_had_grad[i] = self.acc[i].is_some();
            let Some(g) = self.acc[i].take() else {
                continue;
            };
            let m = match self.m[i].take() {
                Some(m) => m.affine(b1, 0.0)?.add(&g.affine(1.0 - b1, 0.0)?)?,
                None => g.affine(1.0 - b1, 0.0)?,
            };
            let v = match self.v[i].take() {
                Some(v) => v.affine(b2, 0.0)?.add(&g.sqr()?.affine(1.0 - b2, 0.0)?)?,
                None => g.sqr()?.affine(1.0 - b2, 0.0)?,
            };
            let mh = m.affine(1.0 / (1.0 - b1.powi(self.t as i32)), 0.0)?;
            let vh = v.affine(1.0 / (1.0 - b2.powi(self.t as i32)), 0.0)?;
            let upd = mh.div(&vh.sqrt()?.affine(1.0, eps)?)?;
            let mut new = p.as_tensor().sub(&upd.affine(self.lr, 0.0)?)?;
            if self.weight_decay > 0.0 {
                new = new.sub(&p.as_tensor().affine(self.lr * self.weight_decay, 0.0)?)?;
            }
            p.set(&new)?;
            self.m[i] = Some(m);
            self.v[i] = Some(v);
        }
        Ok(())
    }

    /// Inject preconditioned noise after AdamW, and report the unclipped
    /// noise and drift norms used by the temperature controller.
    pub fn sgld_inject(
        &self,
        cfg: &SgldConfig,
        grads: &GradStore,
        grad_scale: f64,
        rng: &mut impl rand::Rng,
    ) -> Result<HashMap<String, f64>> {
        let mut out = HashMap::new();
        let t_eff = cfg.base_temp * cfg.temp_factor;
        // posterior_scale: 1.0 = TEMPERED (exploration), n_data = the
        // true-posterior scale. Python's `--tempered_sgld` selects 1.0 —
        // dividing by n_data there would inject √n_data ≈ 296× too little.
        let var = 2.0 * self.lr * t_eff * cfg.group_scale / cfg.posterior_scale.max(1e-12);
        out.insert("sgld/temp".into(), t_eff);
        out.insert("sgld/factor".into(), cfg.temp_factor);
        if var <= 0.0 {
            return Ok(out);
        }
        let base = var.sqrt();

        let (mut total_norm, mut n_touched, mut n_clamped) = (0.0f64, 0usize, 0usize);
        let mut raw_norm = 0.0;
        let mut signal_norm = 0.0;
        let mut clamp_excess = 0.0f64;
        for (i, (_, p)) in self.params.iter().enumerate() {
            if cfg.only_with_grad && !self.last_had_grad[i] {
                continue;
            }
            // G^{1/2} = √(1/(√v + 1e-7)) — the pSGLD noise preconditioner.
            let pre = match &self.v[i] {
                Some(v) => {
                    let g = v.sqrt()?.affine(1.0, 1e-7)?.recip()?.sqrt()?;
                    if cfg.precond_clamp > 0.0 {
                        g.clamp(0.0, cfg.precond_clamp)?
                    } else {
                        g
                    }
                }
                None => p.as_tensor().ones_like()?,
            };
            if let Some(g) = grads.get(p.as_tensor()) {
                signal_norm += norm(&g.mul(&pre.sqr()?)?)? * self.lr * grad_scale;
            }
            let xi = crate::data::normal(p.shape().dims(), p.device(), rng)?.to_dtype(p.dtype())?;
            let mut noise = xi.mul(&pre)?.affine(base, 0.0)?;

            let n_norm = norm(&noise)?;
            raw_norm += n_norm;
            if cfg.max_noise_ratio > 0.0 {
                let p_norm = p
                    .as_tensor()
                    .sqr()?
                    .sum_all()?
                    .sqrt()?
                    .to_dtype(DType::F64)?
                    .to_scalar::<f64>()?
                    .max(1e-8);
                let cap = cfg.max_noise_ratio * p_norm;
                if n_norm > cap {
                    noise = noise.affine(cap / n_norm.max(1e-12), 0.0)?;
                    n_clamped += 1;
                    clamp_excess = clamp_excess.max(n_norm / cap);
                }
            }
            total_norm += noise
                .sqr()?
                .sum_all()?
                .sqrt()?
                .to_dtype(DType::F64)?
                .to_scalar::<f64>()?;
            n_touched += 1;
            p.set(&p.as_tensor().add(&noise)?)?;
        }
        out.insert("sgld/noise_norm_raw".into(), raw_norm);
        out.insert("sgld/signal_norm".into(), signal_norm);
        out.insert("sgld/clamp_excess".into(), clamp_excess);
        out.insert("sgld/noise_norm".into(), total_norm);
        out.insert("sgld/n_params".into(), n_touched as f64);
        out.insert("sgld/n_clamped".into(), n_clamped as f64);
        Ok(out)
    }
}

fn norm(t: &Tensor) -> Result<f64> {
    t.sqr()?
        .sum_all()?
        .sqrt()?
        .to_dtype(DType::F64)?
        .to_scalar()
}
