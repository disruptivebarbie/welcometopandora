use crate::PandoraVae;
use crate::{anisotropic::AnisotropicVPSchedule, data, gp::RawLatentGp};
use anyhow::{ensure, Context, Result};
use inferno::candle::{Device, Tensor};
use inferno::model::{vae::T_HISTORY, DecoderMode, DirichletMode};
use inferno::nn::VarBuilder;
use inferno::pandora::config::RootConfig;
use std::path::Path;

pub struct AlignmentModel {
    pub gp: RawLatentGp,
    pub schedule: AnisotropicVPSchedule,
}

impl AlignmentModel {
    pub fn new(
        vb: VarBuilder,
        dim: usize,
        latents: usize,
        inducing: usize,
        rank: usize,
        hidden: usize,
    ) -> Result<Self> {
        Ok(Self {
            gp: RawLatentGp::new(vb.pp("gp"), dim, latents, inducing)?,
            schedule: AnisotropicVPSchedule::new(vb.pp("schedule"), dim, rank, hidden)?,
        })
    }

    pub fn drift(&self, x: &Tensor, time: &Tensor, whitening: &Tensor) -> Result<Tensor> {
        let gp_time = time.affine(-1.0, 1.0)?.flatten_all()?;
        Ok(self
            .gp
            .mean(x, &self.schedule.diag(&gp_time)?.detach(), whitening)?)
    }
}

pub fn read_vae_config(path: Option<&Path>) -> Result<RootConfig> {
    match path {
        Some(path) => serde_yaml::from_reader(std::fs::File::open(path)?)
            .with_context(|| format!("invalid VAE config {}", path.display())),
        None => Ok(RootConfig::default()),
    }
}

pub fn load_vae(weights: &Path, config: RootConfig, device: &Device) -> Result<PandoraVae> {
    let mut vae = PandoraVae::load(
        weights,
        config,
        DirichletMode::Deterministic,
        DecoderMode::Deterministic,
        device.clone(),
    )?;
    vae.set_training(false);
    Ok(vae)
}

pub fn encode_windows(
    vae: &PandoraVae,
    input: &Path,
    seq_len: usize,
    device: &Device,
) -> Result<Tensor> {
    let x = data::tensor(input, "x", device)?;
    let width = vae.config.input_dim;
    let (n, t, features) = x.dims3()?;
    ensure!(
        n > 0 && t > 0 && t == seq_len && features == width,
        "expected x shaped [N,{seq_len},{width}], got {:?}",
        x.dims()
    );
    data::finite(&x)?;
    let mut chunks = Vec::new();
    for start in (0..n).step_by(32) {
        let block = x.narrow(0, start, (n - start).min(32))?;
        let pooled = pool_window(&block, t)?;
        let state = vae.deterministic_pass(&pooled, 0.0, None, None)?;
        chunks.push(state.z.context("VAE did not return a latent")?.detach());
    }
    let z = Tensor::cat(&chunks, 0)?;
    data::finite(&z)?;
    Ok(z)
}

// RustySecrets stochastics/time_norm.rs uses rounded contiguous bin edges
// so the observations before the last Itô step contribute to the VAE state.
fn pool_window(x: &Tensor, steps: usize) -> Result<Tensor> {
    if steps <= T_HISTORY {
        return Ok(x.clone());
    }
    let edges: Vec<_> = (0..=T_HISTORY)
        .map(|i| (i as f64 * steps as f64 / T_HISTORY as f64).round() as usize)
        .collect();
    let pooled = edges
        .windows(2)
        .map(|edge| x.narrow(1, edge[0], edge[1] - edge[0])?.mean(1))
        .collect::<inferno::candle::Result<Vec<_>>>()?;
    Ok(Tensor::stack(&pooled, 1)?)
}

pub fn encode(
    input: &Path,
    output: &Path,
    weights: &Path,
    config: RootConfig,
    device: &Device,
) -> Result<()> {
    let seq_len = config.encoder.seq_len;
    let vae = load_vae(weights, config, device)?;
    let z = encode_windows(&vae, input, seq_len, device)?;
    inferno::candle::safetensors::save(&std::collections::HashMap::from([("z", z)]), output)?;
    Ok(())
}
