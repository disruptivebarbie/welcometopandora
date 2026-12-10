use anyhow::{ensure, Result};
use hackathon_inferno::model::AlignmentModel;
use hackathon_inferno::PandoraVae;
use inferno::candle::{safetensors, DType, Device, Tensor};
use inferno::model::{DecoderMode, DirichletMode};
use inferno::nn::{VarBuilder, VarMap};
use inferno::pandora::config::RootConfig;
use serde_json::Value;
use std::{collections::HashMap, fs::File, process::Command};

#[test]
fn trains_from_inferno_vae_windows() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let path = directory.path();
    let device = Device::Cpu;
    let mut config = RootConfig::default();
    config.vae.spectral_emb_dim = 64;
    config.encoder.spectral_emb_dim = 64;
    config.dirichlet.spectral_emb_dim = 64;
    config.decoder.spectral_emb_dim = 64;
    config.kernel_network.spectral_emb_dim = 64;
    config.decoder.spectral_compressions = vec![config.decoder.bottleneck_dim];
    serde_yaml::to_writer(File::create(path.join("vae.yaml"))?, &config)?;
    let seq_len = config.encoder.seq_len;
    let input_dim = config.encoder.input_dim;
    let latent_dim = config.vae.latent_dim;
    let vars = VarMap::new();
    let _vae = PandoraVae::build(
        VarBuilder::from_varmap(&vars, DType::F32, &device),
        config,
        DirichletMode::Deterministic,
        DecoderMode::Deterministic,
        device.clone(),
    )?;
    vars.save(path.join("vae.safetensors"))?;

    let bridge_vars = VarMap::new();
    let _bridge = AlignmentModel::new(
        VarBuilder::from_varmap(&bridge_vars, DType::F32, &device),
        latent_dim,
        3,
        4,
        2,
        7,
    )?;
    bridge_vars.save(path.join("warm.safetensors"))?;

    for (i, shard) in ["sender", "receiver"].into_iter().enumerate() {
        let values = (0..2 * seq_len * input_dim)
            .map(|j| {
                let last_row = (j / input_dim) % seq_len == seq_len - 1;
                let phase = if last_row { 0 } else { i * 5 };
                ((j + phase) as f32 * 0.017).sin()
            })
            .collect();
        let x = Tensor::from_vec(values, (2, seq_len, input_dim), &device)?;
        safetensors::save(
            &HashMap::from([("x", x)]),
            path.join(format!("{shard}.safetensors")),
        )?;
    }

    let result = Command::new(env!("CARGO_BIN_EXE_hackathon-inferno"))
        .current_dir(path)
        .args([
            "train",
            "--train",
            "sender.safetensors",
            "receiver.safetensors",
            "--heldout",
            "sender.safetensors",
            "receiver.safetensors",
            "--vae-weights",
            "vae.safetensors",
            "--vae-config",
            "vae.yaml",
            "--epochs",
            "1",
            "--weights",
            "warm.safetensors",
            "--out",
            "run",
        ])
        .output()?;
    ensure!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let summary: Value = serde_json::from_slice(&result.stdout)?;
    assert_eq!(summary["steps"], 1);
    assert_eq!(summary["warm_start"], true);
    assert_eq!(summary["inducing"], 4);
    assert_eq!(summary["after"]["pairs"], 2);
    assert!(summary["before"]["identity"]["mse"].as_f64().unwrap() > 0.0);
    assert!(path.join("run/bridge.safetensors").is_file());
    Ok(())
}
