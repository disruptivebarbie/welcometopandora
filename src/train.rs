use crate::{
    data,
    model::{self, AlignmentModel},
    optim::{GroupOptimizer, SgldConfig},
    reward::{GaussianReference, MaxMarginRewardHead},
};
use anyhow::{ensure, Context, Result};
use inferno::candle::{DType, Device, DeviceLocation, Tensor};
use inferno::nn::{VarBuilder, VarMap};
use rand::{seq::SliceRandom, Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

pub enum TrainingData<'a> {
    Smoke,
    Latents {
        train: &'a [PathBuf],
        heldout: &'a [PathBuf],
    },
    Windows {
        train: &'a [PathBuf],
        heldout: &'a [PathBuf],
        weights: &'a Path,
        config: Option<&'a Path>,
    },
}

pub struct TrainingOptions<'a> {
    pub data: TrainingData<'a>,
    pub weights: Option<&'a Path>,
    pub out: &'a Path,
    pub epochs: usize,
    pub seed: u64,
    pub inducing: Option<usize>,
}

const ROLLOUT_STEPS: usize = 12;
const BRIDGE_SIGMA: f64 = 0.15;

fn scores(x: &Tensor, y: &Tensor) -> Result<Value> {
    fn normalize(x: &Tensor) -> Result<Tensor> {
        Ok(x.broadcast_div(
            &x.sqr()?
                .sum_keepdim(1)?
                .sqrt()?
                .clamp(1e-12, f64::INFINITY)?,
        )?)
    }
    let n = y.dim(0)?;
    let candidates = normalize(y)?.t()?.contiguous()?;
    let mut hits = 0;
    for offset in (0..n).step_by(32) {
        let block = x.narrow(0, offset, 32.min(n - offset))?;
        let closest = normalize(&block)?
            .matmul(&candidates)?
            .argmax(1)?
            .to_vec1::<u32>()?;
        hits += closest
            .iter()
            .enumerate()
            .filter(|(i, j)| offset + i == **j as usize)
            .count();
    }
    let mse = x.sub(y)?.sqr()?.mean_all()?.to_scalar::<f32>()?;
    ensure!(mse.is_finite(), "non-finite evaluation MSE");
    Ok(json!({"mse": mse, "recall_at_1": hits as f64 / n as f64}))
}

fn evaluate(model: &AlignmentModel, a: &Tensor, b: &Tensor) -> Result<Value> {
    let n = a.dim(0)?;
    let whitening = model.gp.whitening()?.detach();
    let mut aligned = Vec::new();
    for offset in (0..n).step_by(32) {
        let mut x = a.narrow(0, offset, 32.min(n - offset))?;
        for i in 0..ROLLOUT_STEPS {
            let t = Tensor::full(i as f32 / ROLLOUT_STEPS as f32, x.dim(0)?, x.device())?;
            let drift = model.drift(&x, &t, &whitening)?.detach();
            x = x.add(&drift.affine(1.0 / ROLLOUT_STEPS as f64, 0.0)?)?;
        }
        aligned.push(x);
    }
    let aligned = Tensor::cat(&aligned, 0)?;
    data::finite(&aligned)?;
    Ok(json!({"pairs": n, "identity": scores(a, b)?, "aligned": scores(&aligned, b)?}))
}

fn optimizer(vars: &VarMap, prefix: &'static str, lr: f64) -> GroupOptimizer {
    let mut params: Vec<_> = vars
        .data()
        .lock()
        .unwrap()
        .iter()
        .filter(|(name, _)| name.starts_with(prefix))
        .map(|(name, var)| (name.clone(), var.clone()))
        .collect();
    params.sort_by(|a, b| a.0.cmp(&b.0));
    GroupOptimizer::new(0.01, lr, 1.0, params)
}

pub fn run(args: TrainingOptions<'_>, device: &Device) -> Result<Value> {
    let smoke = matches!(args.data, TrainingData::Smoke);
    ensure!(
        args.epochs > 0 && args.inducing != Some(0),
        "epochs and inducing count must be positive"
    );
    ensure!(
        !smoke || args.weights.is_none(),
        "smoke starts without pretrained weights"
    );
    let mut rng = ChaCha8Rng::seed_from_u64(args.seed);
    let mut vars = VarMap::new();
    let ((a, b), (eval_a, eval_b)) = match args.data {
        TrainingData::Smoke => data::synthetic(device, &mut rng)?,
        TrainingData::Latents { train, heldout } => {
            (data::pairs(train, device)?, data::pairs(heldout, device)?)
        }
        TrainingData::Windows {
            train,
            heldout,
            weights,
            config,
        } => {
            let config = model::read_vae_config(config)?;
            let seq_len = config.encoder.seq_len;
            let vae = model::load_vae(weights, config, device)?;
            let encode = |path: &Path| {
                model::encode_windows(&vae, path, seq_len, device)
                    .with_context(|| format!("encoding {}", path.display()))
            };
            (
                data::load_pairs(train, encode)?,
                data::load_pairs(heldout, encode)?,
            )
        }
    };
    let (n, dim) = a.dims2()?;
    ensure!(
        n <= u32::MAX as usize && eval_a.dim(0)? <= u32::MAX as usize,
        "too many rows"
    );
    ensure!(
        eval_a.dim(1)? == dim,
        "train and held-out latent widths differ"
    );
    let stored = args
        .weights
        .map(|path| data::checkpoint(path, device))
        .transpose()?;
    let (latents, inducing, rank, hidden) = match &stored {
        Some(tensors) => {
            let (latents, inducing, width) = tensors
                .get("gp.variational_strategy.z_base_variational_strategy.inducing_points")
                .context("checkpoint is missing raw-z inducing points")?
                .dims3()?;
            ensure!(
                width == dim && latents > 0,
                "invalid checkpoint latent dimensions"
            );
            let (hidden, inputs) = tensors
                .get("schedule.u_net.0.weight")
                .context("checkpoint is missing the anisotropic schedule input layer")?
                .dims2()?;
            let (factor_width, factor_inputs) = tensors
                .get("schedule.u_net.2.weight")
                .context("checkpoint is missing the anisotropic schedule output layer")?
                .dims2()?;
            ensure!(
                inputs == 1
                    && hidden > 0
                    && hidden == factor_inputs
                    && factor_width > 0
                    && factor_width % dim == 0,
                "invalid checkpoint schedule dimensions"
            );
            (latents, inducing, factor_width / dim, hidden)
        }
        None => (
            8,
            args.inducing.unwrap_or(if smoke { 16 } else { 256 }),
            3,
            64,
        ),
    };
    ensure!(
        inducing > 0 && args.inducing.is_none_or(|requested| inducing == requested),
        "checkpoint inducing count differs from --inducing"
    );
    let model = AlignmentModel::new(
        VarBuilder::from_varmap(&vars, DType::F32, device),
        dim,
        latents,
        inducing,
        rank,
        hidden,
    )?;
    if let Some(tensors) = stored {
        let names: Vec<_> = vars.data().lock().unwrap().keys().cloned().collect();
        for name in names {
            let value = tensors
                .get(&name)
                .with_context(|| format!("missing checkpoint tensor {name}"))?;
            data::finite(value)?;
            let shape = vars.data().lock().unwrap()[&name].shape().clone();
            let value =
                if name.ends_with("raw_outputscale") || name.ends_with("raw_latent_amplitude") {
                    value.reshape(shape)?
                } else {
                    value.clone()
                };
            vars.set_one(&name, value.to_dtype(DType::F32)?.to_device(device)?)?;
        }
    }
    let reference = GaussianReference::fit(&mut vars, &b)?;
    let reward = MaxMarginRewardHead::new(
        VarBuilder::from_varmap(&vars, DType::F32, device).pp("reward"),
        reference,
        0.1,
    )?;
    let before = evaluate(&model, &eval_a, &eval_b)?;
    if let Some(parent) = args.out.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(args.out).context("output directory must be new")?;
    let mut log = BufWriter::new(File::create(args.out.join("metrics.jsonl"))?);
    let mut gp_opt = optimizer(&vars, "gp.", 0.003);
    let mut reward_opt = optimizer(&vars, "reward.", 0.01);
    let mut sgld = SgldConfig::legacy(5e-5, n as f64);
    let mut snr_ema = None;
    let mut aux_gain = None;
    let mut step = 0;
    let mut rows: Vec<_> = (0..n as u32).collect();
    for _ in 0..args.epochs {
        rows.shuffle(&mut rng);
        for indices in rows.chunks(16) {
            let count = indices.len();
            let indices = Tensor::new(indices, device)?;
            let sender = a.index_select(&indices, 0)?;
            let receiver = b.index_select(&indices, 0)?;
            let t = Tensor::from_vec(
                (0..count).map(|_| rng.gen_range(0.05f32..0.90)).collect(),
                (count, 1),
                device,
            )?;
            let remaining = t.affine(-1.0, 1.0)?;
            let noise = data::normal(sender.dims(), device, &mut rng)?;
            let x = sender
                .add(&receiver.sub(&sender)?.broadcast_mul(&t)?)?
                .add(
                    &noise.broadcast_mul(&t.mul(&remaining)?.sqrt()?.affine(BRIDGE_SIGMA, 0.0)?)?,
                )?;
            let prediction = model.drift(&x, &t, &model.gp.whitening()?)?;
            let target = receiver.sub(&x)?.broadcast_div(&remaining)?;
            let covered = x.add(&prediction.broadcast_mul(&remaining)?)?;
            let error = prediction.sub(&target)?.abs()?;
            let quadratic = error.clamp(0.0, 1.0)?;
            let fit = quadratic
                .sqr()?
                .affine(0.5, 0.0)?
                .add(&error.sub(&quadratic)?)?
                .mean_all()?;
            let hinge = reward.hinge(
                &reward.features(&receiver)?.mean(0)?,
                &reward.features(&covered.detach())?.mean(0)?,
            )?;
            let policy = reward.reward(&covered, true)?.mean_all()?.neg()?;
            let irl = policy.add(&hinge)?;
            let control_mag = f64::from(fit.to_scalar::<f32>()?).abs();
            let aux_mag = f64::from(irl.to_scalar::<f32>()?).abs();
            let control = fit.affine(50.0 / control_mag.max(50.0), 0.0)?;
            let aux = irl.affine(50.0 / aux_mag.max(50.0), 0.0)?;
            // BridgeObjective's AUX budget is half of CONTROL, smoothed across steps.
            let gain = if control_mag > 0.0 && aux_mag > 0.0 {
                let raw = (0.5 * control_mag.min(50.0) / aux_mag.min(50.0)).clamp(0.1, 1.0);
                let smooth = aux_gain.map_or(raw, |previous| 0.97 * previous + 0.03 * raw);
                aux_gain = Some(smooth);
                smooth
            } else {
                1.0
            };
            let loss = control.add(&aux.affine(0.25 * gain, 0.0)?)?;
            data::finite(&loss)?;
            let grads = loss.backward()?;
            gp_opt.absorb(&grads, 1.0)?;
            reward_opt.absorb(&grads, 1.0)?;
            let gp_norm = gp_opt.clip_global()?;
            let reward_norm = reward_opt.clip_global()?;
            ensure!(
                gp_norm.is_finite() && reward_norm.is_finite(),
                "non-finite gradient norm"
            );
            gp_opt.step()?;
            reward_opt.step()?;
            let scale = if gp_norm > 1.0 {
                1.0 / (gp_norm + 1e-6)
            } else {
                1.0
            };
            let mut stats = gp_opt.sgld_inject(&sgld, &grads, scale, &mut rng)?;
            stats.insert("sgld/base_temp".into(), sgld.base_temp);
            let snr = stats["sgld/noise_norm_raw"] / stats["sgld/signal_norm"];
            if snr.is_finite() && snr > 0.0 {
                let ema = snr_ema.map_or(snr, |prev| 0.9 * prev + 0.1 * snr);
                snr_ema = Some(ema);
                let factor = (0.1 / ema.max(1e-12)).powf(0.1).clamp(0.8, 1.25);
                sgld.base_temp = (sgld.base_temp * factor).clamp(1e-12, 1.0);
                stats.extend([
                    ("sgld/snr".into(), snr),
                    ("sgld/snr_ema".into(), ema),
                    ("sgld/snr_target".into(), 0.1),
                    ("sgld/base_temp_next".into(), sgld.base_temp),
                ]);
            }
            step += 1;
            let mut record = json!(stats);
            record["step"] = json!(step);
            record["loss"] = json!(loss.to_scalar::<f32>()?);
            record["drift_huber"] = json!(fit.to_scalar::<f32>()?);
            record["irl_hinge"] = json!(hinge.to_scalar::<f32>()?);
            writeln!(log, "{record}")?;
            log.flush()?;
        }
    }
    let device_name = match device.location() {
        DeviceLocation::Cpu => "cpu".into(),
        DeviceLocation::Cuda { gpu_id } => format!("cuda:{gpu_id}"),
        DeviceLocation::Metal { gpu_id } => format!("metal:{gpu_id}"),
    };
    let summary = json!({"seed": args.seed, "steps": step, "device": device_name,
        "synthetic": smoke, "warm_start": args.weights.is_some(),
        "latent_dim": dim, "inducing": inducing,
        "before": before, "after": evaluate(&model, &eval_a, &eval_b)?});
    vars.save(args.out.join("bridge.safetensors"))?;
    let mut file = File::create(args.out.join("summary.json"))?;
    writeln!(file, "{}", serde_json::to_string_pretty(&summary)?)?;
    Ok(summary)
}
