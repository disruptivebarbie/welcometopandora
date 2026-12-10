use anyhow::{ensure, Context, Result};
use inferno::candle::{DType, Device, Tensor};
use rand::Rng;
use rand_distr::StandardNormal;
use std::path::Path;

pub fn normal(
    shape: &[usize],
    device: &Device,
    rng: &mut impl Rng,
) -> inferno::candle::Result<Tensor> {
    let values: Vec<f32> = (0..shape.iter().product())
        .map(|_| rng.sample(StandardNormal))
        .collect();
    Tensor::from_vec(values, shape, device)
}

pub fn tensor(path: &Path, key: &str, device: &Device) -> Result<Tensor> {
    let tensors = if matches!(
        path.extension().and_then(|e| e.to_str()),
        Some("pt" | "pth")
    ) {
        inferno::candle::pickle::read_all(path)?
            .into_iter()
            .collect()
    } else {
        inferno::candle::safetensors::load(path, device)?
    };
    tensors
        .get(key)
        .with_context(|| format!("{} is missing {key}", path.display()))?
        .to_dtype(DType::F32)?
        .to_device(device)
        .map_err(Into::into)
}

pub fn pairs(paths: &[std::path::PathBuf], device: &Device) -> Result<(Tensor, Tensor)> {
    load_pairs(paths, |path| tensor(path, "z", device))
}

pub fn load_pairs(
    paths: &[std::path::PathBuf],
    mut load: impl FnMut(&Path) -> Result<Tensor>,
) -> Result<(Tensor, Tensor)> {
    fn latent(x: Tensor, path: &Path) -> Result<Tensor> {
        let x = match x.dims() {
            [_, _] => x,
            [_, t, _] if *t > 0 => x.narrow(1, t - 1, 1)?.squeeze(1)?,
            _ => anyhow::bail!("{} must hold z shaped [N,D] or [N,T,D]", path.display()),
        };
        ensure!(
            x.dim(0)? >= 2 && x.dim(1)? > 0,
            "each split needs at least two rows and one task"
        );
        finite(&x)?;
        Ok(x.contiguous()?)
    }
    let [sender, receiver] = paths else {
        anyhow::bail!("expected one sender shard and one receiver shard");
    };
    let a = latent(load(sender)?, sender)?;
    let b = latent(load(receiver)?, receiver)?;
    ensure!(
        a.dims() == b.dims(),
        "sender and receiver shapes must match"
    );
    Ok((a, b))
}

pub fn finite(x: &Tensor) -> Result<()> {
    let valid = x.abs()?.le(f32::MAX as f64)?.min_all()?.to_scalar::<u8>()?;
    ensure!(valid == 1, "non-finite tensor");
    Ok(())
}

pub fn synthetic(
    device: &Device,
    rng: &mut impl Rng,
) -> Result<((Tensor, Tensor), (Tensor, Tensor))> {
    let a = normal(&[112, 16], device, rng)?.affine(0.4, 0.0)?;
    let shift = Tensor::from_vec(
        (0..16).map(|i| -1.5f32 + 3.0 * i as f32 / 15.0).collect(),
        (1, 16),
        device,
    )?;
    let b = a
        .broadcast_add(&shift)?
        .add(&normal(a.dims(), device, rng)?.affine(0.03, 0.0)?)?;
    Ok((
        (a.narrow(0, 0, 80)?, b.narrow(0, 0, 80)?),
        (a.narrow(0, 80, 32)?, b.narrow(0, 80, 32)?),
    ))
}

pub fn checkpoint(
    path: &Path,
    device: &Device,
) -> Result<std::collections::HashMap<String, Tensor>> {
    use inferno::candle::pickle::{read_all, read_all_with_key};
    if !matches!(
        path.extension().and_then(|e| e.to_str()),
        Some("pt" | "pth")
    ) {
        return Ok(inferno::candle::safetensors::load(path, device)?);
    }

    let (gp, schedule) = if let Ok(gp) = read_all_with_key(path, Some("gp")) {
        (
            gp,
            read_all_with_key(path, Some("schedule")).unwrap_or_default(),
        )
    } else if let Ok(model) = read_all_with_key(path, Some("model_state_dict")) {
        let gp = model
            .into_iter()
            .filter_map(|(name, t)| Some((name.strip_prefix("gp.")?.to_owned(), t)))
            .collect();
        let schedule = read_all_with_key(path, Some("wrapper_state_dict"))?
            .into_iter()
            .filter_map(|(name, t)| Some((name.strip_prefix("noise_schedule.")?.to_owned(), t)))
            .collect();
        (gp, schedule)
    } else {
        (read_all(path)?, Vec::new())
    };

    let mut mapped = std::collections::HashMap::new();
    for (name, t) in gp {
        if name.starts_with("schedule.") {
            mapped.insert(name, t);
            continue;
        }
        let name = name.strip_prefix("gp.").unwrap_or(&name);
        if let Some(suffix) = name.strip_prefix("variational_strategy.noise_schedule.") {
            mapped.insert(format!("schedule.{suffix}"), t);
        } else {
            let name = match name {
                "variational_strategy._external_w_base" | "variational_strategy.W_base" => "W_base",
                "variational_strategy.W_score" => "W_score",
                _ => name,
            };
            mapped.insert(format!("gp.{name}"), t);
        }
    }
    mapped.extend(
        schedule
            .into_iter()
            .map(|(name, t)| (format!("schedule.{name}"), t)),
    );
    Ok(mapped)
}
