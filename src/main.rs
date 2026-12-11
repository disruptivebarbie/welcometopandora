use anyhow::{bail, ensure, Context, Result};
use clap::{Args, Parser, Subcommand};
use hackathon_inferno::{
    model,
    train::{self, TrainingData, TrainingOptions},
};
use inferno::candle::Device;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

#[derive(Parser)]
#[command(about = "Train and show the Pandora latent bridge")]
struct Cli {
    #[command(subcommand)]
    command: Action,
}

#[derive(Subcommand)]
enum Action {
    /// Predict with real weights on the hosted DeepKernels CPU worker.
    Infer {
        /// JSON file containing x and, if required, manifest_hash.
        #[arg(long)]
        input: PathBuf,
        /// Public HTTPS endpoint ending in /api/hackathon/infer.
        #[arg(long)]
        endpoint: String,
    },
    /// Post-train the latent GP on row-aligned sender and receiver shards.
    Train(TrainArgs),
    /// Encode input windows with the Inferno spectral VAE.
    Encode {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        weights: PathBuf,
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value = "cpu")]
        device: String,
    },
}

#[derive(Args)]
struct TrainArgs {
    #[arg(long, conflicts_with_all = ["train", "heldout", "weights", "vae_weights"])]
    smoke: bool,
    #[arg(long, num_args = 2, value_names = ["SENDER", "RECEIVER"], required_unless_present = "smoke")]
    train: Vec<PathBuf>,
    #[arg(long, num_args = 2, value_names = ["SENDER", "RECEIVER"], required_unless_present = "smoke")]
    heldout: Vec<PathBuf>,
    #[arg(long)]
    weights: Option<String>,
    /// Encode x windows from both splits with this Inferno VAE checkpoint.
    #[arg(long)]
    vae_weights: Option<PathBuf>,
    #[arg(long, requires = "vae_weights")]
    vae_config: Option<PathBuf>,
    #[arg(long, default_value = "cpu")]
    device: String,
    #[arg(long, default_value_t = 12)]
    epochs: usize,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long)]
    inducing: Option<usize>,
    #[arg(long)]
    out: PathBuf,
}

struct Weights {
    path: PathBuf,
    _temporary: Option<tempfile::TempDir>,
}

impl Weights {
    fn path(&self) -> &Path {
        &self.path
    }

    fn open(location: &str) -> Result<Self> {
        let Some(key) = location.strip_prefix("s3://") else {
            return Ok(Self {
                path: location.into(),
                _temporary: None,
            });
        };
        let (bucket, object) = key.split_once('/').context("use s3://bucket/key")?;
        ensure!(
            !bucket.is_empty() && !object.trim_matches('/').is_empty() && !key.contains(['?', '#']),
            "use s3://bucket/key"
        );
        let temporary = tempfile::tempdir()?;
        let filename = if object.ends_with(".pt") || object.ends_with(".pth") {
            "bridge.pt"
        } else {
            "bridge.safetensors"
        };
        let path = temporary.path().join(filename);
        let status = Command::new("aws")
            .args(["s3", "cp", location])
            .arg(&path)
            .status()
            .context("could not run the AWS CLI")?;
        ensure!(status.success(), "could not download checkpoint");
        Ok(Self {
            path,
            _temporary: Some(temporary),
        })
    }
}

fn device(name: &str) -> Result<Device> {
    match name {
        "cpu" => Ok(Device::Cpu),
        "cuda" => Ok(Device::new_cuda(0)?),
        _ if name.starts_with("cuda:") => Ok(Device::new_cuda(name[5..].parse()?)?),
        _ => bail!("use cpu, cuda, or cuda:N"),
    }
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Action::Infer { input, endpoint } => {
            let token = std::env::var("HACKATHON_INFERENCE_TOKEN")
                .context("set HACKATHON_INFERENCE_TOKEN to the token issued by Pandora")?;
            ensure!(
                token.len() == 43
                    && token.bytes().all(|byte| {
                        byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_'
                    }),
                "invalid HACKATHON_INFERENCE_TOKEN"
            );
            ensure!(endpoint.starts_with("https://"), "use an HTTPS inference endpoint");
            let mut input_arg = std::ffi::OsString::from("@");
            input_arg.push(if input.is_absolute() {
                input
            } else {
                Path::new(".").join(input)
            });
            let mut curl = Command::new("curl")
                .env_remove("HACKATHON_INFERENCE_TOKEN")
                .args([
                    "--disable", "--proto", "=https", "--silent", "--show-error",
                    "--fail-with-body", "--connect-timeout", "5", "--max-time", "55",
                    "--config", "-", "--header", "Content-Type: application/json",
                    "--data-binary",
                ])
                .arg(input_arg)
                .args(["--url", &endpoint])
                .stdin(Stdio::piped())
                .spawn()
                .context("could not run curl")?;
            let config_result = writeln!(
                curl.stdin.take().context("could not open curl stdin")?,
                "header = \"Authorization: Bearer {token}\""
            );
            let status = curl.wait().context("could not wait for curl")?;
            config_result.context("could not pass credentials to curl")?;
            ensure!(status.success(), "hosted inference request failed");
        }
        Action::Train(args) => {
            ensure!(
                args.epochs > 0 && args.inducing != Some(0),
                "epochs and inducing count must be positive"
            );
            let device = device(&args.device)?;
            let weights = args.weights.as_deref().map(Weights::open).transpose()?;
            let data = if args.smoke {
                TrainingData::Smoke
            } else if let Some(weights) = &args.vae_weights {
                TrainingData::Windows {
                    train: &args.train,
                    heldout: &args.heldout,
                    weights,
                    config: args.vae_config.as_deref(),
                }
            } else {
                TrainingData::Latents {
                    train: &args.train,
                    heldout: &args.heldout,
                }
            };
            let summary = train::run(
                TrainingOptions {
                    data,
                    weights: weights.as_ref().map(Weights::path),
                    out: &args.out,
                    epochs: args.epochs,
                    seed: args.seed,
                    inducing: args.inducing,
                },
                &device,
            )?;
            println!("{}", serde_json::to_string_pretty(&summary)?);
        }
        Action::Encode {
            input,
            weights,
            config,
            out,
            device: name,
        } => {
            let config = model::read_vae_config(config.as_deref())?;
            model::encode(&input, &out, &weights, config, &device(&name)?)?;
        }
    }
    Ok(())
}
