# Hackathon Inferno

Pandora's paired-latent Schrödinger bridge runs in Rust. The repo includes the
Inferno spectral VAE and the RustySecrets training components used by the bridge.
The trainer accepts aligned sender and receiver latents or runs the Inferno
VAE on aligned feature windows before fitting the bridge. Rust callers can use
`hackathon_inferno::train::run` with the same three input modes.

## Run the demo

With Rust 1.95 or newer and a C linker installed:

```sh
cargo run --locked -- train --smoke --out out/demo
```

The seeded fixture trains on 80 synthetic pairs and evaluates on 32 held-out
pairs. The 12-epoch run writes 60 steps to `metrics.jsonl`, a warm-start
checkpoint to `bridge.safetensors`, and `summary.json` with paired MSE and
cosine recall@1 for the identity baseline and deterministic GP rollouts.

## Real data and weights

```sh
cargo run --locked -- train \
  --train data/train-sender.pt data/train-receiver.pt \
  --heldout data/test-sender.pt data/test-receiver.pt \
  --weights out/demo/bridge.safetensors --out out/posttrain
```

Each shard holds a tensor named `z` shaped `[N,D]` or `[N,T,D]`. Training
uses the last time bin and assumes matching row order within each split.
Safetensors and zip-format PyTorch tensor dictionaries are supported. Omit
`--weights` to start from scratch. Warm starts restore the GP drift and frozen
schedule and initialize a fresh reward, Gaussian reference, and optimizer.
The PyTorch loader maps the raw-z tensors from the Python demo checkpoint or
from a matching production state dictionary with its schedule. An
`s3://bucket/key` URI uses the locally configured AWS CLI to download the
checkpoint. Build with `--features cuda` before the command separator and use
`--device cuda:N` to select a GPU. The differentiable GP factorizations run on
the CPU and move their results back to the selected device.

To run the VAE and bridge trainer together, supply the four feature-window
shards. Each shard contains `x` shaped `[N,T,features]`, with rows aligned
within each split. The encoder mean-pools contiguous bins into at most 12
Itô steps and uses the deterministic VAE pass to extract the final latent.
Add `--vae-config` for a custom Inferno VAE YAML.

```sh
cargo run --locked -- train \
  --train data/train-sender-windows.safetensors data/train-receiver-windows.safetensors \
  --heldout data/test-sender-windows.safetensors data/test-receiver-windows.safetensors \
  --vae-weights weights/vae.safetensors --out out/from-windows
```

To export one window shard as latents for reuse:

```sh
cargo run --locked -- encode --input data/window.safetensors \
  --weights weights/vae.safetensors --out data/latents.safetensors
```

The encoder reads `x` shaped `[N,T,features]` and writes `z` through
Inferno's spectral VAE. Use `--config` for checkpoints requiring a custom
Inferno VAE YAML. This repo ships source and uses caller-provided VAE weights.

## Pandora terminal

```sh
just show-off-preview
just show-off-build
just show-off
```

The local terminal starts a loopback daemon and opens this repo in Ratatui.
Press Enter, then Ctrl-G to take control. Run
`cargo run --locked -- train --smoke --out out/terminal-demo` in the workspace
shell. Ctrl-Q detaches and stops the demo daemon. Python 3.9+ runs the existing
show-off launcher. Its banner retains the original Pandora demo copy.

## Port scope

The alignment path uses the raw-z Gibbs GP posterior mean, the frozen
anisotropic VP diagonal, max-margin IRL, role-weighted Huber fitting, clipped
AdamW and adaptive Langevin injection. The checkpoint carries the tensors for
this drift path, including the receiver reference and reward head. The Rust
trainer uses f32 Candle tensors and its own sampling, so numerical results
can differ from PyTorch. The VAE is the Inferno spectral implementation.
The production packed 134-feature GP, text condenser, and auxiliary model
heads from Python's `DeepKernels` still need to be ported.

Inferno source comes from the mounted `inferno-for-crates-io` checkout
(`63f4c52f4e0137c6aedc4418fb23652bcf1e7e35`). RustySecrets and the local
terminal come from `notebook-workspace`
(`6ecab26d15fa3329e2d2db4b459ab86a0fcf4460`).

## Hosted inference with real weights

Open Pandora and select **Get an inference token** in the hackathon banner.
Save the token when it appears. Pandora issues one token per IP for the
event, with seven inference requests per token. The token works from any
network until the allocation is used or the demo closes. The demo is free.

Set `HACKATHON_INFERENCE_TOKEN` in your shell environment, then use the
published HTTPS inference endpoint and curl 7.76 or newer:

```sh
cargo run --locked -- infer --input features.json \
  --endpoint https://YOUR_PUBLIC_ENDPOINT/api/hackathon/infer
```

`features.json` contains `{"x":[...],"manifest_hash":"..."}`, with one
feature vector in the hosted model's input order. Use the deployment's
feature manifest for the vector and layout hash. The endpoint returns
predictive mean, variance, per-latent statistics and worker latency as JSON.
Local `train --weights` still warm-starts from a caller-supplied checkpoint.

### Run the inference proxy in Docker

Set `HACKATHON_API_ORIGIN` to your deployment's HTTPS DeepKernels API origin
at runtime. Publish this proxy over HTTPS for remote clients.

```sh
docker build -t hackathon-inferno .
docker run --rm -p 127.0.0.1:8080:8080 \
  --env HACKATHON_API_ORIGIN hackathon-inferno
```

For a local check, send the token as a bearer header over loopback:

```sh
printf 'header = "Authorization: Bearer %s"\n' "$HACKATHON_INFERENCE_TOKEN" |
  curl --disable --config - --fail-with-body \
    --header 'Content-Type: application/json' --data-binary @features.json \
    http://127.0.0.1:8080/api/hackathon/infer
```

Browser clients on any origin can send the same bearer header and JSON to
the published proxy URL. DeepKernels API validates the token and charges
one request per dispatch attempt. Responses include `401 invalid_token`,
`429 token_exhausted` and `410 demo_closed`. `GET /healthz` checks the
proxy process.
