# Hackathon Inferno

Pandora’s hackathon submission pairs an Inferno spectral VAE with a
Schrödinger bridge trainer in Rust. The bridge learns to map aligned sender
latents to receiver latents. See the [Nomad NeurIPS paper, *Amortised
Schrödinger Bridges via Joint Hierarchical Dirichlet Inference*](THEORY.md).

## Run locally on CPU

From the repository root, use Rust 1.95 or newer and a C linker. Both commands
generate their own fixtures and run without environment variables, API keys,
downloaded datasets, or preexisting weights files.

### 1. Train and evaluate the bridge

```sh
cargo run --locked -- train --smoke --out out/demo
```

The seeded demo trains on 80 synthetic pairs and evaluates on 32 held-out
pairs. After 12 epochs, inspect `out/demo/summary.json` for paired MSE and
cosine recall@1 for both the identity baseline and deterministic GP rollouts.
The run also writes 60 training steps to `out/demo/metrics.jsonl` and saves
the trained bridge to `out/demo/bridge.safetensors`.

### 2. Encode feature windows and train from their latents

```sh
cargo test --locked --test window_training
```

The integration test generates synthetic feature windows and initializes a
VAE and a bridge checkpoint in a temporary directory. It then runs the CLI
through VAE encoding, bridge warm-start training, and evaluation, and checks
that the CLI saves a new bridge checkpoint.

### Use your own data

For aligned latent shards, run bridge training from scratch with your own
sender and receiver files. Each Safetensors or zip-format PyTorch tensor
dictionary holds a tensor named `z` shaped `[N,D]` or `[N,T,D]`. Training
uses the last time bin of a 3D tensor. Match the row order within each split.

```sh
cargo run --locked -- train \
  --train data/train-sender.safetensors data/train-receiver.safetensors \
  --heldout data/test-sender.safetensors data/test-receiver.safetensors \
  --out out/from-latents
```

The window-training test exercises the same encoder used by the standalone
`encode` command. To export latents from your own `x` windows shaped
`[N,T,features]`, `encode` requires a compatible VAE checkpoint via
`--weights` and accepts its YAML via `--config`. To encode four aligned
window shards inside `train`, use `--vae-weights` and, if needed,
`--vae-config`. For inference with Pandora’s trained model, use the cloud
service below.

## Pandora terminal

```sh
just show-off-preview
just show-off-build
just show-off
```

`just show-off-build` builds the CPU-only daemon and Ratatui client into
`.show-off-target`. Run it again after changing the terminal source. The launcher
starts a loopback daemon and opens this repo in Ratatui.
Press Enter to open the workspace. The demo claims terminal control automatically.
If control is lost, press Ctrl-G to reclaim it. Run
`cargo run --locked -- train --smoke --out out/terminal-demo` in the workspace
shell. Ctrl-Q detaches and stops the demo daemon. Python 3.9+ runs the existing
show-off launcher. This client renders the workspace shell and sends keyboard
input to it. The notebook editor and composer are outside this demo's scope.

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

## Pandora Cloud inference · Live on Saturday

Go to [pndra.io](https://pndra.io/) and select **Get an inference token** in
the hackathon banner to get your API key. Save it when it appears. The free
demo issues one key per IP, with seven requests per key. Pandora hosts the
trained weights, so you only need the key, the published HTTPS inference URL,
and a JSON input built from the deployment’s feature manifest.

1. Save `features.json` as an object with an `x` array containing one
   feature vector in manifest order and a `manifest_hash` string containing
   the manifest’s layout hash.
2. Set `HACKATHON_INFERENCE_TOKEN` in your shell to the key from Pandora.
3. With curl 7.76 or newer installed, replace the example URL with the
   published URL and run:

   ```sh
   cargo run --locked -- infer --input features.json \
     --endpoint https://YOUR_PUBLIC_ENDPOINT/api/hackathon/infer
   ```

The worker returns predictive mean, variance, per-latent statistics, and
worker latency as JSON.

### Deploy the inference proxy

The proxy forwards requests to the hosted DeepKernels API. Set
`HACKATHON_API_ORIGIN` to your deployment’s HTTPS DeepKernels API origin
before starting the container.

```sh
docker build -t hackathon-inferno .
docker run --rm -p 127.0.0.1:8080:8080 \
  --env HACKATHON_API_ORIGIN hackathon-inferno
```

In another shell, check the proxy and send an authenticated request:

```sh
curl --fail http://127.0.0.1:8080/healthz
printf 'header = "Authorization: Bearer %s"\n' "$HACKATHON_INFERENCE_TOKEN" |
  curl --disable --config - --fail-with-body \
    --header 'Content-Type: application/json' --data-binary @features.json \
    http://127.0.0.1:8080/api/hackathon/infer
```

Publish the proxy over HTTPS for remote clients. Browser clients can send
the same bearer header and JSON to the published URL. DeepKernels charges
one request per dispatch attempt and can return `401 invalid_token`,
`429 token_exhausted`, or `410 demo_closed`.
