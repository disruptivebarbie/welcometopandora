# Inferno

Inferno is an open-source machine learning library for Rust. Use it to work
with tensors on CPUs and NVIDIA GPUs, differentiate tensor computations, and
build neural networks, Gaussian processes (GPs), and variational autoencoders
(VAEs). Inferno is in alpha and its APIs may change.

## Install

With Rust 1.95 or newer, add Inferno to your Cargo project:

```sh
cargo add inferno-rs --rename inferno
```

The default build runs on CPU. Inferno’s model API uses Candle tensors and
layers through `inferno::prelude`.

## Run on NVIDIA GPUs

```sh
cargo add inferno-rs --rename inferno --features cuda
```

With the CUDA toolkit and a compatible NVIDIA driver installed, select GPU 0
with `Device::new_cuda(0)?` and create your model parameters and input tensors
on that device.

| Cargo feature | What it enables |
| --- | --- |
| `cuda` | CUDA support for Candle-based tensor workloads and Inferno’s tensor backend |
| `torch-kernels-cuda` | CUDA plus Inferno’s native C++ bridge for ATen-derived kernels, using cuBLAS and cuDNN |
| `torch-kernels` | The bridge API with stubs that report CUDA is unavailable |

The native bridge also requires a C++17 compiler and cuBLAS and cuDNN
development libraries. The [CUDA guide](src/cuda/README.md) describes the bridge
entry points. The small introductory GP example below is CPU-only.

## Train a model

This example takes one optimizer step toward fitting the line *y = 2x + 1*.

```rust
use inferno::prelude::*;

fn main() -> Result<()> {
    let device = Device::Cpu;
    let mut model = Model::new(&device, |vb| nn::linear(1, 1, vb.pp("output")))?;
    let mut optimizer = model.adam(0.01)?;
    let x = Tensor::new(&[[0f32], [1.]], &device)?;
    let target = x.affine(2., 1.)?;
    model.train();
    let loss = nn::loss::mse(&model.forward(&x)?, &target)?;
    optimizer.backward_step(&loss)?;
    Ok(())
}
```

## Examples and documentation

Run these examples from a source checkout.

| Goal | Command |
| --- | --- |
| Train a small neural network | `cargo run --example notebook_mlp` |
| Predict with a small exact GP and an RBF kernel | `cargo run --example notebook_gp` |
| Choose your own GP kernel, mean, and observation noise | `cargo run --example custom_gp` |
| Build a spectral VAE | `cargo run --example vae` |

See the [API reference](https://docs.rs/inferno-rs), [model guide](notebook/README.md),
and [GP development guide](docs/DEVELOPER_GUIDE.md). The
[advanced API guide](docs/PUBLIC_ML.md) covers tensor types and specialized models.
The [Pudding proof guide](proofs/README.md) describes the bundled Lean proofs and
the scope of the Rust runtime checks.

Created by Liam Dziga Douglas Giles. Released under [MPL-2.0](LICENSE).
