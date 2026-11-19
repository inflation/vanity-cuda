# vanity-cuda

Generate WireGuard keypairs whose Base64 public key starts with a chosen prefix. An RTX 4080 SUPER
can search about 17 billion candidates per second for a single case-sensitive prefix.

## Install

Building requires Rust, the NVIDIA CUDA Toolkit, and a host C++ compiler supported by the toolkit
(MSVC on Windows). Set `CUDA_PATH` to the toolkit directory or put `nvcc` on `PATH`. The build
targets compute capability 8.9. Running the binary requires a compatible NVIDIA GPU and a driver
that supports the PTX version emitted by your toolkit. The generator uses CUDA device 0.

```sh
cargo install --locked vanity-cuda
```

From a source checkout, use `cargo install --locked --path .`. To run the tests, use
`cargo test --locked --release` on a machine with a supported GPU.

## Usage

```sh
vanity-cuda wg0a
vanity-cuda --ignore-case --count 2 home work
```

Give one or more prefixes of 1 to 10 standard Base64 characters (`A–Z`, `a–z`, `0–9`, `+`, `/`).
A public key can match any of them. Matching is case-sensitive by default. Use `-i` to ignore case
and `-n COUNT` to request multiple keypairs.

Each result goes to stdout in this format. Progress and timing go to stderr. Protect any file
you redirect stdout into, since it contains the private keys.

```text
private: <Base64 private key>
public:  <Base64 public key starting with your prefix>
-----------------------------------------------------
```

For one case-sensitive prefix, each extra character increases the expected work by a factor of 64.
At 17 billion candidates per second, six characters take about four seconds on average and seven
take about four minutes. Individual searches can take considerably longer.

## Key generation

Each GPU search lane starts with an independently generated, clamped X25519 scalar from the OS
random number generator. The generator resamples seeds too close to the upper clamping boundary
to accommodate every 64-bit lane offset. The CPU sends curve points to the GPU and keeps the private scalars on
the host. Before reporting a match, it reconstructs the private key, recomputes its public key
with `curve25519-dalek`, and verifies the prefix. Each lane produces at most one reported keypair
before it is reseeded.

The [algorithm and benchmark notes](ALGORITHM.md) cover the curve walk, batched field inversion,
prefix filters, and measurements on the RTX 4080 SUPER.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT)
at your option. Unless you explicitly state otherwise, any contribution intentionally submitted for
inclusion in this work, as defined in the Apache-2.0 license, shall be dual licensed as above,
without any additional terms or conditions.

The modular inversion code adapted from libsecp256k1 carries its
[upstream MIT notice](THIRD-PARTY-NOTICES).
