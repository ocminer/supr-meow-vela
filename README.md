# supr-meow-vela

GPU miner for **Vela** (Proof-of-Inference v2, `sd-turbo-int` W8A16) and the pool-side share verifier for vela.suprnova.cc.
Pure C++/CUDA: no Python, no torch. Bit-exact against `contrib/poi-sd/sdint.py` (the consensus reference) — every share
is a real inference, verified by the pool with the same engine in `--verify-server` mode.

## License

The current source uses the [Suprnova Vela Source-Available License 1.1](LICENSE).
You may run the unmodified miner and verifier, including to earn mining rewards.
**This source code must not be used in any closed-source or commercial product**,
in whole or in substantial part, including its GPU kernels and any port or
translation of it, without prior written permission from ocminer / suprnova.
Permitted derivative works must be non-commercial and publish their complete
corresponding source under the same license. See LICENSE for the full terms.

This is source-available software, not MIT-licensed or OSI-approved open-source
software. License 1.1 applies to versions carrying it from 2026-12-26. Versions
published with License 1.0 keep that license, and releases through **v0.1.4 remain
under their original MIT license**; permissions already granted are not revoked.
Third-party components and models keep their own licenses.

## Features

* int8 tensor-core GEMMs through cuBLASLt (16-bit activations as a hi/lo int8 split with exact int64 reconstruction)
* fused exact attention (`mma.sync` int8, 3-pass softmax, never materialises the score matrix)
* exact integer GroupNorm / LayerNorm / LUT non-linearities, ChaCha20 noise on the GPU, CUDA Graphs, 2 lanes per GPU
* one fatbin for Ampere (sm_80 CMP 170HX / A100 / 30xx, sm_86 A6000), Ada (sm_89), Hopper (sm_90 H100 / H200), Blackwell datacenter (sm_100 B200) and Blackwell consumer (sm_120 RTX 50xx / PRO 6000) — needs CUDA 13 to build the full set

## Download
[GitHub Releases](https://github.com/ocminer/supr-meow-vela/releases) (and mirrored at https://vela.suprnova.cc/dl/):

> **HiveOS / MMPOS / SMOS: works on older images since 0.1.8.** Linux packages up to 0.1.7 needed glibc 2.38 and
> stopped with `version 'GLIBC_2.36' not found` / `'GLIBC_2.38' not found` on most mining OS images. From 0.1.8 the
> Linux build runs on **Ubuntu 20.04 up to the latest release** (glibc 2.31+, OpenSSL built in), and the model
> downloads automatically from suprnova.cc or Hugging Face.
>
> **Update to 0.3.1.** 0.3.0 fell back to about 1 inf/s on every card we tested unless it was started with
> `--mem 2048`. 0.3.1 needs no such setting, is faster, and is ready for the inference gateway fork at block 22,400.

* `supr-meow-vela-0.3.1.tar.gz` — Linux x86-64 + bundled CUDA 13 runtime and the Fork-M engine library. One tarball serves **HiveOS** (`h-run.sh`), **MMPOS** (`mmpos-run.sh`) and **SMOS** (`smos-run.sh`) — extracts into `supr-meow-vela/`. For HiveOS use the [custom-miner setup instructions](docs/hiveos.md); for MMPOS/SMOS set `POOL_URL` and `WALLET` for the matching launcher. The models download automatically if they are not cached.
* `supr-meow-vela-0.3.1-windows-x86_64.zip` — native **Windows** x64 build (no WSL/Docker). Edit `start.cmd` with your wallet and run it; both model files download on first start. No TLS on Windows — use the plain-TCP port.
* `sd-turbo-int.poisd` and `sd-turbo-int.vir` — the two model files (~1.2 GB each); the launchers download them.

The model's primary URL is `https://vela.suprnova.cc/dl/sd-turbo-int.poisd`;
`https://www.suprnova.cc/dl/sd-turbo-int.poisd` and
`https://huggingface.co/valereseach/vela-sd-turbo-int-v2/resolve/main/sd-turbo-int.poisd`
are mirrors. SHA-256:
`ba38ab96b3398e22ea631d8a457350f91833e57463199d063663308513651f36`.
For the published HiveOS 0.1.1 package, set `MODEL_URL` to any of these URLs in the
flight sheet's extra config; prefer the Vela URL.

The HiveOS, MMPOS, SMOS, Docker and Windows launchers (0.1.8 and newer) try the
Vela URL first, then the Suprnova mirror, then Hugging Face, moving on whenever a
download or its checksum fails. Downloads are checksum-verified before caching;
cached files are checked before mining.
An explicit `MODEL_PATH` reuses a local file. `MODEL_URL` overrides the primary;
for a custom URL, set `MODEL_FALLBACK_URL` (a space-separated list) explicitly if
mirrors are wanted. Set `MODEL_FALLBACK_URL=""` to disable fallback. `MODEL_SHA256`
can override the expected checksum for an explicitly selected model.

## HiveOS

Use the **versioned** `supr-meow-vela-0.3.1.tar.gz` installation URL and the custom miner name **`supr-meow-vela`**. See [flight sheet fields, upgrade steps and troubleshooting](docs/hiveos.md). From 0.1.10 the model cache is `/hive/models/supr-meow-vela`, outside the configuration partition.

## Fork-M / zkml-lite at height 15,000 (version 0.3.0)

Vela Core 0.3.1 activates Fork-M with the zkml-lite v4 payload at **mainnet height 15,000**. From that
block a share needs the VIR inference with **every node output digested into 9,415 leaves**, the leaves
commitment `R` and `hashPoI = POI/out5(seed || x0 || R)`; blocks additionally carry a q=2 proof. The miner
handles the switch by itself: on the first job with `poi_version ≥ 3` every lane changes to the
**leaf-exact fast engine** — the same fused integer kernels, now also writing the intermediates the fusion
skipped, with all node outputs hashed on the GPU while the inference runs. It is bit-identical to the node
engine (checked at every start on your card). It needs the second model file **`sd-turbo-int.vir`** (1.2 GB, SHA-256
`80c548386b613378cd6377319e28c38e8881487551ea6606611ed189381ddf17`, <https://vela.suprnova.cc/dl/sd-turbo-int.vir>),
which the launchers download next to the v2 model; manual starts pass `--vir FILE` (default
`./sd-turbo-int.vir`). Before height 15,000 nothing changes. See [RELEASE-v0.3.0.md](RELEASE-v0.3.0.md).

## Usage
```
./supr-meow-vela -o vela.suprnova.cc:7601 -u vela1…yourAddress.worker --model sd-turbo-int.poisd --vir sd-turbo-int.vir [--batch 8 --lanes 2] [--devices 0,1] [--tls]
./supr-meow-vela --check                  # spec test vector on every selected GPU (sha256(x0) = bef682cc…)
./supr-meow-vela --bench 20 --batch 8     # throughput
./supr-meow-vela --verify-server --port 9010 --mem 1024 --batch 1 --vir sd-turbo-int.vir   # pool verifier: POST /verify (v2 + v4), POST /prove, GET /health
```
`--mem` is not needed: the miner plans its memory per card.

## Performance (0.3.1)

| GPU | 0.3.0 (inf/s) | **0.3.1 (inf/s)** | Gain | GPU power (W) | inf/s per 100 W |
|---|---:|---:|---:|---:|---:|
| GeForce RTX 5090 | 83.3 | **110.9** | +33 % | 599 | 18.5 |
| GeForce RTX 5080 (card 1) | 52.1 | **62.1** | +19 % | 359 | 17.3 |
| GeForce RTX 5080 (card 2) | 49.3 | **59.0** | +20 % | 359 | 16.4 |
| GeForce RTX 5070 Ti | 44.7 | **52.4** | +17 % | 299 | 17.5 |
| A100 80GB PCIe | 35.4 | **42.8** | +21 % | 294 | 14.6 |
| GeForce RTX 4070 Ti SUPER | 36.5 | **41.3** | +13 % | 283 | 14.6 |
| GeForce RTX 5060 Ti | 24.0 | **26.7** | +11 % | 179 | 14.9 |
| GeForce RTX 3070 (card 1) | 19.9 | **21.4** | +8 % | 238 | 9.0 |
| GeForce RTX 3070 (card 2) | 19.8 | **21.3** | +8 % | 238 | 9.0 |
| GeForce RTX 3060 Ti | 17.0 | **18.1** | +6 % | 204 | 8.9 |

Measured on 26 December 2026 while mining on vela.suprnova.cc, with the Linux release binaries of both versions on
the same cards, stock clocks and stock power limits, batch 4 and 2 lanes. Every card ran 0.3.0, 0.3.1, 0.3.1, 0.3.0
in turn; each figure is the mean of two runs of two minutes after the start-up phase (RTX 5090: one run of 0.3.0).
0.3.0 ran with `--mem 2048`,
which it needs to reach its full speed. In the 0.3.1 runs the pool accepted 74 shares, rejected 0 and counted 0 as stale.
[Benchmark sheet](docs/benchmarks-2026-12-26.md) and [CSV](docs/benchmarks-2026-12-26.csv). Rates of versions before
0.3.0 ([October 2026](docs/benchmarks-2026-10-27.md)) are from before block 15,000, when a share needed less work.

## Monitoring

`--stats-file /path/to/stats.json` writes an atomic local JSON snapshot every ten seconds while mining. It contains per-GPU inf/s, PCI bus IDs, temperatures, fans, power, uptime and share counts, with no pool credentials. The file is removed on a clean shutdown. HiveOS enables this automatically; no API port or verifier mode is required.

## Build
CUDA 12.8+ (13.3 used for releases), CMake ≥ 3.24, gcc 13. `cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j`.
Release tarballs ship `lib/libcudart.so.13` and `lib/libcublasLt.so.13` next to the binary (RPATH `$ORIGIN/lib`); the NVIDIA driver must be ≥ R580 (CUDA 13).
The Linux packages run on Ubuntu 20.04 or newer (glibc 2.31+, including current
HiveOS, MMPOS and SMOS images); OpenSSL is built in, so no system OpenSSL is needed.
Release binaries are built with `scripts/build-linux-portable.sh` (GCC 13 with a
glibc 2.17 sysroot, static OpenSSL 3 and libstdc++), then packaged with
`BUILD_DIR=<build-dir> scripts/package.sh`.

Build with `-DMEOW_BUILD_TESTS=ON` and run `ctest --test-dir build --output-on-failure` for CPU tests.
For GPU arithmetic checks, select an available card with `CUDA_VISIBLE_DEVICES`
and run `./build/meow-im2col-test` and `./build/meow-normalization-test`.
These compare output bytes, quantization scales and padding against independent
integer references, including extreme inputs and partial rows.
With two available GPUs and the model installed, run
`python3 tests/multi_gpu.py --miner ./build/supr-meow-vela --model sd-turbo-int.poisd --devices 0,1`.
This checks the consensus vector across devices in both orders, eager and graph execution, and concurrent mining lanes.

## Protocol
Named-params JSON-RPC stratum, see `VELA-STRATUM-PROTOCOL.md` in the pool repo (`mining.subscribe` / `mining.authorize` /
`mining.notify` with `prompt_tokens` / `mining.submit` with `x0_hex` + `hashpoi_hex`; difficulty = expected inferences per share).
