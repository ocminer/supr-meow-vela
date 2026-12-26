# supr-meow-vela 0.3.1: full speed again, faster on every measured card, Windows is back

**Please update.** Version 0.3.0 failed its own start-up check for lack of GPU memory on every card we tested and then
mined at about 1 inf/s. 0.3.1 fixes this and is 6 to 33 % faster than 0.3.0 at its full speed.

## Speed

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
More in the [benchmark sheet](https://github.com/ocminer/supr-meow-vela/blob/v0.3.1/docs/benchmarks-2026-12-26.md).

## What is new

- **Start-up fixed.** The check no longer needs a second engine in GPU memory, takes about half a second per card, and
  still proves bit-exact results on your card before it mines.
- **Faster mining** on all measured RTX 30, RTX 40, RTX 50 and A100 cards. Results are bit-identical to the engine of the Vela node.
- **Memory is planned per card.** Remove `--mem 2048` from your settings if you added it for 0.3.0. Cards with little
  free memory get a smaller batch by themselves.
- **Windows is back.** The package mines current blocks natively; `start.cmd` downloads both model files (about 1.2 GB each).

## Ready for block 22,400 (inference gateway, about 31 December 2026)

Tested with simulated gateway jobs: the miner takes the task prompt from the pool, and no setting has to change. A job
whose prompt no block can carry is skipped until the next job arrives. 0.3.0 is compatible with the fork too.

## Tested

- Every compared result (x0, all 9,415 leaves, R, hashPoI) equals the Vela node engine on RTX 3060 Ti, 3070, 4070 Ti SUPER, 5060 Ti, 5070 Ti, 5080, 5090 and A100.
- Three cards in one process, and live pool mining as listed above.
- **Not tested on hardware:** Windows with a GPU (the package is built and started in CI, without a graphics card), H100 / H200, B200, RTX PRO 6000 and the CMP 170HX.

## License

This version carries the **Suprnova Vela Source-Available License 1.1**. The source code must not be used in any
closed-source or commercial product, in whole or in substantial part, including its GPU kernels and any port or
translation of it, without prior written permission from ocminer / suprnova. Mining with the unmodified miner,
including for profit, remains allowed. Earlier versions keep the license they were published with.

## Downloads

- `supr-meow-vela-0.3.1.tar.gz`: Linux x86-64, HiveOS, MMPOS and SMOS (NVIDIA driver 580 or newer).
- `supr-meow-vela-hiveos.tar.gz`: the same file under the legacy name. Prefer the versioned URL.
- `supr-meow-vela-0.3.1-windows-x86_64.zip`: Windows 10 / 11 x64. No TLS on Windows, use port 7601.
- Docker: `ocminersupr/supr-meow-vela:0.3.1` and `:latest`.
