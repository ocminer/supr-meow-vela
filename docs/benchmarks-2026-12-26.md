# Vela v0.3.1 benchmarks, 26 December 2026

[Spreadsheet CSV](benchmarks-2026-12-26.csv)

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

## Method

Measured on 26 December 2026 while mining on vela.suprnova.cc, with the Linux release binaries of both versions on
the same cards, stock clocks and stock power limits, batch 4 and 2 lanes. Every card ran 0.3.0, 0.3.1, 0.3.1, 0.3.0
in turn; each figure is the mean of two runs of two minutes after the start-up phase (RTX 5090: one run of 0.3.0).
0.3.0 ran with `--mem 2048`,
which it needs to reach its full speed. In the 0.3.1 runs the pool accepted 74 shares, rejected 0 and counted 0 as stale.

GPU power is the reading of the card, not of the whole system. Clocks, cooling and driver change the results. The table
makes no statement about cards that are not listed. The older sheet of [27 October 2026](benchmarks-2026-10-27.md)
shows inference rates from before block 15,000, when a share needed less work, so the two sheets are not comparable.
