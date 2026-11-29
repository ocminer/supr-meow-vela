# supr-meow-vela 0.3.0 — fast leaf-exact Fork-M engine

Vela Core 0.3.1 activates Fork-M with the zkml-lite v4 payload at **mainnet height 15,000**. 0.2.0 made the
miner fork-ready with the node's own PoI engine, exact but about 1 attempt per second per GPU. 0.3.0 replaces
that path with a **leaf-exact fast engine**: the miner's fused integer kernels now also produce every
intermediate the fusion used to skip, and every one of the model's 9,415 node outputs is digested on the GPU
into the consensus leaves while the inference runs.

> **Linux only for now** (plain Linux, HiveOS, MMPOS, SMOS, Docker). There is no Windows build of 0.3.0 yet;
> the 0.1.11 Windows build keeps working until height 15,000 and stops finding valid shares there.

## What is new

- **Fast Fork-M mining.** On a payload-v3/v4 job every lane switches from the v2 engine to the leaf-exact
  engine (same kernels plus leaf hashing) and submits x0, R and hashPoI. Measured on an RTX 5080: about 60 %
  of the v2 attempt rate (52 vs 84 inferences/s at batch 4 x 2 lanes), roughly 50x the 0.2.0 node-engine lane.
  Before height 15,000 nothing changes.
- **Bit-exact by construction and checked at start.** The engine walks the VIR graph node by node and
  refuses to run if an op or shape does not match. At start-up it hashes test tensors against a host
  SHA-256, then runs two attempts on both engines (fast and `libvelapoi`) and compares x0, all leaves, R and
  hashPoI; on any difference it falls back to the node engine for Fork-M jobs (`--no-fast-forkm` forces
  that fallback). `--leaf-check N` repeats the comparison on N random batches.
- **Verify-server.** `/verify` for `poi_version >= 3` now uses the fast engine (about 0.2 s instead of
  1-2 s per share on a 5080); `/prove` keeps the node engine. `/health` reports `forkm_fast_engine`.
- **Files.** Unchanged: `sd-turbo-int.poisd` and `sd-turbo-int.vir` (1.2 GB, downloaded by the launchers).
  The fast engine reads only the graph of the `.vir` file; `libvelapoi` (shipped in `lib/`) remains for the
  start-up cross-check and for proofs.

## Options

```
--vir FILE          Fork-M model (default ./sd-turbo-int.vir)
--no-fast-forkm     Fork-M jobs on the node engine instead of the fast engine
--leaf-check N      compare the fast engine with the node engine on N random batches
--bench-leaves [N]  --bench with leaf hashing enabled
--vir-lanes N       node-engine lanes per GPU (only used without the fast engine)
```

## Notes

- Memory: leaf mode keeps a transformer block's temporaries until the block ends and hashes on a second
  stream; the arena peak grows by about 50 % (1.5 GB at batch 4 on a 5080). 8 GB cards: use `--batch 2` or
  one lane if the arena warning appears.
- The pool protocol (v1.2, `r_hex` on shares) is unchanged from 0.2.0; pools that verified 0.2.0 shares
  accept 0.3.0 shares.
- Windows: Linux first; the Windows build follows.

## License

The Suprnova Vela Source-Available License 1.0 is unchanged; prior published MIT grants through v0.1.4
remain unaffected. Commercial or closed-source incorporation requires prior written permission from the
owner; normal mining, including for profit, remains allowed. `LICENSE`, `NOTICE` and the third-party
notices (`licenses/`) are included in every package.
