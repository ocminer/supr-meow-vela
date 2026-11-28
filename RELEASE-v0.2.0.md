# supr-meow-vela 0.2.0 — ready for the Vela Fork-M / zkml-lite upgrade at height 15,000

Vela Core 0.3.1 activates Fork-M together with the zkml-lite v4 payload at **mainnet height 15,000**
(expected around 4 December 2026). From that block on, a valid attempt is no longer "x0 + hashPoI": the
miner must run the model as the VIR program the chain now defines, digest **every node output** into
9,415 leaf hashes, commit to them (`R`) and hash `seed || x0 || R`. Pools (and blocks) additionally need a
q=2 ZML1 proof. Miners that do not implement this stop producing valid shares at the fork.

## What is new

- **Fork-M mining lane (automatic switch).** Each GPU gets a Fork-M lane next to the existing v2 lanes.
  It idles while the pool issues payload-v2 jobs and takes over on the first job with `poi_version ≥ 3`
  (height 15,000); the v2 lanes release their memory at that moment. No restart needed at the fork.
- **Consensus-exact engine.** The Fork-M lane uses the node's own PoI engine (`libvelapoi`, built from the
  Vela Core 0.3.1 tree: VIR inference, leaf digests, `R`, `hashPoI = POI/out5`, proofs). Every byte agrees
  with velad — the price is speed: about 1.1–1.3 s per attempt on an RTX 5090/5080 in this release.
  Everyone on the network pays this cost at the fork; a faster leaf-exact engine is in development.
- **New model file.** `sd-turbo-int.vir` (1.2 GB, SHA-256 `80c54838…ddf17`) next to the existing
  `sd-turbo-int.poisd`. The HiveOS, mmpOS, SMOS and Docker launchers download it from
  `https://vela.suprnova.cc/dl/sd-turbo-int.vir` on first start (same cache directory as the v2 model) and
  pass `--vir`. Manual starts: put the file next to the miner or use `--vir FILE`.
- **Pool protocol v1.2.** Shares on Fork-M jobs carry `r_hex` (leaves commitment); jobs carry the Fork-M
  header version bits and the VIR model hash. The pool side (vela.suprnova.cc) is live with it.
- **Verify-server.** `--verify-server` verifies v2 and v4 shares (`/verify` with `poi_version`, `r_hex`)
  and produces leaves + proofs for block candidates (`POST /prove`); `/health` lists `poi_versions`.

## New options

```
--vir FILE        Fork-M model (default ./sd-turbo-int.vir)
--vir-lanes N     Fork-M attempts in flight per GPU (default 1)
--no-vir          v2 only (the miner then stops at height 15,000)
```

## Notes

- Memory: the Fork-M engine needs about 2 GB of GPU memory per lane; the v2 arena is freed when the
  fork arrives, so 8 GB cards keep working.
- Windows: this release ships the Linux build with the Fork-M engine; the Windows build follows.
- Before height 15,000 nothing changes for you: same speed, same shares. Update early so the switch is
  automatic.
