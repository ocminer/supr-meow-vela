#!/usr/bin/env bash
# Build the Linux release tarball: binary + bundled CUDA runtime libs + HiveOS/MMPOS/SMOS
# launchers. One tarball serves all three mining OSes (pick the matching *-run.sh).
# Run on the build host after `cmake --build <build-dir>`.
set -euo pipefail
cd "$(dirname "$0")/.."
VER=${1:-0.3.0}
BUILD=${BUILD_DIR:-build-release}
CUDA=${CUDA_HOME:-/usr/local/cuda-13.3}
D=dist/supr-meow-vela
rm -rf "$D"; mkdir -p "$D/lib"

cp "$BUILD/supr-meow-vela" "$D/"; strip "$D/supr-meow-vela"
cp "$CUDA/targets/x86_64-linux/lib/libcudart.so.13" "$CUDA/targets/x86_64-linux/lib/libcublasLt.so.13" "$D/lib/"
# Fork-M engine (2026-11-28): libvelapoi.so (built by build-linux-portable.sh with VELA_SRC) + libcublas it links
VELAPOI_LIB=${VELAPOI_LIB:-$(dirname "$BUILD")/vela-build/lib/libvelapoi.so}
if [[ -f $VELAPOI_LIB ]]; then
  cp "$VELAPOI_LIB" "$D/lib/"; strip --strip-unneeded "$D/lib/libvelapoi.so"
  cp "$CUDA/targets/x86_64-linux/lib/libcublas.so.13" "$D/lib/"
  # export for the Docker build (docker/Dockerfile copies dist/velapoi/)
  VSRC=${VELA_SRC:-$(dirname "$(dirname "$VELAPOI_LIB")")}
  mkdir -p dist/velapoi/src/zkml_lite dist/velapoi/lib
  cp "$D/lib/libvelapoi.so" dist/velapoi/lib/
  for h in "$VSRC/src/zkml_lite/velapoi.h" "$(dirname "$VELAPOI_LIB")/../../src/zkml_lite/velapoi.h"; do [[ -f $h ]] && cp "$h" dist/velapoi/src/zkml_lite/ && break; done
  FORKM=true
else
  echo "WARNING: no libvelapoi.so — this package cannot mine after Vela height 15,000"; FORKM=false
fi
cp README.md LICENSE NOTICE "$D/"
cp RELEASE-v"$VER".md "$D/"
mkdir -p "$D/licenses" "$D/docs"
cp licenses/*.txt "$D/licenses/"
cp docs/benchmarks-2026-10-27.md docs/benchmarks-2026-10-27.csv docs/hiveos.md "$D/docs/"
cp "$CUDA/EULA.txt" "$D/licenses/NVIDIA-CUDA-EULA.txt"
printf '{"version":"%s","binary_version":"0.3.0","source_commit":"%s","cuda":"%s","architectures":[80,86,89,90,100,120],"forkm_engine":%s}\n' \
  "$VER" "$(git rev-parse HEAD 2>/dev/null || echo unknown)" "$(basename "$CUDA" | sed 's/cuda-//')" "$FORKM" > "$D/BUILD-INFO.json"
# HiveOS
cp hiveos/h-config.sh hiveos/h-run.sh hiveos/h-stats.sh hiveos/h-manifest.conf "$D/"
# MMPOS / SMOS
cp mmpos/mmpos-run.sh smos/smos-run.sh "$D/"
chmod +x "$D"/*.sh "$D/supr-meow-vela"

# Inner manifest: sha256 of every shipped file (package self-check)
( cd "$D" && find . -type f ! -name SHA256SUMS.txt -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.txt )

# One tarball for all Linux mining OSes
( cd dist && tar czf "supr-meow-vela-$VER.tar.gz" supr-meow-vela \
    && sha256sum "supr-meow-vela-$VER.tar.gz" > "supr-meow-vela-$VER.tar.gz.sha256" )

# Legacy download alias; prefer the versioned URL above so Hive's installer
# cannot reuse an older archive with the same basename during an upgrade.
( cd dist && cp "supr-meow-vela-$VER.tar.gz" supr-meow-vela-hiveos.tar.gz \
    && sha256sum supr-meow-vela-hiveos.tar.gz > supr-meow-vela-hiveos.tar.gz.sha256 )

echo "== dist =="; ls -la dist/ | grep -E "$VER|hiveos"
echo "== package contents =="; tar tzf "dist/supr-meow-vela-$VER.tar.gz"
