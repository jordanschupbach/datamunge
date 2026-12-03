# Rust: stage the crate with its native sources (scripts/stage_package.py), `cargo package` it, and
# build a consumer against the extracted .crate (what crates.io would serve). Self-contained mode
# depends on the crate in this checkout (as a git dependency would) with the `bundled` feature.
supports_bundled() { return 0; }

package_crate() {
  [[ -n "${CRATE_DIR:-}" ]] && return
  python3 "$ROOT/scripts/stage_package.py" rust "$SCRATCH/staged" >/dev/null
  log "cargo package"
  (cd "$SCRATCH/staged" && CARGO_TARGET_DIR="$SCRATCH/target" cargo package --allow-dirty --no-verify \
    >"$SCRATCH/package.log" 2>&1) || { tail -30 "$SCRATCH/package.log" >&2; die "cargo package failed"; }
  local crate
  crate="$(ls "$SCRATCH"/target/package/datamunge-*.crate)"
  log "crate $(basename "$crate") ($(du -h "$crate" | cut -f1))"
  mkdir -p "$SCRATCH/registry"
  tar -xzf "$crate" -C "$SCRATCH/registry"
  CRATE_DIR="$(ls -d "$SCRATCH"/registry/datamunge-*)"
}

verify_install() {
  local dependency
  if [[ "$VERIFY_MODE" == bundled ]]; then
    dependency="datamunge = { path = \"$ROOT/src/datamungerust/datamunge\", features = [\"bundled\"] }"
  else
    package_crate
    dependency="datamunge = { path = \"$CRATE_DIR\" }"
    # The installed core is a shared library outside the loader's default path.
    export RUSTFLAGS="-C link-arg=-Wl,-rpath,$CORE_LIBDIR"
  fi
  cd "$SCRATCH/consumer"
  cat >Cargo.toml <<TOML
[package]
name = "consumer"
version = "0.1.0"
edition = "2021"

[dependencies]
$dependency

[workspace]
TOML
  mkdir -p src
  cat >src/main.rs <<'RS'
use datamunge::*;
fn main() -> Result<()> {
    let p = Polynomial::new_coeffs(&[-1.0, 0.0, 1.0])?;
    println!("{}", p.to_tex_with_variable("h")?);
    drop(p);
    Ok(())
}
RS
  log "cargo build (consumer)"
  CARGO_TARGET_DIR="$SCRATCH/consumer-target" cargo build --release >"$SCRATCH/build.log" 2>&1 ||
    { tail -40 "$SCRATCH/build.log" >&2; die "cargo build failed"; }
  expect_smoke "$("$SCRATCH/consumer-target/release/consumer")"
}

registry_check() {
  package_crate
  log "cargo publish --dry-run"
  (cd "$SCRATCH/staged" && CARGO_TARGET_DIR="$SCRATCH/target" RUSTFLAGS="-C link-arg=-Wl,-rpath,$CORE_LIBDIR" \
    cargo publish --dry-run --allow-dirty >"$SCRATCH/publish.log" 2>&1) ||
    { tail -30 "$SCRATCH/publish.log" >&2; die "cargo publish --dry-run failed"; }
  grep -E "Packaged|Uploading|aborting" "$SCRATCH/publish.log" >&2 || true
}
