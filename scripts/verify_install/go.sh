# Go: a consumer module requires github.com/jordanschupbach/datamunge/src/datamungego/go/datamunge.
# `go get` downloads only that module directory (go.mod's tree), so the check copies exactly that tree
# (as the module proxy would zip it) and points the consumer at it with a replace directive; cgo then
# compiles the module's C++ part and finds the core through pkg-config. `go mod verify`/`go vet`
# stand in for the proxy's checks. Self-contained mode: system core only (cgo cannot run CMake;
# point PKG_CONFIG_PATH at a core built by cmake/BuildBundledCore.cmake instead).
MODULE=github.com/jordanschupbach/datamunge/src/datamungego/go/datamunge

verify_install() {
  export GOFLAGS=-mod=mod GOTOOLCHAIN=local GOWORK=off GOPATH="$SCRATCH/gopath" GOCACHE="$SCRATCH/gocache"
  unset CGO_LDFLAGS DATAMUNGE_GO_LIB
  # The module zip: every file under the module root, minus nested modules (none here).
  mkdir -p "$SCRATCH/module"
  cp -a "$ROOT/src/datamungego/go/datamunge/." "$SCRATCH/module/"
  log "module tree $(du -sh "$SCRATCH/module" | cut -f1) ($(find "$SCRATCH/module" -type f | wc -l) files)"
  cd "$SCRATCH/consumer"
  cat >go.mod <<MOD
module example.com/consumer

go 1.24

require $MODULE v0.0.0

replace $MODULE => $SCRATCH/module
MOD
  cat >main.go <<GO
package main

import (
	"fmt"

	"$MODULE"
)

func main() {
	p, err := datamunge.NewPolynomialCoeffs([]float64{-1, 0, 1})
	if err != nil {
		panic(err)
	}
	defer p.Close()
	tex, err := p.ToTexWithVariable("h")
	if err != nil {
		panic(err)
	}
	fmt.Println(tex)
}
GO
  log "go build (consumer; cgo compiles the module's C++ part)"
  CGO_ENABLED=1 CGO_LDFLAGS="-Wl,-rpath,$CORE_LIBDIR" go build -o consumer . >"$SCRATCH/build.log" 2>&1 ||
    { tail -40 "$SCRATCH/build.log" >&2; die "go build failed"; }
  expect_smoke "$(./consumer)"
}

registry_check() {
  cd "$SCRATCH/module"
  log "go vet / go mod verify (module)"
  CGO_ENABLED=1 go vet ./... >"$SCRATCH/vet.log" 2>&1 || { tail -30 "$SCRATCH/vet.log" >&2; die "go vet failed"; }
  go mod verify >"$SCRATCH/verify.log" 2>&1 || { cat "$SCRATCH/verify.log" >&2; die "go mod verify failed"; }
  # proxy.golang.org rejects module zips over 500 MB and files over 500 MB uncompressed.
  local size
  size="$(du -sm . | cut -f1)"
  ((size < 500)) || die "module tree is ${size} MB (proxy limit 500 MB)"
  log "module tree ${size} MB; vet and verify passed"
}
