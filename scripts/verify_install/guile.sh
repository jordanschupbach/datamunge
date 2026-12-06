# Guile: the native distribution channel is Guix (guix.scm at the repository root, a cmake-build-system
# package). Building it needs a Guix daemon, so this verifies what that package does — configure, build and
# `cmake --install` the binding's CMake project from its staged source release (scripts/stage_package.py
# guile) into a prefix with Guix's Guile layout — then (use-modules (datamunge)) from that prefix's
# share/guile/site/3.0 and lib/guile/3.0/site-ccache. The registry check evaluates guix.scm with Guix.
supports_bundled() { return 0; }

stage() {
  [[ -n "${GUILE_STAGED:-}" ]] && return
  GUILE_STAGED="$SCRATCH/staged/guile-datamunge"
  python3 "$ROOT/scripts/stage_package.py" guile "$GUILE_STAGED" >/dev/null
  log "source tree $(du -sh "$GUILE_STAGED" | cut -f1)"
}

verify_install() {
  stage
  local system_lib=ON
  [[ "$VERIFY_MODE" == bundled ]] && { system_lib=OFF; export DATAMUNGE_SOURCE_DIR="$ROOT"; }
  log "cmake configure/build/install (guild compiles the modules)"
  { cmake -S "$GUILE_STAGED" -B "$SCRATCH/build" -DCMAKE_BUILD_TYPE=Release -DDATAMUNGE_USE_SYSTEM_LIB=$system_lib \
      -DCMAKE_INSTALL_PREFIX="$SCRATCH/prefix" &&
    cmake --build "$SCRATCH/build" --parallel "${MAX_JOBS:-12}" &&
    cmake --install "$SCRATCH/build"; } >"$SCRATCH/install.log" 2>&1 || { tail -30 "$SCRATCH/install.log" >&2; die "CMake build/install failed"; }
  local version; version="$(guile -c '(display (effective-version))')"
  # Only the installed prefix: the dev shell's repository paths are dropped.
  export GUILE_LOAD_PATH="$SCRATCH/prefix/share/guile/site/$version"
  export GUILE_LOAD_COMPILED_PATH="$SCRATCH/prefix/lib/guile/$version/site-ccache" GUILE_AUTO_COMPILE=0
  expect_smoke "$(guile -c '(use-modules (datamunge)) (display (to-tex (make-polynomial (list -1.0 0.0 1.0)) "h"))' 2>&1)"
  if [[ "$VERIFY_MODE" == bundled ]]; then
    if ldd "$GUILE_LOAD_PATH/libdatamunge_guile.so" | grep -Eq 'libdatamunge(_c|_cpp)?\.so'; then die "bundled extension still links a datamunge shared library"; fi
    log "bundled extension has no datamunge shared library dependency"
  fi
}

registry_check() {
  command -v guix >/dev/null || die "guix not found (nix develop .#guile provides it)"
  log "guix repl: guix.scm evaluates (modules, inputs) with the required package fields"
  (cd "$ROOT" && guix repl /dev/stdin) <<'SCM' >&2 || die "guix.scm does not evaluate"
(use-modules (guix packages) (srfi srfi-1))
(define binding (load (string-append (getcwd) "/guix.scm")))
(for-each
 (lambda (p)
   (for-each (lambda (field)
               (unless (field p) (format (current-error-port) "~a lacks a field~%" (package-name p)) (exit 1)))
             (list package-synopsis package-description package-home-page package-license))
   (format #t "~a ~a: ~a~%" (package-name p) (package-version p)
           (map (lambda (i) (if (package? (second i)) (package-name (second i)) (second i))) (package-inputs p))))
 (list binding (second (assoc "datamunge" (package-inputs binding)))))
SCM
}
