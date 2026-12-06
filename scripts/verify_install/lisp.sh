# Common Lisp: stage the ASDF system (scripts/stage_package.py lisp; the release tarball Quicklisp/Ultralisp
# would fetch), put it on a fresh ASDF source registry beside the toolchain's cffi/trivial-garbage, and
# asdf:load-system it: the system's prepare-op hook builds datamunge.so with CMake before compiling.
supports_bundled() { return 0; }

stage() {
  [[ -n "${LISP_STAGED:-}" ]] && return
  LISP_STAGED="$SCRATCH/staged/datamunge"
  python3 "$ROOT/scripts/stage_package.py" lisp "$LISP_STAGED" >/dev/null
  log "system tree $(du -sh "$LISP_STAGED" | cut -f1)"
}

verify_install() {
  stage
  unset DATAMUNGE_LISP_LIBRARY
  [[ "$VERIFY_MODE" == bundled ]] && export DATAMUNGE_USE_SYSTEM_LIB=0 DATAMUNGE_SOURCE_DIR="$ROOT"
  export HOME="$SCRATCH/home" XDG_CACHE_HOME="$SCRATCH/cache" CMAKE_BUILD_PARALLEL_LEVEL="${MAX_JOBS:-12}"
  mkdir -p "$HOME"
  # The toolchain's systems (cffi, trivial-garbage) stay on the registry; repo paths were stripped.
  export CL_SOURCE_REGISTRY="$LISP_STAGED//${CL_SOURCE_REGISTRY:+:$CL_SOURCE_REGISTRY}"
  cd "$SCRATCH/consumer"
  log "asdf:load-system \"datamunge\" (builds datamunge.so with CMake)"
  sbcl --non-interactive --no-userinit --eval '(require "asdf")' \
    --eval '(asdf:load-system "datamunge")' >"$SCRATCH/install.log" 2>&1 ||
    { tail -40 "$SCRATCH/install.log" >&2; die "load-system failed"; }
  expect_smoke "$(sbcl --script /dev/stdin <<'LISP' 2>&1
(require "asdf")
(asdf:load-system "datamunge")
(write-line (dm:to-tex (dm:make-polynomial '(-1d0 0d0 1d0)) "h"))
LISP
)"
  if [[ "$VERIFY_MODE" == bundled ]]; then
    if ldd "$LISP_STAGED/datamunge.so" | grep -Eq 'libdatamunge(_c|_cpp)?\.so'; then die "bundled library still links a datamunge shared library"; fi
    log "bundled library has no datamunge shared library dependency"
  fi
}

registry_check() {
  stage
  log "ASDF system metadata (Quicklisp/Ultralisp listing fields)"
  sbcl --non-interactive --no-userinit --eval '(require "asdf")' --eval "
    (let ((s (progn (asdf:load-asd \"$LISP_STAGED/datamunge.asd\") (asdf:find-system \"datamunge\"))))
      (dolist (f (list #'asdf:system-description #'asdf:system-author #'asdf:system-license
                       #'asdf:system-homepage #'asdf:component-version))
        (unless (funcall f s) (format *error-output* \"missing ~a~%\" f) (uiop:quit 1)))
      (format *error-output* \"~a ~a: ~a~%\" (asdf:component-name s) (asdf:component-version s)
              (asdf:system-license s)))" >&2 || die "system metadata incomplete"
}
