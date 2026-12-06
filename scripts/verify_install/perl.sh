# Perl: build the CPAN distribution (`make dist` in the staged package, scripts/stage_package.py perl),
# then install the tarball the way cpanm would (perl Makefile.PL INSTALL_BASE=..., make, make test,
# make install) into a scratch local::lib and use it from outside the repository.
supports_bundled() { return 0; }

build_dist() {
  [[ -n "${PERL_DIST:-}" ]] && return
  python3 "$ROOT/scripts/stage_package.py" perl "$SCRATCH/staged" >/dev/null
  log "make dist (staged package)"
  (cd "$SCRATCH/staged" && perl Makefile.PL >/dev/null && make manifest >/dev/null 2>&1 &&
    make dist DIST_DEFAULT=tardist >"$SCRATCH/dist.log" 2>&1) || { tail -30 "$SCRATCH/dist.log" >&2; die "make dist failed"; }
  PERL_DIST="$(ls "$SCRATCH"/staged/Datamunge-*.tar.gz)"
  log "distribution $(basename "$PERL_DIST") ($(du -h "$PERL_DIST" | cut -f1))"
}

verify_install() {
  build_dist
  unset PERL5LIB DATAMUNGE_PERL_LIBRARY
  [[ "$VERIFY_MODE" == bundled ]] && export DATAMUNGE_USE_SYSTEM_LIB=0 DATAMUNGE_SOURCE_DIR="$ROOT"
  mkdir -p "$SCRATCH/build" && tar -xzf "$PERL_DIST" -C "$SCRATCH/build"
  local dir
  dir="$(ls -d "$SCRATCH"/build/Datamunge-*)"
  log "perl Makefile.PL && make && make test && make install"
  (cd "$dir" && perl Makefile.PL INSTALL_BASE="$SCRATCH/perl5" && make && make test && make install) \
    >"$SCRATCH/install.log" 2>&1 || { tail -40 "$SCRATCH/install.log" >&2; die "install failed"; }
  cd "$SCRATCH/consumer"
  expect_smoke "$(PERL5LIB="$SCRATCH/perl5/lib/perl5" perl -MDatamunge -e '
my $p = Datamunge::Polynomial->new([-1, 0, 1]);
print $p->to_tex("h"), "\n";
undef $p;
')"
  if [[ "$VERIFY_MODE" == bundled ]]; then
    local so
    so="$(find "$SCRATCH/perl5" -name 'libdatamunge_perl.*' | head -1)"
    if ldd "$so" | grep -Eq 'libdatamunge(_c|_cpp)?\.so'; then die "bundled module still links a datamunge shared library"; fi
    log "bundled native library has no datamunge shared library dependency"
  fi
}

registry_check() {
  build_dist
  log "make distcheck / META validation (PAUSE)"
  (cd "$SCRATCH/staged" && make distcheck >"$SCRATCH/distcheck.log" 2>&1) || { cat "$SCRATCH/distcheck.log" >&2; die "make distcheck failed"; }
  if grep -q "^Not in MANIFEST\|^No such file" "$SCRATCH/distcheck.log"; then cat "$SCRATCH/distcheck.log" >&2; die "MANIFEST mismatch"; fi
  mkdir -p "$SCRATCH/meta" && tar -xzf "$PERL_DIST" -C "$SCRATCH/meta"
  perl -MCPAN::Meta -e 'my $m = CPAN::Meta->load_file(shift); die "no license\n" if grep { $_ eq "unknown" } $m->license;
    die "no repository\n" unless $m->resources->{repository}; print $m->name, " ", $m->version, "\n"' \
    "$(ls "$SCRATCH"/meta/Datamunge-*/META.json)" >&2 || die "META.json invalid"
  log "META.json valid; MANIFEST matches"
}
