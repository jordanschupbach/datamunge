# Shared by csharp.sh and vb.sh: `dotnet pack` the project (which builds the native library through
# its CMake project) into a local feed, then restore and run a fresh console project against it.
# DOTNET_LANG (csharp|vb), DOTNET_PROJECT, DOTNET_PACKAGE, DOTNET_NATIVE, DOTNET_EXT and the smoke
# program DOTNET_SMOKE come from the caller.
supports_bundled() { return 0; }

dotnet_pack() {
  [[ -n "${DOTNET_PACKED:-}" ]] && return
  export DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1 DOTNET_SKIP_FIRST_TIME_EXPERIENCE=1
  export NUGET_PACKAGES="$SCRATCH/nuget-cache"
  [[ "$VERIFY_MODE" == bundled ]] && export DATAMUNGE_USE_SYSTEM_LIB=0
  log "dotnet pack $(basename "$DOTNET_PROJECT")"
  dotnet pack "$ROOT/$DOTNET_PROJECT" -c Release -o "$SCRATCH/feed" -p:EnablePackageValidation=true \
    -p:DatamungeNativeBuildDir="$SCRATCH/native" >"$SCRATCH/pack.log" 2>&1 ||
    { tail -40 "$SCRATCH/pack.log" >&2; die "dotnet pack failed"; }
  local nupkg
  nupkg="$(ls "$SCRATCH"/feed/*.nupkg)"
  python3 -m zipfile -l "$nupkg" | grep -q "runtimes/.*/native/$DOTNET_NATIVE" || die "$(basename "$nupkg") lacks runtimes/*/native/$DOTNET_NATIVE"
  log "package $(basename "$nupkg") ($(du -h "$nupkg" | cut -f1)), native: $(python3 -m zipfile -l "$nupkg" | grep -o "runtimes/.*/native/[^ ]*")"
  DOTNET_PACKED=1
}

verify_install() {
  dotnet_pack
  cd "$SCRATCH/consumer"
  cat >nuget.config <<XML
<?xml version="1.0" encoding="utf-8"?>
<configuration>
  <packageSources>
    <clear />
    <add key="local" value="$SCRATCH/feed" />
  </packageSources>
</configuration>
XML
  cat >"Consumer.$DOTNET_EXT" <<XML
<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <OutputType>Exe</OutputType>
    <TargetFramework>net10.0</TargetFramework>
  </PropertyGroup>
  <ItemGroup>
    <PackageReference Include="$DOTNET_PACKAGE" Version="0.0.1" />
  </ItemGroup>
</Project>
XML
  printf '%s\n' "$DOTNET_SMOKE" >"Program.${DOTNET_EXT%proj}"
  log "dotnet run (consumer)"
  # The consumer must not see the dev shells' library override.
  unset "DATAMUNGE_${DOTNET_LANG^^}_LIBRARY"
  local out
  out="$(dotnet run -c Release 2>"$SCRATCH/run.log")" || { tail -40 "$SCRATCH/run.log" >&2; die "dotnet run failed"; }
  expect_smoke "$out"
  if [[ "$VERIFY_MODE" == bundled ]]; then
    local native
    native="$(find bin -name "$DOTNET_NATIVE" | head -1)"
    if ldd "$native" 2>/dev/null | grep -Eq 'libdatamunge(_c|_cpp)?\.so'; then die "bundled $DOTNET_NATIVE still links a datamunge shared library"; fi
    log "bundled $DOTNET_NATIVE has no datamunge shared library dependency"
  fi
}

registry_check() {
  dotnet_pack
  log "NuGet package validation passed during pack (EnablePackageValidation); checking metadata"
  local nuspec
  nuspec="$(python3 -c 'import sys, zipfile; z = zipfile.ZipFile(sys.argv[1]); print(z.read(next(n for n in z.namelist() if n.endswith(".nuspec"))).decode())' "$SCRATCH"/feed/*.nupkg)"
  for field in '<license type="expression">MIT</license>' '<readme>README.md</readme>' '<repository type="git"' '<description>'; do
    grep -qF "$field" <<<"$nuspec" || die "nuspec lacks $field"
  done
  log "nuspec has license, readme, repository and description"
}
