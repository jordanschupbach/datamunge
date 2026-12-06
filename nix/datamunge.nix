{
  pkgs ? import <nixpkgs> { config.allowUnfree = true; },
  useNinja ? false,
  usePrecompiledHeaders ? pkgs.stdenv.isLinux,
  enableCuda ? false,
  enableMujoco ? false,
  enableCublas ? false,
  cudaToolkit ? null,
}:

let
  datamunge = pkgs.stdenv.mkDerivation rec {
    pname = "datamunge";
    version = "0.0.1";

    # Only what the core's CMake build reads; binding and tooling edits never rebuild the core.
    src = import ./source.nix {
      lib = pkgs.lib;
      only = [
        "CMakeLists.txt"
        "cmake"
        "include"
        "src/datamunge"
        "datamunge.pc.in"
        "datamunge-c.pc.in"
        "third_party_licenses"
        "tools/prepare_example_data.cpp"
      ];
    };

    nativeBuildInputs = [
      pkgs.cmake
      pkgs.pkg-config
    ] ++ pkgs.lib.optional useNinja pkgs.ninja;

    buildInputs = [
      pkgs.clang
      pkgs.arrow-cpp
      pkgs.nlohmann_json
      pkgs.hdf5-cpp
    ]
    # No BLAS/LAPACK: datamunge::nn ships its own GEMM/GEMV/level-1 kernels
    # (src/datamunge/nn/blas_kernels.h, AVX-512/AVX2/baseline chosen at run
    # time) and built-in decompositions. DATAMUNGE_USE_BLAS / DATAMUNGE_USE_LAPACK
    # exist only to compare against an external library.
    ++ pkgs.lib.optionals enableCublas [ cudaToolkit ]
    ++ pkgs.lib.optional enableMujoco pkgs.mujoco;

    cmakeFlags = [
      "-DCMAKE_CXX_COMPILER=clang++"
      "-DDATAMUNGE_PRECOMPILE_HEADERS=${if usePrecompiledHeaders then "ON" else "OFF"}"
      "-DDATAMUNGE_ENABLE_MUJOCO=${if enableMujoco then "ON" else "OFF"}"
      "-DCMAKE_INSTALL_LIBDIR=lib"
      "-DDATAMUNGE_ENABLE_CUDA=${if enableCuda then "ON" else "OFF"}"
      "-DDATAMUNGE_ENABLE_CUBLAS=${if enableCublas then "ON" else "OFF"}"
      # Both default OFF in CMake (a bare host needs neither); the Nix package keeps them.
      "-DDATAMUNGE_ENABLE_DATA_ASSETS=ON"
      "-DDATAMUNGE_ENABLE_HDF5=ON"
      "-DDATAMUNGE_ENABLE_ARROW=ON"
      # Plot::show dlopens libX11; NixOS has no global library path, so name the store copy.
      "-DDATAMUNGE_X11_LIBRARY=${pkgs.xorg.libX11}/lib/libX11.so.6"
    ]
    ++ pkgs.lib.optional enableCublas "-DCUDAToolkit_ROOT=${cudaToolkit}";

    configurePhase = ''
      cmake -S . -B build -G ${pkgs.lib.escapeShellArg (if useNinja then "Ninja" else "Unix Makefiles")} -DCMAKE_INSTALL_PREFIX=$out ${pkgs.lib.escapeShellArgs cmakeFlags}
    '';

    buildPhase = ''
      cmake --build build --parallel "$NIX_BUILD_CORES" ${pkgs.lib.optionalString (!useNinja) "-- --jobserver-style=pipe"}
    '';

    installPhase = ''
      cmake --install build --prefix $out

      # CMake installs into versioned subdirectories (include/datamunge-X.Y.Z,
      # lib/datamunge-X.Y.Z), which nixpkgs' cc-wrapper does not search: a
      # consumer that only has this package in a nix shell could not find
      # <dm/dm.hpp> or -ldatamunge_cpp without pkg-config. Expose both under the
      # standard $out/include and $out/lib too (the versioned paths stay, so
      # pkg-config and the CMake config are unchanged).
      for d in $out/include/${pname}-${version}/*; do
        ln -s "$d" "$out/include/$(basename "$d")"
      done
      for f in $out/lib/${pname}-${version}/*; do
        ln -s "$f" "$out/lib/$(basename "$f")"
      done
    '';
  };
in
datamunge
