// Build script of the datamunge crate (src/datamungerust/packaging overlays Rosetta's build.rs on
// every `just prebuild-rust`; see plans/native-packaging.md).
//
// 1. DATAMUNGE_RUST_LIB_DIR set: link the prebuilt libdatamunge_rust from that directory (the
//    CMake workflow of `just build-rust`/`just test-rust`).
// 2. Otherwise compile the generated wrapper (native/, or the repository's src/) into a static
//    library and link the core: the installed one through pkg-config, or, with the `bundled`
//    feature or DATAMUNGE_USE_SYSTEM_LIB=0, one built from source by cmake/BuildBundledCore.cmake.
//
// With the installed core the program finds libdatamunge at run time like any shared library (a
// standard library directory, LD_LIBRARY_PATH/DYLD_LIBRARY_PATH, or
// RUSTFLAGS="-C link-arg=-Wl,-rpath,$(pkg-config --variable=libdir datamunge)").
use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    for var in ["DATAMUNGE_RUST_LIB_DIR", "DATAMUNGE_USE_SYSTEM_LIB", "DATAMUNGE_SOURCE_DIR", "DATAMUNGE_CORE_BUILD_DIR"] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    if let Some(dir) = env::var_os("DATAMUNGE_RUST_LIB_DIR") {
        println!("cargo:rustc-link-search=native={}", Path::new(&dir).display());
        return;
    }

    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    // (sources, include directory holding datamungerust/rosetta/bindings.hpp)
    let (sources, wrapper_include) = wrapper_sources(&manifest);
    for source in &sources {
        println!("cargo:rerun-if-changed={}", source.display());
    }

    let bundled = env::var_os("CARGO_FEATURE_BUNDLED").is_some()
        || env::var("DATAMUNGE_USE_SYSTEM_LIB").map(|v| v == "0").unwrap_or(false);
    let core = if bundled { bundled_core(&manifest) } else { system_core() };

    let mut build = cc::Build::new();
    build.cpp(true).std("c++23").warnings(false).include(&wrapper_include);
    for dir in &core.include_paths {
        build.include(dir);
    }
    if env::var("PROFILE").map(|p| p == "debug").unwrap_or(false) {
        // The wrapper is a thin dispatch layer; -O1 keeps debug builds quick to link and run.
        build.opt_level(1);
    }
    build.files(&sources).compile("datamunge_rust");

    // After the wrapper, so the linker resolves its references to the core.
    for dir in &core.link_paths {
        println!("cargo:rustc-link-search=native={}", dir.display());
    }
    for lib in &core.libs {
        let kind = if bundled && lib == "datamunge" { "static=" } else { "" };
        println!("cargo:rustc-link-lib={kind}{lib}");
    }
    if let Some(libdir) = core.link_paths.first() {
        println!("cargo:libdir={}", libdir.display());
    }
}

fn wrapper_sources(manifest: &Path) -> (Vec<PathBuf>, PathBuf) {
    // A packaged crate (cargo package/publish) carries them in native/.
    let packaged = manifest.join("native");
    // A git or path dependency builds inside the repository: <repo>/src/datamungerust/datamunge.
    let repository = manifest.join("../..");
    for (dir, include) in [(packaged.clone(), packaged), (repository.clone(), repository)] {
        let mut sources: Vec<PathBuf> = std::fs::read_dir(&dir)
            .map(|entries| {
                entries
                    .filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|p| {
                        p.file_name()
                            .and_then(|n| n.to_str())
                            .map(|n| n.starts_with("datamunge_rust_wrap") && n.ends_with(".cpp"))
                            .unwrap_or(false)
                    })
                    .collect()
            })
            .unwrap_or_default();
        if !sources.is_empty() && include.join("datamungerust/rosetta/bindings.hpp").is_file() {
            sources.sort();
            return (sources, include);
        }
    }
    panic!(
        "datamunge: no generated wrapper sources (native/datamunge_rust_wrap*.cpp) in {}; \
         run `just prebuild-rust`, or `just package-rust` for a packaged crate",
        manifest.display()
    );
}

struct Core {
    include_paths: Vec<PathBuf>,
    link_paths: Vec<PathBuf>,
    libs: Vec<String>,
}

fn system_core() -> Core {
    let lib = pkg_config::Config::new()
        .atleast_version("0.0.1")
        .cargo_metadata(false)
        .probe("datamunge")
        .unwrap_or_else(|e| {
            panic!(
                "datamunge: the installed core was not found through pkg-config ({e}). Install the \
                 datamunge C++ library (datamunge.pc on PKG_CONFIG_PATH), or enable the `bundled` \
                 feature / DATAMUNGE_USE_SYSTEM_LIB=0 to build it from source."
            )
        });
    Core { include_paths: lib.include_paths, link_paths: lib.link_paths, libs: lib.libs }
}

fn bundled_core(manifest: &Path) -> Core {
    let source = env::var_os("DATAMUNGE_SOURCE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| manifest.join("../../.."));
    let helper = source.join("cmake/BuildBundledCore.cmake");
    if !helper.is_file() {
        panic!(
            "datamunge: self-contained mode needs the datamunge sources (a git/path dependency, or \
             DATAMUNGE_SOURCE_DIR naming a checkout); {} not found",
            helper.display()
        );
    }
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let prefix = out.join("datamunge-core");
    let mut cmake = Command::new(env::var("CMAKE").unwrap_or_else(|_| "cmake".into()));
    cmake
        .arg(format!("-DDATAMUNGE_SOURCE_DIR={}", source.canonicalize().unwrap().display()))
        .arg(format!("-DDATAMUNGE_CORE_PREFIX={}", prefix.display()));
    if let Ok(jobs) = env::var("NUM_JOBS") {
        cmake.arg(format!("-DDATAMUNGE_CORE_JOBS={jobs}"));
    }
    let status = cmake.arg("-P").arg(&helper).status().expect("datamunge: cannot run cmake");
    assert!(status.success(), "datamunge: building the bundled core failed");

    let pkgconfig = prefix.join("lib/pkgconfig");
    env::set_var(
        "PKG_CONFIG_PATH",
        match env::var_os("PKG_CONFIG_PATH") {
            Some(old) => format!("{}:{}", pkgconfig.display(), old.to_string_lossy()),
            None => pkgconfig.display().to_string(),
        },
    );
    let lib = pkg_config::Config::new()
        .statik(true)
        .cargo_metadata(false)
        .probe("datamunge")
        .expect("datamunge: the bundled core's datamunge.pc is unusable");
    Core { include_paths: lib.include_paths, link_paths: lib.link_paths, libs: lib.libs }
}
