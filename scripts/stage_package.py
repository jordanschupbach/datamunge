#!/usr/bin/env python3
"""Stage a language package as a self-contained directory, for its ecosystem's packaging tool.

Most package managers only see files inside the package root (cargo package, gem build, luarocks
pack, cabal sdist, ...), but the Rosetta-generated wrapper parts live in src/ beside every
binding. This copies the package directory and adds the native sources it builds itself:

    scripts/stage_package.py <lang> <destination>

<destination> is replaced. The package's build hook looks in its native directory first and falls
back to the repository layout, so a git/path install works without staging (plans/native-packaging.md).
"""
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# CMake-built packages carry the core-finding module (their CMakeLists.txt looks in cmake/ first).
CORE_CMAKE = ("cmake/DatamungeBindingCore.cmake", "cmake/DatamungeBindingCore.cmake")

# lang: (package directory, native subdirectory inside the staged package, wrapper stem,
#        extra (source, destination-relative) copies)
PACKAGES = {
    "rust": ("src/datamungerust/datamunge", "native", "datamunge_rust_wrap", []),
    "csharp": ("src/datamungecsharp", "native", "datamunge_csharp_wrap", [CORE_CMAKE, ("LICENSE", "LICENSE")]),
    "vb": ("src/datamungevb", "native", "datamunge_vb_wrap", [CORE_CMAKE, ("LICENSE", "LICENSE")]),
    "java": ("src/datamungejava", "native", "datamunge_java_wrap", [CORE_CMAKE, ("LICENSE", "LICENSE")]),
    "ruby": ("src/datamungeruby", "ext/datamunge/native", "datamunge_ruby_wrap", []),
    "perl": ("src/datamungeperl", "native", "datamunge_perl_wrap", [CORE_CMAKE]),
    "lua": ("src/datamungelua", "native", "datamunge_lua_wrap", [CORE_CMAKE]),
    "php": ("src/datamungephp", "native", "datamunge_php_wrap", [CORE_CMAKE]),
    "haskell": ("src/datamungehaskell", "cbits", "datamunge_haskell_wrap", []),
    # The opam/dune package: the template in opam/ plus the generated library and stubs in src/.
    "ocaml": ("src/datamungeocaml/opam", "src", "datamunge_ocaml_wrap",
              [("src/datamungeocaml/ocaml/datamunge/datamunge.ml", "src/datamunge.ml"),
               ("src/datamungeocaml/ocaml/datamunge/datamunge.mli", "src/datamunge.mli"),
               ("LICENSE", "LICENSE")]),
    # The SwiftPM package: the generated Datamunge/ with the template's manifest, the core's system
    # library target and the C ABI header as the C++ target's public header.
    "swift": ("src/datamungeswift/Datamunge", "Sources/CDatamunge", "datamunge_swift_wrap",
              [("src/datamungeswift/spm/Package.swift", "Package.swift"),
               ("src/datamungeswift/spm/README.md", "README.md"),
               ("src/datamungeswift/spm/CDatamungeCore", "Sources/CDatamungeCore"),
               ("src/datamungeswift/Datamunge/Sources/CDatamunge/datamunge.h", "Sources/CDatamunge/include/datamunge.h"),
               ("LICENSE", "LICENSE")]),
    # The pub package: the generated datamunge/ with the template's pubspec, build hook and docs.
    "dart": ("src/datamungedart/datamunge", "native", "datamunge_dart_wrap",
             [("src/datamungedart/pub/pubspec.yaml", "pubspec.yaml"),
              ("src/datamungedart/pub/hook", "hook"),
              ("src/datamungedart/pub/README.md", "README.md"),
              ("src/datamungedart/pub/CHANGELOG.md", "CHANGELOG.md"),
              ("LICENSE", "LICENSE")]),
    # The Octave package (pkg install): the template's DESCRIPTION and src/Makefile, the generated
    # classdef package in inst/ and the parts in src/.
    "octave": ("src/datamungeoctave/pkg", "src", "datamunge_octave_wrap",
               [("src/datamungeoctave/inst", "inst"), ("LICENSE", "COPYING")]),
    "prolog": ("src/datamungeprolog", "native", "datamunge_prolog_wrap", [CORE_CMAKE, ("LICENSE", "LICENSE")]),
    "lisp": ("src/datamungelisp", "native", "datamunge_lisp_wrap", [CORE_CMAKE, ("LICENSE", "LICENSE")]),
    "ada": ("src/datamungeada", "native", "datamunge_ada_wrap", [CORE_CMAKE, ("LICENSE", "LICENSE")]),
    # The fpm package: the template's fpm.toml and the generated modules and parts in src/.
    "fortran": ("src/datamungefortran/fpm", "src", "datamunge_fortran_wrap",
                [("src/datamungefortran/datamunge.f90", "src/datamunge.f90"), ("LICENSE", "LICENSE")]),
    "pascal": ("src/datamungepascal", "native", "datamunge_pascal_wrap", [CORE_CMAKE, ("LICENSE", "LICENSE")]),
    # The source release of the Guile binding (guix.scm builds the same CMake project from a checkout).
    "guile": ("src/datamungeguile", "native", "datamunge_guile_wrap", [CORE_CMAKE, ("LICENSE", "LICENSE")]),
    "objc": ("src/datamungeobjc", "native", "datamunge_objc_wrap", [CORE_CMAKE, ("LICENSE", "LICENSE")]),
    # Source releases installed with CMake (no package manager in these ecosystems).
    "tcl": ("src/datamungetcl", "native", "datamunge_tcl_wrap", [CORE_CMAKE, ("LICENSE", "LICENSE")]),
    "cobol": ("src/datamungecobol", "native", "datamunge_cobol_wrap", [CORE_CMAKE, ("LICENSE", "LICENSE")]),
    "apl": ("src/datamungeapl", "native", "datamunge_apl_wrap", [CORE_CMAKE, ("LICENSE", "LICENSE")]),
}

IGNORE = shutil.ignore_patterns("target", "build", "dist", "*.o", "*.so", "*.dylib", "*.dll", "*.a",
                                "__pycache__", "swig", "packaging", ".stack-work", "dist-newstyle", "_build", "node_modules",
                                ".dart_tool", ".build")


# MSBuild's local output directories (PHP's package keeps a bin/ of its own, so only for .NET).
DOTNET_IGNORE = shutil.ignore_patterns("bin", "obj")


def ignore_for(lang):
    if lang not in ("csharp", "vb"):
        return IGNORE
    return lambda directory, names: set(IGNORE(directory, names)) | set(DOTNET_IGNORE(directory, names))


def stage(lang, destination):
    package, native, stem, extras = PACKAGES[lang]
    binding_dir = ROOT / package
    while binding_dir.parent != ROOT / "src":
        binding_dir = binding_dir.parent
    destination = destination.resolve()
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(ROOT / package, destination, ignore=ignore_for(lang))
    native_dir = destination / native
    native_dir.mkdir(parents=True, exist_ok=True)
    parts = sorted((ROOT / "src").glob(stem + "*.cpp"))
    if not parts:
        sys.exit(f"stage_package: no {stem}*.cpp in src/ (run `just prebuild-{lang}`)")
    for part in parts:
        shutil.copy2(part, native_dir / part.name)
    # The parts include <binding>/rosetta/*.hpp relative to src/.
    rosetta = binding_dir / "rosetta"
    for header in sorted(rosetta.glob("*.hpp")):
        target = native_dir / binding_dir.name / "rosetta" / header.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(header, target)
    for source, relative in extras:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if (ROOT / source).is_dir():
            shutil.copytree(ROOT / source, target, ignore=IGNORE, dirs_exist_ok=True)
        else:
            shutil.copy2(ROOT / source, target)
    print(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("lang", choices=sorted(PACKAGES))
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    stage(args.lang, args.destination)


if __name__ == "__main__":
    main()
