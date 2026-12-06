#!/usr/bin/env python3
"""Stage the R package inputs without copying other languages' build trees."""

import argparse
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, default=ROOT / "build/r/source/datamunger",
                        help="staging directory (replaced)")
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument("--output", type=Path, default=ROOT / "dist",
                             help="directory receiving datamunger_<version>.tar.gz")
    destination.add_argument("--install-library", type=Path,
                             help="install the staged package into this R library instead of building a tarball")
    args = parser.parse_args()
    stage = args.stage.resolve()
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    inputs = [
        "DESCRIPTION",
        "NAMESPACE",
        "R",
        "man",
        "inst",
        "src/Makevars",
        "src/Makevars.win",
        "src/datamunge",
        # The wrapper parts include datamunger/rosetta/bindings.hpp relative to src/.
        "src/datamunger/rosetta",
        "tests/testthat",
        "tests/testthat.R",
    ]
    # Rosetta splits the wrapper into parts (scripts/prebuild_bindings.py r); ship all of them.
    inputs += sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "src").glob("datamunge_r_wrap*.cpp"))
    for name in inputs:
        source, target = ROOT / name, stage / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(
                source,
                target,
                ignore=shutil.ignore_patterns(
                    "*.o", "*.so", "*.dll", "*.dylib", "__pycache__"
                ),
            )
        else:
            shutil.copy2(source, target)
    # Headers go under src/ (Makevars: -Iinclude), a standard package directory that R does not install.
    shutil.copytree(ROOT / "include", stage / "src/include")
    licenses = stage / "inst/licenses"
    licenses.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "third_party_licenses/ryu-LICENSE-Boost", licenses)
    # CRAN's form of "MIT + file LICENSE": the year and holder only; the full text is in the repository.
    holder = next(line for line in (ROOT / "LICENSE").read_text().splitlines() if line.startswith("Copyright"))
    year, _, owner = holder.removeprefix("Copyright (c)").strip().partition(" ")
    (stage / "LICENSE").write_text(f"YEAR: {year}\nCOPYRIGHT HOLDER: {owner}\n")
    if args.install_library is not None:
        library = args.install_library.resolve()
        library.mkdir(parents=True, exist_ok=True)
        subprocess.run(["R", "CMD", "INSTALL", "-l", str(library), str(stage)], check=True)
    else:
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["R", "CMD", "build", "--no-manual", "--no-build-vignettes", str(stage)],
            cwd=output,
            check=True,
        )


if __name__ == "__main__":
    main()
