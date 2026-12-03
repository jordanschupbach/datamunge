"""Configure and incrementally build the working-tree core or its Debug tests."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import time


@contextmanager
def timing(stage):
    start = time.monotonic()
    try:
        yield
    finally:
        if os.environ.get("DATAMUNGE_BUILD_TIMINGS") == "1":
            print(f"{stage} {time.monotonic() - start:.3f} seconds", flush=True)


@contextmanager
def locked(path):
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def atomic_write(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        name = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            name.replace(path)
        finally:
            name.unlink(missing_ok=True)


def merge_commands(root, active=None):
    """Publish one editor database, including databases added by other language recipes."""
    dest = Path("compile_commands.json")
    # find traverses large language build trees without allocating a Path for every entry.
    found = subprocess.check_output(["find", "-H", str(root), "-name", dest.name, "-print0"])
    paths = sorted((Path(os.fsdecode(p)) for p in found.split(b"\0") if p),
                   key=lambda p: (p.parent != active, p))
    inputs = []
    for path in paths:
        stat = path.stat()
        inputs.append((str(path), stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size))
    state = root / ".compile-commands-state"

    def signature():
        return json.dumps([inputs, dest.stat().st_mtime_ns, dest.stat().st_size]).encode()

    if dest.is_file() and state.is_file() and state.read_bytes() == signature():
        return
    commands = []
    for path in paths:
        commands.extend(json.loads(path.read_bytes()))
    atomic_write(dest, json.dumps(commands, indent=2).encode() + b"\n")
    atomic_write(state, signature())


def cached_options(directory):
    cache = directory / "CMakeCache.txt"
    if not cache.exists():
        return {}
    result = {}
    for line in cache.read_text().splitlines():
        if "=" in line and not line.startswith(("#", "//")):
            key, value = line.split("=", 1)
            result[key.split(":")[0]] = value
    return result


def select_directory(directory, identity, environment, source):
    cached = cached_options(directory)
    stamp = directory / ".native-configure"
    previous = json.loads(stamp.read_bytes()) if stamp.exists() else {}
    compiler_changed = any(cached[k] != v for k, v in identity.items() if k in cached)
    environment_changed = previous.get("environment", environment) != environment
    toolchain_changed = cached and cached.get("CMAKE_TOOLCHAIN_FILE") != identity.get("CMAKE_TOOLCHAIN_FILE")
    source_changed = cached.get("CMAKE_HOME_DIRECTORY", str(source)) != str(source)
    if compiler_changed or environment_changed or toolchain_changed or source_changed:
        # Distinct CMake source trees and toolchains need distinct caches.
        fields = [identity, environment]
        if source_changed:
            fields.append(str(source))
        key = json.dumps(fields, sort_keys=True).encode()
        directory = directory / ("native-" + hashlib.sha256(key).hexdigest()[:10])
    return directory


def nix_environment(env):
    if not env.get("NIX_CC"):
        return ""
    # The Nix compiler wrapper adds these flags after ccache sees the command.
    keys = ("NIX_CC", "NIX_BINTOOLS", "NIX_CFLAGS_COMPILE", "NIX_LDFLAGS", "NIX_HARDENING_ENABLE",
            "CMAKE_PREFIX_PATH", "PKG_CONFIG_PATH")
    flags = [env.get(key) for key in keys]
    # Extra wrapper flags and CMake's configure-time environment can vary
    # independently of the compiler's store path.
    optional = {"CFLAGS", "CXXFLAGS", "CPPFLAGS", "LDFLAGS", "CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH"}
    flags.extend(sorted((key, value) for key, value in env.items() if value and key not in keys
                        and (key in optional or key.startswith(("NIX_CFLAGS_", "NIX_LDFLAGS_")))))
    return hashlib.sha256(json.dumps(flags).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tests", action="store_true")
    parser.add_argument("--jobs", type=int, default=os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL") or None)
    parser.add_argument("--merge-only", action="store_true", help="refresh the editor compilation database")
    parser.add_argument("--target")
    filters = parser.add_mutually_exclusive_group()
    filters.add_argument("--filter", help="CTest regular expression")
    filters.add_argument("--gtest-filter", help="run the selected GoogleTest binary once with this filter")
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--clean-first", action="store_true", help="rebuild every target in the selected tree")
    args = parser.parse_args()
    root = Path(os.environ.get("DATAMUNGE_BUILD_ROOT", "build"))
    root.mkdir(parents=True, exist_ok=True)
    if args.merge_only:
        marker = root / ".native-directory"
        active = root / marker.read_text() if marker.is_file() else root
        with locked(root / ".compile-commands.lock"):
            merge_commands(root, active)
        return
    if args.gtest_filter and not args.target:
        parser.error("--gtest-filter requires --target")
    if args.jobs is not None and args.jobs < 1:
        parser.error("--jobs must be positive")
    directory = root / "debug/tests" if args.tests else root
    directory.mkdir(parents=True, exist_ok=True)
    with locked(directory / ".native-build.lock"):
        build(args, root, directory, parser)


def build(args, root, directory, parser):
    profile = os.environ.get("DATAMUNGE_BUILD_PROFILE", "fast")
    if profile not in ("fast", "cold", "baseline"):
        parser.error("DATAMUNGE_BUILD_PROFILE must be fast, cold or baseline")
    fast = profile != "baseline"
    env = os.environ
    if not fast and env.get("NIX_CC"):
        env["PATH"] = str(Path(env["NIX_CC"]) / "bin") + os.pathsep + env["PATH"]
    if args.jobs is None:
        available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
        args.jobs = min(available, 20 if args.tests or not fast else 32)
    generator = env.get("CMAKE_GENERATOR") or ("Ninja" if fast and shutil.which("ninja") else "Unix Makefiles")
    identity = {"CMAKE_GENERATOR": generator}
    for language, variable in (("C", "CC"), ("CXX", "CXX")):
        if env.get(variable):
            identity["CMAKE_" + language + "_COMPILER"] = shutil.which(env[variable]) or env[variable]

    extra = shlex.split(env.get("DATAMUNGE_CMAKE_ARGS", ""))
    definitions = {}
    for arg in extra:
        if not arg.startswith("-D") or "=" not in arg:
            parser.error("DATAMUNGE_CMAKE_ARGS accepts -Dname=value CMake cache entries")
        key, value = arg[2:].split("=", 1)
        definitions[key.split(":")[0]] = value
    for key in ("CMAKE_C_COMPILER", "CMAKE_CXX_COMPILER", "CMAKE_TOOLCHAIN_FILE"):
        if key in definitions:
            identity[key] = shutil.which(definitions[key]) or definitions[key]
    if "CMAKE_TOOLCHAIN_FILE" in env and "CMAKE_TOOLCHAIN_FILE" not in identity:
        identity["CMAKE_TOOLCHAIN_FILE"] = env["CMAKE_TOOLCHAIN_FILE"]
    environment = nix_environment(env)
    original = directory
    source = Path("tests" if args.tests else ".").resolve()
    directory = select_directory(original, identity, environment, source)
    if environment:
        compilers = {key: value for key, value in identity.items() if key != "CMAKE_GENERATOR"}
        fingerprint = json.dumps([environment, compilers], sort_keys=True).encode()
        env["CCACHE_NAMESPACE"] = env.get("CCACHE_NAMESPACE", "") + hashlib.sha256(fingerprint).hexdigest()
    build_type = "Debug" if args.tests else "Release"
    configure = ["cmake", "-S", str(source), "-B", str(directory), "-G", generator,
                 "-DCMAKE_BUILD_TYPE=" + build_type]
    if directory != original:
        # Preserve the developer's feature choices when moving off an existing Make tree.
        for key, value in cached_options(original).items():
            if key.startswith("DATAMUNGE_") and "-" not in key:
                configure.append(f"-D{key}={value}")
    if args.tests:
        configure.append("-DCMAKE_EXPORT_COMPILE_COMMANDS=ON")
    else:
        configure.extend(["-DDATAMUNGE_ENABLE_DATA_ASSETS=ON", "-DDATAMUNGE_ENABLE_HDF5=ON"])
    for lang in ("C", "CXX"):
        key = f"CMAKE_{lang}_COMPILER_LAUNCHER"
        launcher = env.get(key, "ccache" if profile == "fast" and shutil.which("ccache") else "")
        configure.append(f"-D{key}={launcher}")
        if lang == "CXX" and not args.tests:
            use_pch = fast and sys.platform.startswith("linux") and not definitions.get(key, launcher)
            configure.append("-DDATAMUNGE_PRECOMPILE_HEADERS=" + ("ON" if use_pch else "OFF"))
    use_mold = fast and sys.platform.startswith("linux") and shutil.which("ld.mold")
    linker = env.get("CMAKE_LINKER_TYPE", "MOLD" if use_mold else "DEFAULT")
    configure.append("-DCMAKE_LINKER_TYPE=" + linker)
    configure.extend(extra)
    signature = json.dumps(dict(toolchain=identity, environment=environment, command=configure, definitions=sorted(definitions))).encode()
    stamp = directory / ".native-configure"
    if not (directory / "CMakeCache.txt").exists() or not stamp.exists() or stamp.read_bytes() != signature:
        # An override removed from the command line must also leave the CMake cache.
        previous = json.loads(stamp.read_bytes())["definitions"] if stamp.exists() else []
        unset = ["-U" + key for key in previous if key not in definitions]
        # CMake may write its cache even when configuration fails. A retry must
        # clear options from that attempt as well as the last successful one.
        directory.mkdir(parents=True, exist_ok=True)
        pending = dict(environment=environment, definitions=sorted(set(previous) | definitions.keys()))
        atomic_write(stamp, json.dumps(pending).encode())
        with timing("configure"):
            subprocess.run([configure[0], *unset, *configure[1:]], check=True)
        atomic_write(stamp, signature)
    command = ["cmake", "--build", str(directory), "--config", build_type, "--parallel", str(args.jobs)]
    if args.clean_first:
        command.append("--clean-first")
    if args.target:
        command.extend(["--target", args.target])
    with timing("build"):
        subprocess.run(command, check=True)
    marker = original / ".native-directory"
    selected = str(directory.relative_to(original)).encode()
    if not marker.is_file() or marker.read_bytes() != selected:
        atomic_write(marker, selected)
    with timing("compilation database"), locked(root / ".compile-commands.lock"):
        merge_commands(root, directory)
    if args.gtest_filter:
        runner = directory / args.target
        if not runner.is_file():
            runner = directory / build_type / args.target
        subprocess.run([runner.resolve(), "--gtest_filter=" + args.gtest_filter], check=True)
    elif args.tests and not args.build_only:
        command = ["ctest", "--test-dir", str(directory), "-C", build_type, "--output-on-failure"]
        if args.filter:
            command.extend(["-R", args.filter, "--no-tests=error"])
        with timing("CTest"):
            subprocess.run(command, check=True)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from None
