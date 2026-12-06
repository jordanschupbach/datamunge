"""Configure and incrementally build the working-tree core or its Debug tests."""
import argparse
from contextlib import contextmanager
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

if os.name == "nt":
    import msvcrt
else:
    import fcntl


# Disposable trees must not appear in the working tree's editor database.
BENCHMARK_TREE_PREFIX = "datamunge-benchmark-"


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
    with path.open("a+b") as handle:
        if os.name == "nt":
            if handle.seek(0, os.SEEK_END) == 0:
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            while True:
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as error:
                    if error.errno not in (13, 36):
                        raise
                    time.sleep(0.1)
        else:
            fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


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
    # CMake publishes its database beside the cache, outside CMakeFiles.
    # Its internal directories contain objects and probes, which can be costly
    # to scan on every incremental build.
    # Prune nested benchmark trees, but still publish a database from inside
    # a benchmark when the benchmark's build directory is itself the root.
    paths = []
    for directory, children, files in os.walk(root):
        children[:] = [name for name in children
                       if name != "CMakeFiles" and not name.startswith(BENCHMARK_TREE_PREFIX)]
        if dest.name in files:
            paths.append(Path(directory) / dest.name)
    paths.sort(key=lambda p: (p.parent != active, p))
    inputs = []
    for path in paths:
        stat = path.stat()
        inputs.append((str(path), stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size))
    state = root / ".compile-commands-state"

    def destination_signature():
        if not dest.is_file():
            return b""
        stat = dest.stat()
        return json.dumps([stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size]).encode()

    input_signature = json.dumps(inputs).encode()
    dest_signature = destination_signature()
    previous = state.read_bytes().splitlines() if state.is_file() else []
    if dest_signature and previous[:2] == [input_signature, dest_signature]:
        return

    # CMake can rewrite unchanged databases during regeneration (e.g. an
    # editor's atomic save). Avoid parsing, publishing and reloading them.
    databases = [path.read_bytes() for path in paths]
    digests = (hashlib.sha256(data).digest() for data in databases)
    content = hashlib.sha256(b"".join(digests)).hexdigest().encode()
    if not dest_signature or previous[1:] != [dest_signature, content]:
        commands = []
        for data in databases:
            commands.extend(json.loads(data))
        atomic_write(dest, json.dumps(commands, indent=2).encode() + b"\n")
        dest_signature = destination_signature()
    atomic_write(state, b"\n".join([input_signature, dest_signature, content]))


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


def on_fuse_block_filesystem(source):
    if not sys.platform.startswith("linux"):
        return False
    try:
        device = source.stat().st_dev
        mount_device = f"{os.major(device)}:{os.minor(device)}".encode("ascii")
        mounts = Path("/proc/self/mountinfo").read_bytes()
    except OSError:
        return False
    for line in mounts.splitlines():
        mount, _, filesystem = line.partition(b" - ")
        if filesystem.startswith(b"fuseblk ") and mount.split(b" ", 3)[2] == mount_device:
            return True
    return False


def select_directory(directory, identity, environment, source):
    cached = cached_options(directory)
    stamp = directory / ".native-configure"
    previous = json.loads(stamp.read_bytes()) if stamp.exists() else {}
    def same_option(key, left, right):
        if key in ("CMAKE_C_COMPILER", "CMAKE_CXX_COMPILER", "CMAKE_TOOLCHAIN_FILE") and left and right:
            return Path(left).resolve() == Path(right).resolve()
        return left == right

    compiler_changed = any(not same_option(k, cached[k], v) for k, v in identity.items() if k in cached)
    environment_changed = previous.get("environment", environment) != environment
    toolchain_changed = cached and not same_option(
        "CMAKE_TOOLCHAIN_FILE", cached.get("CMAKE_TOOLCHAIN_FILE"), identity.get("CMAKE_TOOLCHAIN_FILE"))
    source_changed = Path(cached.get("CMAKE_HOME_DIRECTORY", str(source))).resolve() != source.resolve()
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


def activate_msvc():
    """Load the installed x64 MSVC toolchain without requiring a developer prompt."""
    if shutil.which("cl"):
        return
    vswhere = Path(os.environ.get("ProgramFiles(x86)", "C:/Program Files (x86)")) / "Microsoft Visual Studio/Installer/vswhere.exe"
    if not vswhere.is_file():
        raise RuntimeError("MSVC fallback requires Visual Studio Build Tools with the C++ workload.")
    installation = subprocess.check_output(
        [str(vswhere), "-latest", "-products", "*", "-requires",
         "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
        text=True).strip()
    vcvars = Path(installation) / "VC/Auxiliary/Build/vcvars64.bat"
    if not installation or not vcvars.is_file():
        raise RuntimeError("MSVC fallback requires Visual Studio Build Tools with the C++ workload.")
    output = subprocess.check_output(
        [os.environ.get("COMSPEC", "cmd.exe"), "/d", "/u", "/s", "/c",
         f'""{vcvars}" >nul && set"']).decode("utf-16le")
    for line in output.splitlines():
        key, separator, value = line.partition("=")
        if separator and key:
            os.environ[key] = value
    if not shutil.which("cl"):
        raise RuntimeError("Visual Studio initialization did not provide cl.exe.")


def tinycc_windows_support(compiler):
    """Check the CRT and Windows SDK features required by the full C library."""
    source = r'''
#include "atomic.h"
#include <windows.h>
#include "tinycc_win32.h"
#include <math.h>
#include <fenv.h>
#include <string.h>
int main(void) {
    char formatted[32], truncated[4];
    if (snprintf(formatted, sizeof formatted, "%.6g", 1234567.) < 0 ||
        strcmp(formatted, "1.23457e+06") != 0 ||
        snprintf(truncated, sizeof truncated, "%s", "abcdef") != 6 ||
        strcmp(truncated, "abc") != 0 ||
        fma(DBL_MAX, 2., -DBL_MAX) != DBL_MAX) return 1;
    atomic_int state = 0;
    SRWLOCK lock;
    CONDITION_VARIABLE condition;
    FILETIME time;
    unsigned char entropy;
    InitializeSRWLock(&lock);
    InitializeConditionVariable(&condition);
    GetSystemTimePreciseAsFileTime(&time);
    RtlGenRandom(&entropy, sizeof entropy);
    atomic_fetch_add(&state, 1);
    return atomic_load(&state) != 1 ||
        (fma(1., 2., 3.) + remainder(5., 2.) + erf(0.5) + erfc(0.5) +
         nearbyint(1.5) + atan2l(1.L, 2.L) + erfcl(0.5L) + erfl(0.5L) +
         copysignl(1.L, -1.L) + fmal(1.L, 2.L, 3.L) == 0) ||
        fesetround(fegetround());
}
'''
    with tempfile.TemporaryDirectory(prefix="datamunge-tcc-probe-") as temporary:
        directory = Path(temporary)
        platform_source = Path(__file__).resolve().parents[1] / "src/datamunge/base/platform"
        probe = directory / "probe.c"
        probe.write_text(source)
        result = subprocess.run([compiler, "-std=c11", "-Werror", "-I" + str(platform_source),
                                 "-include", str(platform_source / "tinycc_runtime.h"), str(probe),
                                 str(platform_source / "atomic.c"), str(platform_source / "tinycc_runtime.c"),
                                 "-o", str(directory / "probe.exe"), "-ladvapi32", "-lucrtbase"],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if not result.returncode:
            result = subprocess.run([str(directory / "probe.exe")], stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, timeout=30)
    if result.returncode:
        lines = result.stdout.strip().splitlines()
        reason = lines[-1].split("error:", 1)[-1].strip() if lines else "compiler/SDK capability check failed"
        return False, reason
    return True, ""


def build_with_fallback(args, root, directory, parser):
    # Only the default Windows development path may change compilers on failure.
    # Explicit compiler/toolchain choices must report their own errors.
    extra = shlex.split(os.environ.get("DATAMUNGE_CMAKE_ARGS", ""))
    automatic = (os.name == "nt" and args.c_only and args.config is None and not args.cc
                 and not os.environ.get("CC") and not os.environ.get("CMAKE_TOOLCHAIN_FILE")
                 and not any(arg.split("=", 1)[0].split(":", 1)[0] in
                             ("-DCMAKE_C_COMPILER", "-DCMAKE_TOOLCHAIN_FILE") for arg in extra))
    if not automatic:
        return build(args, root, directory, parser)
    tinycc = shutil.which("tcc")
    if tinycc:
        supported, reason = tinycc_windows_support(tinycc)
        if supported:
            os.environ["CC"] = tinycc
            print("Default Windows C compiler: TinyCC", flush=True)
            try:
                return build(args, root, directory, parser)
            except subprocess.CalledProcessError:
                print("TinyCC build failed; retrying with MSVC in a separate CMake tree.", flush=True)
        else:
            print(f"TinyCC cannot build the Windows core ({reason}); using MSVC.", flush=True)
    else:
        print("TinyCC is unavailable; using MSVC.", flush=True)
    activate_msvc()
    os.environ["CC"] = shutil.which("cl")
    return build(args, root, directory, parser)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tests", action="store_true")
    mode.add_argument("--c-only", action="store_true", help="build datamunge_c without a C++ compiler")
    mode.add_argument("--cpp-only", action="store_true", help="build datamunge_cpp against an existing C build")
    parser.add_argument("--cc", help="select the C compiler for this invocation")
    parser.add_argument("--config", choices=("Debug", "Release"), help="build a C library for debugging or release")
    parser.add_argument("--jobs", type=int, default=os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL") or None)
    parser.add_argument("--merge-only", action="store_true", help="refresh the editor compilation database")
    parser.add_argument("--target")
    filters = parser.add_mutually_exclusive_group()
    filters.add_argument("--filter", help="CTest regular expression")
    filters.add_argument("--gtest-filter", help="run the selected GoogleTest binary once with this filter")
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--clean-first", action="store_true", help="clean the build outputs before recompiling")
    parser.add_argument("--no-cache", action="store_true", help="disable compiler cache for this invocation")
    args = parser.parse_args()
    if args.no_cache:
        os.environ["CCACHE_DISABLE"] = "1"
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
    if args.config and not args.c_only:
        parser.error("--config requires --c-only")
    if args.tests:
        directory = root / "debug/tests"
    elif args.c_only:
        directory = root / args.config.lower() / "c" if args.config else root / "c"
    else:
        directory = root
    directory.mkdir(parents=True, exist_ok=True)
    with locked(directory / ".native-build.lock"):
        build_with_fallback(args, root, directory, parser)


def build(args, root, directory, parser):
    profile = os.environ.get("DATAMUNGE_BUILD_PROFILE", "fast")
    if profile not in ("fast", "cold", "baseline"):
        parser.error("DATAMUNGE_BUILD_PROFILE must be fast, cold or baseline")
    fast = profile != "baseline"
    env = os.environ
    build_type = args.config or ("Debug" if args.tests else "Release")
    dev_c = args.c_only and args.config is None
    if args.cc:
        env["CC"] = args.cc
    elif dev_c and env.get("CC") == env.get("DATAMUNGE_SHELL_CC"):
        # The Nix shell supplies Clang for ordinary tools and CMake invocations.
        # Let the C development recipe choose its compiler when CC came from that hook.
        env.pop("CC", None)
    if not fast and env.get("NIX_CC"):
        env["PATH"] = str(Path(env["NIX_CC"]) / "bin") + os.pathsep + env["PATH"]
    generator = env.get("CMAKE_GENERATOR")
    if not generator:
        if fast and shutil.which("ninja"):
            generator = "Ninja"
        elif os.name == "nt":
            # Let CMake discover the installed Visual Studio version when no
            # command-line compiler is active (rather than pinning a VS release).
            generator = ("NMake Makefiles" if shutil.which("cl") else
                         "MinGW Makefiles" if shutil.which("gcc") else None)
        else:
            generator = "Unix Makefiles"
    identity = {"CMAKE_GENERATOR": generator} if generator else {}
    compilers = []
    if not args.cpp_only:
        compilers.append(("C", "CC"))
    if not args.c_only:
        compilers.append(("CXX", "CXX"))
    for language, variable in compilers:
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
    preferred_c_compiler = None
    if args.c_only and "CMAKE_C_COMPILER" not in identity and "CMAKE_TOOLCHAIN_FILE" not in identity:
        preferred_c_compiler = (shutil.which("tcc") if dev_c else None) or shutil.which("clang")
        if preferred_c_compiler:
            identity["CMAKE_C_COMPILER"] = preferred_c_compiler
    c_compiler = identity.get("CMAKE_C_COMPILER")
    tinycc = c_compiler is not None and Path(c_compiler).resolve().stem.lower() == "tcc"
    source = Path("tests" if args.tests else ".").resolve()
    tinycc_ninja_dev = dev_c and tinycc and fast and generator == "Ninja"
    track_source_directories = tinycc_ninja_dev and sys.platform.startswith("linux")
    fuse_source = track_source_directories and on_fuse_block_filesystem(source)
    if args.jobs is None:
        available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
        job_limit = 20 if build_type == "Debug" or not fast else 32
        if tinycc_ninja_dev:
            job_limit = 12 if fuse_source else 28
        args.jobs = min(available, job_limit)
    environment = nix_environment(env)
    original = directory
    directory = select_directory(original, identity, environment, source)
    if environment:
        compiler_paths = {key: value for key, value in identity.items() if key != "CMAKE_GENERATOR"}
        fingerprint = json.dumps([environment, compiler_paths], sort_keys=True).encode()
        env["CCACHE_NAMESPACE"] = env.get("CCACHE_NAMESPACE", "") + hashlib.sha256(fingerprint).hexdigest()
    configure = ["cmake", "-S", str(source), "-B", str(directory), "-DCMAKE_BUILD_TYPE=" + build_type]
    if generator:
        configure.extend(["-G", generator])
    if preferred_c_compiler:
        configure.append(f"-DCMAKE_C_COMPILER={preferred_c_compiler}")
    if directory != original:
        # Preserve the developer's feature choices when moving off an existing Make tree.
        for key, value in cached_options(original).items():
            if key.startswith("DATAMUNGE_") and "-" not in key:
                configure.append(f"-D{key}={value}")
    if args.c_only:
        configure.extend(["-DDATAMUNGE_BUILD_C=ON", "-DDATAMUNGE_BUILD_CPP=OFF"])
        if dev_c:
            configure.append("-DCMAKE_UNITY_BUILD=OFF")
        configure.append("-DDATAMUNGE_C_TRACK_SOURCE_DIRECTORIES="
                         + ("ON" if track_source_directories else "OFF"))
    elif args.tests:
        configure.append("-DCMAKE_EXPORT_COMPILE_COMMANDS=ON")
    else:
        configure.extend(["-DDATAMUNGE_ENABLE_DATA_ASSETS=ON", "-DDATAMUNGE_ENABLE_HDF5=ON"])
    if args.cpp_only:
        configure.extend(["-DDATAMUNGE_BUILD_C=OFF", "-DDATAMUNGE_BUILD_CPP=ON"])
        if "datamunge_c_DIR" not in definitions:
            c_tree = root / "c"
            marker = c_tree / ".native-directory"
            if marker.is_file():
                c_tree /= marker.read_text()
            configure.append(f"-Ddatamunge_c_DIR={c_tree.resolve()}")
    elif not args.c_only:
        configure.extend(["-DDATAMUNGE_BUILD_C=ON", "-DDATAMUNGE_BUILD_CPP=ON"])
    for lang, _ in compilers:
        key = f"CMAKE_{lang}_COMPILER_LAUNCHER"
        use_cache = profile == "fast" and not (lang == "C" and tinycc) and shutil.which("ccache")
        launcher = env.get(key, "ccache" if use_cache else "")
        configure.append(f"-D{key}={launcher}")
        if lang == "CXX" and not args.tests:
            use_pch = fast and sys.platform.startswith("linux") and not definitions.get(key, launcher)
            configure.append("-DDATAMUNGE_PRECOMPILE_HEADERS=" + ("ON" if use_pch else "OFF"))
    use_mold = fast and not tinycc and sys.platform.startswith("linux") and shutil.which("ld.mold")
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
    if tinycc_ninja_dev:
        # CMake has already generated the single-config Ninja build. Use its
        # pinned Ninja directly to avoid the CMake build wrapper on every edit.
        ninja = [cached_options(directory)["CMAKE_MAKE_PROGRAM"], "-C", str(directory)]
        if args.clean_first:
            with timing("clean"):
                # Keep Ninja's source list and recompile the library and any requested target.
                subprocess.run([*ninja, "-t", "clean", args.target or "datamunge_c"], check=True)
        command = [*ninja, "-j", str(args.jobs)]
        if "VERBOSE" in env:
            command.append("-v")
        if args.target:
            command.append(args.target)
    else:
        command = ["cmake", "--build", str(directory), "--config", build_type, "--parallel", str(args.jobs)]
        if args.clean_first:
            command.append("--clean-first")
        if args.target:
            command.extend(["--target", args.target])
    if env.get("DATAMUNGE_BUILD_TIMINGS") == "1":
        print(f"build jobs {args.jobs}", flush=True)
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
    except RuntimeError as error:
        raise SystemExit(str(error)) from None
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from None
