"""Time native builds on an isolated copy of the working tree in the current toolchain."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import threading
import tempfile
import time

from native_build import BENCHMARK_TREE_PREFIX, cached_options

ROOT = Path(__file__).resolve().parents[1]
CORE = ("CMakeLists.txt", "cmake", "include", "src/datamunge", "third_party_licenses",
        "datamunge.pc.in", "datamunge-c.pc.in", "tools/prepare_example_data.cpp")


def output(*command):
    return subprocess.check_output(command, text=True).strip()


def sample_rss(pid, stopped, samples):
    """Sample summed RSS of the build and its descendants, including Ninja's job groups."""
    while not stopped.wait(0.5):
        children = {}
        rss = {}
        for entry in Path("/proc").glob("[0-9]*/stat"):
            try:
                fields = entry.read_bytes().rsplit(b")", 1)[1].split()
                child = int(entry.parent.name)
                children.setdefault(int(fields[1]), []).append(child)
                rss[child] = int(fields[21])
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                continue
        pages = 0
        pending = [pid]
        while pending:
            child = pending.pop()
            pages += rss.get(child, 0)
            pending.extend(children.get(child, ()))
        samples.append(pages * os.sysconf("SC_PAGE_SIZE"))


def cache_stats():
    return {key: int(value) for key, value in
            (line.split() for line in output("ccache", "--print-stats").splitlines())}


def save_c_link_command(build, run, options):
    """Record the generated link rule, which can differ from CMAKE_LINKER."""
    command = build / "CMakeFiles/datamunge_c.dir/link.txt"
    destination = run / "link-command.txt"
    if command.is_file():
        shutil.copy2(command, destination)
    elif options["CMAKE_GENERATOR"] == "Ninja":
        library = next((path for path in build.glob("*datamunge_c.*")
                        if path.suffix in (".so", ".dylib", ".dll", ".a", ".lib")
                        and not path.is_symlink()), None)
        if library is None:
            return None
        destination.write_bytes(subprocess.check_output(
            [options["CMAKE_MAKE_PROGRAM"], "-t", "commands", "-s", library.name], cwd=build))
    else:
        return None
    return destination.name


def measure(directory, name, command, env=None):
    log = directory / (name + ".log")
    private_cache = os.environ.get("CCACHE_DIR") == str(directory / "ccache")
    before = cache_stats() if private_cache else {}
    start = time.monotonic()
    with log.open("w") as stream:
        with subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, env=env, start_new_session=True) as process:
            stopped = threading.Event()
            samples = []
            if sys.platform.startswith("linux"):
                monitor = threading.Thread(target=sample_rss, args=(process.pid, stopped, samples))
                monitor.start()
            try:
                status = process.wait()
            finally:
                stopped.set()
                if sys.platform.startswith("linux"):
                    monitor.join()
    elapsed = time.monotonic() - start
    content = log.read_text(errors="replace")
    row = dict(case=name, seconds=round(elapsed, 3), exit=status,
               sampled_peak_rss_bytes=max(samples, default=None),
               compiled=len(re.findall(r"Building (?:C|CXX) object ", content)),
               linked=len(re.findall(r"Linking (?:C|CXX) ", content)), command=command)
    stages = re.findall(r"^(configure|clean|build|compilation database|CTest) ([0-9.]+) seconds$", content, re.MULTILINE)
    if stages:
        row["stage_seconds"] = {stage: float(seconds) for stage, seconds in stages}
    jobs = re.search(r"^build jobs (\d+)$", content, re.MULTILINE)
    if jobs:
        row["effective_jobs"] = int(jobs[1])
    if private_cache:
        after = cache_stats()
        row["cache"] = {k: after[k] - before[k] for k in ("direct_cache_hit", "preprocessed_cache_hit",
                                                            "cache_miss", "could_not_use_precompiled_header")}
        row["cache_size_kib"] = after["cache_size_kibibyte"]
    with (directory / "results.jsonl").open("a") as stream:
        print(json.dumps(row), file=stream)
    print(f"{name:22} {elapsed:8.3f} s   {row['compiled']} compiled, {row['linked']} linked", flush=True)
    if status:
        sys.exit(f"Build failed. See {log}\n{content[-3500:]}")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT, help="core source tree to snapshot")
    parser.add_argument("--jobs", type=int)
    parser.add_argument("--generator")
    parser.add_argument("--recipe", action="store_true", help="use the just recipes instead of direct CMake commands")
    parser.add_argument("--c-only", action="store_true", help="benchmark the C-only just recipes in the current shell")
    parser.add_argument("--cache", action="store_true", help="use a new private ccache directory")
    parser.add_argument("--cases", nargs="+",
                        choices=("clean", "rebuild", "noop", "c", "atomic-c", "cpp", "header", "link", "warm"),
                        help=("rebuild times just rebuild with the selected compiler cache; "
                              "atomic-c simulates an editor saving by renaming a temporary file"))
    parser.add_argument("--repeat-short", type=int, default=1)
    parser.add_argument("--keep-tree", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "output/build-timing")
    parser.add_argument("--build-output", type=Path,
                        help="parent for the disposable C build tree on a separate filesystem")
    parser.add_argument("cmake_args", nargs="*", help="extra configure arguments after --")
    args = parser.parse_args()
    if args.cases is None:
        args.cases = ["clean", "noop", "c", "header", "link"] if args.c_only else ["noop", "c", "cpp", "header", "link"]
    if args.c_only:
        if set(args.cases) & {"cpp", "warm"}:
            parser.error("--c-only supports clean, rebuild, noop, c, atomic-c, header and link")
    else:
        if args.build_output:
            parser.error("--build-output requires --c-only")
        args.jobs = 20 if args.jobs is None else args.jobs
        args.generator = args.generator or "Unix Makefiles"
        if set(args.cases) & {"clean", "rebuild", "atomic-c"}:
            parser.error("clean, rebuild and atomic-c require --c-only")
    if (args.jobs is not None and args.jobs < 1) or args.repeat_short < 1:
        parser.error("--jobs and --repeat-short must be positive")
    if args.cache and not shutil.which("ccache"):
        parser.error("--cache requires ccache in PATH")
    if "warm" in args.cases and not args.cache:
        parser.error("warm requires --cache")
    lock_dir = ROOT / "output"
    lock_dir.mkdir(exist_ok=True)
    with (lock_dir / "build-timing.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        benchmark(args)


def benchmark(args):
    args.output.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(dir=args.output.resolve(), prefix=BENCHMARK_TREE_PREFIX))
    print(run, flush=True)
    source, build = run / "source", run / "build"
    if args.build_output:
        args.build_output.mkdir(parents=True, exist_ok=True)
        build = Path(tempfile.mkdtemp(dir=args.build_output.resolve(), prefix=f"{run.name}-"))
        print(f"Build tree {build}", flush=True)
    if args.recipe and not args.c_only:
        build = source / "build"
        # A tracked source edit changes the flake fingerprint on the next
        # invocation. Time that cost and leave the developer's checkout alone.
        subprocess.run(["git", "clone", "--quiet", "--shared", "--", str(ROOT), str(source)], check=True)
        revision = output("git", "-C", str(source), "rev-parse", "HEAD")
        patch = subprocess.check_output(["git", "-C", str(ROOT), "diff", "--binary", revision])
        if patch:
            subprocess.run(["git", "-C", str(source), "apply", "--index", "--whitespace=nowarn", "-"],
                           input=patch, check=True)
    for item in CORE:
        dest = source / item
        if dest.is_symlink() or dest.is_file():
            dest.unlink()
        elif dest.is_dir():
            shutil.rmtree(dest)
        dest.parent.mkdir(exist_ok=True, parents=True)
        if (args.source / item).is_dir():
            shutil.copytree(args.source / item, dest, ignore=shutil.ignore_patterns("*.o", "__pycache__"))
        else:
            shutil.copy2(args.source / item, dest)
    launcher = "ccache" if args.cache else ""
    configure = None
    if not args.c_only:
        configure = ["cmake", "-S", str(source), "-B", str(build), "-G", args.generator,
                     "-DCMAKE_BUILD_TYPE=Release", "-DDATAMUNGE_ENABLE_DATA_ASSETS=ON",
                     "-DDATAMUNGE_ENABLE_HDF5=ON", "-DDATAMUNGE_ENABLE_ARROW=OFF",
                     f"-DCMAKE_C_COMPILER_LAUNCHER={launcher}",
                     f"-DCMAKE_CXX_COMPILER_LAUNCHER={launcher}", *args.cmake_args]
    if args.cache:
        for key in list(os.environ):
            if key.startswith("CCACHE_"):
                del os.environ[key]
        os.environ["CCACHE_DIR"] = str(run / "ccache")
        os.environ["CCACHE_CONFIGPATH"] = os.devnull
        os.environ["CCACHE_REMOTE_STORAGE"] = ""
    compile_cmd = ["cmake", "--build", str(build), "--config", "Release", "--parallel", str(args.jobs)]
    meta = dict(revision=output("git", "-C", str(ROOT), "rev-parse", "HEAD"),
                lock=hashlib.sha256((ROOT / "flake.lock").read_bytes()).hexdigest(),
                platform=platform.platform(), jobs=args.jobs, cmake=output("cmake", "--version"),
                recipe=args.recipe or args.c_only, c_only=args.c_only,
                source_tree=str(source), build_tree=str(build),
                recipe_flake="disposable checkout" if args.recipe and not args.c_only else None,
                configure=configure, page_cache="uncontrolled", load_average=os.getloadavg())
    meta["workflow_sha256"] = {
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        for name in ("flake.nix", "justfile", "scripts/native_build.py", "scripts/benchmark_build.py")
    }
    meta["tools"] = {
        name: {"path": path, "version": output(path, "--version").splitlines()[0]}
        for name in ("cmake", "make", "ninja", "ccache", "tcc", "ld", "ld.mold")
        if (path := shutil.which(name))
    }
    if Path("/proc/self/cgroup").is_file():
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            if line.startswith("0::"):
                directory = Path("/sys/fs/cgroup") / line[3:].lstrip("/")
                for filename in ("cpu.max", "memory.max", "cpuset.cpus.effective"):
                    if (directory / filename).is_file():
                        meta[filename] = (directory / filename).read_text().strip()
    if Path("/proc/cpuinfo").is_file():
        cpu = Path("/proc/cpuinfo").read_text()
        match = re.search(r"^model name\s*:\s*(.*)", cpu, re.MULTILINE)
        meta["cpu"] = match.group(1) if match else platform.machine()
        meta["available_cpus"] = len(os.sched_getaffinity(0))
        meta["mem_total"] = Path("/proc/meminfo").read_text().splitlines()[0]
    for name, path in (("rosetta", os.environ.get("DATAMUNGE_ROSETTA_SRC", str(ROOT.parent / "rosetta"))),
                       ("swig", os.environ.get("DATAMUNGE_SWIG_SRC"))):
        if path and (Path(path) / ".git").exists():
            changes = subprocess.check_output(["git", "-C", path, "diff", "--binary", "HEAD"])
            meta[name] = dict(path=path, revision=output("git", "-C", path, "rev-parse", "HEAD"),
                              dirty=bool(output("git", "-C", path, "status", "--porcelain")),
                              tracked_diff_sha256=hashlib.sha256(changes).hexdigest())
    digest = hashlib.sha256()
    files = []
    for item in CORE:
        path = source / item
        if path.is_dir():
            files.extend(p for p in path.rglob("*") if p.is_file())
        else:
            files.append(path)
    for path in sorted(files):
        digest.update(str(path.relative_to(source)).encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    meta["core_sha256"] = digest.hexdigest()
    (run / "metadata.json").write_text(json.dumps(meta, indent=2))
    recipe_env = None
    if args.c_only:
        shutil.copy2(ROOT / "justfile", source)
        (source / "scripts").mkdir()
        shutil.copy2(ROOT / "scripts/native_build.py", source / "scripts")
        recipe_env = dict(os.environ, DATAMUNGE_BUILD_ROOT=str(build), DATAMUNGE_BUILD_TIMINGS="1")
        if args.generator:
            recipe_env["CMAKE_GENERATOR"] = args.generator
        if args.cmake_args:
            recipe_env["DATAMUNGE_CMAKE_ARGS"] = shlex.join(args.cmake_args)
        if args.cache:
            recipe_env["CMAKE_C_COMPILER_LAUNCHER"] = launcher
        jobs = [] if args.jobs is None else [f"JOBS={args.jobs}"]
        compile_cmd = ["just", "--working-directory", str(source), "--justfile", str(source / "justfile"), *jobs, "build"]
    elif args.recipe:
        (source / "scripts").mkdir(exist_ok=True)
        shutil.copy2(ROOT / "scripts/native_build.py", source / "scripts")
        subprocess.run(["git", "-C", str(source), "add", "-A", "--", *CORE, "scripts/native_build.py"], check=True)
        compile_cmd = ["just", "--justfile", str(source / "justfile"), "--working-directory", str(source),
                       f"JOBS={args.jobs}", "build-cpp"]
        recipe_env = dict(os.environ, CMAKE_GENERATOR=args.generator, DATAMUNGE_BUILD_ROOT="build",
                          CMAKE_C_COMPILER_LAUNCHER=launcher, CMAKE_CXX_COMPILER_LAUNCHER=launcher,
                          CMAKE_LINKER_TYPE=os.environ.get("CMAKE_LINKER_TYPE", "DEFAULT"),
                          DATAMUNGE_BUILD_TIMINGS="1",
                          DATAMUNGE_CMAKE_ARGS=shlex.join(args.cmake_args))
        sibling = ROOT.parent / "rosetta"
        if not recipe_env.get("DATAMUNGE_ROSETTA_SRC") and (sibling / "flake.nix").is_file():
            recipe_env["DATAMUNGE_ROSETTA_SRC"] = str(sibling)
    else:
        measure(run, "configure", configure)
    fresh = measure(run, "fresh" if args.c_only else "clean", compile_cmd, env=recipe_env)
    c_build = build
    if args.recipe or args.c_only:
        c_build = build / "c"
        marker = c_build / ".native-directory"
        if marker.is_file():
            c_build /= marker.read_text()
    primary_build = c_build if args.c_only else build
    shutil.copy2(primary_build / "CMakeCache.txt", run)
    for compiler in primary_build.glob("CMakeFiles/*/CMake*Compiler.cmake"):
        if compiler.name in ("CMakeCCompiler.cmake", "CMakeCXXCompiler.cmake"):
            shutil.copy2(compiler, run)
    if args.c_only:
        options = cached_options(primary_build)
        if fresh["compiled"] == 0 or fresh["linked"] != 1 or options.get("DATAMUNGE_BUILD_CPP") != "OFF":
            raise RuntimeError(f"Expected a fresh C-only library build. See {run / 'fresh.log'}")
        c_compiler = (run / "CMakeCCompiler.cmake").read_text()
        compiler_info = dict(re.findall(r'^set\(CMAKE_C_COMPILER_(ID|VERSION|LINKER|LINKER_ID) "([^"]*)"\)',
                                        c_compiler, re.MULTILINE))
        detected_linker = compiler_info.get("LINKER") or None
        config = options["CMAKE_BUILD_TYPE"]
        meta["configured_c_build"] = {
            "compiler": options["CMAKE_C_COMPILER"],
            "compiler_id": compiler_info.get("ID"),
            "compiler_version": compiler_info.get("VERSION") or None,
            "build_type": config,
            "c_flags": [options.get("CMAKE_C_FLAGS", ""), options.get(f"CMAKE_C_FLAGS_{config.upper()}", "")],
            "generator": options["CMAKE_GENERATOR"],
            "compiler_launcher": options.get("CMAKE_C_COMPILER_LAUNCHER", ""),
            "linker_type": options.get("CMAKE_LINKER_TYPE", "DEFAULT"),
            "compiler_linker": None if detected_linker == "NOTFOUND" else detected_linker,
            "compiler_linker_id": compiler_info.get("LINKER_ID") or None,
            "link_command_file": save_c_link_command(primary_build, run, options),
            "unity": options.get("CMAKE_UNITY_BUILD", "OFF"),
            "track_source_directories": options.get("DATAMUNGE_C_TRACK_SOURCE_DIRECTORIES", "OFF"),
            "effective_jobs": fresh.get("effective_jobs"),
            "compiled_sources": fresh["compiled"],
        }
        (run / "metadata.json").write_text(json.dumps(meta, indent=2))
    if (primary_build / ".ninja_log").exists():
        shutil.copy2(primary_build / ".ninja_log", run / "clean.ninja_log")
    if "warm" in args.cases:
        shutil.rmtree(build)
        if not args.recipe:
            measure(run, "warm-configure", configure)
        measure(run, "warm", compile_cmd, env=recipe_env)
    artifacts = build / "Release" if (build / "Release").is_dir() else build
    c_artifacts = c_build if args.recipe or args.c_only else artifacts
    library = next((p for p in c_artifacts.glob("libdatamunge_c.*") if p.suffix in (".so", ".dylib")), None)
    c_edits = {"c", "atomic-c"}
    checks_source_edits = bool(c_edits.intersection(args.cases))
    if checks_source_edits and library is None:
        sys.exit("the C edit probe requires a shared core")
    probe = None
    expected_status = "ok"
    if library is not None and (args.c_only or checks_source_edits):
        probe = run / "probe"
        probe_source = probe.with_suffix(".c")
        probe_source.write_text(
            '#include <stdio.h>\n#include <datamunge/base/status.h>\n'
            'int main(void) { return puts(datamunge_status_name(DATAMUNGE_OK)) < 0; }\n'
        )
        compiler = cached_options(c_build)["CMAKE_C_COMPILER"]
        subprocess.run([compiler, str(probe_source), "-I", str(source / "include"),
                        "-L", str(c_artifacts), "-ldatamunge_c",
                        "-Wl,-rpath," + str(c_artifacts), "-o", str(probe)], check=True)
        if output(str(probe)) != expected_status:
            raise RuntimeError("Fresh C library failed the native probe")
    edits = {"c": ("src/datamunge/base/status.c", 'return "ok";', 'return "bench-%d";'),
             "cpp": ("src/datamunge/algorithms/addition_chain.cpp", "return out;", "return out + %d;"),
             "header": ("include/datamunge/base/status.h", "DATAMUNGE_UNDERFLOW_ERROR = 11",
                        "DATAMUNGE_UNDERFLOW_ERROR = 1%d1")}
    samples = {}
    revisions = {}
    for case in args.cases:
        if case == "warm":
            continue
        repeats = 1 if case == "header" and not args.c_only else args.repeat_short
        for i in range(1, repeats + 1):
            command = compile_cmd
            edit = "c" if case == "atomic-c" else case
            if edit in edits:
                filename, original, changed = edits[edit]
                path = source / filename
                previous = revisions.get(edit, 0)
                revision = previous + 1
                token = changed % previous if previous else original
                content = path.read_text()
                if token not in content:
                    raise ValueError(f"Edit fixture changed in {filename}")
                content = content.replace(token, changed % revision, 1)
                if case == "atomic-c":
                    replacement = path.with_suffix(".c.tmp")
                    replacement.write_text(content)
                    replacement.replace(path)
                else:
                    path.write_text(content)
                revisions[edit] = revision
                if edit == "c":
                    expected_status = f"bench-{revision}"
            elif case == "link":
                directory, pattern = (c_artifacts, "libdatamunge_c.*") if args.c_only else (artifacts, "libdatamunge_cpp.*")
                next(p for p in directory.glob(pattern) if p.suffix in (".so", ".dylib", ".a") and not p.is_symlink()).unlink()
            elif case in ("clean", "rebuild"):
                recipe = "clean-build" if case == "clean" else "rebuild"
                command = [*compile_cmd[:-1], recipe]
            row = measure(run, f"{case}-{i}", command, env=recipe_env)
            samples.setdefault(case, []).append(row["seconds"])
            if args.c_only:
                expected = {
                    "clean": (fresh["compiled"], 1),
                    "rebuild": (fresh["compiled"], 1),
                    "noop": (0, 0),
                    "c": (1, 1),
                    "atomic-c": (1, 1),
                    "link": (0, 1),
                }
                count = row["compiled"], row["linked"]
                if case in expected and count != expected[case]:
                    raise RuntimeError(f"{case} ran {count[0]} compiles and {count[1]} links, "
                                       f"expected {expected[case]}. See {run / (row['case'] + '.log')}")
                if case == "header" and (count[0] < 2 or count[1] != 1):
                    raise RuntimeError(f"Common-header edit failed to rebuild dependent objects. "
                                       f"See {run / (row['case'] + '.log')}")
            if probe is not None and output(str(probe)) != expected_status:
                raise RuntimeError(f"{case} produced a C library that failed the native probe")
    if args.c_only:
        for case, times in samples.items():
            print(f"{case:22} {statistics.median(times):8.3f} s median ({len(times)} runs)")
    if args.cache:
        (run / "ccache.txt").write_text(output("ccache", "--show-stats", "--verbose"))
    (run / "disk.txt").write_text(output("du", "-sk", str(build), *([str(run / "ccache")] if args.cache else [])))
    if not args.keep_tree:
        for path in (build, source, run / "ccache"):
            if path.is_dir():
                shutil.rmtree(path)


if __name__ == "__main__":
    main()
