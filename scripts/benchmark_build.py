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
import subprocess
import sys
import threading
import tempfile
import time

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
    stages = re.findall(r"^(configure|build|compilation database|CTest) ([0-9.]+) seconds$", content, re.MULTILINE)
    if stages:
        row["stage_seconds"] = {stage: float(seconds) for stage, seconds in stages}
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT, help="core source tree to snapshot")
    parser.add_argument("--jobs", type=int, default=20)
    parser.add_argument("--generator", default="Unix Makefiles")
    parser.add_argument("--recipe", action="store_true", help="time each case through just build, including Nix shell entry")
    parser.add_argument("--cache", action="store_true", help="use a new private ccache directory")
    parser.add_argument("--cases", nargs="+", choices=("noop", "c", "cpp", "header", "link", "warm"),
                        default=["noop", "c", "cpp", "header", "link"])
    parser.add_argument("--repeat-short", type=int, default=1)
    parser.add_argument("--keep-tree", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "output/build-timing")
    parser.add_argument("cmake_args", nargs="*", help="extra configure arguments after --")
    args = parser.parse_args()
    if args.jobs < 1 or args.repeat_short < 1:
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
    run = Path(tempfile.mkdtemp(dir=args.output.resolve(), prefix="run-"))
    print(run, flush=True)
    source, build = run / "source", run / "build"
    if args.recipe:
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
    configure = ["cmake", "-S", str(source), "-B", str(build), "-G", args.generator,
                 "-DCMAKE_BUILD_TYPE=Release", "-DDATAMUNGE_ENABLE_DATA_ASSETS=ON",
                 "-DDATAMUNGE_ENABLE_HDF5=ON", "-DDATAMUNGE_ENABLE_ARROW=OFF"]
    launcher = "ccache" if args.cache else ""
    for language in ("C", "CXX"):
        configure.append(f"-DCMAKE_{language}_COMPILER_LAUNCHER={launcher}")
    if args.cache:
        for key in list(os.environ):
            if key.startswith("CCACHE_"):
                del os.environ[key]
        os.environ["CCACHE_DIR"] = str(run / "ccache")
        os.environ["CCACHE_CONFIGPATH"] = os.devnull
        os.environ["CCACHE_REMOTE_STORAGE"] = ""
    configure += args.cmake_args
    compile_cmd = ["cmake", "--build", str(build), "--config", "Release", "--parallel", str(args.jobs)]
    meta = dict(revision=output("git", "-C", str(ROOT), "rev-parse", "HEAD"),
                lock=hashlib.sha256((ROOT / "flake.lock").read_bytes()).hexdigest(),
                platform=platform.platform(), jobs=args.jobs, cmake=output("cmake", "--version"),
                recipe=args.recipe, recipe_flake="disposable checkout" if args.recipe else None,
                configure=configure, page_cache="uncontrolled", load_average=os.getloadavg())
    meta["workflow_sha256"] = {
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        for name in ("flake.nix", "justfile", "scripts/native_build.py", "scripts/benchmark_build.py")
    }
    meta["tools"] = {
        name: {"path": path, "version": output(path, "--version").splitlines()[0]}
        for name in ("cmake", "make", "ninja", "ccache", "ld", "ld.mold")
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
    if args.recipe:
        (source / "scripts").mkdir(exist_ok=True)
        shutil.copy2(ROOT / "scripts/native_build.py", source / "scripts")
        subprocess.run(["git", "-C", str(source), "add", "-A", "--", *CORE, "scripts/native_build.py"], check=True)
        compile_cmd = ["just", "--justfile", str(source / "justfile"), "--working-directory", str(source),
                       f"JOBS={args.jobs}", "build"]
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
    measure(run, "clean", compile_cmd, env=recipe_env)
    shutil.copy2(build / "CMakeCache.txt", run)
    for compiler in build.glob("CMakeFiles/*/CMake*Compiler.cmake"):
        if compiler.name in ("CMakeCCompiler.cmake", "CMakeCXXCompiler.cmake"):
            shutil.copy2(compiler, run)
    if (build / ".ninja_log").exists():
        shutil.copy2(build / ".ninja_log", run / "clean.ninja_log")
    if "warm" in args.cases:
        shutil.rmtree(build)
        if not args.recipe:
            measure(run, "warm-configure", configure)
        measure(run, "warm", compile_cmd, env=recipe_env)
    # Probe the library in a fresh process so dlopen never reuses the old image.
    artifacts = build / "Release" if (build / "Release").is_dir() else build
    library = next((p for p in artifacts.glob("libdatamunge_c.*") if p.suffix in (".so", ".dylib")), None)
    if "c" in args.cases and library is None:
        sys.exit("the C edit probe requires a shared core")
    probe = ("import ctypes,sys; f=ctypes.CDLL(sys.argv[1]).datamunge_status_name; "
             "f.restype=ctypes.c_char_p; print(f(0).decode())")
    edits = {"c": ("src/datamunge/base/status.c", 'return "ok";', 'return "bench-%d";'),
             "cpp": ("src/datamunge/algorithms/addition_chain.cpp", "return out;", "return out + %d;"),
             "header": ("include/datamunge/base/status.h", "DATAMUNGE_UNDERFLOW_ERROR = 11",
                        "DATAMUNGE_UNDERFLOW_ERROR = 1%d1")}
    for case in args.cases:
        if case == "warm":
            continue
        repeats = 1 if case == "header" else args.repeat_short
        for i in range(1, repeats + 1):
            if case in edits:
                filename, original, changed = edits[case]
                path = source / filename
                token = original if i == 1 else changed % (i - 1)
                content = path.read_text()
                if token not in content:
                    raise ValueError(f"Edit fixture changed in {filename}")
                path.write_text(content.replace(token, changed % i, 1))
            elif case == "link":
                next(p for p in artifacts.glob("libdatamunge.*") if p.is_file() and not p.is_symlink()).unlink()
            measure(run, f"{case}-{i}", compile_cmd, env=recipe_env)
            if case == "c" and output(sys.executable, "-c", probe, str(library)) != f"bench-{i}":
                raise RuntimeError("Rebuilt C library returned stale code")
    if args.cache:
        (run / "ccache.txt").write_text(output("ccache", "--show-stats", "--verbose"))
    (run / "disk.txt").write_text(output("du", "-sk", str(build), *([str(run / "ccache")] if args.cache else [])))
    if not args.keep_tree:
        for path in (build, source, run / "ccache"):
            if path.is_dir():
                shutil.rmtree(path)


if __name__ == "__main__":
    main()
