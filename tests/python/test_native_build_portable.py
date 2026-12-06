"""Native driver checks that run on Windows as well as POSIX, without pytest."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


DRIVER = Path(__file__).resolve().parents[2] / "scripts/native_build.py"
SPEC = importlib.util.spec_from_file_location("native_build", DRIVER)
driver = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(driver)


class NativeBuildPortableTests(unittest.TestCase):
    def test_merge_prunes_and_preserves_incremental_database(self):
        with tempfile.TemporaryDirectory() as temp:
            # merge_commands publishes into the process working directory.
            previous = Path(os.getcwd())
            try:
                os.chdir(temp)
                root = Path("build")
                for name in ("active", "binding", "CMakeFiles/hidden", "datamunge-benchmark-hidden"):
                    directory = root / name
                    directory.mkdir(parents=True)
                    (directory / "compile_commands.json").write_text(json.dumps([{"file": name}]))
                with driver.locked(root / ".lock"):
                    driver.merge_commands(root, root / "active")
                dest = Path("compile_commands.json")
                self.assertEqual(json.loads(dest.read_text()), [{"file": "active"}, {"file": "binding"}])
                modified = dest.stat().st_mtime_ns
                driver.merge_commands(root, root / "active")
                self.assertEqual(dest.stat().st_mtime_ns, modified)
            finally:
                os.chdir(previous)

    def test_cache_accepts_cmake_path_separators(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            source = directory / "source"
            source.mkdir()
            (directory / "CMakeCache.txt").write_text(f"CMAKE_HOME_DIRECTORY:INTERNAL={source.as_posix()}\n")
            self.assertEqual(driver.select_directory(directory, {}, "", source), directory)

    def test_lock_blocks_another_process_and_releases(self):
        with tempfile.TemporaryDirectory() as temp:
            lock = Path(temp) / ".lock"
            done = Path(temp) / "done"
            program = (
                "import importlib.util, pathlib, sys; "
                "s=importlib.util.spec_from_file_location('driver',sys.argv[1]); "
                "d=importlib.util.module_from_spec(s); s.loader.exec_module(d); "
                "\nwith d.locked(pathlib.Path(sys.argv[2])): pathlib.Path(sys.argv[3]).touch()\n"
            )
            with driver.locked(lock):
                child = subprocess.Popen([sys.executable, "-c", program, str(DRIVER), str(lock), str(done)])
                try:
                    with self.assertRaises(subprocess.TimeoutExpired):
                        child.wait(timeout=0.5)
                    self.assertFalse(done.exists())
                except BaseException:
                    child.kill()
                    child.wait()
                    raise
            try:
                self.assertEqual(child.wait(timeout=10), 0)
                self.assertTrue(done.exists())
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait()

    @unittest.skipUnless(shutil.which("cmake") and shutil.which("ninja"), "requires CMake and Ninja")
    def test_real_clean_build_without_cache(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "CMakeLists.txt").write_text(
                'cmake_minimum_required(VERSION 3.21)\nproject(probe C)\n'
                'set(CMAKE_EXPORT_COMPILE_COMMANDS ON)\n'
                'file(WRITE "${CMAKE_BINARY_DIR}/cache-disabled" "$ENV{CCACHE_DISABLE}")\n'
                'add_executable(probe probe.c)\n'
            )
            (root / "probe.c").write_text("int main(void) { return 0; }\n")
            env = dict(os.environ, CMAKE_GENERATOR="Ninja", DATAMUNGE_BUILD_ROOT="build",
                       DATAMUNGE_CMAKE_ARGS="", DATAMUNGE_BUILD_PROFILE="baseline")
            command = [sys.executable, str(DRIVER), "--c-only", "--clean-first", "--no-cache", "--jobs", "2"]
            for _ in range(2):
                subprocess.run(command, cwd=root, env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            build = root / "build/c"
            self.assertEqual((build / "cache-disabled").read_text(), "1")
            self.assertFalse(list(build.glob("native-*")))
            self.assertEqual(subprocess.run([build / ("probe.exe" if os.name == "nt" else "probe")]).returncode, 0)
            self.assertEqual(len(json.loads((root / "compile_commands.json").read_text())), 1)


if __name__ == "__main__":
    unittest.main()
