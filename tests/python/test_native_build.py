"""Regression checks for cached configure options and editor database invalidation."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


pytestmark = pytest.mark.skipif(
    os.name != "posix" or not all(shutil.which(tool) for tool in ("cmake", "make", "cc", "c++")),
    reason="the Nix recipe uses a POSIX native toolchain",
)

DRIVER = Path(__file__).resolve().parents[2] / "scripts/native_build.py"


def test_incremental_build(tmp_path):
    (tmp_path / "CMakeLists.txt").write_text(
        'cmake_minimum_required(VERSION 3.16)\nproject(probe C CXX)\n'
        'set(CMAKE_EXPORT_COMPILE_COMMANDS ON)\nfile(GLOB sources CONFIGURE_DEPENDS "*.c")\n'
        'add_executable(probe ${sources})\noption(SWITCH "enable switch" OFF)\n'
        'if(SWITCH)\n  target_compile_definitions(probe PRIVATE SWITCH)\nendif()\n'
        'if(BROKEN)\n  message(FATAL_ERROR "broken configure")\nendif()\n'
    )
    (tmp_path / "probe.c").write_text("int main(void) {\n#ifdef SWITCH\nreturn 7;\n#else\nreturn 0;\n#endif\n}\n")
    env = dict(os.environ, DATAMUNGE_BUILD_PROFILE="baseline", DATAMUNGE_BUILD_ROOT="build",
               CMAKE_GENERATOR="Unix Makefiles", DATAMUNGE_CMAKE_ARGS="")
    db = tmp_path / "compile_commands.json"

    def build():
        subprocess.run([sys.executable, DRIVER, "--jobs", "2"], check=True, cwd=tmp_path, env=env)
        return {Path(entry["file"]).name for entry in json.loads(db.read_text())}

    assert build() == {"probe.c"}
    original = db.stat().st_mtime_ns
    assert build() == {"probe.c"}
    assert db.stat().st_mtime_ns == original

    extra = tmp_path / "extra.c"
    extra.write_text("int extra(void) { return 1; }\n")
    other = tmp_path / "build/binding/compile_commands.json"
    other.parent.mkdir()
    other.write_text('[{"file":"binding.cpp","directory":".","command":"c++ -c binding.cpp"}]')
    assert build() == {"probe.c", "extra.c", "binding.cpp"}
    extra.unlink()
    other.unlink()
    assert build() == {"probe.c"}

    env["DATAMUNGE_CMAKE_ARGS"] = "-DSWITCH=ON"
    build()
    assert subprocess.run([tmp_path / "build/probe"]).returncode == 7
    env["DATAMUNGE_CMAKE_ARGS"] = ""
    build()
    assert subprocess.run([tmp_path / "build/probe"]).returncode == 0

    env["DATAMUNGE_CMAKE_ARGS"] = "-DBROKEN=ON -DSWITCH=ON"
    with pytest.raises(subprocess.CalledProcessError):
        build()
    env["DATAMUNGE_CMAKE_ARGS"] = ""
    build()
    assert subprocess.run([tmp_path / "build/probe"]).returncode == 0


def test_optional_tool_fallback(tmp_path, monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location("native_build", DRIVER)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    (tmp_path / "CMakeLists.txt").write_text(
        'cmake_minimum_required(VERSION 3.16)\nproject(probe C CXX)\n'
        'set(CMAKE_EXPORT_COMPILE_COMMANDS ON)\nadd_library(probe probe.c)\n'
    )
    (tmp_path / "probe.c").write_text("int probe(void) { return 42; }\n")
    monkeypatch.chdir(tmp_path)
    real_which = shutil.which
    monkeypatch.setattr(driver.shutil, "which", lambda name: (
        None if name in ("ninja", "ccache", "ld.mold") else real_which(name)))
    for key in ("CMAKE_GENERATOR", "CMAKE_C_COMPILER_LAUNCHER", "CMAKE_CXX_COMPILER_LAUNCHER",
                "CMAKE_LINKER_TYPE", "DATAMUNGE_CMAKE_ARGS", "DATAMUNGE_BUILD_ROOT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("DATAMUNGE_BUILD_PROFILE", "fast")
    monkeypatch.setenv("CCACHE_NAMESPACE", "fixture")
    monkeypatch.setattr(sys, "argv", [str(DRIVER), "--jobs", "2"])
    driver.main()
    cache = driver.cached_options(tmp_path / "build")
    assert cache["CMAKE_GENERATOR"] == "Unix Makefiles"
    assert cache["CMAKE_C_COMPILER_LAUNCHER"] == cache["CMAKE_CXX_COMPILER_LAUNCHER"] == ""
    assert cache["CMAKE_LINKER_TYPE"] == "DEFAULT"
    assert (tmp_path / "build/libprobe.a").is_file()
