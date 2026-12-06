"""Install the pinned Windows TinyCC snapshot with host SDK import definitions.

Invoked by shly's project-local recipe callback. MSVC is needed only to bootstrap
the compiler; subsequent library builds use TinyCC and the Windows UCRT.
"""
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

from native_build import activate_msvc

REVISION = "79ba990875c3c316f8cd06672896063e38f40887"
SHA256 = "6948d1b05a426c4b1f0c47b4cb92fab1b698e7db92064ce6fb275cbd523fbd15"


def install(prefix):
    if os.name != "nt" or platform.machine().lower() not in ("amd64", "x86_64"):
        raise RuntimeError("The project TinyCC package currently supports x64 Windows only.")
    activate_msvc()
    with tempfile.TemporaryDirectory(prefix="datamunge-tinycc-") as temporary:
        work = Path(temporary)
        archive = work / "source.zip"
        print(f"Building pinned TinyCC {REVISION[:12]} for Windows...", file=sys.stderr)
        urllib.request.urlretrieve(f"https://codeload.github.com/TinyCC/tinycc/zip/{REVISION}", archive)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
            raise RuntimeError("TinyCC source archive SHA-256 mismatch.")
        with zipfile.ZipFile(archive) as source:
            for entry in source.infolist():
                if not (work / entry.filename).resolve().is_relative_to(work.resolve()):
                    raise RuntimeError("Unsafe path in TinyCC archive.")
            source.extractall(work)
        source = work / f"tinycc-{REVISION}"
        windows = source / "win32"
        log = work / "bootstrap.log"
        with log.open("w") as output:
            result = subprocess.run([os.environ.get("COMSPEC", "cmd.exe"), "/d", "/c",
                                     "build-tcc.bat", "-c", "cl", "-t", "x86_64"],
                                    cwd=windows, stdout=output, stderr=subprocess.STDOUT)
        if result.returncode:
            print(log.read_text(errors="replace"), file=sys.stderr)
            raise RuntimeError("TinyCC bootstrap failed.")
        destination = prefix / "lib/tinycc"
        destination.mkdir(parents=True, exist_ok=True)
        for directory in ("include", "lib", "libtcc"):
            shutil.copytree(windows / directory, destination / directory)
        for filename in ("tcc.exe", "libtcc.dll"):
            shutil.copy2(windows / filename, destination / filename)
        shutil.copy2(source / "COPYING", destination / "COPYING")
        # The bundled .def files describe an old Windows SDK. Derive complete
        # import definitions from this host without copying system DLLs.
        for library in ("kernel32", "advapi32", "ucrtbase"):
            subprocess.run([str(destination / "tcc.exe"), "-impdef",
                            str(Path(os.environ["SystemRoot"]) / "System32" / f"{library}.dll"),
                            "-o", str(destination / "lib" / f"{library}.def")], check=True,
                           stdout=sys.stderr, stderr=sys.stderr)
        (prefix / "bin").mkdir(exist_ok=True)
        for name in ("tinycc", "tcc"):
            (prefix / "bin" / f"{name}.cmd").write_text(
                '@echo off\n@"%~dp0..\\lib\\tinycc\\tcc.exe" %*\n@exit /b %errorlevel%\n')
        (destination / "SOURCE_REVISION").write_text(REVISION + "\n")


if __name__ == "__main__":
    try:
        install(Path(sys.argv[1]).resolve())
    except (RuntimeError, OSError, subprocess.CalledProcessError) as error:
        print(error, file=sys.stderr)
        raise SystemExit(1) from None
