#!/usr/bin/env node
// Build configuration of the Node-API addon, queried by binding.gyp at configure time
// (`<!@(node setup.js <key>)`), so binding.gyp is static and portable: `npm install` from the
// registry, a tarball or a git checkout configures it for the machine it runs on.
//
// DATAMUNGE_USE_SYSTEM_LIB=1 links an installed libdatamunge found through pkg-config (the nix
// build and `just build-javascript` use it, so the core compiles once). Otherwise the addon is
// self-contained: the core sources shipped in the package compile into it.
//
//   node setup.js sources | c_sources | c_target_type | include_dirs | libraries | library_dirs | ldflags | cflags
//   node setup.js            (prints the whole configuration)
"use strict";
const fs = require("fs");
const path = require("path");
const { execFileSync } = require("child_process");

const root = __dirname;
const rel = (p) => path.relative(root, p).split(path.sep).join("/");
const useSystemLib = process.env.DATAMUNGE_USE_SYSTEM_LIB === "1";

function pkgConfig(...args) {
  try {
    return execFileSync("pkg-config", [...args, "datamunge"], { encoding: "utf8" }).trim();
  } catch (error) {
    throw new Error(
      "DATAMUNGE_USE_SYSTEM_LIB=1 needs the datamunge core on PKG_CONFIG_PATH (pkg-config datamunge failed)",
    );
  }
}

function walk(dir, out = []) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) walk(full, out);
    else out.push(full);
  }
  return out;
}

// Rosetta's generated addon, split into parts (scripts/prebuild_bindings.py javascript).
function addonSources() {
  return fs
    .readdirSync(path.join(root, "src"))
    .filter((name) => /^datamunge_js_wrap(_\d+)?\.cpp$/.test(name))
    .sort()
    .map((name) => `src/${name}`);
}

// The same core sources as CMake with the optional native data assets off (the dataset
// preparation adapters need nlohmann_json, and HDF5 for depth/style).
function coreSources(extension) {
  return walk(path.join(root, "src", "datamunge"))
    .filter((p) => p.endsWith(extension) && !/[\\/]datasets[\\/]preparation[\\/]/.test(p))
    .map(rel)
    .sort();
}

const config = {
  sources: () => (useSystemLib ? [] : coreSources(".cpp")).concat(addonSources()),
  // The C core (plans/c-port.md) builds as its own static library: a unit's x.c and x.cpp
  // would otherwise both compile to x.o in the addon target.
  c_sources: () => (useSystemLib ? [] : coreSources(".c")),
  c_target_type: () => [useSystemLib ? "none" : "static_library"],
  // src/ resolves the wrappers' "datamungejs/rosetta/bindings.hpp".
  include_dirs: () => [useSystemLib ? pkgConfig("--variable=includedir") : "include", "src"],
  // advapi32: the C core's OS entropy (RtlGenRandom) on Windows.
  libraries: () => (useSystemLib ? ["-ldatamunge_cpp", "-ldatamunge_c"] : process.platform === "win32" ? ["advapi32.lib"] : []),
  library_dirs: () => (useSystemLib ? [pkgConfig("--variable=libdir")] : []),
  ldflags: () => (useSystemLib && process.platform !== "win32" ? [`-Wl,-rpath,${pkgConfig("--variable=libdir")}`] : []),
  // The CAD kernel needs individually rounded floating-point operations (as in CMake).
  cflags: () => (useSystemLib ? [] : ["-ffp-contract=off"]),
};

const key = process.argv[2];
if (key) {
  if (!config[key]) {
    console.error(`setup.js: unknown key ${key}; expected one of ${Object.keys(config).join(", ")}`);
    process.exit(2);
  }
  // gyp splits `<!@(...)` output on whitespace.
  process.stdout.write(config[key]().join(" "));
} else {
  for (const [name, value] of Object.entries(config)) {
    const items = value();
    console.log(`${name}: ${items.length > 6 ? `${items.length} entries` : items.join(" ")}`);
  }
}
