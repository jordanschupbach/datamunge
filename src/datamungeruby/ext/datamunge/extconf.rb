# frozen_string_literal: true

# Builds the MRI extension datamunge/datamunge from the Rosetta-generated C++ parts
# (datamunge_ruby_wrap*.cpp): ext/datamunge/native in a packaged gem, else the repository's src/
# (a git install). The datamunge core is the installed one, found through pkg-config, unless
# DATAMUNGE_USE_SYSTEM_LIB=0: then cmake/BuildBundledCore.cmake builds it from source
# (DATAMUNGE_SOURCE_DIR, default the repository holding this file) and it is linked statically.
require "mkmf"

here = File.expand_path(__dir__)
candidates = [File.join(here, "native"), File.expand_path("../../..", here)]
native = candidates.find do |dir|
  !Dir[File.join(dir, "datamunge_ruby_wrap*.cpp")].empty? &&
    File.file?(File.join(dir, "datamungeruby", "rosetta", "bindings.hpp"))
end
abort "datamunge: no generated sources (datamunge_ruby_wrap*.cpp) in #{candidates.join(' or ')}" unless native

if ENV["DATAMUNGE_USE_SYSTEM_LIB"] == "0"
  source = ENV["DATAMUNGE_SOURCE_DIR"] || File.expand_path("../../../..", here)
  helper = File.join(source, "cmake", "BuildBundledCore.cmake")
  abort "datamunge: self-contained mode needs the datamunge sources (DATAMUNGE_SOURCE_DIR); #{helper} not found" unless File.file?(helper)
  prefix = File.expand_path("datamunge-core")
  system("cmake", "-DDATAMUNGE_SOURCE_DIR=#{source}", "-DDATAMUNGE_CORE_PREFIX=#{prefix}", "-P", helper) ||
    abort("datamunge: building the bundled core failed")
  ENV["PKG_CONFIG_PATH"] = File.join(prefix, "lib", "pkgconfig")
end

pkg_config("datamunge") ||
  abort("datamunge: the datamunge C++ library was not found through pkg-config (datamunge.pc on PKG_CONFIG_PATH); " \
        "install it, or set DATAMUNGE_USE_SYSTEM_LIB=0 to build it from source")
unless ENV["DATAMUNGE_USE_SYSTEM_LIB"] == "0"
  # The installed core is a shared library, usually outside the loader's default path.
  libdir = `pkg-config --variable=libdir datamunge`.strip
  $LDFLAGS << " -Wl,-rpath,#{libdir}" unless libdir.empty? || RbConfig::CONFIG["host_os"] =~ /mswin|mingw/
end

$CXXFLAGS << " -std=c++23"
$INCFLAGS << " -I#{native}"
$srcs = Dir[File.join(native, "datamunge_ruby_wrap*.cpp")].map { |f| File.basename(f) }.sort
$VPATH << native
create_makefile("datamunge/datamunge")
