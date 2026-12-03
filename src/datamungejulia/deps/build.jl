# Pkg.build (run by Pkg.add): builds the native library deps/datamunge.<dlext>, which
# src/Datamunge.jl loads, from the Rosetta-generated C++ parts in native/ with CMake (CMakeLists.txt
# beside deps/; a C++23 compiler is required). The datamunge core is the installed one (pkg-config
# or its CMake package) unless DATAMUNGE_USE_SYSTEM_LIB=0, which builds it from source
# (DATAMUNGE_SOURCE_DIR, a datamunge checkout) and links it into the library.
const PACKAGE = dirname(@__DIR__)
const BUILD = joinpath(@__DIR__, "build")
const LIBRARY = "datamunge." * Base.Libc.Libdl.dlext

cmake = get(ENV, "CMAKE", "cmake")
system = get(ENV, "DATAMUNGE_USE_SYSTEM_LIB", "1") == "0" ? "OFF" : "ON"
Sys.which(cmake) === nothing && error("Datamunge: CMake (>= 3.16) is required to build the native library")
run(`$cmake -S $PACKAGE -B $BUILD -DCMAKE_BUILD_TYPE=Release -DDATAMUNGE_USE_SYSTEM_LIB=$system`)
run(`$cmake --build $BUILD --parallel`)

built = String[]
for (root, _, files) in walkdir(BUILD), file in files
    file == LIBRARY && push!(built, joinpath(root, file))
end
isempty(built) && error("Datamunge: the build produced no $LIBRARY")
cp(first(built), joinpath(@__DIR__, LIBRARY); force = true)
@info "Datamunge: built $(joinpath(@__DIR__, LIBRARY))"
