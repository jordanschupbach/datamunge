# Built by Octave's `pkg install` (see plans/native-packaging.md): compiles the Rosetta-generated C++
# parts (datamunge_octave_wrap*.cpp, C++23) with mkoctfile into __datamunge__.oct, which the classdef
# package +datamunge calls. It links the installed datamunge C++ library (pkg-config datamunge) unless
# DATAMUNGE_USE_SYSTEM_LIB=0, which builds it from the checkout in DATAMUNGE_SOURCE_DIR
# (cmake/BuildBundledCore.cmake) and links it statically.
MKOCTFILE ?= mkoctfile
SOURCES := $(sort $(wildcard datamunge_octave_wrap*.cpp))
OBJECTS := $(SOURCES:.cpp=.o)

ifeq ($(DATAMUNGE_USE_SYSTEM_LIB),0)
CORE_PREFIX := $(CURDIR)/datamunge-core
export PKG_CONFIG_PATH := $(CORE_PREFIX)/lib/pkgconfig
CORE_STAMP := $(CORE_PREFIX)/lib/pkgconfig/datamunge.pc
CORE_LIBS = $(shell pkg-config --static --libs datamunge)
else
CORE_STAMP :=
CORE_LIBS = $(shell pkg-config --libs datamunge) -Wl,-rpath,$(shell pkg-config --variable=libdir datamunge)
endif

CXXFLAGS_OCT := $(shell $(MKOCTFILE) -p CXXFLAGS) -std=c++23 -O1

all: __datamunge__.oct

$(CORE_PREFIX)/lib/pkgconfig/datamunge.pc:
	@test -n "$(DATAMUNGE_SOURCE_DIR)" || { echo "datamunge: DATAMUNGE_USE_SYSTEM_LIB=0 needs DATAMUNGE_SOURCE_DIR (a datamunge checkout)" >&2; exit 1; }
	cmake -DDATAMUNGE_SOURCE_DIR="$(DATAMUNGE_SOURCE_DIR)" -DDATAMUNGE_CORE_PREFIX="$(CORE_PREFIX)" \
	  -P "$(DATAMUNGE_SOURCE_DIR)/cmake/BuildBundledCore.cmake"

%.o: %.cpp $(CORE_STAMP)
	@pkg-config --exists datamunge || { echo "datamunge: pkg-config cannot find datamunge (datamunge.pc on PKG_CONFIG_PATH)" >&2; exit 1; }
	CXXFLAGS="$(CXXFLAGS_OCT)" $(MKOCTFILE) -c $(shell pkg-config --cflags-only-I datamunge) -I. $< -o $@

__datamunge__.oct: $(OBJECTS)
	$(MKOCTFILE) -o $@ $(OBJECTS) $(CORE_LIBS)

clean:
	rm -f $(OBJECTS) __datamunge__.oct

.PHONY: all clean
