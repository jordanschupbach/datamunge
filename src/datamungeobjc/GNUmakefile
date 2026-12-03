# GNUstep-make package of the Rosetta-generated Objective-C binding (see plans/native-packaging.md):
#   make && make install          (GNUSTEP_INSTALLATION_DOMAIN=USER|LOCAL|SYSTEM as usual)
# The Objective-C classes become the GNUstep library libDM (headers in <DM/DM.h>); their C ABI part,
# libdatamunge_objc, is built first with CMake (CMakeLists.txt, from the generated parts in native/ or the
# repository's src/) against the installed datamunge library (pkg-config), or, with
# DATAMUNGE_USE_SYSTEM_LIB=0, the core built from DATAMUNGE_SOURCE_DIR and linked in. It is installed beside
# libDM. Programs: `ADDITIONAL_OBJC_LIBS += -lDM` in a GNUstep-make tool, or
# `clang $(gnustep-config --objc-flags) -fobjc-arc program.m -lDM $(gnustep-config --base-libs)`.
ifeq ($(GNUSTEP_MAKEFILES),)
  GNUSTEP_MAKEFILES := $(shell gnustep-config --variable=GNUSTEP_MAKEFILES 2>/dev/null)
endif
ifeq ($(GNUSTEP_MAKEFILES),)
  $(error GNUstep-make not found: source GNUstep.sh or put gnustep-config on PATH)
endif

include $(GNUSTEP_MAKEFILES)/common.make

PACKAGE_NAME = datamunge
VERSION = 0.0.1

NATIVE_BUILD = build/native
NATIVE_LIBRARY = $(NATIVE_BUILD)/libdatamunge_objc$(SHARED_LIBEXT)
ifeq ($(DATAMUNGE_USE_SYSTEM_LIB),0)
  NATIVE_SYSTEM_LIB = OFF
else
  NATIVE_SYSTEM_LIB = ON
endif

LIBRARY_NAME = libDM
libDM_OBJC_FILES = objc/DM.m
libDM_HEADER_FILES_DIR = objc
libDM_HEADER_FILES = DM.h
libDM_HEADER_FILES_INSTALL_DIR = DM
ADDITIONAL_OBJCFLAGS += -fobjc-arc -fobjc-arc-exceptions -fblocks
libDM_LIBRARIES_DEPEND_UPON = -L$(NATIVE_BUILD) -ldatamunge_objc $(FND_LIBS) $(OBJC_LIBS) $(SYSTEM_LIBS)
# libDM finds libdatamunge_objc beside it, wherever the domain's Libraries directory is.
libDM_LDFLAGS = -Wl,-rpath,'$$ORIGIN'

include $(GNUSTEP_MAKEFILES)/library.make

before-all:: $(NATIVE_LIBRARY)

$(NATIVE_LIBRARY):
	cmake -S . -B $(NATIVE_BUILD) -DCMAKE_BUILD_TYPE=Release -DDATAMUNGE_USE_SYSTEM_LIB=$(NATIVE_SYSTEM_LIB)
	cmake --build $(NATIVE_BUILD) --target datamunge_objc --parallel

after-install::
	$(INSTALL_PROGRAM) -m 0755 $(NATIVE_LIBRARY) $(GNUSTEP_LIBRARIES)/

after-uninstall::
	rm -f $(GNUSTEP_LIBRARIES)/libdatamunge_objc$(SHARED_LIBEXT)

after-clean::
	rm -rf $(NATIVE_BUILD)
