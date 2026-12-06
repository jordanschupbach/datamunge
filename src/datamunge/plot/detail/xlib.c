/** @file xlib.c
 *  @brief Lazily binds the Xlib functions used by the interactive plot viewer.
 */
#include "xlib.h"
#include <stddef.h>

#ifndef _WIN32
#include "../../base/platform/dl.h"
#include "../../base/platform/thread.h"

#include <datamunge/base/text.h>

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/** @brief One-time flag for the immutable Xlib table and failure state. */
static datamunge_once xlib_once = DATAMUNGE_ONCE_INIT;
/** @brief Xlib entry points, published only after every required symbol has been resolved. */
static datamunge_xlib_Api functions;
/** @brief Status returned by the first library search. */
static datamunge_status load_status;
/** @brief Process-lifetime error message cached by the first library search. */
static const char* load_error;

/** @brief Attempts one file and records the platform error before trying another name. */
static void* try_library(const char* name, datamunge_text_buffer* errors) {
  if (!name || !*name) return NULL;
  void* handle = datamunge_dl_try_open(name);
  if (handle) return handle;
  const char* why = datamunge_dl_error();
  datamunge_text_append(errors, datamunge_text_of("\n  "));
  datamunge_text_append(errors, datamunge_text_of(name));
  if (why) {
    datamunge_text_append(errors, datamunge_text_of(": "));
    datamunge_text_append(errors, datamunge_text_of(why));
  }
  return NULL;
}

/** @brief Saves a failure so every caller observes the same search result and full diagnostic. */
static void cache_error(const char* prefix, const char* detail, bool detail_failed) {
  /* The borrowed message lives until process exit. Keep its storage independent
     of the caller's replaceable allocator. */
  const size_t head = strlen(prefix), tail = detail ? strlen(detail) : 0;
  char* message = detail_failed || tail >= SIZE_MAX - head ? NULL : malloc(head + tail + 1);
  if (message) {
    memcpy(message, prefix, head);
    if (tail) memcpy(message + head, detail, tail);
    message[head + tail] = '\0';
    load_error = message;
    load_status = DATAMUNGE_RUNTIME_ERROR;
  } else {
    load_error = "could not allocate the Xlib loader diagnostic";
    load_status = DATAMUNGE_NO_MEMORY;
  }
}

/** @brief Resolves one symbol and casts it to the corresponding ABI signature. */
#define BIND_XLIB(name, result, ...) do {                                                       \
    void (*address)(void) = datamunge_dl_symbol(handle, #name);                                  \
    if (!address) return #name;                                                                 \
    api->name = (result (*)(__VA_ARGS__))address;                                                \
  } while (0)

/** @brief Resolves the complete Xlib API and returns the name of the first missing symbol. */
static const char* bind_functions(void* handle, datamunge_xlib_Api* api) {
  BIND_XLIB(XOpenDisplay, datamunge_xlib_Display*, const char*);
  BIND_XLIB(XCloseDisplay, int, datamunge_xlib_Display*);
  BIND_XLIB(XDefaultScreen, int, datamunge_xlib_Display*);
  BIND_XLIB(XDefaultVisual, datamunge_xlib_Visual*, datamunge_xlib_Display*, int);
  BIND_XLIB(XDefaultDepth, int, datamunge_xlib_Display*, int);
  BIND_XLIB(XRootWindow, datamunge_xlib_Window, datamunge_xlib_Display*, int);
  BIND_XLIB(XBlackPixel, unsigned long, datamunge_xlib_Display*, int);
  BIND_XLIB(XWhitePixel, unsigned long, datamunge_xlib_Display*, int);
  BIND_XLIB(XCreateSimpleWindow, datamunge_xlib_Window, datamunge_xlib_Display*, datamunge_xlib_Window,
      int, int, unsigned int, unsigned int, unsigned int, unsigned long, unsigned long);
  BIND_XLIB(XStoreName, int, datamunge_xlib_Display*, datamunge_xlib_Window, const char*);
  BIND_XLIB(XSelectInput, int, datamunge_xlib_Display*, datamunge_xlib_Window, long);
  BIND_XLIB(XInternAtom, datamunge_xlib_Atom, datamunge_xlib_Display*, const char*, datamunge_xlib_Bool);
  BIND_XLIB(XSetWMProtocols, datamunge_xlib_Status, datamunge_xlib_Display*, datamunge_xlib_Window, datamunge_xlib_Atom*, int);
  BIND_XLIB(XMapWindow, int, datamunge_xlib_Display*, datamunge_xlib_Window);
  BIND_XLIB(XCreateGC, datamunge_xlib_GC, datamunge_xlib_Display*, datamunge_xlib_Drawable, unsigned long, datamunge_xlib_XGCValues*);
  BIND_XLIB(XFreeGC, int, datamunge_xlib_Display*, datamunge_xlib_GC);
  BIND_XLIB(XCreateImage, datamunge_xlib_XImage*, datamunge_xlib_Display*, datamunge_xlib_Visual*,
      unsigned int, int, int, char*, unsigned int, unsigned int, int, int);
  BIND_XLIB(XPutImage, int, datamunge_xlib_Display*, datamunge_xlib_Drawable, datamunge_xlib_GC,
      datamunge_xlib_XImage*, int, int, int, int, unsigned int, unsigned int);
  BIND_XLIB(XFlush, int, datamunge_xlib_Display*);
  BIND_XLIB(XNextEvent, int, datamunge_xlib_Display*, datamunge_xlib_XEvent*);
  BIND_XLIB(XLookupKeysym, datamunge_xlib_KeySym, datamunge_xlib_XKeyEvent*, int);
  return NULL;
}
#undef BIND_XLIB

/** @brief Searches the configured paths and resolves Xlib on the first viewer request. */
static void initialize_xlib(void* context) {
  const char* configured = *(const char* const*)context;
#ifdef DATAMUNGE_X11_LIBRARY
  if (!configured || !*configured) configured = DATAMUNGE_X11_LIBRARY;
#endif
  const char* candidates[] = {getenv("DATAMUNGE_X11_LIBRARY"), configured,
#ifdef __APPLE__
      "libX11.6.dylib", "/opt/X11/lib/libX11.6.dylib", "/usr/X11/lib/libX11.6.dylib"
#else
      "libX11.so.6", "libX11.so"
#endif
  };
  datamunge_text_buffer errors = {0};
  void* handle = NULL;
  for (size_t i = 0; !handle && i < sizeof(candidates) / sizeof(*candidates); ++i)
    handle = try_library(candidates[i], &errors);
  if (!handle)
    cache_error("libX11 could not be loaded (install X11 or set DATAMUNGE_X11_LIBRARY); tried:", errors.data, errors.failed);
  datamunge_text_buffer_free(&errors);
  if (!handle) return;
  /* Xlib keeps process-wide state, so a selected library is retained. */
  const char* missing = bind_functions(handle, &functions);
  if (missing) cache_error("libX11 lacks the symbol ", missing, false);
}
#endif

datamunge_status datamunge_xlib_get(const char* configured, const datamunge_xlib_Api** out, const char** diagnostic) {
  if (diagnostic) *diagnostic = NULL;
  if (!out) {
    const char* message = "Xlib function-table output is required";
    if (diagnostic) *diagnostic = message;
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", message);
  }
  *out = NULL;
#ifdef _WIN32
  (void)configured;
  const char* message = "the interactive X11 viewer is not available on Windows; use save()";
  if (diagnostic) *diagnostic = message;
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "%s", message);
#else
  datamunge_call_once_context(&xlib_once, initialize_xlib, &configured);
  if (load_status != DATAMUNGE_OK) {
    if (diagnostic) *diagnostic = load_error;
    return datamunge_error(load_status, "%s", load_error);
  }
  *out = &functions;
  return DATAMUNGE_OK;
#endif
}
