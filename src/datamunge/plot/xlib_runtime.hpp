#pragma once

/// @file xlib_runtime.hpp
/// @brief Run-time binding to libX11 for the interactive plot viewer (internal).
///
/// The viewer needs neither X11 headers at build time nor libX11 at link time: the library is
/// opened with dlopen() the first time a plot is shown. Hosts without X11 still load
/// libdatamunge; only Plot::show()/RLayout::show() report that X11 is unavailable.
///
/// The declarations below mirror the Xlib client ABI (X11/Xlib.h, X11/Xutil.h, X11/X.h and
/// X11/keysymdef.h, X11R6 and later). Only the members and constants the viewer reads are
/// named; every struct keeps the original field order and types so the layout is identical.
///
/// Library search order: the DATAMUNGE_X11_LIBRARY environment variable, the
/// DATAMUNGE_X11_LIBRARY compile definition (CMake cache variable of the same name), then the
/// platform's usual sonames through the dynamic loader.

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif

namespace datamunge::plot_detail::xlib {

// ---- X11/X.h, X11/Xlib.h scalar types -------------------------------------------------------
using XID = unsigned long;
using Window = XID;
using Drawable = XID;
using KeySym = XID;
using Atom = unsigned long;
using Time = unsigned long;
using Bool = int;
using Status = int;

struct Display;  ///< opaque; accessed only through functions (XDefaultScreen, ...)
struct XGC;
using GC = XGC*;

/// X11/Xlib.h `Visual`.
struct Visual {
  void*         ext_data;
  unsigned long visualid;
  int           c_class;
  unsigned long red_mask;
  unsigned long green_mask;
  unsigned long blue_mask;
  int           bits_per_rgb;
  int           map_entries;
};

/// X11/Xlib.h `XImage`, including its per-image function table (used by XPutPixel and
/// XDestroyImage, which are macros over it in Xutil.h).
struct XImage {
  int           width;
  int           height;
  int           xoffset;
  int           format;
  char*         data;
  int           byte_order;
  int           bitmap_unit;
  int           bitmap_bit_order;
  int           bitmap_pad;
  int           depth;
  int           bytes_per_line;
  int           bits_per_pixel;
  unsigned long red_mask;
  unsigned long green_mask;
  unsigned long blue_mask;
  char*         obdata;
  struct Funcs {
    XImage* (*create_image)(Display*, Visual*, unsigned int, int, int, char*, unsigned int, unsigned int, int,
                            int);
    int (*destroy_image)(XImage*);
    unsigned long (*get_pixel)(XImage*, int, int);
    int (*put_pixel)(XImage*, int, int, unsigned long);
    XImage* (*sub_image)(XImage*, int, int, unsigned int, unsigned int);
    int (*add_pixel)(XImage*, long);
  } f;
};

/// X11/Xlib.h `XKeyEvent`.
struct XKeyEvent {
  int           type;
  unsigned long serial;
  Bool          send_event;
  Display*      display;
  Window        window;
  Window        root;
  Window        subwindow;
  Time          time;
  int           x, y;
  int           x_root, y_root;
  unsigned int  state;
  unsigned int  keycode;
  Bool          same_screen;
};

/// X11/Xlib.h `XButtonEvent`.
struct XButtonEvent {
  int           type;
  unsigned long serial;
  Bool          send_event;
  Display*      display;
  Window        window;
  Window        root;
  Window        subwindow;
  Time          time;
  int           x, y;
  int           x_root, y_root;
  unsigned int  state;
  unsigned int  button;
  Bool          same_screen;
};

/// X11/Xlib.h `XConfigureEvent`.
struct XConfigureEvent {
  int           type;
  unsigned long serial;
  Bool          send_event;
  Display*      display;
  Window        event;
  Window        window;
  int           x, y;
  int           width, height;
  int           border_width;
  Window        above;
  Bool          override_redirect;
};

/// X11/Xlib.h `XClientMessageEvent`.
struct XClientMessageEvent {
  int           type;
  unsigned long serial;
  Bool          send_event;
  Display*      display;
  Window        window;
  Atom          message_type;
  int           format;
  union {
    char  b[20];
    short s[10];
    long  l[5];
  } data;
};

/// X11/Xlib.h `XEvent`: every event fits in 24 longs.
union XEvent {
  int                 type;
  XKeyEvent           xkey;
  XButtonEvent        xbutton;
  XConfigureEvent     xconfigure;
  XClientMessageEvent xclient;
  long                pad[24];
};

// ---- X11/X.h constants ----------------------------------------------------------------------
inline constexpr int  False = 0;
inline constexpr int  KeyPress = 2;
inline constexpr int  ButtonPress = 4;
inline constexpr int  Expose = 12;
inline constexpr int  DestroyNotify = 17;
inline constexpr int  ConfigureNotify = 22;
inline constexpr int  ClientMessage = 33;
inline constexpr long KeyPressMask = 1L << 0;
inline constexpr long ButtonPressMask = 1L << 2;
inline constexpr long ExposureMask = 1L << 15;
inline constexpr long StructureNotifyMask = 1L << 17;
inline constexpr unsigned ShiftMask = 1U << 0;
inline constexpr unsigned Button1 = 1U;
inline constexpr int  ZPixmap = 2;

// ---- X11/keysymdef.h ------------------------------------------------------------------------
inline constexpr KeySym XK_0 = 0x0030;
inline constexpr KeySym XK_plus = 0x002b;
inline constexpr KeySym XK_minus = 0x002d;
inline constexpr KeySym XK_equal = 0x003d;
inline constexpr KeySym XK_H = 0x0048;
inline constexpr KeySym XK_J = 0x004a;
inline constexpr KeySym XK_K = 0x004b;
inline constexpr KeySym XK_L = 0x004c;
inline constexpr KeySym XK_Q = 0x0051;
inline constexpr KeySym XK_h = 0x0068;
inline constexpr KeySym XK_j = 0x006a;
inline constexpr KeySym XK_k = 0x006b;
inline constexpr KeySym XK_l = 0x006c;
inline constexpr KeySym XK_q = 0x0071;
inline constexpr KeySym XK_Escape = 0xff1b;
inline constexpr KeySym XK_Left = 0xff51;
inline constexpr KeySym XK_Up = 0xff52;
inline constexpr KeySym XK_Right = 0xff53;
inline constexpr KeySym XK_Down = 0xff54;
inline constexpr KeySym XK_KP_Add = 0xffab;
inline constexpr KeySym XK_KP_Subtract = 0xffad;

/// @brief libX11 entry points used by the viewer, resolved once per process.
struct Api {
  Display* (*XOpenDisplay)(const char*);
  int (*XCloseDisplay)(Display*);
  int (*XDefaultScreen)(Display*);
  Visual* (*XDefaultVisual)(Display*, int);
  int (*XDefaultDepth)(Display*, int);
  Window (*XRootWindow)(Display*, int);
  unsigned long (*XBlackPixel)(Display*, int);
  unsigned long (*XWhitePixel)(Display*, int);
  Window (*XCreateSimpleWindow)(Display*, Window, int, int, unsigned int, unsigned int, unsigned int, unsigned long,
                                unsigned long);
  int (*XStoreName)(Display*, Window, const char*);
  int (*XSelectInput)(Display*, Window, long);
  Atom (*XInternAtom)(Display*, const char*, Bool);
  Status (*XSetWMProtocols)(Display*, Window, Atom*, int);
  int (*XMapWindow)(Display*, Window);
  GC (*XCreateGC)(Display*, Drawable, unsigned long, void*);
  int (*XFreeGC)(Display*, GC);
  XImage* (*XCreateImage)(Display*, Visual*, unsigned int, int, int, char*, unsigned int, unsigned int, int, int);
  int (*XPutImage)(Display*, Drawable, GC, XImage*, int, int, int, int, unsigned int, unsigned int);
  int (*XFlush)(Display*);
  int (*XNextEvent)(Display*, XEvent*);
  KeySym (*XLookupKeysym)(XKeyEvent*, int);
};

/// @brief The process-wide libX11 binding.
/// @param caller Prefix for error messages, e.g. "Plot::show".
/// @throws std::runtime_error If libX11 cannot be loaded or lacks a required symbol.
inline const Api& api(const char* caller) {
#if defined(_WIN32)
  throw std::runtime_error(std::string(caller) + ": the interactive X11 viewer is not available on Windows; use save()");
#else
  struct Loaded {
    Api         api{};
    std::string error;
    Loaded() {
      void* handle = nullptr;
      std::string tried;
      auto attempt = [&](const char* name) {
        if (handle != nullptr || name == nullptr || *name == '\0') return;
        handle = dlopen(name, RTLD_NOW | RTLD_LOCAL);
        if (handle == nullptr) {
          const char* why = dlerror();
          tried += std::string("\n  ") + name + (why ? std::string(": ") + why : std::string());
        }
      };
      attempt(std::getenv("DATAMUNGE_X11_LIBRARY"));
#if defined(DATAMUNGE_X11_LIBRARY)
      attempt(DATAMUNGE_X11_LIBRARY);
#endif
#if defined(__APPLE__)
      attempt("libX11.6.dylib");
      attempt("/opt/X11/lib/libX11.6.dylib");
      attempt("/usr/X11/lib/libX11.6.dylib");
#else
      attempt("libX11.so.6");
      attempt("libX11.so");
#endif
      if (handle == nullptr) {
        error = "libX11 could not be loaded (install X11 or set DATAMUNGE_X11_LIBRARY); tried:" + tried;
        return;
      }
      // The handle is intentionally never closed: Xlib keeps process-wide state.
      auto resolve = [&](auto& target, const char* symbol) {
        if (!error.empty()) return;
        void* address = dlsym(handle, symbol);
        if (address == nullptr) {
          error = std::string("libX11 lacks the symbol ") + symbol;
          return;
        }
        target = reinterpret_cast<std::remove_reference_t<decltype(target)>>(address);
      };
#define DATAMUNGE_XLIB_RESOLVE(name) resolve(api.name, #name)
      DATAMUNGE_XLIB_RESOLVE(XOpenDisplay);
      DATAMUNGE_XLIB_RESOLVE(XCloseDisplay);
      DATAMUNGE_XLIB_RESOLVE(XDefaultScreen);
      DATAMUNGE_XLIB_RESOLVE(XDefaultVisual);
      DATAMUNGE_XLIB_RESOLVE(XDefaultDepth);
      DATAMUNGE_XLIB_RESOLVE(XRootWindow);
      DATAMUNGE_XLIB_RESOLVE(XBlackPixel);
      DATAMUNGE_XLIB_RESOLVE(XWhitePixel);
      DATAMUNGE_XLIB_RESOLVE(XCreateSimpleWindow);
      DATAMUNGE_XLIB_RESOLVE(XStoreName);
      DATAMUNGE_XLIB_RESOLVE(XSelectInput);
      DATAMUNGE_XLIB_RESOLVE(XInternAtom);
      DATAMUNGE_XLIB_RESOLVE(XSetWMProtocols);
      DATAMUNGE_XLIB_RESOLVE(XMapWindow);
      DATAMUNGE_XLIB_RESOLVE(XCreateGC);
      DATAMUNGE_XLIB_RESOLVE(XFreeGC);
      DATAMUNGE_XLIB_RESOLVE(XCreateImage);
      DATAMUNGE_XLIB_RESOLVE(XPutImage);
      DATAMUNGE_XLIB_RESOLVE(XFlush);
      DATAMUNGE_XLIB_RESOLVE(XNextEvent);
      DATAMUNGE_XLIB_RESOLVE(XLookupKeysym);
#undef DATAMUNGE_XLIB_RESOLVE
    }
  };
  static const Loaded loaded;
  if (!loaded.error.empty()) throw std::runtime_error(std::string(caller) + ": " + loaded.error);
  return loaded.api;
#endif
}

}  // namespace datamunge::plot_detail::xlib
