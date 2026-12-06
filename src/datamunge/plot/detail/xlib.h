/** @file xlib.h
 *  @brief Private Xlib ABI declarations and lazy binding for the interactive plot viewer.
 *
 *  The records mirror the X11 client ABI from X11/Xlib.h and X11/X.h. The build
 *  uses these definitions without including the platform X11 headers or linking libX11.
 *  Key values are from X11/keysymdef.h.
 */
#ifndef DATAMUNGE_PLOT_DETAIL_XLIB_H
#define DATAMUNGE_PLOT_DETAIL_XLIB_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>

DATAMUNGE_C_BEGIN

/** @brief X resource identifier. */
typedef unsigned long datamunge_xlib_XID;
/** @brief Window resource identifier. */
typedef datamunge_xlib_XID datamunge_xlib_Window;
/** @brief Pixmap or window identifier. */
typedef datamunge_xlib_XID datamunge_xlib_Drawable;
/** @brief Numeric keysym. */
typedef datamunge_xlib_XID datamunge_xlib_KeySym;
/** @brief Interned property identifier. */
typedef unsigned long datamunge_xlib_Atom;
/** @brief X server timestamp. */
typedef unsigned long datamunge_xlib_Time;
/** @brief Xlib boolean. */
typedef int datamunge_xlib_Bool;
/** @brief Xlib integer status. */
typedef int datamunge_xlib_Status;

/** @brief Opaque Xlib display connection. */
typedef struct datamunge_xlib_Display datamunge_xlib_Display;
/** @brief Opaque graphics context object. */
typedef struct datamunge_xlib_XGC datamunge_xlib_XGC;
/** @brief Opaque context values; the viewer passes NULL for the defaults. */
typedef struct datamunge_xlib_XGCValues datamunge_xlib_XGCValues;
/** @brief Opaque graphics context handle. */
typedef datamunge_xlib_XGC* datamunge_xlib_GC;
/** @brief Forward declaration for the XImage function table. */
typedef struct datamunge_xlib_XImage datamunge_xlib_XImage;

/** @brief X11/Xlib.h Visual. */
typedef struct datamunge_xlib_Visual {
  void*         ext_data; /**< Extension data. */
  unsigned long visualid; /**< Visual identifier. */
  int           c_class; /**< Visual class. */
  unsigned long red_mask; /**< Red channel mask. */
  unsigned long green_mask; /**< Green channel mask. */
  unsigned long blue_mask; /**< Blue channel mask. */
  int           bits_per_rgb; /**< Significant bits per channel. */
  int           map_entries; /**< Colormap size. */
} datamunge_xlib_Visual;

/** @brief Xlib image storage and its ABI function table. */
struct datamunge_xlib_XImage {
  int           width; /**< Width in pixels. */
  int           height; /**< Height in pixels. */
  int           xoffset; /**< Horizontal image offset. */
  int           format; /**< Xlib image or message format. */
  char*         data; /**< Image bytes or client message payload. */
  int           byte_order; /**< Byte order of pixels. */
  int           bitmap_unit; /**< Bitmap scanline unit. */
  int           bitmap_bit_order; /**< Bit order in each bitmap byte. */
  int           bitmap_pad; /**< Bitmap scanline alignment. */
  int           depth; /**< Drawable or image depth. */
  int           bytes_per_line; /**< Byte stride. */
  int           bits_per_pixel; /**< Storage width per pixel. */
  unsigned long red_mask; /**< Red channel mask. */
  unsigned long green_mask; /**< Green channel mask. */
  unsigned long blue_mask; /**< Blue channel mask. */
  char*         obdata; /**< Private image data. */
  /** @brief ABI operations installed by XCreateImage. */
  struct datamunge_xlib_ImageFunctions {
    datamunge_xlib_XImage* (*create_image)(datamunge_xlib_Display*, datamunge_xlib_Visual*, unsigned int,
        int, int, char*, unsigned int, unsigned int, int, int); /**< Create an image through its ABI operation table. */
    int (*destroy_image)(datamunge_xlib_XImage*); /**< Destroy image through the XImage operation table. */
    unsigned long (*get_pixel)(datamunge_xlib_XImage*, int, int); /**< Get pixel through the XImage operation table. */
    int (*put_pixel)(datamunge_xlib_XImage*, int, int, unsigned long); /**< Put pixel through the XImage operation table. */
    datamunge_xlib_XImage* (*sub_image)(datamunge_xlib_XImage*, int, int, unsigned int, unsigned int); /**< Sub image through the XImage operation table. */
    int (*add_pixel)(datamunge_xlib_XImage*, long); /**< Add pixel through the XImage operation table. */
  } f; /**< Image operations. */
};

/** @brief X11/Xlib.h XKeyEvent. */
typedef struct datamunge_xlib_XKeyEvent {
  int           type; /**< Event discriminant. */
  unsigned long serial; /**< Serial of the last processed request. */
  datamunge_xlib_Bool          send_event; /**< Whether sent via XSendEvent. */
  datamunge_xlib_Display*      display; /**< Connection that received the event. */
  datamunge_xlib_Window        window; /**< Event window. */
  datamunge_xlib_Window        root; /**< Root window. */
  datamunge_xlib_Window        subwindow; /**< Child under the pointer. */
  datamunge_xlib_Time          time; /**< Event timestamp. */
  int           x; /**< Horizontal position in the event window. */
  int           y; /**< Vertical position in the event window. */
  int           x_root; /**< Horizontal position in the root window. */
  int           y_root; /**< Vertical position in the root window. */
  unsigned int  state; /**< Keyboard and pointer modifier flags. */
  unsigned int  keycode; /**< Hardware key code. */
  datamunge_xlib_Bool          same_screen; /**< Whether both windows belong to the same screen. */
} datamunge_xlib_XKeyEvent;

/** @brief X11/Xlib.h XButtonEvent. */
typedef struct datamunge_xlib_XButtonEvent {
  int           type; /**< Event discriminant. */
  unsigned long serial; /**< Serial of the last processed request. */
  datamunge_xlib_Bool          send_event; /**< Whether sent via XSendEvent. */
  datamunge_xlib_Display*      display; /**< Connection that received the event. */
  datamunge_xlib_Window        window; /**< Event window. */
  datamunge_xlib_Window        root; /**< Root window. */
  datamunge_xlib_Window        subwindow; /**< Child under the pointer. */
  datamunge_xlib_Time          time; /**< Event timestamp. */
  int           x; /**< Horizontal position in the event window. */
  int           y; /**< Vertical position in the event window. */
  int           x_root; /**< Horizontal position in the root window. */
  int           y_root; /**< Vertical position in the root window. */
  unsigned int  state; /**< Keyboard and pointer modifier flags. */
  unsigned int  button; /**< Pointer button number. */
  datamunge_xlib_Bool          same_screen; /**< Whether both windows belong to the same screen. */
} datamunge_xlib_XButtonEvent;

/** @brief X11/Xlib.h XConfigureEvent. */
typedef struct datamunge_xlib_XConfigureEvent {
  int           type; /**< Event discriminant. */
  unsigned long serial; /**< Serial of the last processed request. */
  datamunge_xlib_Bool          send_event; /**< Whether sent via XSendEvent. */
  datamunge_xlib_Display*      display; /**< Connection that received the event. */
  datamunge_xlib_Window        event; /**< Window receiving the configure event. */
  datamunge_xlib_Window        window; /**< Event window. */
  int           x; /**< Horizontal position in the event window. */
  int           y; /**< Vertical position in the event window. */
  int           width; /**< Window width after configuration. */
  int           height; /**< Window height after configuration. */ /**< Height in pixels. */
  int           border_width; /**< Window border width. */
  datamunge_xlib_Window        above; /**< Sibling above this window. */
  datamunge_xlib_Bool          override_redirect; /**< Window-manager override flag. */
} datamunge_xlib_XConfigureEvent;

/** @brief X11/Xlib.h XClientMessageEvent. */
typedef struct datamunge_xlib_XClientMessageEvent {
  int           type; /**< Event discriminant. */
  unsigned long serial; /**< Serial of the last processed request. */
  datamunge_xlib_Bool          send_event; /**< Whether sent via XSendEvent. */
  datamunge_xlib_Display*      display; /**< Connection that received the event. */
  datamunge_xlib_Window        window; /**< Event window. */
  datamunge_xlib_Atom          message_type; /**< Message atom. */
  int           format; /**< Xlib image or message format. */
  /** @brief Wire payload in one of the three protocol formats. */
  union {
    char  b[20]; /**< Payload as bytes. */
    short s[10]; /**< Payload as shorts. */
    long  l[5]; /**< Payload as longs. */
  } data; /**< Image bytes or client message payload. */
} datamunge_xlib_XClientMessageEvent;

/** @brief X11/Xlib.h XEvent: every event fits in 24 longs. */
typedef union datamunge_xlib_XEvent {
  int                 type; /**< Event discriminant. */
  datamunge_xlib_XKeyEvent           xkey; /**< Keyboard event view. */
  datamunge_xlib_XButtonEvent        xbutton; /**< Pointer event view. */
  datamunge_xlib_XConfigureEvent     xconfigure; /**< Configure event view. */
  datamunge_xlib_XClientMessageEvent xclient; /**< Client message view. */
  long                pad[24]; /**< Storage for any Xlib event. */
} datamunge_xlib_XEvent;


/** @brief X11 protocol constants and keysyms used by the plot viewer. */
enum datamunge_xlib_Constant {
  datamunge_xlib_False = 0, /**< X11 False constant. */
  datamunge_xlib_KeyPress = 2, /**< X11 KeyPress constant. */
  datamunge_xlib_ButtonPress = 4, /**< X11 ButtonPress constant. */
  datamunge_xlib_Expose = 12, /**< X11 Expose constant. */
  datamunge_xlib_DestroyNotify = 17, /**< X11 DestroyNotify constant. */
  datamunge_xlib_ConfigureNotify = 22, /**< X11 ConfigureNotify constant. */
  datamunge_xlib_ClientMessage = 33, /**< X11 ClientMessage constant. */
  datamunge_xlib_KeyPressMask = 1L << 0, /**< X11 KeyPressMask constant. */
  datamunge_xlib_ButtonPressMask = 1L << 2, /**< X11 ButtonPressMask constant. */
  datamunge_xlib_ExposureMask = 1L << 15, /**< X11 ExposureMask constant. */
  datamunge_xlib_StructureNotifyMask = 1L << 17, /**< X11 StructureNotifyMask constant. */
  datamunge_xlib_ShiftMask = 1U << 0, /**< X11 ShiftMask constant. */
  datamunge_xlib_Button1 = 1U, /**< X11 Button1 constant. */
  datamunge_xlib_ZPixmap = 2, /**< X11 ZPixmap constant. */
  datamunge_xlib_XK_0 = 0x0030, /**< Keyboard symbol 0. */
  datamunge_xlib_XK_plus = 0x002b, /**< Keyboard symbol plus. */
  datamunge_xlib_XK_minus = 0x002d, /**< Keyboard symbol minus. */
  datamunge_xlib_XK_equal = 0x003d, /**< Keyboard symbol equal. */
  datamunge_xlib_XK_H = 0x0048, /**< Keyboard symbol H. */
  datamunge_xlib_XK_J = 0x004a, /**< Keyboard symbol J. */
  datamunge_xlib_XK_K = 0x004b, /**< Keyboard symbol K. */
  datamunge_xlib_XK_L = 0x004c, /**< Keyboard symbol L. */
  datamunge_xlib_XK_Q = 0x0051, /**< Keyboard symbol Q. */
  datamunge_xlib_XK_h = 0x0068, /**< Keyboard symbol h. */
  datamunge_xlib_XK_j = 0x006a, /**< Keyboard symbol j. */
  datamunge_xlib_XK_k = 0x006b, /**< Keyboard symbol k. */
  datamunge_xlib_XK_l = 0x006c, /**< Keyboard symbol l. */
  datamunge_xlib_XK_q = 0x0071, /**< Keyboard symbol q. */
  datamunge_xlib_XK_Escape = 0xff1b, /**< Keyboard symbol Escape. */
  datamunge_xlib_XK_Left = 0xff51, /**< Keyboard symbol Left. */
  datamunge_xlib_XK_Up = 0xff52, /**< Keyboard symbol Up. */
  datamunge_xlib_XK_Right = 0xff53, /**< Keyboard symbol Right. */
  datamunge_xlib_XK_Down = 0xff54, /**< Keyboard symbol Down. */
  datamunge_xlib_XK_KP_Add = 0xffab, /**< Keyboard symbol KP_Add. */
  datamunge_xlib_XK_KP_Subtract = 0xffad, /**< Keyboard symbol KP_Subtract. */
};

/** @brief libX11 entry points used by the viewer, resolved once per process. */
typedef struct datamunge_xlib_Api {
  datamunge_xlib_Display* (*XOpenDisplay)(const char*); /**< Connect to an X server. */
  int (*XCloseDisplay)(datamunge_xlib_Display*); /**< Close a display connection. */
  int (*XDefaultScreen)(datamunge_xlib_Display*); /**< Query the default screen number. */
  datamunge_xlib_Visual* (*XDefaultVisual)(datamunge_xlib_Display*, int); /**< Get the screen's default visual. */
  int (*XDefaultDepth)(datamunge_xlib_Display*, int); /**< Get the screen's default depth. */
  datamunge_xlib_Window (*XRootWindow)(datamunge_xlib_Display*, int); /**< Get the root window. */
  unsigned long (*XBlackPixel)(datamunge_xlib_Display*, int); /**< Get the screen's black pixel value. */
  unsigned long (*XWhitePixel)(datamunge_xlib_Display*, int); /**< Get the screen's white pixel value. */
  datamunge_xlib_Window (*XCreateSimpleWindow)(datamunge_xlib_Display*, datamunge_xlib_Window, int, int,
      unsigned int, unsigned int, unsigned int, unsigned long, unsigned long); /**< Create a window with the parent's visual. */
  int (*XStoreName)(datamunge_xlib_Display*, datamunge_xlib_Window, const char*); /**< Set the window title. */
  int (*XSelectInput)(datamunge_xlib_Display*, datamunge_xlib_Window, long); /**< Subscribe to input events. */
  datamunge_xlib_Atom (*XInternAtom)(datamunge_xlib_Display*, const char*, datamunge_xlib_Bool); /**< Look up or create an atom. */
  datamunge_xlib_Status (*XSetWMProtocols)(datamunge_xlib_Display*, datamunge_xlib_Window,
      datamunge_xlib_Atom*, int); /**< Set window-manager protocols. */
  int (*XMapWindow)(datamunge_xlib_Display*, datamunge_xlib_Window); /**< Map the window for display. */
  datamunge_xlib_GC (*XCreateGC)(datamunge_xlib_Display*, datamunge_xlib_Drawable,
      unsigned long, datamunge_xlib_XGCValues*); /**< Create a graphics context. */
  int (*XFreeGC)(datamunge_xlib_Display*, datamunge_xlib_GC); /**< Free a graphics context. */
  datamunge_xlib_XImage* (*XCreateImage)(datamunge_xlib_Display*, datamunge_xlib_Visual*, unsigned int,
      int, int, char*, unsigned int, unsigned int, int, int); /**< Create an image for the visual. */
  int (*XPutImage)(datamunge_xlib_Display*, datamunge_xlib_Drawable, datamunge_xlib_GC,
      datamunge_xlib_XImage*, int, int, int, int, unsigned int, unsigned int); /**< Copy an image to a drawable. */
  int (*XFlush)(datamunge_xlib_Display*); /**< Flush outgoing requests. */
  int (*XNextEvent)(datamunge_xlib_Display*, datamunge_xlib_XEvent*); /**< Read the next event. */
  datamunge_xlib_KeySym (*XLookupKeysym)(datamunge_xlib_XKeyEvent*, int); /**< Resolve a key event to a keysym. */
} datamunge_xlib_Api;

/** @brief Obtains the process-wide Xlib function table, loading it on first use.
 *  @param configured Optional path from a separately configured C++ viewer. On first use it
 *         takes precedence over the C build's configured path. The environment override
 *         DATAMUNGE_X11_LIBRARY is always tried first.
 *  @param out Required output, set to the borrowed function table on success and NULL on failure.
 *  @param diagnostic Optional output for the full borrowed error message, or NULL on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_RUNTIME_ERROR for an unavailable or incomplete Xlib,
 *          DATAMUNGE_NO_MEMORY for diagnostic storage, or DATAMUNGE_INVALID_ARGUMENT for a missing
 *          output pointer. The table and diagnostic storage are valid for the process lifetime.
 */
DATAMUNGE_C_API datamunge_status datamunge_xlib_get(const char* configured, const datamunge_xlib_Api** out,
    const char** diagnostic);

DATAMUNGE_C_END
#endif
