/** @file viewer_x11.c
 *  @brief Native plot and layout X11 interaction, presentation and resource lifetime.
 */
#include "viewer_x11.h"

#include "raster_plot.h"
#include "raster_text.h"
#include "text.h"
#include "xlib.h"

#include <datamunge/base/alloc.h>
#include <datamunge/plot/render.h>

#include <limits.h>
#include <math.h>

/** @brief Fixed viewer geometry and toolbar size, in logical pixels. */
enum {
  MENU_HEIGHT = 44, /**< Toolbar height. */
  BUTTON_FONT = 13, /**< Computer Modern pixels per em. */
  BUTTON_COUNT = 7  /**< Number of toolbar buttons. */
};

/** @brief Data-space controls applied to every visible panel. */
typedef enum Action {
  ZOOM_IN,  /**< Narrow the data extents. */
  ZOOM_OUT, /**< Widen the data extents. */
  PAN_LEFT, /**< Shift the x extent left. */
  PAN_RIGHT, /**< Shift the x extent right. */
  PAN_UP,   /**< Shift the y extent up. */
  PAN_DOWN, /**< Shift the y extent down. */
  RESET     /**< Restore the initial data extents. */
} Action;

/** @brief An interactive toolbar rectangle and its label. */
typedef struct Button {
  int x; /**< Logical left edge. */
  int y; /**< Logical top edge. */
  int w; /**< Logical width. */
  int h; /**< Logical height. */
  datamunge_text label; /**< Static label. */
  Action action; /**< Input action. */
} Button;

/** @brief The borrowed scenes and the viewer's mutable bounds arrays. */
typedef struct Scene {
  const datamunge_plot_PlotView* const* plots; /**< Borrowed panel list. */
  const datamunge_plot_LayoutView* layout; /**< NULL when showing an individual plot. */
  size_t count; /**< Number of visible plots. */
  const datamunge_plot_RenderBounds* original; /**< One initial data rectangle per plot. */
  datamunge_plot_RenderBounds* current; /**< One mutable data rectangle per plot. */
} Scene;

/** @brief Viewer-owned resources and current image transform. */
typedef struct Viewer {
  const datamunge_xlib_Api* x11; /**< Borrowed, process-wide Xlib symbols. */
  datamunge_xlib_Display* display; /**< Owned server connection. */
  datamunge_xlib_Visual* visual; /**< Borrowed screen visual, valid while connected. */
  int depth; /**< X image depth. */
  datamunge_xlib_Window window; /**< Window owned by the server connection. */
  datamunge_xlib_Atom wm_delete; /**< Window manager close request. */
  datamunge_xlib_GC gc; /**< Owned graphics context. */
  datamunge_xlib_XImage* ximage; /**< Xlib-owned image object with library-owned pixel data. */
  datamunge_plot_Raster plot; /**< Current render before keyboard zoom and pan. */
  unsigned long red[256]; /**< Red channel values in native visual encoding. */
  unsigned long green[256]; /**< Green channel values in native visual encoding. */
  unsigned long blue[256]; /**< Blue channel values in native visual encoding. */
  Button buttons[BUTTON_COUNT]; /**< In display and hit-test order. */
  int width; /**< Current window width. */
  int height; /**< Current window height. */
  double zoom; /**< Keyboard image zoom. */
  double pan_x; /**< Horizontal translation in device pixels. */
  double pan_y; /**< Vertical translation in device pixels. */
} Viewer;

/** @brief Scales one byte into the contiguous bits of a visual channel mask. */
static unsigned long expand_component(unsigned value, unsigned long mask) {
  if (!mask) return 0;
  unsigned int shift = 0;
  while (((mask >> shift) & 1UL) == 0) ++shift;
  const unsigned long field = mask >> shift;
  const unsigned long max_mask = field & ~(field + 1UL);
  const unsigned long scaled = (max_mask / 255UL) * value + ((max_mask % 255UL) * value + 127UL) / 255UL;
  return (scaled << shift) & mask;
}

/** @brief Builds the native visual lookup tables once, rather than extracting masks for each pixel. */
static void init_visual(Viewer* v) {
  for (unsigned i = 0; i < 256; ++i) {
    v->red[i] = expand_component(i, v->visual->red_mask);
    v->green[i] = expand_component(i, v->visual->green_mask);
    v->blue[i] = expand_component(i, v->visual->blue_mask);
  }
}

/** @brief Creates the fixed toolbar with the same typeface as the plot labels. */
static void init_buttons(Button* buttons) {
  const char* labels[BUTTON_COUNT] = {"PLOT+", "PLOT-", "LEFT", "RIGHT", "UP", "DOWN", "RESET"};
  const Action actions[BUTTON_COUNT] = {ZOOM_IN, ZOOM_OUT, PAN_LEFT, PAN_RIGHT, PAN_UP, PAN_DOWN, RESET};
  int x = 10;
  for (size_t i = 0; i < BUTTON_COUNT; ++i) {
    const datamunge_text label = datamunge_text_of(labels[i]);
    const int width = 18 + (int)ceil(datamunge_plot_detail_text_width(label.data, label.size, BUTTON_FONT));
    buttons[i] = (Button){x, 8, width, 26, label, actions[i]};
    x += width + 8;
  }
}

/** @brief Draws a toolbar button into the packed RGB image. */
static datamunge_status draw_button(datamunge_plot_Raster image, Button b) {
  const datamunge_plot_RGB border = {55, 65, 81, 1.0}, fill = {243, 244, 246, 1.0};
  const datamunge_plot_RGB ink = {31, 41, 55, 1.0};
  datamunge_plot_raster_rect(image, b.x, b.y, b.x + b.w, b.y + b.h, border, 1.0);
  datamunge_plot_raster_rect(image, b.x + 1, b.y + 1, b.x + b.w - 1, b.y + b.h - 1, fill, 1.0);
  return datamunge_plot_raster_text(image, b.x + b.w / 2.0, b.y + b.h / 2.0 + 0.35 * BUTTON_FONT,
      b.label.data, b.label.size, ink, BUTTON_FONT, DATAMUNGE_PLOT_TEXT_MIDDLE, false);
}

/** @brief Builds a toolbar and fits the current plot into the window canvas. */
static datamunge_status render_frame(const Viewer* v, datamunge_plot_Raster* out) {
  const int width = v->width > 240 ? v->width : 240;
  const int height = v->height > 160 ? v->height : 160;
  const datamunge_plot_RGB white = {255, 255, 255, 1.0};
  const datamunge_plot_RGB toolbar = {229, 231, 235, 1.0}, rule = {209, 213, 219, 1.0};
  datamunge_plot_Raster image;
  DATAMUNGE_TRY(datamunge_plot_raster_create((size_t)width, (size_t)height, 1.0, white, &image));
  datamunge_plot_raster_rect(image, 0, 0, width - 1, MENU_HEIGHT - 1, toolbar, 1.0);
  datamunge_plot_raster_rect(image, 0, MENU_HEIGHT - 1, width - 1, MENU_HEIGHT - 1, rule, 1.0);
  for (size_t i = 0; i < BUTTON_COUNT; ++i) {
    const datamunge_status status = draw_button(image, v->buttons[i]);
    if (status != DATAMUNGE_OK) {
      datamunge_free(image.pixels);
      return status;
    }
  }
  const datamunge_plot_Raster p = v->plot;
  const datamunge_plot_RasterView src = {p.pixels, p.width * p.height * 3, p.width, p.height, p.scale};
  datamunge_plot_raster_blit(src, image, 0, MENU_HEIGHT, width, height - MENU_HEIGHT, v->zoom, v->pan_x, v->pan_y);
  *out = image;
  return DATAMUNGE_OK;
}

/** @brief Packs the RGB frame into the visible span of the X image. */
static void copy_frame(const Viewer* v, datamunge_plot_Raster frame) {
  datamunge_xlib_XImage* dest = v->ximage;
  for (int y = 0; y < dest->height; ++y) {
    const uint8_t* pixel = frame.pixels + (size_t)y * frame.width * 3;
    for (int x = 0; x < dest->width; ++x, pixel += 3)
      dest->f.put_pixel(dest, x, y, v->red[pixel[0]] | v->green[pixel[1]] | v->blue[pixel[2]]);
  }
}

/** @brief Renders the current data bounds at the viewer's unscaled pixel resolution. */
static datamunge_status render_scene(const Scene* scene, datamunge_plot_Raster* out) {
  if (!scene->layout) return datamunge_plot_raster_plot(scene->plots[0], scene->current, 1.0, out);
  const datamunge_plot_LayoutView* layout = scene->layout;
  const datamunge_plot_RasterGrid grid = {layout->rows, layout->cols, layout->width, layout->height,
    1.0, layout->title, DATAMUNGE_PLOT_LAYOUT_TITLE_BAND};
  return datamunge_plot_raster_grid(grid, scene->plots, scene->current, scene->count, out);
}

/** @brief Adjusts data extents around their center and keeps a nonzero zoom range. */
static void zoom_bounds(datamunge_plot_RenderBounds* bounds, double factor) {
  const double cx = (bounds->x_min + bounds->x_max) * 0.5;
  const double cy = (bounds->y_min + bounds->y_max) * 0.5;
  const double w = (bounds->x_max - bounds->x_min) * factor * 0.5;
  const double h = (bounds->y_max - bounds->y_min) * factor * 0.5;
  const double half_width = w < 1e-9 ? 1e-9 : w;
  const double half_height = h < 1e-9 ? 1e-9 : h;
  *bounds = (datamunge_plot_RenderBounds){cx - half_width, cx + half_width, cy - half_height, cy + half_height};
}

/** @brief Shifts a data extent by fractions of its width and height. */
static void pan_bounds(datamunge_plot_RenderBounds* bounds, double x, double y) {
  const double dx = (bounds->x_max - bounds->x_min) * x;
  const double dy = (bounds->y_max - bounds->y_min) * y;
  bounds->x_min += dx;
  bounds->x_max += dx;
  bounds->y_min += dy;
  bounds->y_max += dy;
}

/** @brief Applies a toolbar action to all panels. */
static void apply_action(Scene* scene, Action action) {
  for (size_t i = 0; i < scene->count; ++i) {
    datamunge_plot_RenderBounds* bounds = &scene->current[i];
    switch (action) {
      case ZOOM_IN: zoom_bounds(bounds, 0.8); break;
      case ZOOM_OUT: zoom_bounds(bounds, 1.25); break;
      case PAN_LEFT: pan_bounds(bounds, -0.1, 0.0); break;
      case PAN_RIGHT: pan_bounds(bounds, 0.1, 0.0); break;
      case PAN_UP: pan_bounds(bounds, 0.0, -0.1); break;
      case PAN_DOWN: pan_bounds(bounds, 0.0, 0.1); break;
      case RESET: *bounds = scene->original[i]; break;
    }
  }
}

/** @brief Finds the inclusive hit rectangle for a toolbar click. */
static const Button* find_button(const Button* buttons, int x, int y) {
  for (size_t i = 0; i < BUTTON_COUNT; ++i) {
    const Button* b = &buttons[i];
    if (x >= b->x && x <= b->x + b->w && y >= b->y && y <= b->y + b->h) return b;
  }
  return NULL;
}

/** @brief Releases the X image with the allocator that created each allocation. */
static void free_image(Viewer* v) {
  if (v->ximage) {
    datamunge_free(v->ximage->data);
    v->ximage->data = NULL;
    v->ximage->f.destroy_image(v->ximage);
    v->ximage = NULL;
  }
}

/** @brief Recreates the X image after window creation or a resize. */
static datamunge_status ensure_image(Viewer* v, const char* caller) {
  if (v->ximage && v->ximage->width == v->width && v->ximage->height == v->height) return DATAMUNGE_OK;
  free_image(v);
  v->ximage = v->x11->XCreateImage(v->display, v->visual, (unsigned)v->depth, datamunge_xlib_ZPixmap,
      0, NULL, (unsigned)v->width, (unsigned)v->height, 32, 0);
  if (!v->ximage)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "%s: could not allocate X11 image", caller);
  if (v->ximage->width != v->width || v->ximage->height != v->height || v->ximage->bytes_per_line <= 0)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "%s: invalid X11 image geometry", caller);
  const size_t stride = (size_t)v->ximage->bytes_per_line;
  if ((size_t)v->height > SIZE_MAX / stride)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "%s: X11 image is too large", caller);
  v->ximage->data = datamunge_calloc((size_t)v->height, stride);
  if (!v->ximage->data) return datamunge_error(DATAMUNGE_NO_MEMORY, "%s: could not allocate X11 pixels", caller);
  return DATAMUNGE_OK;
}

/** @brief Composes and presents the current plot with its keyboard image transform. */
static datamunge_status redraw(Viewer* v, const char* caller) {
  DATAMUNGE_TRY(ensure_image(v, caller));
  datamunge_plot_Raster frame;
  DATAMUNGE_TRY(render_frame(v, &frame));
  copy_frame(v, frame);
  datamunge_free(frame.pixels);
  v->x11->XPutImage(v->display, v->window, v->gc, v->ximage, 0, 0, 0, 0, (unsigned)v->width, (unsigned)v->height);
  v->x11->XFlush(v->display);
  return DATAMUNGE_OK;
}

/** @brief Clamps image-space zoom and pan before raster coordinates leave the signed pixel range. */
static double clamp(double value, double low, double high) {
  return value < low ? low : value > high ? high : value;
}

/** @brief Updates the keyboard image transform. Returns true if presentation should redraw. */
static bool handle_key(Viewer* v, datamunge_xlib_XKeyEvent* event, bool* running) {
  const datamunge_xlib_KeySym key = v->x11->XLookupKeysym(event, 0);
  const double pan_bound = INT_MAX / 4.0;
  if (event->state & datamunge_xlib_ShiftMask) {
    if (key == datamunge_xlib_XK_minus || key == datamunge_xlib_XK_KP_Subtract) {
      v->zoom /= 1.25;
    } else if (key == datamunge_xlib_XK_equal || key == datamunge_xlib_XK_plus || key == datamunge_xlib_XK_KP_Add) {
      const int longest = v->width > v->height ? v->width : v->height;
      v->zoom = clamp(v->zoom * 1.25, 0.0, pan_bound / (double)longest);
    } else return false;
    return true;
  }
  switch (key) {
    case datamunge_xlib_XK_h: case datamunge_xlib_XK_H: case datamunge_xlib_XK_Left:
      v->pan_x = clamp(v->pan_x - 40.0, -pan_bound, pan_bound);
      break;
    case datamunge_xlib_XK_l: case datamunge_xlib_XK_L: case datamunge_xlib_XK_Right:
      v->pan_x = clamp(v->pan_x + 40.0, -pan_bound, pan_bound);
      break;
    case datamunge_xlib_XK_j: case datamunge_xlib_XK_J: case datamunge_xlib_XK_Down:
      v->pan_y = clamp(v->pan_y + 40.0, -pan_bound, pan_bound);
      break;
    case datamunge_xlib_XK_k: case datamunge_xlib_XK_K: case datamunge_xlib_XK_Up:
      v->pan_y = clamp(v->pan_y - 40.0, -pan_bound, pan_bound);
      break;
    case datamunge_xlib_XK_0:
      v->zoom = 1.0;
      v->pan_x = 0.0;
      v->pan_y = 0.0;
      break;
    case datamunge_xlib_XK_q: case datamunge_xlib_XK_Q: case datamunge_xlib_XK_Escape:
      *running = false;
      return false;
    default:
      return false;
  }
  return true;
}

/** @brief Runs the event loop until the user closes the window or a render fails. */
static datamunge_status events(Viewer* v, Scene* scene, const char* caller) {
  DATAMUNGE_TRY(redraw(v, caller));
  bool running = true;
  while (running) {
    datamunge_xlib_XEvent event;
    v->x11->XNextEvent(v->display, &event);
    bool changed = false;
    switch (event.type) {
      case datamunge_xlib_Expose:
        changed = true;
        break;
      case datamunge_xlib_ConfigureNotify:
        if (event.xconfigure.width > 0 && event.xconfigure.height > 0 &&
            (event.xconfigure.width != v->width || event.xconfigure.height != v->height)) {
          v->width = event.xconfigure.width;
          v->height = event.xconfigure.height;
          const int longest = v->width > v->height ? v->width : v->height;
          v->zoom = clamp(v->zoom, 0.0, (INT_MAX / 4.0) / (double)longest);
          changed = true;
        }
        break;
      case datamunge_xlib_KeyPress:
        changed = handle_key(v, &event.xkey, &running);
        break;
      case datamunge_xlib_ButtonPress:
        if (event.xbutton.button == datamunge_xlib_Button1) {
          const Button* button = find_button(v->buttons, event.xbutton.x, event.xbutton.y);
          if (button) {
            apply_action(scene, button->action);
            datamunge_plot_Raster next;
            DATAMUNGE_TRY(render_scene(scene, &next));
            datamunge_free(v->plot.pixels);
            v->plot = next;
            changed = true;
          }
        }
        break;
      case datamunge_xlib_ClientMessage:
        if ((datamunge_xlib_Atom)event.xclient.data.l[0] == v->wm_delete) running = false;
        break;
      case datamunge_xlib_DestroyNotify:
        running = false;
        break;
    }
    if (changed) DATAMUNGE_TRY(redraw(v, caller));
  }
  return DATAMUNGE_OK;
}

/** @brief Connects to X11, creates a window and installs the input subscription. */
static datamunge_status open_window(Viewer* v, const char* title, const char* caller) {
  if (!v->plot.width || v->plot.width > UINT16_MAX || v->plot.height > UINT16_MAX - MENU_HEIGHT)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "%s: X11 window dimensions are out of range", caller);
  v->width = (int)v->plot.width;
  v->height = (int)v->plot.height + MENU_HEIGHT;
  v->display = v->x11->XOpenDisplay(NULL);
  if (!v->display)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "%s: could not connect to the X11 display", caller);
  const int screen = v->x11->XDefaultScreen(v->display);
  v->visual = v->x11->XDefaultVisual(v->display, screen);
  v->depth = v->x11->XDefaultDepth(v->display, screen);
  if (!v->visual || v->depth < 15)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "%s: unsupported X11 visual", caller);
  v->window = v->x11->XCreateSimpleWindow(v->display, v->x11->XRootWindow(v->display, screen),
      10, 10, (unsigned)v->width, (unsigned)v->height, 1,
      v->x11->XBlackPixel(v->display, screen), v->x11->XWhitePixel(v->display, screen));
  if (!v->window) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "%s: could not create X11 window", caller);
  v->x11->XStoreName(v->display, v->window, title);
  v->x11->XSelectInput(v->display, v->window, datamunge_xlib_ExposureMask | datamunge_xlib_KeyPressMask |
      datamunge_xlib_StructureNotifyMask | datamunge_xlib_ButtonPressMask);
  v->wm_delete = v->x11->XInternAtom(v->display, "WM_DELETE_WINDOW", datamunge_xlib_False);
  v->x11->XSetWMProtocols(v->display, v->window, &v->wm_delete, 1);
  v->x11->XMapWindow(v->display, v->window);
  v->gc = v->x11->XCreateGC(v->display, v->window, 0, NULL);
  if (!v->gc) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "%s: could not create X11 graphics context", caller);
  init_visual(v);
  init_buttons(v->buttons);
  return DATAMUNGE_OK;
}

/** @brief Runs the window and releases all owned resources on both success and failure. */
static datamunge_status show_scene(Scene* scene, datamunge_text title, const char* configured, const char* caller) {
  if (title.size && !title.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: missing window title bytes", caller);
  Viewer v = {.zoom = 1.0};
  const char* diagnostic = NULL;
  datamunge_status status = datamunge_xlib_get(configured, &v.x11, &diagnostic);
  if (status != DATAMUNGE_OK)
    return datamunge_error(status, "%s: %s", caller, diagnostic ? diagnostic : "could not load X11");
  DATAMUNGE_TRY(render_scene(scene, &v.plot));

  char* window_title = NULL;
  if (title.size) status = datamunge_text_dup(title, &window_title);
  if (status == DATAMUNGE_OK) status = open_window(&v, title.size ? window_title : "datamunge plot", caller);
  datamunge_free(window_title);
  if (status == DATAMUNGE_OK) status = events(&v, scene, caller);
  free_image(&v);
  if (v.gc) v.x11->XFreeGC(v.display, v.gc);
  /* Closing the display releases the window, including one already closed by the window manager. */
  if (v.display) v.x11->XCloseDisplay(v.display);
  datamunge_free(v.plot.pixels);
  return status;
}

datamunge_status datamunge_plot_show_x11(const datamunge_plot_PlotView* plot,
    datamunge_text title_hint, const char* configured) {
  if (!plot || !plot->settings || (title_hint.size && !title_hint.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid plot viewer arguments");
  datamunge_plot_RenderBounds original;
  DATAMUNGE_TRY(datamunge_plot_render_bounds(plot, &original));
  datamunge_plot_RenderBounds current = original;
  Scene scene = {&plot, NULL, 1, &original, &current};
  return show_scene(&scene, title_hint.size ? title_hint : plot->title, configured, "Plot::show");
}

datamunge_status datamunge_plot_show_layout_x11(const datamunge_plot_LayoutView* layout,
    datamunge_text title_hint, const char* configured) {
  if (!layout || !layout->count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RLayout::show: layout has no panels");
  if (!layout->rows || !layout->cols || !layout->panels || (layout->count - 1) / layout->cols >= layout->rows ||
      (title_hint.size && !title_hint.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid plot layout viewer arguments");
  if (layout->count > SIZE_MAX / sizeof(datamunge_plot_RenderBounds) / 2)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "too many plot viewer panels");

  datamunge_plot_RenderBounds stack[16];
  datamunge_plot_RenderBounds* bounds = stack;
  if (layout->count > sizeof(stack) / sizeof(*stack) / 2) {
    bounds = datamunge_alloc(layout->count * 2 * sizeof(*bounds));
    if (!bounds) return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate plot viewer bounds");
  }
  Scene scene = {layout->panels, layout, layout->count, bounds, bounds + layout->count};
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < layout->count; ++i) {
    const datamunge_plot_PlotView* plot = layout->panels[i];
    if (!plot || !plot->settings) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing plot view or settings");
      break;
    }
    status = datamunge_plot_render_bounds(plot, &bounds[i]);
    if (status != DATAMUNGE_OK) break;
    scene.current[i] = bounds[i];
  }
  if (status == DATAMUNGE_OK)
    status = show_scene(&scene, title_hint.size ? title_hint : layout->title, configured, "RLayout::show");
  if (bounds != stack) datamunge_free(bounds);
  return status;
}

datamunge_status datamunge_plot_show(const datamunge_plot_PlotView* plot, datamunge_text title_hint) {
  return datamunge_plot_show_x11(plot, title_hint, NULL);
}

datamunge_status datamunge_plot_show_layout(const datamunge_plot_LayoutView* layout, datamunge_text title_hint) {
  return datamunge_plot_show_layout_x11(layout, title_hint, NULL);
}
