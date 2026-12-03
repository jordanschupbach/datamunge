/** @file diagram.h
 *  @brief Native vector diagrams in C: labelled nodes, boundary-anchored arrows, free labels,
 *         paths, polygons, ellipses and cell rasters, exported as standalone SVG.
 *
 *  A diagram (datamunge_plot_Diagram) is an opaque, owned list of drawing items in insertion
 *  order. Coordinates are diagram units with equal scales on both axes and y pointing upwards;
 *  each item is stored in pixels (units times the diagram's unit size). Text is UTF-8 with
 *  explicit newlines; it is measured and drawn with the embedded Computer Modern outlines
 *  (Unicode sub/superscript digits, superscript plus/minus/T and script ell are built from base
 *  glyphs, other characters missing from the font become '?'). Export fits every item, stroke
 *  and arrowhead plus a margin, and scales uniformly down to the maximum width.
 *
 *  Every function validates first, with the C++ API's messages, and then appends; nothing keeps
 *  a pointer into caller data. edge()/link() append a path and then an optional label, so an
 *  allocation failure between the two can leave the path (as in C++). Mutation is not
 *  thread-safe; const functions may run concurrently on an unmodified diagram.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) for bad arguments,
 *  DATAMUNGE_LENGTH_ERROR (std::length_error) for the rooted-tree caps,
 *  DATAMUNGE_RUNTIME_ERROR (std::runtime_error) for an empty diagram or a failed file write,
 *  DATAMUNGE_NO_MEMORY when allocation fails. The message is in datamunge_last_error().
 *
 *  C++: datamunge/plot/diagram.hpp (`graphics::Diagram`, `DiagramPoint`, `DiagramStroke`,
 *  `DiagramNodeStyle`).
 */
#ifndef DATAMUNGE_PLOT_DIAGRAM_H
#define DATAMUNGE_PLOT_DIAGRAM_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/plot.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A diagram coordinate (C++ `graphics::DiagramPoint`, layout-identical); x grows
 *         rightwards and y upwards, in diagram units. */
typedef struct datamunge_plot_DiagramPoint {
  double x; /**< Horizontal coordinate. */
  double y; /**< Vertical coordinate. */
} datamunge_plot_DiagramPoint;

/** @brief Appearance of a path, polygon or ellipse outline (C++ `graphics::DiagramStroke`,
 *         layout-identical). Width is in pixels and must be positive and finite; opacity must be
 *         finite; channels and opacity are clamped on export. */
typedef struct datamunge_plot_DiagramStroke {
  datamunge_plot_RGB color; /**< Outline or line colour, including opacity. */
  double width;             /**< Positive stroke width in pixels. */
  bool arrow;               /**< Filled arrowhead at the last point of a path. */
  bool dashed;              /**< Dashed outline. */
} datamunge_plot_DiagramStroke;

/** @brief The C++ defaults of DiagramStroke: slate (51, 65, 85), width 2, no arrow, solid. */
#define DATAMUNGE_PLOT_DIAGRAM_STROKE_INIT {{51, 65, 85, 1.0}, 2.0, false, false}

/** @brief Node appearance and minimum size (C++ `graphics::DiagramNodeStyle`, layout-identical).
 *         Width and height are diagram units, the rest pixels; text expands the box. */
typedef struct datamunge_plot_DiagramNodeStyle {
  double width;              /**< Minimum width and preferred wrapping width (diagram units). */
  double height;             /**< Minimum height (diagram units). */
  double font_size;          /**< Text size in pixels. */
  double padding;            /**< Interior padding in pixels. */
  double corner_radius;      /**< Rectangle corner radius in pixels. */
  datamunge_plot_RGB fill;   /**< Interior colour. */
  datamunge_plot_RGB border; /**< Border colour. */
  datamunge_plot_RGB ink;    /**< Label colour. */
  bool circle;               /**< Circle enclosing the label instead of a rounded rectangle. */
} datamunge_plot_DiagramNodeStyle;

/** @brief The C++ defaults of DiagramNodeStyle: 3.8 x 1.2 units, 18 px text, 12 px padding,
 *         9 px corners, fill (239, 246, 255), border (51, 65, 85), ink (15, 23, 42), rectangle. */
#define DATAMUNGE_PLOT_DIAGRAM_NODE_STYLE_INIT \
  {3.8, 1.2, 18.0, 12.0, 9.0, {239, 246, 255, 1.0}, {51, 65, 85, 1.0}, {15, 23, 42, 1.0}, false}

/** @brief An editable diagram (C++ `graphics::Diagram`); opaque, owned by the caller. */
typedef struct datamunge_plot_Diagram datamunge_plot_Diagram;

/** @brief Default stroke (DATAMUNGE_PLOT_DIAGRAM_STROKE_INIT).
 *  @return The stroke. */
DATAMUNGE_C_API datamunge_plot_DiagramStroke datamunge_plot_DiagramStroke_default(void);

/** @brief Default node style (DATAMUNGE_PLOT_DIAGRAM_NODE_STYLE_INIT).
 *  @return The style. */
DATAMUNGE_C_API datamunge_plot_DiagramNodeStyle datamunge_plot_DiagramNodeStyle_default(void);

/** @brief Creates an empty diagram (C++ `Diagram(unit_pixels, max_width)`; defaults 64, 1100).
 *  @param unit_pixels Pixels per diagram unit; positive and finite.
 *  @param max_width Maximum exported width in pixels; positive and finite.
 *  @param out Receives the diagram, released with datamunge_plot_Diagram_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Diagram: sizes must be positive and
 *          finite"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_plot_Diagram_create(double unit_pixels, double max_width,
                                                              datamunge_plot_Diagram** out);

/** @brief Releases a diagram.
 *  @param d The diagram, or NULL. */
DATAMUNGE_C_API void datamunge_plot_Diagram_free(datamunge_plot_Diagram* d);

/** @brief Deep copy.
 *  @param d The diagram.
 *  @param out Receives the copy.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_plot_Diagram_clone(const datamunge_plot_Diagram* d,
                                                             datamunge_plot_Diagram** out);

/** @brief Pixels per diagram unit.
 *  @param d The diagram.
 *  @return The unit size. */
DATAMUNGE_C_API double datamunge_plot_Diagram_unit(const datamunge_plot_Diagram* d);

/** @brief Maximum exported width in pixels.
 *  @param d The diagram.
 *  @return The width cap. */
DATAMUNGE_C_API double datamunge_plot_Diagram_max_width(const datamunge_plot_Diagram* d);

/** @brief Number of drawing items (nodes, labels, paths, ...); 0 for an empty diagram.
 *  @param d The diagram.
 *  @return The count. */
DATAMUNGE_C_API size_t datamunge_plot_Diagram_item_count(const datamunge_plot_Diagram* d);

/** @brief Adds a uniquely named, automatically sized label box or circle (Diagram::node()).
 *
 *  Explicit newlines are kept; a line wider than the style width (less padding) wraps at
 *  white space. The box grows to fit the text plus padding (a circle encloses the whole text
 *  block).
 *  @param d The diagram.
 *  @param id Nonempty identifier, unique among the nodes.
 *  @param centre Centre in diagram units.
 *  @param label UTF-8 text (may be empty).
 *  @param style Sizes and colours (NULL for the defaults).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Diagram: coordinates must be finite",
 *          "Diagram: sizes must be positive and finite", "Diagram: padding and corner radius must
 *          be finite and nonnegative", "Diagram: opacity must be finite", "Diagram: node ids must
 *          be nonempty and unique"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_plot_Diagram_node(datamunge_plot_Diagram* d, datamunge_text id,
                                                            datamunge_plot_DiagramPoint centre, datamunge_text label,
                                                            const datamunge_plot_DiagramNodeStyle* style);

/** @brief Joins two node boundaries with an arrow and an optional label left of the edge, on a
 *         white backing (Diagram::edge()). The arrow is drawn whatever stroke->arrow says.
 *  @param d The diagram.
 *  @param from Source node id.
 *  @param to Destination node id.
 *  @param label Edge label at 16 px (empty for none).
 *  @param stroke Line style (NULL for the default).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (invalid stroke, "Diagram: unknown node <id>",
 *          "Diagram: edge nodes must have different centres", "Diagram: connected node boxes
 *          overlap", or a nonfinite label position); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_plot_Diagram_edge(datamunge_plot_Diagram* d, datamunge_text from,
                                                            datamunge_text to, datamunge_text label,
                                                            const datamunge_plot_DiagramStroke* stroke);

/** @brief datamunge_plot_Diagram_edge() without an arrowhead, whatever stroke->arrow says
 *         (Diagram::link()).
 *  @param d The diagram.
 *  @param from First node id.
 *  @param to Second node id.
 *  @param label Label (empty for none).
 *  @param stroke Line style (NULL for the default).
 *  @return As datamunge_plot_Diagram_edge(). */
DATAMUNGE_C_API datamunge_status datamunge_plot_Diagram_link(datamunge_plot_Diagram* d, datamunge_text from,
                                                            datamunge_text to, datamunge_text label,
                                                            const datamunge_plot_DiagramStroke* stroke);

/** @brief Adds a centred multiline label without a box (Diagram::text()).
 *  @param d The diagram.
 *  @param centre Centre in diagram units.
 *  @param label UTF-8 text; newlines separate lines.
 *  @param font_size Positive finite size in pixels (C++ default 18).
 *  @param ink Text colour (C++ default (15, 23, 42)); opacity must be finite.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_plot_Diagram_text(datamunge_plot_Diagram* d, datamunge_plot_DiagramPoint centre,
                                                            datamunge_text label, double font_size,
                                                            datamunge_plot_RGB ink);

/** @brief datamunge_plot_Diagram_text() on a white backing rectangle (Diagram::label()).
 *  @param d The diagram.
 *  @param centre Centre in diagram units.
 *  @param label UTF-8 text.
 *  @param font_size Positive finite size in pixels.
 *  @param ink Text colour.
 *  @return As datamunge_plot_Diagram_text(). */
DATAMUNGE_C_API datamunge_status datamunge_plot_Diagram_label(datamunge_plot_Diagram* d,
                                                             datamunge_plot_DiagramPoint centre, datamunge_text label,
                                                             double font_size, datamunge_plot_RGB ink);

/** @brief Adds a polyline (Diagram::path()); adjacent repeated points are dropped.
 *  @param d The diagram.
 *  @param points Vertices in diagram units, in drawing order.
 *  @param n Their number.
 *  @param stroke Line style (NULL for the default).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (invalid stroke, "Diagram: coordinates must be
 *          finite", "Diagram: a path needs two distinct points"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_plot_Diagram_path(datamunge_plot_Diagram* d,
                                                            const datamunge_plot_DiagramPoint* points, size_t n,
                                                            const datamunge_plot_DiagramStroke* stroke);

/** @brief Adds a closed filled polygon (Diagram::polygon()); no arrowhead.
 *  @param d The diagram.
 *  @param points At least three vertices in diagram units.
 *  @param n Their number.
 *  @param fill Interior colour.
 *  @param stroke Outline style (NULL for the default).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Diagram: a polygon needs three vertices",
 *          invalid colours, stroke or coordinates); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_plot_Diagram_polygon(datamunge_plot_Diagram* d,
                                                               const datamunge_plot_DiagramPoint* points, size_t n,
                                                               datamunge_plot_RGB fill,
                                                               const datamunge_plot_DiagramStroke* stroke);

/** @brief Adds a grid of opaque cells, written as one SVG path per colour with horizontal runs
 *         merged (Diagram::raster()).
 *  @param d The diagram.
 *  @param top_left Top-left corner in diagram units.
 *  @param cell_width Cell width in diagram units (positive).
 *  @param cell_height Cell height in diagram units (positive); rows run downwards.
 *  @param columns Cells per row.
 *  @param cells Row-major colours (alpha must be finite; it is not drawn).
 *  @param n Their number: a positive multiple of @p columns.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Diagram: raster cells must fill whole
 *          rows", invalid corner, sizes or opacity); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_plot_Diagram_raster(datamunge_plot_Diagram* d,
                                                              datamunge_plot_DiagramPoint top_left, double cell_width,
                                                              double cell_height, size_t columns,
                                                              const datamunge_plot_RGB* cells, size_t n);

/** @brief Adds a filled ellipse (Diagram::ellipse()).
 *  @param d The diagram.
 *  @param centre Centre in diagram units.
 *  @param radius_x Positive finite horizontal radius in diagram units.
 *  @param radius_y Positive finite vertical radius in diagram units.
 *  @param fill Interior colour.
 *  @param stroke Outline style (NULL for the default).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_plot_Diagram_ellipse(datamunge_plot_Diagram* d,
                                                               datamunge_plot_DiagramPoint centre, double radius_x,
                                                               double radius_y, datamunge_plot_RGB fill,
                                                               const datamunge_plot_DiagramStroke* stroke);

/** @brief Width in pixels of one line of label text, as node(), text() and label() measure it
 *         (no kerning; script glyphs at 0.7 size) (Diagram::measure_text()).
 *  @param line UTF-8 text (a newline counts as an unknown glyph).
 *  @param font_size Positive finite size in pixels.
 *  @param out Receives the width (0 for empty text).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("Diagram: sizes must be positive and
 *          finite"). */
DATAMUNGE_C_API datamunge_status datamunge_plot_Diagram_measure_text(datamunge_text line, double font_size,
                                                                    double* out);

/** @brief Renders the standalone SVG (Diagram::to_svg()).
 *  @param d The diagram.
 *  @param out Receives the NUL-terminated SVG, released with datamunge_free().
 *  @param size Receives its length in bytes (may be NULL).
 *  @return DATAMUNGE_OK; DATAMUNGE_RUNTIME_ERROR ("Diagram: cannot render an empty diagram");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_plot_Diagram_to_svg(const datamunge_plot_Diagram* d, char** out,
                                                              size_t* size);

/** @brief Writes the SVG to @p path, replacing an existing file (Diagram::save_svg()).
 *  @param d The diagram.
 *  @param path File name (bytes up to the first NUL are used).
 *  @return DATAMUNGE_OK; DATAMUNGE_RUNTIME_ERROR ("Diagram: cannot render an empty diagram",
 *          "Diagram: cannot write <path>"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_plot_Diagram_save_svg(const datamunge_plot_Diagram* d,
                                                                datamunge_text path);

/** @brief Draws a rooted tree of measured label boxes (Diagram::rooted_tree()).
 *
 *  parents[0] must be SIZE_MAX; every other node has one valid, non-self parent. Leaves take
 *  consecutive slots in depth-first order (siblings by index) and ancestors are centred over
 *  their descendants; arrows point from parent to child. No nodes gives an "Empty tree" label.
 *  @param parents Parent index per node.
 *  @param n Number of nodes.
 *  @param labels One UTF-8 label per node.
 *  @param n_labels Number of labels (must equal @p n).
 *  @param title Title above the tree (empty for none).
 *  @param max_nodes Node cap (C++ default 1000); 0 disables it.
 *  @param out Receives the new diagram.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Diagram tree: parent/label sizes differ",
 *          "Diagram tree: index0 must be the root", "Diagram tree: invalid parent", "Diagram
 *          tree: disconnected cycle"); DATAMUNGE_LENGTH_ERROR ("Diagram tree: primitive
 *          capacity", "Diagram tree: node cap"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_plot_Diagram_rooted_tree(const size_t* parents, size_t n,
                                                                   const datamunge_text* labels, size_t n_labels,
                                                                   datamunge_text title, size_t max_nodes,
                                                                   datamunge_plot_Diagram** out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_PLOT_DIAGRAM_H */
