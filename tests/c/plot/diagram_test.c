/** @file diagram_test.c
 *  @brief Native diagrams: validation messages, node sizing, boundary anchoring, wrapping,
 *         copies, rooted trees, file output and a golden SVG produced by the former C++ code. */
#include <datamunge/plot/diagram.h>

#include <datamunge/base/alloc.h>

#include "../check.h"

#include <locale.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static datamunge_text T(const char* s) {
  datamunge_text t;
  t.data = s;
  t.size = strlen(s);
  return t;
}

static datamunge_plot_DiagramPoint P(double x, double y) {
  datamunge_plot_DiagramPoint p;
  p.x = x;
  p.y = y;
  return p;
}

static const datamunge_plot_RGB INK = {15, 23, 42, 1.0};

/* Expected bytes from the C++ implementation before the port (path with arrow, script label). */
static const char* const GOLDEN =
    "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"100.000\" height=\"81.739\" viewBox=\"0 0 115.000 94.000\" role=\"img\"><title>Method diagram</title>\n"
    "<defs>\n"
    "<path id=\"dm-g-18\" d=\"M50 0 L421 0 L449 174 L424 174 C419 144 412 100 402 85 C395 77 329 77 307 77 L127 77 L233 180 C389 318 449 372 449 472 C449 586 359 666 237 666 C124 666 50 574 50 485 C50 429 100 429 103 429 C120 429 155 441 155 482 C155 508 137 534 102 534 C94 534 92 534 89 533 C112 598 166 635 224 635 C315 635 358 554 358 472 C358 392 308 313 253 251 L61 37 C50 26 50 24 50 0 Z\"/>\n"
    "<path id=\"dm-g-76\" d=\"M33 0 C66 1 119 3 144 3 C169 3 218 1 255 0 L255 31 C188 31 177 31 177 76 L177 694 L33 683 L33 652 C103 652 111 645 111 596 L111 76 C111 31 100 31 33 31 Z\"/>\n"
    "</defs>\n"
    "<rect width=\"100%\" height=\"100%\" fill=\"white\"/>\n"
    "<polyline points=\"37.500,56.500 77.500,56.500 \" fill=\"rgb(255,255,255)\" fill-opacity=\"0.000\" stroke=\"rgb(200,0,0)\" stroke-opacity=\"0.500\" stroke-width=\"1.500\" stroke-linejoin=\"round\"/>\n"
    "<polygon points=\"77.500,56.500 66.000,51.670 66.000,61.330\" fill=\"rgb(200,0,0)\" fill-opacity=\"0.500\"/>\n"
    "<text aria-hidden=\"true\" opacity=\"0\" x=\"57.500\" y=\"39.700\" text-anchor=\"middle\" font-size=\"10.000\" fill=\"rgb(15,23,42)\" fill-opacity=\"1.000\">l\xC2\xB2""</text>\n"
    "<g role=\"img\" aria-label=\"l\xC2\xB2""\" fill=\"rgb(15,23,42)\" fill-opacity=\"1.000\"><title>l\xC2\xB2""</title>\n"
    "<use href=\"#dm-g-76\" transform=\"translate(54.365 39.700) scale(0.010000 -0.010000)\"/>\n"
    "<use href=\"#dm-g-18\" transform=\"translate(57.135 35.700) scale(0.007000 -0.007000)\"/>\n"
    "</g>\n"
    "</svg>\n"
;

static int count(const char* s, const char* needle) {
  int n = 0;
  for (const char* p = strstr(s, needle); p; p = strstr(p + 1, needle)) ++n;
  return n;
}

int main(void) {
  datamunge_plot_Diagram* d = NULL;
  datamunge_plot_Diagram* c = NULL;
  char* svg = NULL;
  size_t n = 0;
  double w = 0;
  datamunge_plot_DiagramStroke stroke = datamunge_plot_DiagramStroke_default();
  datamunge_plot_DiagramNodeStyle style = datamunge_plot_DiagramNodeStyle_default();

  /* defaults match the C++ member initialisers */
  CHECK(stroke.width == 2 && stroke.color.r == 51 && !stroke.arrow && !stroke.dashed);
  CHECK(style.width == 3.8 && style.height == 1.2 && style.font_size == 18 && style.padding == 12 &&
        style.corner_radius == 9 && style.fill.b == 255 && style.ink.r == 15 && !style.circle);

  /* construction */
  CHECK_STATUS(datamunge_plot_Diagram_create(0, 100, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Diagram: sizes must be positive and finite");
  CHECK_STATUS(datamunge_plot_Diagram_create(64, INFINITY, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_plot_Diagram_create(20, 100, &d));
  CHECK(datamunge_plot_Diagram_unit(d) == 20 && datamunge_plot_Diagram_max_width(d) == 100);
  CHECK_STATUS(datamunge_plot_Diagram_to_svg(d, &svg, &n), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "Diagram: cannot render an empty diagram");

  /* golden scene */
  {
    datamunge_plot_DiagramPoint pts[2] = {{0, 0}, {2, 0}};
    datamunge_plot_DiagramStroke s = {{200, 0, 0, 0.5}, 1.5, true, false};
    CHECK_OK(datamunge_plot_Diagram_path(d, pts, 2, &s));
    CHECK_OK(datamunge_plot_Diagram_text(d, P(1, 1), T("l\xc2\xb2"), 10, INK));
    CHECK_OK(datamunge_plot_Diagram_to_svg(d, &svg, &n));
    CHECK_STR(svg, GOLDEN);
    CHECK(n == strlen(GOLDEN));
    datamunge_free(svg);
  }
  /* the numbers stay '.'-separated under a comma locale */
  if (setlocale(LC_ALL, "de_DE.UTF-8") || setlocale(LC_ALL, "de_DE")) {
    CHECK_OK(datamunge_plot_Diagram_to_svg(d, &svg, &n));
    CHECK_STR(svg, GOLDEN);
    datamunge_free(svg);
    setlocale(LC_ALL, "C");
  }
  /* deep copy */
  CHECK_OK(datamunge_plot_Diagram_clone(d, &c));
  CHECK(datamunge_plot_Diagram_item_count(c) == 2);
  CHECK_OK(datamunge_plot_Diagram_text(c, P(0, 0), T("more"), 10, INK));
  CHECK(datamunge_plot_Diagram_item_count(c) == 3 && datamunge_plot_Diagram_item_count(d) == 2);
  datamunge_plot_Diagram_free(c);
  datamunge_plot_Diagram_free(d);
  datamunge_plot_Diagram_free(NULL);

  /* validation messages */
  CHECK_OK(datamunge_plot_Diagram_create(64, 1100, &d));
  CHECK_STATUS(datamunge_plot_Diagram_node(d, T("a"), P(NAN, 0), T("x"), NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Diagram: coordinates must be finite");
  style.padding = -1;
  CHECK_STATUS(datamunge_plot_Diagram_node(d, T("a"), P(0, 0), T("x"), &style), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Diagram: padding and corner radius must be finite and nonnegative");
  style = datamunge_plot_DiagramNodeStyle_default();
  style.ink.alpha = NAN;
  CHECK_STATUS(datamunge_plot_Diagram_node(d, T("a"), P(0, 0), T("x"), &style), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Diagram: opacity must be finite");
  CHECK_STATUS(datamunge_plot_Diagram_node(d, T(""), P(0, 0), T("x"), NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Diagram: node ids must be nonempty and unique");
  CHECK_OK(datamunge_plot_Diagram_node(d, T("a"), P(0, 0), T("Input"), NULL));
  CHECK_STATUS(datamunge_plot_Diagram_node(d, T("a"), P(5, 0), T("x"), NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_plot_Diagram_node(d, T("b"), P(5, 0), T("Output"), NULL));
  CHECK_STATUS(datamunge_plot_Diagram_edge(d, T("a"), T("zz"), T(""), NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Diagram: unknown node zz");
  CHECK_STATUS(datamunge_plot_Diagram_edge(d, T("a"), T("a"), T(""), NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Diagram: edge nodes must have different centres");
  CHECK_OK(datamunge_plot_Diagram_node(d, T("c"), P(1, 0), T("Overlap"), NULL));
  CHECK_STATUS(datamunge_plot_Diagram_link(d, T("a"), T("c"), T(""), NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Diagram: connected node boxes overlap");
  CHECK(datamunge_plot_Diagram_item_count(d) == 3);
  {
    datamunge_plot_DiagramPoint same[3] = {{1, 1}, {1, 1}, {1, 1}};
    CHECK_STATUS(datamunge_plot_Diagram_path(d, same, 3, NULL), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "Diagram: a path needs two distinct points");
    CHECK_STATUS(datamunge_plot_Diagram_polygon(d, same, 2, INK, NULL), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "Diagram: a polygon needs three vertices");
    stroke.width = 0;
    CHECK_STATUS(datamunge_plot_Diagram_path(d, same, 3, &stroke), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "Diagram: sizes must be positive and finite");
    stroke = datamunge_plot_DiagramStroke_default();
    CHECK_STATUS(datamunge_plot_Diagram_raster(d, P(0, 0), 1, 1, 2, &INK, 1), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "Diagram: raster cells must fill whole rows");
    CHECK_STATUS(datamunge_plot_Diagram_ellipse(d, P(0, 0), 1, -1, INK, NULL), DATAMUNGE_INVALID_ARGUMENT);
  }
  CHECK(datamunge_plot_Diagram_item_count(d) == 3);

  /* an edge ends on the box boundary: box "b" is 3.8 units wide around x = 5, so the arrow tip is
   * at 5 - 1.9 = 3.1 units = 198.4 px from the left of the content, and has a label */
  CHECK_OK(datamunge_plot_Diagram_edge(d, T("a"), T("b"), T("go"), NULL));
  CHECK(datamunge_plot_Diagram_item_count(d) == 5);
  CHECK_OK(datamunge_plot_Diagram_to_svg(d, &svg, &n));
  CHECK(strlen(svg) == n);
  CHECK(count(svg, "<polyline") == 1);
  CHECK(count(svg, "fill=\"white\"/>") == 2); /* background + edge-label backing */
  CHECK_CONTAINS(svg, ">Input</text>");
  CHECK_CONTAINS(svg, "aria-label=\"go\"");
  datamunge_free(svg);
  datamunge_plot_Diagram_free(d);

  /* text: escaping, scripts, wrapping and widths */
  CHECK_STATUS(datamunge_plot_Diagram_measure_text(T("x"), 0, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_plot_Diagram_measure_text(T(""), 12, &w));
  CHECK(w == 0);
  {
    double one, two, sub, q, ell, l;
    CHECK_OK(datamunge_plot_Diagram_measure_text(T("1"), 10, &one));
    CHECK_OK(datamunge_plot_Diagram_measure_text(T("11"), 20, &two));
    CHECK(two == 4 * one);
    CHECK_OK(datamunge_plot_Diagram_measure_text(T("\xe2\x82\x81"), 10, &sub)); /* subscript one: 0.7 size */
    CHECK_NEAR(sub, 0.7 * one, 1e-12);
    CHECK_OK(datamunge_plot_Diagram_measure_text(T("?"), 10, &q));
    CHECK_OK(datamunge_plot_Diagram_measure_text(T("\xe4\xb8\xad"), 10, &w)); /* missing glyph */
    CHECK(w == q);
    CHECK_OK(datamunge_plot_Diagram_measure_text(T("\xe2\x84\x93"), 10, &ell)); /* script ell = l */
    CHECK_OK(datamunge_plot_Diagram_measure_text(T("l"), 10, &l));
    CHECK(ell == l);
  }
  CHECK_OK(datamunge_plot_Diagram_create(64, 1100, &d));
  CHECK_OK(datamunge_plot_Diagram_text(d, P(0, 0), T("<a & \"b\">\n"), 18, INK));
  style = datamunge_plot_DiagramNodeStyle_default();
  style.width = 1;
  CHECK_OK(datamunge_plot_Diagram_node(d, T("w"), P(0, -3), T("several words that wrap"), &style));
  CHECK_OK(datamunge_plot_Diagram_to_svg(d, &svg, &n));
  CHECK_CONTAINS(svg, ">&lt;a &amp; &quot;b&quot;&gt;</text>");
  CHECK(count(svg, "<text ") == 2 + 4); /* "..." and "" (trailing newline), then one per word */
  CHECK(count(svg, "<rect x=") == 1);
  datamunge_free(svg);
  datamunge_plot_Diagram_free(d);

  /* rooted trees */
  {
    const size_t parents[4] = {SIZE_MAX, 0, 0, 1};
    const size_t bad[3] = {SIZE_MAX, 2, 1};
    datamunge_text labels[4] = {{"r", 1}, {"a", 1}, {"b", 1}, {"c", 1}};
    CHECK_STATUS(datamunge_plot_Diagram_rooted_tree(parents, 4, labels, 3, T(""), 1000, &d), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "Diagram tree: parent/label sizes differ");
    CHECK_STATUS(datamunge_plot_Diagram_rooted_tree(parents + 1, 3, labels, 3, T(""), 1000, &d),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "Diagram tree: index0 must be the root");
    CHECK_STATUS(datamunge_plot_Diagram_rooted_tree(bad, 3, labels, 3, T(""), 1000, &d), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "Diagram tree: disconnected cycle");
    CHECK_STATUS(datamunge_plot_Diagram_rooted_tree(parents, 4, labels, 4, T(""), 3, &d), DATAMUNGE_LENGTH_ERROR);
    CHECK_STR(datamunge_last_error(), "Diagram tree: node cap");
    CHECK_OK(datamunge_plot_Diagram_rooted_tree(parents, 4, labels, 4, T("Tree"), 1000, &d));
    CHECK(datamunge_plot_Diagram_item_count(d) == 4 + 3 + 1);
    CHECK_OK(datamunge_plot_Diagram_to_svg(d, &svg, &n));
    CHECK(count(svg, "<polyline") == 3 && count(svg, "<polygon") == 3);
    CHECK_CONTAINS(svg, ">Tree</text>");
    datamunge_free(svg);
    datamunge_plot_Diagram_free(d);
    CHECK_OK(datamunge_plot_Diagram_rooted_tree(NULL, 0, NULL, 0, T(""), 0, &d));
    CHECK_OK(datamunge_plot_Diagram_to_svg(d, &svg, &n));
    CHECK_CONTAINS(svg, ">Empty tree</text>");
    datamunge_free(svg);

    /* files */
    CHECK_STATUS(datamunge_plot_Diagram_save_svg(d, T("/nonexistent-dir/x.svg")), DATAMUNGE_RUNTIME_ERROR);
    CHECK_STR(datamunge_last_error(), "Diagram: cannot write /nonexistent-dir/x.svg");
    datamunge_plot_Diagram_free(d);
  }
  return check_finish();
}
