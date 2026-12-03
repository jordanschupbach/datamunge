/** @file polygon_clip.c
 *  @brief Sutherland-Hodgman polygon clipping (C port of polygon_clip.hpp).
 */
#include <datamunge/geometry/polygon_clip.h>
#include <datamunge/base/alloc.h>
#include <datamunge/geometry/segment_intersection.h>
#include <string.h>

typedef struct point_buf {
  datamunge_geometry_Point2D* data;
  size_t size, cap;
} point_buf;

static datamunge_status push(point_buf* b, datamunge_geometry_Point2D p) {
  if (b->size == b->cap) {
    const size_t cap = b->cap ? 2 * b->cap : 8;
    datamunge_geometry_Point2D* d = (datamunge_geometry_Point2D*)datamunge_realloc(b->data, cap * sizeof *d);
    if (!d) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    b->data = d;
    b->cap = cap;
  }
  b->data[b->size++] = p;
  return DATAMUNGE_OK;
}

static datamunge_status add_intersection(point_buf* b, datamunge_geometry_Point2D prev, datamunge_geometry_Point2D cur,
                                         datamunge_geometry_Point2D a, datamunge_geometry_Point2D e) {
  int found = 0;
  datamunge_geometry_Point2D x = {0.0, 0.0};
  DATAMUNGE_TRY(datamunge_geometry_line_intersection_point(prev, cur, a, e, &found, &x));
  return found ? push(b, x) : DATAMUNGE_OK;
}

static datamunge_status clip_edges(point_buf* output, point_buf* input, const datamunge_geometry_Point2D* clip,
                                   size_t clip_n) {
  for (size_t i = 0; i < clip_n && output->size != 0; ++i) {
    const datamunge_geometry_Point2D edge_a = clip[i];
    const datamunge_geometry_Point2D edge_b = clip[(i + 1) % clip_n];
    point_buf t = *input;
    *input = *output;
    *output = t;
    output->size = 0;
    const size_t n = input->size;
    for (size_t j = 0; j < n; ++j) {
      const datamunge_geometry_Point2D current = input->data[j];
      const datamunge_geometry_Point2D prev = input->data[(j + n - 1) % n];
      const int current_inside = datamunge_geometry_inside_clip_edge(current, edge_a, edge_b);
      const int prev_inside = datamunge_geometry_inside_clip_edge(prev, edge_a, edge_b);
      if (current_inside) {
        if (!prev_inside) DATAMUNGE_TRY(add_intersection(output, prev, current, edge_a, edge_b));
        DATAMUNGE_TRY(push(output, current));
      } else if (prev_inside) {
        DATAMUNGE_TRY(add_intersection(output, prev, current, edge_a, edge_b));
      }
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_clip_polygon(const datamunge_geometry_Point2D* subject, size_t subject_n,
                                                 const datamunge_geometry_Point2D* clip, size_t clip_n,
                                                 datamunge_geometry_Point2D** out, size_t* out_n) {
  point_buf output = {NULL, 0, 0}, input = {NULL, 0, 0};
  datamunge_status s = DATAMUNGE_OK;
  for (size_t i = 0; i < subject_n && s == DATAMUNGE_OK; ++i) s = push(&output, subject[i]);
  if (s == DATAMUNGE_OK) s = clip_edges(&output, &input, clip, clip_n);
  datamunge_free(input.data);
  if (s != DATAMUNGE_OK) {
    datamunge_free(output.data);
    return s;
  }
  if (output.size == 0) {
    datamunge_free(output.data);
    output.data = NULL;
  }
  *out = output.data;
  *out_n = output.size;
  return DATAMUNGE_OK;
}
