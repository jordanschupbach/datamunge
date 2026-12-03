/** @file sutherland_hodgman.c
 *  @brief Half-plane emission kernel over the Cohen-Sutherland segment clipper (C port of
 *         sutherland_hodgman.cpp). */
#include <datamunge/algorithms/cohen_sutherland.h>
#include <datamunge/algorithms/sutherland_hodgman.h>
#include <datamunge/base/alloc.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_Point2D Point;

void datamunge_algorithms_SutherlandRun_free(datamunge_algorithms_SutherlandRun* run) {
  if (!run) return;
  datamunge_free(run->polygon);
  datamunge_free(run->steps);
  datamunge_free(run->history);
  datamunge_free(run->history_points);
  memset(run, 0, sizeof *run);
}

/** @brief Inclusive half-plane test of boundary @p e. */
static bool inside(Point p, int e, const double b[4]) {
  return e == 0 ? p.x >= b[0] : e == 1 ? p.x <= b[2] : e == 2 ? p.y >= b[1] : p.y <= b[3];
}

/** @brief Crossing of segment a-b with boundary @p e (via the single-half-plane segment clip). */
static datamunge_status intersection(Point a, Point b, int e, const double box[4], bool a_inside, Point* out) {
  const double m = DBL_MAX;
  double half[4] = {-m, -m, m, m};
  const int k = e == 0 ? 0 : e == 1 ? 2 : e == 2 ? 1 : 3;
  half[k] = box[k];
  datamunge_algorithms_ClippedSegment c;
  DATAMUNGE_TRY(datamunge_algorithms_cohen_sutherland_clip(a.x, a.y, b.x, b.y, half[0], half[1], half[2], half[3], &c));
  if (!c.visible) return datamunge_error(DATAMUNGE_OVERFLOW, "polygon crossing lost");
  if (a_inside) {
    out->x = c.x1;
    out->y = c.y1;
  } else {
    out->x = c.x0;
    out->y = c.y0;
  }
  return DATAMUNGE_OK;
}

/** @brief Grows a buffer of @p elem-byte items to hold @p need items. */
static datamunge_status reserve(void** p, size_t* cap, size_t need, size_t elem) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t c = *cap ? *cap : 8;
  while (c < need) c = c > SIZE_MAX / 2 ? need : 2 * c;
  if (c > SIZE_MAX / elem) return datamunge_error(DATAMUNGE_NO_MEMORY, "polygon: out of memory");
  void* q = datamunge_realloc(*p, c * elem);
  if (!q) return datamunge_error(DATAMUNGE_NO_MEMORY, "polygon: out of memory");
  *p = q;
  *cap = c;
  return DATAMUNGE_OK;
}

/** @brief Bounds the retained history by @p n more values. */
static datamunge_status retain(size_t* retained, size_t n, const datamunge_algorithms_SutherlandOptions* o) {
  if (*retained > SIZE_MAX - n ||
      (o->max_history_values && (*retained > o->max_history_values || n > o->max_history_values - *retained)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "polygon history");
  *retained += n;
  return DATAMUNGE_OK;
}

/** @brief Appends @p p to the phase output under the vertex policy (and to @p step when tracing). */
static datamunge_status emit(datamunge_algorithms_SutherlandRun* r, size_t* poly_cap,
                             const datamunge_algorithms_SutherlandOptions* o, datamunge_algorithms_SutherlandStep* step,
                             Point p) {
  if ((o->max_vertices && r->polygon_size >= o->max_vertices) || r->emissions == SIZE_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "polygon output");
  DATAMUNGE_TRY(reserve((void**)&r->polygon, poly_cap, r->polygon_size + 1, sizeof(Point)));
  r->polygon[r->polygon_size++] = p;
  ++r->emissions;
  if (step) step->emitted[step->emitted_count++] = p;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_sutherland_hodgman_run(const Point* polygon, size_t n, double xmin, double ymin,
                                                             double xmax, double ymax,
                                                             const datamunge_algorithms_SutherlandOptions* o,
                                                             bool capture, datamunge_algorithms_SutherlandRun* out) {
  const double box[4] = {xmin, ymin, xmax, ymax};
  for (int i = 0; i < 4; ++i)
    if (!isfinite(box[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "polygon finite bounds");
  if (box[0] > box[2] || box[1] > box[3]) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "polygon bounds order");
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(polygon[i].x) || !isfinite(polygon[i].y))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "polygon finite vertices");
  if (o->max_vertices && n > o->max_vertices) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "polygon complete vertices");

  datamunge_algorithms_SutherlandRun r;
  memset(&r, 0, sizeof r);
  datamunge_status s = DATAMUNGE_OK;
  Point* input = NULL;
  size_t input_size = 0, input_cap = 0, poly_cap = 0, steps_cap = 0, hist_cap = 0, hp_cap = 0, retained = 0;
  if (n) {
    if ((s = reserve((void**)&r.polygon, &poly_cap, n, sizeof(Point))) != DATAMUNGE_OK) goto fail;
    memcpy(r.polygon, polygon, n * sizeof(Point));
    r.polygon_size = n;
  }
  for (int e = 0; e < 4 && r.polygon_size; ++e) {
    /* input = move(polygon); polygon cleared */
    {
      Point* tp = input;
      size_t tc = input_cap;
      input = r.polygon;
      input_cap = poly_cap;
      input_size = r.polygon_size;
      r.polygon = tp;
      poly_cap = tc;
      r.polygon_size = 0;
    }
    ++r.phases;
    for (size_t i = 0; i < input_size; ++i) {
      if (r.edge_visits == SIZE_MAX || (o->max_edge_visits && r.edge_visits >= o->max_edge_visits)) {
        s = datamunge_error(DATAMUNGE_LENGTH_ERROR, "polygon edge visits");
        goto fail;
      }
      ++r.edge_visits;
      const Point cur = input[i], prev = input[i ? i - 1 : input_size - 1];
      const bool cin = inside(cur, e, box), pin = inside(prev, e, box);
      datamunge_algorithms_SutherlandStep step;
      memset(&step, 0, sizeof step);
      step.boundary = e;
      step.previous = prev;
      step.current = cur;
      step.previous_inside = pin;
      step.current_inside = cin;
      if (cin != pin) {
        Point p = {0};
        if ((s = intersection(prev, cur, e, box, pin, &p)) != DATAMUNGE_OK) goto fail;
        ++r.intersections;
        if ((s = emit(&r, &poly_cap, o, capture ? &step : NULL, p)) != DATAMUNGE_OK) goto fail;
      }
      if (cin && (s = emit(&r, &poly_cap, o, capture ? &step : NULL, cur)) != DATAMUNGE_OK) goto fail;
      if (capture) {
        if ((s = retain(&retained, 5 + 2 * step.emitted_count, o)) != DATAMUNGE_OK) goto fail;
        if ((s = reserve((void**)&r.steps, &steps_cap, r.step_count + 1, sizeof step)) != DATAMUNGE_OK) goto fail;
        r.steps[r.step_count++] = step;
      }
    }
    if (capture) {
      if (r.polygon_size > (SIZE_MAX - 1) / 2) {
        s = datamunge_error(DATAMUNGE_LENGTH_ERROR, "polygon phase history capacity");
        goto fail;
      }
      if ((s = retain(&retained, 1 + 2 * r.polygon_size, o)) != DATAMUNGE_OK) goto fail;
      if ((s = reserve((void**)&r.history, &hist_cap, r.history_count + 1, sizeof *r.history)) != DATAMUNGE_OK ||
          (s = reserve((void**)&r.history_points, &hp_cap, r.history_points_size + r.polygon_size, sizeof(Point))) !=
              DATAMUNGE_OK)
        goto fail;
      r.history[r.history_count].boundary = e;
      r.history[r.history_count].offset = r.history_points_size;
      r.history[r.history_count].count = r.polygon_size;
      ++r.history_count;
      if (r.polygon_size) memcpy(r.history_points + r.history_points_size, r.polygon, r.polygon_size * sizeof(Point));
      r.history_points_size += r.polygon_size;
    }
  }
  datamunge_free(input);
  if (!r.polygon_size) {
    datamunge_free(r.polygon);
    r.polygon = NULL;
  }
  *out = r;
  return DATAMUNGE_OK;
fail:
  datamunge_free(input);
  datamunge_algorithms_SutherlandRun_free(&r);
  return s;
}
