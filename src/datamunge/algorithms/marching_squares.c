/* Shared checked crossed-edge contour producer with explicit saddle pairing. */
#include <datamunge/algorithms/marching_squares.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_MarchingSquaresAnalysis Analysis;
typedef datamunge_algorithms_MarchingSquaresTrace Trace;

static datamunge_status no_memory(void) {
  return (void)datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"), DATAMUNGE_NO_MEMORY;
}

static datamunge_status product(size_t a, size_t b, size_t* out) {
  if (a && b > SIZE_MAX / a)
    return (void)datamunge_error(DATAMUNGE_LENGTH_ERROR, "Marching squares: count overflow"), DATAMUNGE_LENGTH_ERROR;
  *out = a * b;
  return DATAMUNGE_OK;
}

static datamunge_status admit(Trace* trace, size_t count, size_t quota) {
  if (!trace) return DATAMUNGE_OK;
  if (count > SIZE_MAX - trace->captured_entries)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Marching squares: capture overflow");
  trace->captured_entries += count;
  if (quota && trace->captured_entries > quota) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Marching squares: capture quota");
  return DATAMUNGE_OK;
}

static datamunge_status reserve(void** data, size_t* cap, size_t need, size_t elem) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t nc = *cap ? *cap : 16;
  while (nc < need) nc = nc > SIZE_MAX / 2 ? need : nc * 2;
  if (nc > SIZE_MAX / elem) return no_memory();
  void* p = datamunge_realloc(*data, nc * elem);
  if (!p) return no_memory();
  *data = p;
  *cap = nc;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_marching_squares_validate(const double* grid, size_t rows, size_t cols,
                                                                double iso, int rule) {
  if (!isfinite(iso) || (rule != DATAMUNGE_ALGORITHMS_MARCHING_ABOVE_DISCONNECTED &&
                         rule != DATAMUNGE_ALGORITHMS_MARCHING_ABOVE_CONNECTED))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Marching squares: invalid level or saddle rule");
  if (!rows) cols = 0;
  for (size_t r = 0; r < rows; ++r)
    for (size_t c = 0; c < cols; ++c)
      if (!isfinite(grid[r * cols + c])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Marching squares: nonfinite sample");
  if ((rows && rows - 1 > 9007199254740992ULL) || (cols && cols - 1 > 9007199254740992ULL))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Marching squares: grid index exceeds exact double integer coordinates");
  size_t t = 0, cells = 0, twice = 0;
  DATAMUNGE_TRY(product(rows, cols, &t));
  DATAMUNGE_TRY(product(rows ? rows - 1 : 0, cols ? cols - 1 : 0, &cells));
  DATAMUNGE_TRY(product(cells, 4, &t));
  DATAMUNGE_TRY(product(cells, 2, &twice));
  if (twice > (size_t)PTRDIFF_MAX / sizeof(datamunge_algorithms_ContourSegment))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Marching squares: segment geometry");
  return DATAMUNGE_OK;
}

static datamunge_status fraction(double fa, double fb, double iso, bool* scaled, double* out) {
  const double numerator = iso - fa, denominator = fb - fa;
  double t = numerator / denominator;
  *scaled = false;
  if (!isfinite(numerator) || !isfinite(denominator) || !isfinite(t)) {
    *scaled = true;
    double scale = fabs(fa);
    if (scale < fabs(fb)) scale = fabs(fb);
    if (scale < fabs(iso)) scale = fabs(iso);
    t = (iso / scale - fa / scale) / (fb / scale - fa / scale);
  }
  if (!isfinite(t)) return datamunge_error(DATAMUNGE_OVERFLOW, "Marching squares: nonfinite crossing fraction");
  *out = t < 0. ? 0. : (1. < t ? 1. : t);
  return DATAMUNGE_OK;
}

typedef struct producer {
  Analysis* out;
  Trace* trace;
  size_t quota;
  size_t segment_cap, cell_cap, crossing_cap;
} producer;

static datamunge_status segment(producer* p, const datamunge_algorithms_MarchingCell* cell, unsigned a, unsigned b) {
  if (!cell->crossed[a] || !cell->crossed[b])
    return datamunge_error(DATAMUNGE_LOGIC_ERROR, "Marching squares: case selected noncrossing edge");
  DATAMUNGE_TRY(admit(p->trace, 1, p->quota));
  Analysis* out = p->out;
  DATAMUNGE_TRY(reserve((void**)&out->segments, &p->segment_cap, out->segment_count + 1, sizeof *out->segments));
  datamunge_algorithms_ContourSegment s = {{cell->points[a][0], cell->points[a][1], cell->points[b][0], cell->points[b][1]}};
  out->segments[out->segment_count++] = s;
  ++out->work.segments;
  return DATAMUNGE_OK;
}

static datamunge_status produce(const double* grid, size_t rows, size_t cols, double iso, int rule, Trace* trace,
                                size_t quota, Analysis* out) {
  DATAMUNGE_TRY(datamunge_algorithms_marching_squares_validate(grid, rows, cols, iso, rule));
  if (!rows) cols = 0;
  if (trace) {
    size_t n = 0;
    DATAMUNGE_TRY(product(rows, cols, &n));
    DATAMUNGE_TRY(admit(trace, n, quota));
    trace->grid = (double*)datamunge_alloc(n * sizeof(double));
    if (!trace->grid) return no_memory();
    if (n) memcpy(trace->grid, grid, n * sizeof(double));
    trace->rows = rows;
    trace->cols = cols;
    trace->iso = iso;
    trace->connectivity = rule;
  }
  producer p = {out, trace, quota, 0, 0, 0};
  static const unsigned ends[4][2] = {{0, 1}, {1, 2}, {3, 2}, {0, 3}};
  for (size_t r = 0; r + 1 < rows; ++r)
    for (size_t c = 0; c + 1 < cols; ++c) {
      datamunge_algorithms_MarchingCell cell;
      memset(&cell, 0, sizeof cell);
      cell.row = r;
      cell.column = c;
      cell.values[0] = grid[r * cols + c];
      cell.values[1] = grid[r * cols + c + 1];
      cell.values[2] = grid[(r + 1) * cols + c + 1];
      cell.values[3] = grid[(r + 1) * cols + c];
      cell.segment_begin = out->segment_count;
      cell.segment_end = out->segment_count;
      bool above[4];
      for (unsigned k = 0; k < 4; ++k) {
        above[k] = cell.values[k] >= iso;
        if (above[k]) cell.case_index |= 1u << k;
        ++out->work.classifications;
      }
      ++out->work.cells;
      const double x = (double)c, y = (double)r;
      const double corners[4][2] = {{x, y}, {x + 1, y}, {x + 1, y + 1}, {x, y + 1}};
      for (unsigned edge = 0; edge < 4; ++edge) {
        const unsigned a = ends[edge][0], b = ends[edge][1];
        cell.crossed[edge] = above[a] != above[b];
        if (!cell.crossed[edge]) continue;
        bool scaled = false;
        double t = 0;
        DATAMUNGE_TRY(fraction(cell.values[a], cell.values[b], iso, &scaled, &t));
        cell.points[edge][0] = corners[a][0] + t * (corners[b][0] - corners[a][0]);
        cell.points[edge][1] = corners[a][1] + t * (corners[b][1] - corners[a][1]);
        ++out->work.interpolations;
        if (trace) {
          DATAMUNGE_TRY(admit(trace, 1, quota));
          DATAMUNGE_TRY(reserve((void**)&trace->crossings, &p.crossing_cap, trace->crossing_count + 1,
                                sizeof *trace->crossings));
          datamunge_algorithms_MarchingCrossing x0 = {r, c, edge, cell.values[a], cell.values[b], t,
                                                      {cell.points[edge][0], cell.points[edge][1]}, scaled};
          trace->crossings[trace->crossing_count++] = x0;
        }
      }
      switch (cell.case_index) {
        case 0:
        case 15: break;
        case 1:
        case 14: DATAMUNGE_TRY(segment(&p, &cell, 3, 0)); break;
        case 2:
        case 13: DATAMUNGE_TRY(segment(&p, &cell, 0, 1)); break;
        case 3:
        case 12: DATAMUNGE_TRY(segment(&p, &cell, 3, 1)); break;
        case 4:
        case 11: DATAMUNGE_TRY(segment(&p, &cell, 1, 2)); break;
        case 6:
        case 9: DATAMUNGE_TRY(segment(&p, &cell, 0, 2)); break;
        case 7:
        case 8: DATAMUNGE_TRY(segment(&p, &cell, 3, 2)); break;
        case 5:
        case 10: {
          ++out->work.saddle_cells;
          const bool first = cell.case_index == 5;
          const bool disconnect = rule == DATAMUNGE_ALGORITHMS_MARCHING_ABOVE_DISCONNECTED;
          if (first == disconnect) {
            DATAMUNGE_TRY(segment(&p, &cell, 3, 0));
            DATAMUNGE_TRY(segment(&p, &cell, 1, 2));
          } else {
            DATAMUNGE_TRY(segment(&p, &cell, 0, 1));
            DATAMUNGE_TRY(segment(&p, &cell, 3, 2));
          }
          break;
        }
        default: return datamunge_error(DATAMUNGE_LOGIC_ERROR, "Marching squares: invalid case mask");
      }
      cell.segment_end = out->segment_count;
      if (trace) {
        DATAMUNGE_TRY(admit(trace, 1, quota));
        DATAMUNGE_TRY(reserve((void**)&trace->cells, &p.cell_cap, trace->cell_count + 1, sizeof *trace->cells));
        trace->cells[trace->cell_count++] = cell;
      }
    }
  return DATAMUNGE_OK;
}

void datamunge_algorithms_MarchingSquaresAnalysis_free(Analysis* p) {
  if (!p) return;
  datamunge_free(p->segments);
  memset(p, 0, sizeof *p);
}

void datamunge_algorithms_MarchingSquaresTrace_free(Trace* p) {
  if (!p) return;
  datamunge_free(p->grid);
  datamunge_free(p->cells);
  datamunge_free(p->crossings);
  datamunge_algorithms_MarchingSquaresAnalysis_free(&p->analysis);
  memset(p, 0, sizeof *p);
}

void datamunge_algorithms_MarchingRadialStudy_free(datamunge_algorithms_MarchingRadialStudy* p) {
  if (!p) return;
  datamunge_free(p->grid);
  datamunge_free(p->midpoint_errors);
  datamunge_algorithms_MarchingSquaresAnalysis_free(&p->contour);
  memset(p, 0, sizeof *p);
}

datamunge_status datamunge_algorithms_marching_squares_analyze(const double* grid, size_t rows, size_t cols, double iso,
                                                               int connectivity, Analysis* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = produce(grid, rows, cols, iso, connectivity, NULL, 0, out);
  if (st) datamunge_algorithms_MarchingSquaresAnalysis_free(out);
  return st;
}

datamunge_status datamunge_algorithms_marching_squares_trace(const double* grid, size_t rows, size_t cols, double iso,
                                                             int connectivity, size_t max_entries, Trace* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = produce(grid, rows, cols, iso, connectivity, out, max_entries, &out->analysis);
  if (st) datamunge_algorithms_MarchingSquaresTrace_free(out);
  return st;
}

static datamunge_status radial(size_t size, double radius, datamunge_algorithms_MarchingRadialStudy* out) {
  if (!isfinite(radius) || radius < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Marching squares: invalid radial level");
  size_t n = 0;
  DATAMUNGE_TRY(product(size, size, &n));
  if (size > (size_t)PTRDIFF_MAX / sizeof(double) || size > (size_t)PTRDIFF_MAX / 24)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Marching squares: radial allocation geometry");
  if (n > SIZE_MAX / sizeof(double)) return no_memory();
  out->grid = (double*)datamunge_alloc(n * sizeof(double));
  if (!out->grid) return no_memory();
  out->size = size;
  const double center = ((double)size - 1) * .5;
  for (size_t r = 0; r < size; ++r)
    for (size_t c = 0; c < size; ++c) {
      const double dx = (double)c - center, dy = (double)r - center;
      out->grid[r * size + c] = sqrt(dx * dx + dy * dy);
    }
  DATAMUNGE_TRY(datamunge_algorithms_marching_squares_analyze(out->grid, size, size, radius,
                                                              DATAMUNGE_ALGORITHMS_MARCHING_ABOVE_DISCONNECTED,
                                                              &out->contour));
  const size_t m = out->contour.segment_count;
  out->midpoint_errors = (double*)datamunge_alloc(m * sizeof(double));
  if (!out->midpoint_errors) return no_memory();
  for (size_t k = 0; k < m; ++k) {
    const double* s = out->contour.segments[k].v;
    const double dx = .5 * (s[0] + s[2]) - center, dy = .5 * (s[1] + s[3]) - center;
    const double error = fabs(sqrt(dx * dx + dy * dy) - radius);
    out->midpoint_errors[k] = error;
    out->mean_midpoint_error += error;
    out->maximum_midpoint_error = out->maximum_midpoint_error < error ? error : out->maximum_midpoint_error;
  }
  if (m) out->mean_midpoint_error /= (double)m;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_marching_radial_study(size_t size, double radius,
                                                            datamunge_algorithms_MarchingRadialStudy* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = radial(size, radius, out);
  if (st) datamunge_algorithms_MarchingRadialStudy_free(out);
  return st;
}
