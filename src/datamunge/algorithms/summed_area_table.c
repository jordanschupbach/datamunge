/** @file summed_area_table.c
 *  @brief Integral-image recurrence and inclusive rectangle reads (C port of summed_area_table.cpp). */
#include <datamunge/algorithms/summed_area_table.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <stdint.h>

datamunge_algorithms_SummedAreaOptions datamunge_algorithms_SummedAreaOptions_default(void) {
  datamunge_algorithms_SummedAreaOptions o = {1000000, 1000000, false};
  return o;
}

#define FIN(dst, expr)                                                                   \
  do {                                                                                   \
    double fin_v_ = (expr);                                                              \
    if (!isfinite(fin_v_)) {                                                             \
      st = datamunge_error(DATAMUNGE_OVERFLOW, "summed-area arithmetic");                \
      goto fail;                                                                         \
    }                                                                                    \
    dst = fin_v_;                                                                        \
  } while (0)

datamunge_status datamunge_algorithms_summed_area_build(const double* grid, size_t rows, size_t cols,
                                                        const datamunge_algorithms_SummedAreaOptions* options,
                                                        double** prefix, datamunge_algorithms_SummedAreaStep** steps,
                                                        size_t* step_count) {
  datamunge_algorithms_SummedAreaOptions o = options ? *options : datamunge_algorithms_SummedAreaOptions_default();
  datamunge_status st = DATAMUNGE_OK;
  size_t cells, r, c, w = cols + 1, k = 0;
  double* s;
  datamunge_algorithms_SummedAreaStep* rec = NULL;
  *prefix = NULL;
  *steps = NULL;
  *step_count = 0;
  for (r = 0; r < rows * cols; ++r)
    if (!isfinite(grid[r])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "summed-area finite grid");
  if (rows == SIZE_MAX || cols == SIZE_MAX || rows + 1 > SIZE_MAX / (cols + 1))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "summed-area geometry");
  cells = (rows + 1) * (cols + 1);
  if (o.max_cells && cells > o.max_cells) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "summed-area cells");
  if (o.capture && o.max_records && rows * cols > o.max_records)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "summed-area history");
  s = (double*)datamunge_calloc(cells, sizeof(double));
  if (o.capture && rows * cols != 0) rec = (datamunge_algorithms_SummedAreaStep*)datamunge_alloc(rows * cols * sizeof *rec);
  if (!s || (o.capture && rows * cols != 0 && !rec)) {
    datamunge_free(s);
    datamunge_free(rec);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "summed-area: out of memory");
  }
  for (r = 0; r < rows; ++r)
    for (c = 0; c < cols; ++c) {
      double above = s[r * w + c + 1], left = s[(r + 1) * w + c], diagonal = s[r * w + c], x = grid[r * cols + c];
      double t1, t2, value;
      FIN(t1, x + above);
      FIN(t2, t1 + left);
      FIN(value, t2 - diagonal);
      s[(r + 1) * w + c + 1] = value;
      if (o.capture) {
        datamunge_algorithms_SummedAreaStep step = {r, c, x, above, left, diagonal, value};
        rec[k++] = step;
      }
    }
  *prefix = s;
  *steps = rec;
  *step_count = k;
  return DATAMUNGE_OK;
fail:
  datamunge_free(s);
  datamunge_free(rec);
  return st;
}

datamunge_status datamunge_algorithms_summed_area_query(const double* prefix, size_t rows, size_t cols, size_t r0,
                                                        size_t c0, size_t r1, size_t c1,
                                                        datamunge_algorithms_SummedAreaQuery* out) {
  datamunge_status st = DATAMUNGE_OK;
  datamunge_algorithms_SummedAreaQuery q;
  size_t w = cols + 1;
  double t1, t2;
  if (r0 > r1 || c0 > c1 || r1 >= rows || c1 >= cols)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "summed-area inclusive rectangle");
  q.bottom_right = prefix[(r1 + 1) * w + c1 + 1];
  q.above = prefix[r0 * w + c1 + 1];
  q.left = prefix[(r1 + 1) * w + c0];
  q.diagonal = prefix[r0 * w + c0];
  q.lookups = 4;
  FIN(t1, q.bottom_right - q.above);
  FIN(t2, t1 - q.left);
  FIN(q.value, t2 + q.diagonal);
  *out = q;
  return DATAMUNGE_OK;
fail:
  return st;
}

datamunge_status datamunge_algorithms_summed_area_rect_mean(const double* prefix, size_t rows, size_t cols, size_t r0,
                                                            size_t c0, size_t r1, size_t c1, double* out) {
  datamunge_algorithms_SummedAreaQuery q;
  DATAMUNGE_TRY(datamunge_algorithms_summed_area_query(prefix, rows, cols, r0, c0, r1, c1, &q));
  *out = q.value / (double)((r1 - r0 + 1) * (c1 - c0 + 1));
  return DATAMUNGE_OK;
}

void datamunge_algorithms_summed_area_example_grid(double out[36]) {
  size_t r, c;
  for (r = 0; r < 6; ++r)
    for (c = 0; c < 6; ++c) out[r * 6 + c] = (double)(r * 6 + c + 1);
}
