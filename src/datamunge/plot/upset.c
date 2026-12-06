/** @file upset.c
 *  @brief Native exclusive membership counts and UpSet plot layers.
 */
#include <datamunge/plot/upset.h>

#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/** @brief One unique nonempty pattern represented by its first input row. */
typedef struct Pattern {
  uint64_t hash; /**< Hash of normalized Boolean flags. */
  size_t row;    /**< First matching row. */
  size_t count;  /**< Items with this pattern. */
} Pattern;

/** @brief Color of bars, labels, and present membership dots. */
static const datamunge_plot_RGB ink = {31,41,55,1};

/** @brief Color of absent membership dots. */
static const datamunge_plot_RGB faint = {209,213,219,1};

/** @brief Spacing between successive set rows. */
static const double row_height = .7;

/** @brief Reports a membership table whose scratch or result is too large. */
static datamunge_status too_large(void) {
  return datamunge_error(DATAMUNGE_LENGTH_ERROR, "upset_intersections: too many items or sets");
}

/** @brief Reports failed allocation of intersection or plotting scratch. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate UpSet scratch");
}

/** @brief Validates that all rows share the same number of sets. */
static datamunge_status check_rows(const datamunge_cvec_u8* membership, size_t count) {
  if (count && !membership) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "upset_intersections: missing rows");
  for (size_t i = 0; i < count; ++i)
    if (membership[i].size != membership[0].size || (membership[i].size && !membership[i].data))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "upset_intersections: rows differ in length");
  return DATAMUNGE_OK;
}

/** @brief Tests equality after normalizing nonzero bytes to true. */
static bool equal_rows(datamunge_cvec_u8 a, datamunge_cvec_u8 b) {
  for (size_t s = 0; s < a.size; ++s)
    if ((!datamunge_cvec_u8_get(a, s)) != (!datamunge_cvec_u8_get(b, s))) return false;
  return true;
}

/** @brief Orders by largest count, breaking ties by earliest occurrence. */
static int by_count(const void* first, const void* second) {
  const Pattern* a = first;
  const Pattern* b = second;
  if (a->count != b->count) return a->count > b->count ? -1 : 1;
  return (a->row > b->row) - (a->row < b->row);
}

/** @brief Hashes a membership row and checks whether it contains any true entries. */
static bool row_hash(datamunge_cvec_u8 row, uint64_t* out) {
  uint64_t hash = UINT64_C(14695981039346656037);
  bool any = false;
  for (size_t s = 0; s < row.size; ++s) {
    const bool member = datamunge_cvec_u8_get(row, s) != 0;
    any |= member;
    hash = (hash ^ (uint64_t)member) * UINT64_C(1099511628211);
  }
  *out = hash;
  return any;
}

/** @brief Counts and sorts patterns from a validated table. The caller owns the allocated records. */
static datamunge_status collect(const datamunge_cvec_u8* membership, size_t count, Pattern** out, size_t* n_patterns) {
  *out = NULL;
  *n_patterns = 0;
  if (!count || !membership[0].size) return DATAMUNGE_OK;
  if (count > SIZE_MAX / sizeof(Pattern) || count > SIZE_MAX / sizeof(size_t) / 4) return too_large();
  size_t capacity = 2;
  while (capacity / 2 < count) capacity *= 2;
  const size_t mask = capacity - 1;
  size_t* slots = datamunge_calloc(capacity, sizeof(*slots));
  Pattern* patterns = datamunge_alloc(count * sizeof(*patterns));
  if (!slots || !patterns) {
    datamunge_free(patterns);
    datamunge_free(slots);
    return no_memory();
  }
  size_t used = 0;
  for (size_t i = 0; i < count; ++i) {
    uint64_t hash;
    if (!row_hash(membership[i], &hash)) continue;
    size_t slot = (size_t)(hash ^ (hash >> 32)) & mask;
    while (slots[slot]) {
      const Pattern p = patterns[slots[slot] - 1];
      if (p.hash == hash && equal_rows(membership[i], membership[p.row])) break;
      slot = (slot + 1) & mask;
    }
    if (!slots[slot]) {
      patterns[used] = (Pattern){hash, i, 0};
      slots[slot] = ++used;
    }
    ++patterns[slots[slot] - 1].count;
  }
  qsort(patterns, used, sizeof(*patterns), by_count);
  datamunge_free(slots);
  *out = patterns;
  *n_patterns = used;
  return DATAMUNGE_OK;
}

void datamunge_plot_upset_intersections_free(datamunge_plot_UpsetIntersections* intersections) {
  if (!intersections) return;
  datamunge_free(intersections->members);
  datamunge_free(intersections->counts);
  *intersections = (datamunge_plot_UpsetIntersections){0};
}

datamunge_status datamunge_plot_upset_intersections(const datamunge_cvec_u8* membership, size_t count,
    datamunge_plot_UpsetIntersections* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "upset_intersections: missing output");
  DATAMUNGE_TRY(check_rows(membership, count));
  Pattern* patterns;
  size_t used;
  DATAMUNGE_TRY(collect(membership, count, &patterns, &used));
  datamunge_plot_UpsetIntersections result = {NULL, NULL, used, count ? membership[0].size : 0};
  datamunge_status status = DATAMUNGE_OK;
  if (used > 0) {
    const size_t width = result.width;
    if (used > SIZE_MAX / width) status = too_large();
    else {
      result.members = datamunge_alloc(used * width);
      result.counts = datamunge_alloc(used * sizeof(*result.counts));
      if (!result.members || !result.counts) status = no_memory();
      else {
        for (size_t i = 0; i < used; ++i) {
          result.counts[i] = patterns[i].count;
          for (size_t s = 0; s < width; ++s)
            result.members[i * width + s] = datamunge_cvec_u8_get(membership[patterns[i].row], s) != 0;
        }
      }
    }
  }
  datamunge_free(patterns);
  if (status == DATAMUNGE_OK) *out = result;
  else datamunge_plot_upset_intersections_free(&result);
  return status;
}

/** @brief Draws an axis-aligned bar. */
static datamunge_status rectangle(datamunge_plot_PlotBuilder* plot, double left, double right, double low,
    double high, datamunge_plot_RGB color) {
  const double x[] = {left,right,right,left}, y[] = {low,low,high,high};
  return datamunge_plot_polygon(plot, x, 4, y, 4, color, true);
}

/** @brief Adds an unsigned count as a centered label. */
static datamunge_status count_label(datamunge_plot_PlotBuilder* plot, double x, double y, size_t value, double font) {
  char buffer[3 * sizeof(size_t) + 1];
  const int length = snprintf(buffer, sizeof(buffer), "%zu", value);
  return datamunge_plot_text(plot, x, y, datamunge_text_n(buffer, (size_t)length), ink, font, .5);
}

/** @brief Adds one intersection bar, dots, and connecting line. */
static datamunge_status intersection_column(datamunge_plot_PlotBuilder* plot, double x, double height,
    size_t size, datamunge_cvec_u8 row, double* scratch) {
  DATAMUNGE_TRY(rectangle(plot, x-.35, x+.35, .3, .3+height, ink));
  DATAMUNGE_TRY(count_label(plot, x, .3+height+.18, size, 11));
  double* const xx = scratch;
  double* const yy = scratch + row.size;
  size_t present = 0, absent = 0;
  for (size_t s = 0; s < row.size; ++s) {
    xx[s] = x;
    const double y = -.4 - (double)s * row_height;
    if (datamunge_cvec_u8_get(row, s)) yy[present++] = y;
    else yy[row.size - 1 - absent++] = y;
  }
  if (absent) {
    double* other = yy + present;
    for (size_t i = 0; i < absent/2; ++i) {
      const double tmp = other[i];
      other[i] = other[absent - 1 - i];
      other[absent - 1 - i] = tmp;
    }
    DATAMUNGE_TRY(datamunge_plot_points(plot, xx, absent, other, absent, (datamunge_text){0}, faint, 6));
  }
  if (present > 1) DATAMUNGE_TRY(datamunge_plot_segments(plot, &x, 1, &yy[present - 1], 1, &x, 1, yy, 1, ink, 2.5));
  return datamunge_plot_points(plot, xx, present, yy, present, (datamunge_text){0}, ink, 6);
}

/** @brief Draws each chart layer using counted intersections and marginal sizes. */
static datamunge_status draw(datamunge_plot_PlotBuilder* plot, const datamunge_cvec_u8* membership,
    const Pattern* patterns, size_t used, const datamunge_text* names, size_t n, const size_t* sizes, double* scratch) {
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of("")));
  settings->hide_axes = true;
  settings->show_grid = false;
  const double max_height = 3.0, right = -.8, max_length = 2.6;
  const size_t largest = used ? patterns[0].count : 1;
  for (size_t i = 0; i < used; ++i) {
    const double height = max_height * (double)patterns[i].count / (double)largest;
    DATAMUNGE_TRY(intersection_column(plot, (double)i, height, patterns[i].count, membership[patterns[i].row], scratch));
  }
  size_t max_set = 1;
  for (size_t s = 0; s < n; ++s)
    if (max_set < sizes[s]) max_set = sizes[s];
  for (size_t s = 0; s < n; ++s) {
    const double y = -.4 - (double)s * row_height;
    const double length = max_length * (double)sizes[s] / (double)max_set;
    DATAMUNGE_TRY(rectangle(plot, right - 1.6 - length, right - 1.6, y-.22, y+.22, (datamunge_plot_RGB){100,116,139,1}));
    DATAMUNGE_TRY(count_label(plot, right - 1.6 - length - .35, y, sizes[s], 10));
    DATAMUNGE_TRY(datamunge_plot_text(plot, right-.75, y, names[s], ink, 11, .5));
  }
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, right - 1.6 - max_length - .8, (double)(used ? used : 1) - .4));
  return datamunge_plot_PlotSettings_set_y_limits(settings, -.4 - (double)n * row_height, .3 + max_height + .5);
}

datamunge_status datamunge_plot_upset_plot(datamunge_plot_PlotBuilder* plot, const datamunge_cvec_u8* membership,
    size_t count, const datamunge_text* set_names, size_t n_names, size_t max_intersections) {
  DATAMUNGE_TRY(check_rows(membership, count));
  if ((count && membership[0].size != n_names) || (n_names && !set_names))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "upset_plot: one name per set");
  if (!plot) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "upset_plot: missing plot");
  if (n_names > SIZE_MAX / sizeof(double) / 2 || n_names > SIZE_MAX / sizeof(size_t)) return too_large();
  Pattern* patterns;
  size_t used;
  DATAMUNGE_TRY(collect(membership, count, &patterns, &used));
  if (max_intersections && used > max_intersections) used = max_intersections;
  size_t* sizes = n_names ? datamunge_calloc(n_names, sizeof(*sizes)) : NULL;
  double* scratch = used ? datamunge_alloc(2 * n_names * sizeof(*scratch)) : NULL;
  datamunge_status status;
  if ((n_names && !sizes) || (used && !scratch)) status = no_memory();
  else {
    for (size_t i = 0; i < count; ++i)
      for (size_t s = 0; s < n_names; ++s) sizes[s] += datamunge_cvec_u8_get(membership[i], s) != 0;
    status = draw(plot, membership, patterns, used, set_names, n_names, sizes, scratch);
  }
  datamunge_free(scratch);
  datamunge_free(sizes);
  datamunge_free(patterns);
  return status;
}
