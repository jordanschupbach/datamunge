/** @file canopy_clustering.c
 *  @brief Euclidean canopy construction with optional records, and canopy coverage. */
#include <datamunge/algorithms/canopy_clustering.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "canopy: out of memory"); }

static int grow(void** data, size_t* capacity, size_t need, size_t size) {
  if (need <= *capacity) return 1;
  size_t c = *capacity ? *capacity * 2 : 16;
  if (c < need) c = need;
  void* p = datamunge_realloc(*data, c * size);
  if (!p) return 0;
  *data = p;
  *capacity = c;
  return 1;
}

static datamunge_status add(size_t* value, size_t amount) {
  if (amount > SIZE_MAX - *value) return datamunge_error(DATAMUNGE_OVERFLOW, "canopy: count overflow");
  *value += amount;
  return DATAMUNGE_OK;
}

static double distance(const double* a, const double* b, size_t dimension) {
  double d = 0;
  for (size_t i = 0; i < dimension; ++i) d = hypot(d, a[i] - b[i]);
  return d;
}

void datamunge_algorithms_CanopyTrace_free(datamunge_algorithms_CanopyTrace* trace) {
  if (!trace) return;
  for (size_t i = 0; i < trace->canopy_count; ++i) datamunge_free(trace->canopies[i].members);
  datamunge_free(trace->canopies);
  for (size_t i = 0; i < trace->step_count; ++i) datamunge_free(trace->steps[i].newly_removed);
  datamunge_free(trace->steps);
  datamunge_free(trace->visits);
  memset(trace, 0, sizeof *trace);
}

static datamunge_status build(const double* const* points, const size_t* sizes, size_t n, double t1, double t2,
                              size_t budget, bool record, datamunge_algorithms_CanopyTrace* out) {
  memset(out, 0, sizeof *out);
  if (!isfinite(t1) || !isfinite(t2) || t1 <= 0 || t2 < 0 || t2 > t1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "canopy: invalid radii");
  const size_t dimension = n ? sizes[0] : 0;
  for (size_t p = 0; p < n; ++p) {
    if (sizes[p] != dimension) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "canopy: ragged points");
    for (size_t k = 0; k < dimension; ++k)
      if (!isfinite(points[p][k])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "canopy: nonfinite coordinate");
  }
  out->point_count = n;
  out->dimension = dimension;
  out->loose_radius = t1;
  out->tight_radius = t2;
  datamunge_status status = DATAMUNGE_OK;
  char* removed = (char*)datamunge_calloc(n ? n : 1, 1);
  size_t canopy_capacity = 0, step_capacity = 0, visit_capacity = 0;
  if (!removed) return no_memory();
  size_t remaining = n;
  for (size_t i = 0; i < n; ++i) {
    if (removed[i]) continue;
    if (!grow((void**)&out->canopies, &canopy_capacity, out->canopy_count + 1, sizeof *out->canopies)) goto oom;
    datamunge_algorithms_Canopy* canopy = &out->canopies[out->canopy_count++];
    memset(canopy, 0, sizeof *canopy);
    canopy->center = i;
    size_t member_capacity = 0, removed_capacity = 0;
    datamunge_algorithms_CanopyStep* step = NULL;
    if (record) {
      if (!grow((void**)&out->steps, &step_capacity, out->step_count + 1, sizeof *out->steps)) goto oom;
      step = &out->steps[out->step_count++];
      memset(step, 0, sizeof *step);
      step->remaining_before = remaining;
      step->visit_begin = out->visit_count;
      if (!grow((void**)&step->newly_removed, &removed_capacity, 1, sizeof(size_t))) goto oom;
      step->newly_removed[step->newly_removed_count++] = i;
    }
    removed[i] = 1;
    --remaining;
    for (size_t j = 0; j < n; ++j) {
      if (budget && out->distance_evaluations >= budget) {
        status = datamunge_error(DATAMUNGE_LENGTH_ERROR, "canopy: distance budget exceeded");
        goto fail;
      }
      if ((status = add(&out->distance_evaluations, 1)) != DATAMUNGE_OK) goto fail;
      if ((status = add(&out->coordinate_differences, dimension)) != DATAMUNGE_OK) goto fail;
      const double d = distance(points[i], points[j], dimension);
      const bool before = removed[j] && j != i, member = d < t1, tight = d < t2;
      const bool newly = !before && (j == i || tight);
      if (member) {
        if (!grow((void**)&canopy->members, &member_capacity, canopy->member_count + 1, sizeof(size_t))) goto oom;
        canopy->members[canopy->member_count++] = j;
        if ((status = add(&out->total_memberships, 1)) != DATAMUNGE_OK) goto fail;
      }
      if (tight && !removed[j]) {
        removed[j] = 1;
        --remaining;
        if (record) {
          if (!grow((void**)&step->newly_removed, &removed_capacity, step->newly_removed_count + 1, sizeof(size_t))) goto oom;
          step->newly_removed[step->newly_removed_count++] = j;
        }
      }
      if (record) {
        if (!grow((void**)&out->visits, &visit_capacity, out->visit_count + 1, sizeof *out->visits)) goto oom;
        datamunge_algorithms_CanopyVisit* v = &out->visits[out->visit_count++];
        v->canopy = out->canopy_count - 1;
        v->point = j;
        v->distance = d;
        v->already_removed = before;
        v->member = member;
        v->within_tight = tight;
        v->newly_removed = newly;
      }
    }
    if (record) {
      step->remaining_after = remaining;
      step->visit_count = out->visit_count - step->visit_begin;
    }
  }
  datamunge_free(removed);
  return DATAMUNGE_OK;
oom:
  status = no_memory();
fail:
  datamunge_free(removed);
  datamunge_algorithms_CanopyTrace_free(out);
  return status;
}

datamunge_status datamunge_algorithms_canopy_clustering(const double* const* points, const size_t* sizes, size_t n, double t1,
                                                        double t2, datamunge_algorithms_CanopyTrace* out) {
  return build(points, sizes, n, t1, t2, 0, false, out);
}

datamunge_status datamunge_algorithms_canopy_clustering_trace(const double* const* points, const size_t* sizes, size_t n,
                                                              double t1, double t2, size_t max_distance_evaluations,
                                                              datamunge_algorithms_CanopyTrace* out) {
  return build(points, sizes, n, t1, t2, max_distance_evaluations, true, out);
}

datamunge_status datamunge_algorithms_canopy_centers(size_t point_count, const datamunge_algorithms_Canopy* canopies,
                                                     size_t canopy_count, size_t* centers) {
  for (size_t i = 0; i < canopy_count; ++i) {
    if (canopies[i].center >= point_count)
      return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "canopy_centers: invalid centre index");
    centers[i] = canopies[i].center;
  }
  return DATAMUNGE_OK;
}

void datamunge_algorithms_CanopyCoverage_free(datamunge_algorithms_CanopyCoverage* coverage) {
  if (!coverage) return;
  datamunge_free(coverage->point_canopies);
  datamunge_free(coverage->point_canopy_offsets);
  datamunge_free(coverage->shared_pairs);
  memset(coverage, 0, sizeof *coverage);
}

static int compare_size(const void* x, const void* y) {
  const size_t a = *(const size_t*)x, b = *(const size_t*)y;
  return (a > b) - (a < b);
}

static int compare_pair(const void* x, const void* y) {
  const size_t* a = (const size_t*)x;
  const size_t* b = (const size_t*)y;
  if (a[0] != b[0]) return a[0] < b[0] ? -1 : 1;
  return (a[1] > b[1]) - (a[1] < b[1]);
}

datamunge_status datamunge_algorithms_canopy_coverage(size_t point_count, const datamunge_algorithms_Canopy* canopies,
                                                      size_t canopy_count, size_t max_pair_visits,
                                                      datamunge_algorithms_CanopyCoverage* out) {
  memset(out, 0, sizeof *out);
  /* Same limit (and message) as the former std::vector<std::vector<size_t>>(point_count). */
  if (point_count > PTRDIFF_MAX / (3 * sizeof(void*)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "vector::_M_default_append");
  datamunge_status status = DATAMUNGE_OK;
  size_t* counts = (size_t*)datamunge_calloc(point_count + 1, sizeof(size_t));
  size_t* members = NULL;
  size_t member_capacity = 0, pair_capacity = 0;
  if (!counts) return no_memory();
  /* Pass 1: validate, count memberships per point and collect pairs. */
  for (size_t id = 0; id < canopy_count; ++id) {
    const datamunge_algorithms_Canopy* canopy = &canopies[id];
    if (canopy->center >= point_count) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "canopy_coverage: invalid centre");
      goto fail;
    }
    const size_t m = canopy->member_count;
    if (!grow((void**)&members, &member_capacity, m ? m : 1, sizeof(size_t))) goto oom;
    if (m) memcpy(members, canopy->members, m * sizeof(size_t));
    if (m > 1) qsort(members, m, sizeof(size_t), compare_size);
    for (size_t k = 1; k < m; ++k)
      if (members[k] == members[k - 1]) {
        status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "canopy_coverage: duplicate member");
        goto fail;
      }
    for (size_t k = 0; k < m; ++k)
      if (members[k] >= point_count) {
        status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "canopy_coverage: invalid member");
        goto fail;
      }
    if ((status = add(&out->total_memberships, m)) != DATAMUNGE_OK) goto fail;
    for (size_t k = 0; k < m; ++k) ++counts[members[k] + 1];
    for (size_t a = 0; a < m; ++a)
      for (size_t b = a + 1; b < m; ++b) {
        if (max_pair_visits && out->pair_visits >= max_pair_visits) {
          status = datamunge_error(DATAMUNGE_LENGTH_ERROR, "canopy_coverage: pair budget exceeded");
          goto fail;
        }
        if ((status = add(&out->pair_visits, 1)) != DATAMUNGE_OK) goto fail;
        if (!grow((void**)&out->shared_pairs, &pair_capacity, 2 * (out->shared_pair_count + 1), sizeof(size_t))) goto oom;
        out->shared_pairs[2 * out->shared_pair_count] = members[a];
        out->shared_pairs[2 * out->shared_pair_count + 1] = members[b];
        ++out->shared_pair_count;
      }
  }
  /* Unique sorted pairs. */
  if (out->shared_pair_count > 1) {
    qsort(out->shared_pairs, out->shared_pair_count, 2 * sizeof(size_t), compare_pair);
    size_t w = 1;
    for (size_t r = 1; r < out->shared_pair_count; ++r)
      if (compare_pair(&out->shared_pairs[2 * r], &out->shared_pairs[2 * (w - 1)]) != 0) {
        out->shared_pairs[2 * w] = out->shared_pairs[2 * r];
        out->shared_pairs[2 * w + 1] = out->shared_pairs[2 * r + 1];
        ++w;
      }
    out->shared_pair_count = w;
  }
  /* Pass 2: inverted memberships in canopy id order. */
  for (size_t p = 0; p < point_count; ++p) counts[p + 1] += counts[p];
  out->point_count = point_count;
  out->point_canopy_offsets = counts;
  counts = NULL;
  out->point_canopies = (size_t*)datamunge_alloc((out->total_memberships ? out->total_memberships : 1) * sizeof(size_t));
  if (!out->point_canopies) goto oom;
  {
    size_t* fill = (size_t*)datamunge_alloc((point_count ? point_count : 1) * sizeof(size_t));
    if (!fill) goto oom;
    if (point_count) memcpy(fill, out->point_canopy_offsets, point_count * sizeof(size_t));
    for (size_t id = 0; id < canopy_count; ++id)
      for (size_t k = 0; k < canopies[id].member_count; ++k) out->point_canopies[fill[canopies[id].members[k]]++] = id;
    datamunge_free(fill);
  }
  for (size_t p = 0; p < point_count; ++p) {
    const size_t c = out->point_canopy_offsets[p + 1] - out->point_canopy_offsets[p];
    if (c == 0) ++out->uncovered_points;
    else if (c > 1) ++out->overlapping_points;
  }
  datamunge_free(members);
  return DATAMUNGE_OK;
oom:
  status = no_memory();
fail:
  datamunge_free(counts);
  datamunge_free(members);
  datamunge_algorithms_CanopyCoverage_free(out);
  return status;
}
