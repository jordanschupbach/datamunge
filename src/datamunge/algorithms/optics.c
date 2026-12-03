/** @file optics.c
 *  @brief OPTICS ordering with a linear seed scan and charged traces. */
#include <datamunge/algorithms/optics.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static datamunge_status add(size_t* a, size_t b) {
  if (b > SIZE_MAX - *a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "OPTICS: count geometry");
  *a += b;
  return DATAMUNGE_OK;
}

static datamunge_status mul(size_t a, size_t b, size_t* out) {
  if (b && a > SIZE_MAX / b) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "OPTICS: complete geometry");
  *out = a * b;
  return DATAMUNGE_OK;
}

static datamunge_status grow(void** data, size_t* cap, size_t need, size_t elem) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t c = *cap ? *cap : 16;
  while (c < need) c *= 2;
  void* p = datamunge_realloc(*data, c * elem);
  if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  *data = p;
  *cap = c;
  return DATAMUNGE_OK;
}

static datamunge_status distance(const double* a, const double* b, size_t d, datamunge_algorithms_OpticsWork* work,
                                 double* out) {
  double sum = 0;
  bool widened = false;
  for (size_t i = 0; i < d; ++i) {
    const double delta = a[i] - b[i];
    sum += delta * delta;
    widened |= !isfinite(delta) || !isfinite(sum);
    if (work) DATAMUNGE_TRY(add(&work->coordinate_differences, 1));
  }
  if (work) DATAMUNGE_TRY(add(&work->distance_calls, 1));
  if (!widened) {
    *out = sqrt(sum);
    return DATAMUNGE_OK;
  }
  long double norm = 0;
  for (size_t i = 0; i < d; ++i) norm = hypotl(norm, (long double)a[i] - b[i]);
  const double result = (double)norm;
  if (!isfinite(norm) || !isfinite(result))
    return datamunge_error(DATAMUNGE_OVERFLOW, "OPTICS: finite double distance required");
  if (work) DATAMUNGE_TRY(add(&work->widened_distances, 1));
  *out = result;
  return DATAMUNGE_OK;
}

static int cmp_double(const void* a, const void* b) {
  const double x = *(const double*)a, y = *(const double*)b;
  return x < y ? -1 : (y < x ? 1 : 0);
}

typedef struct op_ctx {
  const double* data;
  size_t n, d, min_pts, cap;
  double eps;
  int capture;
  datamunge_algorithms_OpticsRun* r;
  char* processed;
  size_t* seeds;
  size_t seeds_n;
  /* current neighbor list */
  size_t* nb_ids;
  double* nb_dist;
  double* sorted;
  size_t nb_n;
  size_t c_nh, c_nb, c_up, c_sel, c_seed, c_vis;
} op_ctx;

#define OP_TRY(expr)                              \
  do {                                            \
    datamunge_status op_st_ = (expr);             \
    if (op_st_ != DATAMUNGE_OK) return op_st_;    \
  } while (0)

static datamunge_status charge(op_ctx* c, size_t units) {
  if (!c->capture) return DATAMUNGE_OK;
  size_t next = c->r->captured_entries;
  OP_TRY(add(&next, units));
  if (c->cap && next > c->cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "OPTICS: actual capture quota");
  c->r->captured_entries = next;
  return DATAMUNGE_OK;
}

/* Fills c->nb_* with the eps-neighborhood of p and sets its core distance. */
static datamunge_status neighbors(op_ctx* c, size_t p) {
  datamunge_algorithms_OpticsRun* r = c->r;
  OP_TRY(add(&r->work.neighborhood_queries, 1));
  c->nb_n = 0;
  for (size_t q = 0; q < c->n; ++q) {
    double value;
    OP_TRY(distance(c->data + p * c->d, c->data + q * c->d, c->d, &r->work, &value));
    if (value <= c->eps) {
      c->nb_ids[c->nb_n] = q;
      c->nb_dist[c->nb_n] = value;
      ++c->nb_n;
    }
  }
  double core = INFINITY;
  if (c->nb_n >= c->min_pts) {
    memcpy(c->sorted, c->nb_dist, c->nb_n * sizeof(double));
    qsort(c->sorted, c->nb_n, sizeof(double), cmp_double);
    core = c->sorted[c->min_pts - 1];
  }
  r->core_distance[p] = core;
  if (c->capture) {
    size_t units, k2 = 0;
    OP_TRY(mul(2, c->nb_n, &k2));
    units = 1;
    OP_TRY(add(&units, k2));
    OP_TRY(charge(c, units));
    OP_TRY(grow((void**)&r->neighborhoods, &c->c_nh, r->neighborhoods_size + 1, sizeof *r->neighborhoods));
    const size_t old_cap = c->c_nb;
    OP_TRY(grow((void**)&r->neighbor_ids, &c->c_nb, r->neighbors_size + c->nb_n, sizeof(size_t)));
    if (c->c_nb != old_cap) {
      double* p2 = (double*)datamunge_realloc(r->neighbor_distances, c->c_nb * sizeof(double));
      if (!p2) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
      r->neighbor_distances = p2;
    }
    datamunge_algorithms_OpticsNeighborhood* h = &r->neighborhoods[r->neighborhoods_size++];
    h->point = p;
    h->neighbors_offset = r->neighbors_size;
    h->neighbors_size = c->nb_n;
    h->core_distance = core;
    if (c->nb_n) {
      memcpy(r->neighbor_ids + r->neighbors_size, c->nb_ids, c->nb_n * sizeof(size_t));
      memcpy(r->neighbor_distances + r->neighbors_size, c->nb_dist, c->nb_n * sizeof(double));
    }
    r->neighbors_size += c->nb_n;
  }
  return DATAMUNGE_OK;
}

static datamunge_status update(op_ctx* c, size_t p) {
  datamunge_algorithms_OpticsRun* r = c->r;
  for (size_t k = 0; k < c->nb_n; ++k) {
    const size_t o = c->nb_ids[k];
    const double value = c->nb_dist[k];
    OP_TRY(add(&r->work.update_candidates, 1));
    datamunge_algorithms_OpticsReachUpdate u;
    memset(&u, 0, sizeof u);
    u.from = p;
    u.to = o;
    u.distance = value;
    u.core = r->core_distance[p];
    u.before = r->reachability[o];
    u.after = u.before;
    u.processed = c->processed[o] != 0;
    if (!u.processed) {
      u.proposed = u.core < value ? value : u.core;
      if (u.before == INFINITY) {
        u.after = u.proposed;
        u.inserted = true;
      } else if (u.proposed < u.before) {
        u.after = u.proposed;
        u.decreased = true;
      }
    }
    if (c->capture) {
      OP_TRY(charge(c, 1));
      OP_TRY(grow((void**)&r->updates, &c->c_up, r->updates_size + 1, sizeof *r->updates));
      r->updates[r->updates_size++] = u;
    }
    if (u.inserted) {
      r->reachability[o] = u.after;
      c->seeds[c->seeds_n++] = o;
      OP_TRY(add(&r->work.seed_insertions, 1));
    } else if (u.decreased) {
      r->reachability[o] = u.after;
      OP_TRY(add(&r->work.decreases, 1));
    }
  }
  return DATAMUNGE_OK;
}

static datamunge_status extract(op_ctx* c, size_t* out) {
  datamunge_algorithms_OpticsRun* r = c->r;
  datamunge_algorithms_OpticsSelection sel;
  memset(&sel, 0, sizeof sel);
  if (c->capture) {
    size_t units = 1, k2 = 0;
    OP_TRY(mul(2, c->seeds_n, &k2));
    OP_TRY(add(&units, k2));
    OP_TRY(charge(c, units));
    const size_t old_cap = c->c_seed;
    OP_TRY(grow((void**)&r->seed_ids, &c->c_seed, r->seeds_size + c->seeds_n, sizeof(size_t)));
    if (c->c_seed != old_cap) {
      double* p2 = (double*)datamunge_realloc(r->seed_reachabilities, c->c_seed * sizeof(double));
      if (!p2) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
      r->seed_reachabilities = p2;
    }
    sel.seeds_offset = r->seeds_size;
    sel.seeds_size = c->seeds_n;
    for (size_t i = 0; i < c->seeds_n; ++i) {
      r->seed_ids[r->seeds_size + i] = c->seeds[i];
      r->seed_reachabilities[r->seeds_size + i] = r->reachability[c->seeds[i]];
    }
    r->seeds_size += c->seeds_n;
  }
  size_t best = 0;
  double value = INFINITY;
  for (size_t i = 0; i < c->seeds_n; ++i) {
    OP_TRY(add(&r->work.seed_scan_entries, 1));
    if (r->reachability[c->seeds[i]] < value) {
      value = r->reachability[c->seeds[i]];
      best = i;
    }
  }
  const size_t id = c->seeds[best];
  if (c->capture) {
    sel.winning_position = best;
    sel.point = id;
    OP_TRY(grow((void**)&r->selections, &c->c_sel, r->selections_size + 1, sizeof *r->selections));
    r->selections[r->selections_size++] = sel;
  }
  c->seeds[best] = c->seeds[c->seeds_n - 1];
  --c->seeds_n;
  OP_TRY(add(&r->work.seed_extractions, 1));
  *out = id;
  return DATAMUNGE_OK;
}

static datamunge_status visit(op_ctx* c, size_t p, bool start) {
  datamunge_algorithms_OpticsRun* r = c->r;
  if (c->capture) {
    OP_TRY(charge(c, 1));
    OP_TRY(grow((void**)&r->visits, &c->c_vis, r->visits_size + 1, sizeof *r->visits));
    datamunge_algorithms_OpticsVisit* v = &r->visits[r->visits_size++];
    v->point = p;
    v->core_distance = r->core_distance[p];
    v->reachability = r->reachability[p];
    v->region_start = start;
  }
  c->processed[p] = 1;
  r->ordering[r->n++] = p;
  return DATAMUNGE_OK;
}

static datamunge_status optics_body(op_ctx* c) {
  datamunge_algorithms_OpticsRun* r = c->r;
  for (size_t p = 0; p < c->n; ++p) {
    if (c->processed[p]) continue;
    OP_TRY(neighbors(c, p));
    OP_TRY(visit(c, p, true));
    if (r->core_distance[p] == INFINITY) continue;
    c->seeds_n = 0;
    OP_TRY(update(c, p));
    while (c->seeds_n) {
      size_t q = 0;
      OP_TRY(extract(c, &q));
      if (c->processed[q]) continue;
      OP_TRY(neighbors(c, q));
      OP_TRY(visit(c, q, false));
      if (r->core_distance[q] != INFINITY) OP_TRY(update(c, q));
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_optics_run(const double* data, size_t n, size_t d, double eps, size_t min_pts,
                                                 int capture, size_t max_entries, datamunge_algorithms_OpticsRun* r) {
  if (!isfinite(eps) || eps < 0 || !min_pts)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "OPTICS: finite nonnegative radius and positive min_pts required");
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < d; ++j)
      if (!isfinite(data[i * d + j]))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "OPTICS: complete finite coordinates required");
  size_t nd = 0, nn = 0, nnd = 0;
  DATAMUNGE_TRY(mul(n, d, &nd));
  DATAMUNGE_TRY(mul(n, n, &nn));
  DATAMUNGE_TRY(mul(nn, d, &nnd));
  (void)nnd;
  memset(r, 0, sizeof *r);
  op_ctx c;
  memset(&c, 0, sizeof c);
  c.data = data;
  c.n = n;
  c.d = d;
  c.min_pts = min_pts;
  c.cap = max_entries;
  c.eps = eps;
  c.capture = capture;
  c.r = r;
  datamunge_status st = DATAMUNGE_OK;
  if (capture) {
    size_t units = 2, n3 = 0;
    if ((st = mul(3, n, &n3)) != DATAMUNGE_OK) goto done;
    size_t inner = nd;
    if ((st = add(&inner, n3)) != DATAMUNGE_OK || (st = add(&units, inner)) != DATAMUNGE_OK ||
        (st = charge(&c, units)) != DATAMUNGE_OK)
      goto done;
  }
  r->eps = eps;
  r->min_pts = min_pts;
  {
    const size_t m = n ? n : 1;
    r->ordering = (size_t*)datamunge_alloc(m * sizeof(size_t));
    r->reachability = (double*)datamunge_alloc(m * sizeof(double));
    r->core_distance = (double*)datamunge_alloc(m * sizeof(double));
    c.processed = (char*)datamunge_alloc(m);
    c.seeds = (size_t*)datamunge_alloc(m * sizeof(size_t));
    c.nb_ids = (size_t*)datamunge_alloc(m * sizeof(size_t));
    c.nb_dist = (double*)datamunge_alloc(m * sizeof(double));
    c.sorted = (double*)datamunge_alloc(m * sizeof(double));
    if (!r->ordering || !r->reachability || !r->core_distance || !c.processed || !c.seeds || !c.nb_ids || !c.nb_dist ||
        !c.sorted) {
      st = datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
      goto done;
    }
    for (size_t i = 0; i < n; ++i) r->reachability[i] = r->core_distance[i] = INFINITY;
    memset(c.processed, 0, m);
  }
  st = optics_body(&c);
done:
  datamunge_free(c.processed);
  datamunge_free(c.seeds);
  datamunge_free(c.nb_ids);
  datamunge_free(c.nb_dist);
  datamunge_free(c.sorted);
  if (st != DATAMUNGE_OK) datamunge_algorithms_OpticsRun_free(r);
  return st;
}

void datamunge_algorithms_OpticsRun_free(datamunge_algorithms_OpticsRun* run) {
  if (!run) return;
  datamunge_free(run->ordering);
  datamunge_free(run->reachability);
  datamunge_free(run->core_distance);
  datamunge_free(run->neighborhoods);
  datamunge_free(run->neighbor_ids);
  datamunge_free(run->neighbor_distances);
  datamunge_free(run->updates);
  datamunge_free(run->selections);
  datamunge_free(run->seed_ids);
  datamunge_free(run->seed_reachabilities);
  datamunge_free(run->visits);
  memset(run, 0, sizeof *run);
}

static datamunge_status validate_result(const size_t* ordering, size_t on, const double* reach, size_t rn,
                                        const double* core, size_t cn) {
  if (on != rn || cn != rn)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "OPTICS result: complete dimensions required");
  char* seen = (char*)datamunge_alloc(rn ? rn : 1);
  if (!seen) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  memset(seen, 0, rn);
  for (size_t i = 0; i < on; ++i) {
    const size_t id = ordering[i];
    if (id >= rn || seen[id]) {
      datamunge_free(seen);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "OPTICS result: complete permutation required");
    }
    seen[id] = 1;
  }
  datamunge_free(seen);
  for (size_t i = 0; i < rn; ++i)
    if (isnan(reach[i]) || reach[i] < 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "OPTICS result: nonnegative finite/+inf distances required");
  for (size_t i = 0; i < cn; ++i)
    if (isnan(core[i]) || core[i] < 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "OPTICS result: nonnegative finite/+inf distances required");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_optics_extract_dbscan(const size_t* ordering, size_t on, const double* reach,
                                                            size_t rn, const double* core, size_t cn,
                                                            double eps_cluster, int* labels) {
  DATAMUNGE_TRY(validate_result(ordering, on, reach, rn, core, cn));
  if (!isfinite(eps_cluster) || eps_cluster < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "OPTICS extraction: finite nonnegative cut required");
  for (size_t i = 0; i < on; ++i) labels[i] = -1;
  int cluster = -1;
  for (size_t i = 0; i < on; ++i) {
    const size_t p = ordering[i];
    if (reach[p] > eps_cluster) {
      if (core[p] <= eps_cluster) {
        if (cluster == INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "OPTICS extraction: cluster ID geometry");
        labels[p] = ++cluster;
      }
    } else
      labels[p] = cluster;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_optics_check_cut(double eps, size_t min_pts, double eps_cluster) {
  if (!isfinite(eps) || eps < 0 || !min_pts || !isfinite(eps_cluster) || eps_cluster < 0 || eps_cluster > eps)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "OPTICS extraction: cut must be within generating radius");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_optics_cluster_summary(const int* labels, size_t n, size_t** sizes,
                                                             size_t* clusters, size_t* noise) {
  int maximum = -1;
  for (size_t i = 0; i < n; ++i) {
    const int label = labels[i];
    if (label < -1 || (label >= 0 && (size_t)label >= n))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "OPTICS summary: labels must be noise or contiguous valid IDs");
    if (maximum < label) maximum = label;
  }
  const size_t k = maximum < 0 ? 0 : (size_t)maximum + 1;
  size_t* s = NULL;
  if (k) {
    s = (size_t*)datamunge_alloc(k * sizeof(size_t));
    if (!s) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    memset(s, 0, k * sizeof(size_t));
  }
  size_t z = 0;
  for (size_t i = 0; i < n; ++i)
    if (labels[i] < 0)
      ++z;
    else
      ++s[labels[i]];
  for (size_t i = 0; i < k; ++i)
    if (!s[i]) {
      datamunge_free(s);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "OPTICS summary: no missing cluster IDs allowed");
    }
  *sizes = s;
  *clusters = k;
  *noise = z;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_optics_reachability_profile(const size_t* ordering, size_t on, const double* reach,
                                                                  size_t rn, const double* core, size_t cn,
                                                                  double undefined_height, double* position,
                                                                  double* displayed, char* undefined, double* height) {
  DATAMUNGE_TRY(validate_result(ordering, on, reach, rn, core, cn));
  if (!isfinite(undefined_height) || undefined_height < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "OPTICS profile: finite nonnegative display height required");
  if (undefined_height == 0) {
    double maximum = 0;
    for (size_t i = 0; i < rn; ++i)
      if (isfinite(reach[i]) && maximum < reach[i]) maximum = reach[i];
    undefined_height = maximum > 0 ? maximum * 1.15 : 1.;
    if (!isfinite(undefined_height))
      return datamunge_error(DATAMUNGE_OVERFLOW, "OPTICS profile: finite automatic ceiling required");
  }
  *height = undefined_height;
  for (size_t i = 0; i < on; ++i) {
    const double value = reach[ordering[i]];
    const bool missing = isinf(value);
    position[i] = (double)i;
    undefined[i] = missing;
    displayed[i] = missing ? undefined_height : value;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_optics_demo_data(double out[264]) {
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_MersenneTwister64_seed(&engine, 30);
  datamunge_random_Source src = datamunge_random_MersenneTwister64_source(&engine);
  static const double blobs[3][3] = {{0, 0, .20}, {8, 0, .70}, {4, 7, .35}};
  size_t k = 0;
  for (int b = 0; b < 3; ++b) {
    src.has_spare = 0; /* a fresh std::normal_distribution per blob */
    for (int i = 0; i < 40; ++i, ++k) {
      double x, y;
      DATAMUNGE_TRY(datamunge_random_normal_scaled(&src, 0, blobs[b][2], &x));
      DATAMUNGE_TRY(datamunge_random_normal_scaled(&src, 0, blobs[b][2], &y));
      out[2 * k] = blobs[b][0] + x;
      out[2 * k + 1] = blobs[b][1] + y;
    }
  }
  for (int i = 0; i < 12; ++i, ++k) {
    DATAMUNGE_TRY(datamunge_random_uniform(&src, -2, 10, &out[2 * k]));
    DATAMUNGE_TRY(datamunge_random_uniform(&src, -2, 10, &out[2 * k + 1]));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_optics_euclidean(const double* a, const double* b, size_t d, double* out) {
  for (size_t i = 0; i < d; ++i)
    if (!isfinite(a[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "OPTICS distance: complete finite coordinates required");
  for (size_t i = 0; i < d; ++i)
    if (!isfinite(b[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "OPTICS distance: complete finite coordinates required");
  return distance(a, b, d, NULL, out);
}
