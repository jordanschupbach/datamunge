/** @file grasp.c
 *  @brief GRASP MAX-CUT, traces and analysis helpers (grasp.h). */
#include <datamunge/algorithms/grasp.h>
#include <datamunge/base/alloc.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef datamunge_algorithms_GraspNeighbor Neighbor;
typedef datamunge_algorithms_GraspOptions Options;
typedef datamunge_algorithms_GraspWork Work;
typedef datamunge_algorithms_GraspTrace Trace;

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "GRASP: out of memory"); }

static datamunge_status add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "GRASP count overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

#define INC(x) DATAMUNGE_TRY(add((x), 1, &(x)))

static datamunge_status check_finite(double x) {
  if (!isfinite(x)) return datamunge_error(DATAMUNGE_OVERFLOW, "GRASP arithmetic became nonfinite");
  return DATAMUNGE_OK;
}

/* Grows *cap so that need elements fit; returns the new block or NULL (old block kept). */
static void* grow(void* p, size_t* cap, size_t need, size_t elem) {
  size_t c = *cap ? *cap : 8;
  void* q;
  while (c < need) {
    if (c > SIZE_MAX / 2) return NULL;
    c *= 2;
  }
  if (c > SIZE_MAX / elem || !(q = datamunge_realloc(p, c * elem))) return NULL;
  *cap = c;
  return q;
}

#define RESERVE(p, count, cap, need, T)                                    \
  do {                                                                     \
    if ((need) > (cap)) {                                                  \
      void* grown_ = grow((p), &(cap), (need), sizeof(T));                 \
      if (!grown_) return no_memory();                                     \
      (p) = (T*)grown_;                                                    \
    }                                                                      \
  } while (0)

/* ---- generator --------------------------------------------------------------------------- */

uint64_t datamunge_algorithms_grasp_rng_seed(uint64_t seed) { return seed ? seed : 0x9E3779B97F4A7C15ULL; }

uint64_t datamunge_algorithms_grasp_rng_next(uint64_t* s) {
  *s ^= *s << 13;
  *s ^= *s >> 7;
  *s ^= *s << 17;
  return *s;
}

double datamunge_algorithms_grasp_rng_uniform(uint64_t* s) {
  return (double)(datamunge_algorithms_grasp_rng_next(s) >> 11) * (1. / 9007199254740992.);
}

datamunge_status datamunge_algorithms_grasp_rng_below(uint64_t* s, size_t n, size_t* out) {
  if (!n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GRASP empty modulo range");
  *out = (size_t)(datamunge_algorithms_grasp_rng_next(s) % n);
  return DATAMUNGE_OK;
}

/* ---- validation ---------------------------------------------------------------------------- */

typedef struct Triple {
  int v, u;
  double w;
} Triple;

/* std::tuple<int, int, double> ordering (-0.0 and 0.0 are equivalent). */
static int triple_cmp(const Triple* a, const Triple* b) {
  if (a->v != b->v) return a->v < b->v ? -1 : 1;
  if (a->u != b->u) return a->u < b->u ? -1 : 1;
  if (a->w < b->w) return -1;
  if (b->w < a->w) return 1;
  return 0;
}

static int triple_qsort(const void* a, const void* b) { return triple_cmp((const Triple*)a, (const Triple*)b); }

/* Number of entries equivalent to key in the sorted array. */
static size_t multiplicity(const Triple* t, size_t n, const Triple* key) {
  size_t lo = 0, hi = n, first, last;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (triple_cmp(&t[mid], key) < 0)
      lo = mid + 1;
    else
      hi = mid;
  }
  first = lo;
  hi = n;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (triple_cmp(key, &t[mid]) < 0)
      hi = mid;
    else
      lo = mid + 1;
  }
  last = lo;
  return last - first;
}

datamunge_status datamunge_algorithms_grasp_validate(int n, const Neighbor* const* rows, const size_t* row_sizes,
                                                     size_t row_count, int iterations, double alpha, Options o) {
  size_t entries = 0, k = 0, i;
  int v;
  Triple* t;
  if (n < 0 || row_count != (size_t)n || iterations <= 0 || !isfinite(alpha) || alpha < 0 || alpha > 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GRASP shape/iterations/alpha invalid");
  for (v = 0; v < n; ++v) {
    DATAMUNGE_TRY(add(entries, row_sizes[v], &entries));
    for (i = 0; i < row_sizes[v]; ++i) {
      const int u = rows[v][i].vertex;
      if (u < 0 || u >= n || u == v || !isfinite(rows[v][i].weight))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GRASP requires finite loopless endpoints");
    }
  }
  if ((o.max_vertices && (size_t)n > o.max_vertices) || (o.max_adjacency_entries && entries > o.max_adjacency_entries))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "GRASP complete input cap");
  if (!entries) return DATAMUNGE_OK;
  if (entries > SIZE_MAX / sizeof(Triple) || !(t = (Triple*)datamunge_alloc(entries * sizeof(Triple))))
    return no_memory();
  for (v = 0; v < n; ++v)
    for (i = 0; i < row_sizes[v]; ++i) {
      t[k].v = v;
      t[k].u = rows[v][i].vertex;
      t[k++].w = rows[v][i].weight;
    }
  qsort(t, entries, sizeof(Triple), triple_qsort);
  for (i = 0; i < entries;) {
    const size_t count = multiplicity(t + i, entries - i, &t[i]);
    Triple reverse;
    reverse.v = t[i].u;
    reverse.u = t[i].v;
    reverse.w = t[i].w;
    if (multiplicity(t, entries, &reverse) != count) {
      datamunge_free(t);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GRASP reciprocal weighted multiplicities differ");
    }
    i += count;
  }
  datamunge_free(t);
  return DATAMUNGE_OK;
}

/* ---- kernel ------------------------------------------------------------------------------- */

static datamunge_status admit(Trace* t, size_t count, size_t cap) {
  size_t total = 0;
  if (!t) return DATAMUNGE_OK;
  DATAMUNGE_TRY(add(t->captured_entries, count, &total));
  if (cap && total > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "GRASP trace-entry quota");
  t->captured_entries = total;
  return DATAMUNGE_OK;
}

static datamunge_status cut_value(const Neighbor* const* rows, const size_t* row_sizes, size_t row_count,
                                  const int* side, Work* w, double* out) {
  double val = 0;
  size_t u, i;
  INC(w->objective_calls);
  for (u = 0; u < row_count; ++u)
    for (i = 0; i < row_sizes[u]; ++i) {
      const int v = rows[u][i].vertex;
      INC(w->objective_neighbors);
      if (u < (size_t)v && side[u] != side[v]) val += rows[u][i].weight;
    }
  DATAMUNGE_TRY(check_finite(val));
  *out = val;
  return DATAMUNGE_OK;
}

static datamunge_status flip_gain(const Neighbor* const* rows, const size_t* row_sizes, const int* side, int v,
                                  Work* w, double* out) {
  double gain = 0;
  size_t i;
  INC(w->flip_tests);
  for (i = 0; i < row_sizes[v]; ++i) {
    const int u = rows[v][i].vertex;
    INC(w->local_neighbors);
    gain += (side[u] != side[v]) ? -rows[v][i].weight : rows[v][i].weight;
  }
  DATAMUNGE_TRY(check_finite(gain));
  *out = gain;
  return DATAMUNGE_OK;
}

typedef struct Scratch {
  int* side;
  char* assigned;
  int* cand_v;
  int* cand_s;
  double* gains;
  size_t* rcl;
  size_t construction_cap, candidate_cap, flip_cap, restart_cap;
} Scratch;

static datamunge_status execute(int n, const Neighbor* const* rows, const size_t* row_sizes, size_t row_count,
                                int iterations, double alpha, uint64_t seed, Options o,
                                datamunge_algorithms_GraspRun* run, Trace* trace, Scratch* sc) {
  uint64_t rng = datamunge_algorithms_grasp_rng_seed(seed);
  Work* w = &run->work;
  const size_t N = (size_t)n;
  int iter;
  DATAMUNGE_TRY(datamunge_algorithms_grasp_validate(n, rows, row_sizes, row_count, iterations, alpha, o));
  run->value = -INFINITY;
  if (N) {
    if (!(sc->side = (int*)datamunge_alloc(N * sizeof(int))) || !(sc->assigned = (char*)datamunge_alloc(N)) ||
        !(sc->cand_v = (int*)datamunge_alloc(N * sizeof(int))) || !(sc->cand_s = (int*)datamunge_alloc(N * sizeof(int))) ||
        !(sc->gains = (double*)datamunge_alloc(N * sizeof(double))) ||
        !(sc->rcl = (size_t*)datamunge_alloc(N * sizeof(size_t))) ||
        !(run->side = (int*)datamunge_alloc(N * sizeof(int))))
      return no_memory();
  }
  for (iter = 0; iter < iterations; ++iter) {
    int placed = 0, improved = 1, v;
    size_t pass = 0, i;
    double val;
    int changed;
    if (trace) {
      size_t two = 0, units = 0;
      DATAMUNGE_TRY(add(N, N, &two));
      DATAMUNGE_TRY(add(1, two, &units));
      DATAMUNGE_TRY(admit(trace, units, o.max_trace_entries));
    }
    for (i = 0; i < N; ++i) {
      sc->side[i] = -1;
      sc->assigned[i] = 0;
    }
    while (placed < n) {
      double best_gain = -INFINITY, worst_gain = INFINITY, range, thr;
      size_t cand = 0, rcl = 0, draw = 0, pick;
      datamunge_algorithms_GraspConstruction* step = NULL;
      datamunge_algorithms_GraspCandidate* records = NULL;
      if (trace) {
        size_t units = 0;
        DATAMUNGE_TRY(add(1, (size_t)(n - placed), &units));
        DATAMUNGE_TRY(admit(trace, units, o.max_trace_entries));
        RESERVE(trace->construction, trace->construction_count, sc->construction_cap, trace->construction_count + 1,
                datamunge_algorithms_GraspConstruction);
        RESERVE(trace->candidates, trace->candidate_count, sc->candidate_cap,
                trace->candidate_count + (size_t)(n - placed), datamunge_algorithms_GraspCandidate);
        step = &trace->construction[trace->construction_count];
        memset(step, 0, sizeof(*step));
        step->restart = iter;
        step->step = placed;
        step->candidate_offset = trace->candidate_count;
        records = trace->candidates + trace->candidate_count;
      }
      for (v = 0; v < n; ++v) {
        double g0 = 0, g1 = 0, g;
        int s;
        if (sc->assigned[v]) continue;
        INC(w->candidate_scores);
        for (i = 0; i < row_sizes[v]; ++i) {
          const int u = rows[v][i].vertex;
          INC(w->construction_neighbors);
          if (sc->assigned[u]) {
            if (sc->side[u] == 1)
              g0 += rows[v][i].weight;
            else
              g1 += rows[v][i].weight;
          }
        }
        DATAMUNGE_TRY(check_finite(g0));
        DATAMUNGE_TRY(check_finite(g1));
        s = g0 >= g1 ? 0 : 1;
        g = g0 >= g1 ? g0 : g1;
        sc->cand_v[cand] = v;
        sc->cand_s[cand] = s;
        sc->gains[cand] = g;
        best_gain = best_gain < g ? g : best_gain;  /* std::max */
        worst_gain = g < worst_gain ? g : worst_gain; /* std::min */
        if (records) {
          records[cand].vertex = v;
          records[cand].side = s;
          records[cand].gain0 = g0;
          records[cand].gain1 = g1;
          records[cand].gain = g;
          records[cand].in_rcl = 0;
        }
        ++cand;
      }
      range = best_gain - worst_gain;
      DATAMUNGE_TRY(check_finite(range));
      thr = best_gain - alpha * range;
      DATAMUNGE_TRY(check_finite(thr));
      for (i = 0; i < cand; ++i) {
        int member;
        INC(w->rcl_tests);
        member = sc->gains[i] >= thr - 1e-12;
        if (member) sc->rcl[rcl++] = i;
        if (records) records[i].in_rcl = member;
      }
      if (step) {
        step->best_gain = best_gain;
        step->worst_gain = worst_gain;
        step->threshold = thr;
        step->rng_before = rng;
      }
      INC(w->rng_words);
      DATAMUNGE_TRY(datamunge_algorithms_grasp_rng_below(&rng, rcl, &draw));
      pick = sc->rcl[draw];
      if (step) {
        step->rng_after = rng;
        step->pick = pick;
        step->candidate_count = cand;
        trace->candidate_count += cand;
        ++trace->construction_count;
      }
      sc->side[sc->cand_v[pick]] = sc->cand_s[pick];
      sc->assigned[sc->cand_v[pick]] = 1;
      ++placed;
    }
    if (trace) {
      RESERVE(trace->restarts, trace->restart_count, sc->restart_cap, trace->restart_count + 1,
              datamunge_algorithms_GraspRestart);
      if (N) {
        size_t cap = sc->restart_cap;
        void* p;
        if (cap > SIZE_MAX / N / sizeof(int)) return no_memory();
        p = datamunge_realloc(trace->constructed_sides, cap * N * sizeof(int));
        if (!p) return no_memory();
        trace->constructed_sides = (int*)p;
        if (!(p = datamunge_realloc(trace->final_sides, cap * N * sizeof(int)))) return no_memory();
        trace->final_sides = (int*)p;
        memcpy(trace->constructed_sides + trace->restart_count * N, sc->side, N * sizeof(int));
      }
    }
    while (improved) {
      if (o.max_local_passes && pass >= o.max_local_passes)
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "GRASP local-pass cap");
      INC(pass);
      INC(w->local_passes);
      improved = 0;
      for (v = 0; v < n; ++v) {
        double gain = 0;
        int accepted;
        DATAMUNGE_TRY(admit(trace, 1, o.max_trace_entries));
        DATAMUNGE_TRY(flip_gain(rows, row_sizes, sc->side, v, w, &gain));
        accepted = gain > 1e-12;
        if (trace) {
          datamunge_algorithms_GraspFlip* f;
          RESERVE(trace->flips, trace->flip_count, sc->flip_cap, trace->flip_count + 1, datamunge_algorithms_GraspFlip);
          f = &trace->flips[trace->flip_count++];
          f->restart = iter;
          f->pass = pass;
          f->vertex = v;
          f->before_side = sc->side[v];
          f->delta = gain;
          f->accepted = accepted;
        }
        if (accepted) {
          INC(w->accepted_flips);
          sc->side[v] ^= 1;
          improved = 1;
        }
      }
    }
    DATAMUNGE_TRY(cut_value(rows, row_sizes, row_count, sc->side, w, &val));
    changed = val > run->value;
    if (changed) {
      run->value = val;
      if (N) memcpy(run->side, sc->side, N * sizeof(int));
      run->n = N;
    }
    INC(w->restarts);
    if (trace) {
      datamunge_algorithms_GraspRestart* r = &trace->restarts[trace->restart_count];
      if (N) memcpy(trace->final_sides + trace->restart_count * N, sc->side, N * sizeof(int));
      r->restart = iter;
      r->final_value = val;
      r->best_value = run->value;
      r->improved_best = changed;
      ++trace->restart_count;
    }
  }
  return DATAMUNGE_OK;
}

static datamunge_status run_kernel(int n, const Neighbor* const* rows, const size_t* row_sizes, size_t row_count,
                                   int iterations, double alpha, uint64_t seed, Options o,
                                   datamunge_algorithms_GraspRun* run, Trace* trace) {
  Scratch sc;
  datamunge_status st;
  memset(&sc, 0, sizeof sc);
  memset(run, 0, sizeof(*run));
  st = execute(n, rows, row_sizes, row_count, iterations, alpha, seed, o, run, trace, &sc);
  datamunge_free(sc.side);
  datamunge_free(sc.assigned);
  datamunge_free(sc.cand_v);
  datamunge_free(sc.cand_s);
  datamunge_free(sc.gains);
  datamunge_free(sc.rcl);
  if (st != DATAMUNGE_OK) datamunge_algorithms_GraspRun_free(run);
  return st;
}

datamunge_status datamunge_algorithms_grasp_max_cut_run(int n, const Neighbor* const* rows, const size_t* row_sizes,
                                                        size_t row_count, int iterations, double alpha, uint64_t seed,
                                                        Options options, datamunge_algorithms_GraspRun* out) {
  return run_kernel(n, rows, row_sizes, row_count, iterations, alpha, seed, options, out, NULL);
}

datamunge_status datamunge_algorithms_grasp_max_cut_trace(int n, const Neighbor* const* rows, const size_t* row_sizes,
                                                          size_t row_count, int iterations, double alpha, uint64_t seed,
                                                          Options options, Trace* out) {
  datamunge_status st;
  memset(out, 0, sizeof(*out));
  st = run_kernel(n, rows, row_sizes, row_count, iterations, alpha, seed, options, &out->run, out);
  if (st != DATAMUNGE_OK) datamunge_algorithms_GraspTrace_free(out);
  return st;
}

/* ---- analysis ------------------------------------------------------------------------------ */

void datamunge_algorithms_grasp_demo_graph(datamunge_algorithms_GraspDemoGraph* out) {
  uint64_t rng = datamunge_algorithms_grasp_rng_seed(12345);
  int i, j;
  memset(out, 0, sizeof(*out));
  for (i = 0; i < 14; ++i)
    for (j = i + 1; j < 14; ++j)
      if (datamunge_algorithms_grasp_rng_next(&rng) % 2) {
        const double w = (double)(1 + datamunge_algorithms_grasp_rng_next(&rng) % 9);
        Neighbor* a = &out->rows[i][out->row_sizes[i]++];
        Neighbor* b = &out->rows[j][out->row_sizes[j]++];
        a->vertex = j;
        a->weight = w;
        b->vertex = i;
        b->weight = w;
      }
}

static Options analysis_options(void) {
  Options o;
  o.max_vertices = 0;
  o.max_adjacency_entries = 0;
  o.max_local_passes = 1000000;
  o.max_trace_entries = 1000000;
  return o;
}

datamunge_status datamunge_algorithms_grasp_cut_check(const Neighbor* const* rows, const size_t* row_sizes,
                                                      size_t row_count, const int* side, size_t side_count,
                                                      datamunge_algorithms_GraspCutCheck* out) {
  Work work;
  size_t i;
  double value = 0;
  memset(out, 0, sizeof(*out));
  memset(&work, 0, sizeof work);
  if (row_count > (size_t)INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "MAX-CUT diagnostic vertex limit");
  if (side_count != row_count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MAX-CUT side shape");
  for (i = 0; i < side_count; ++i)
    if (side[i] != 0 && side[i] != 1)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MAX-CUT side must be zero or one");
  DATAMUNGE_TRY(datamunge_algorithms_grasp_validate((int)row_count, rows, row_sizes, row_count, 1, .3,
                                                     analysis_options()));
  DATAMUNGE_TRY(cut_value(rows, row_sizes, row_count, side, &work, &value));
  if (row_count && !(out->flip_gains = (double*)datamunge_alloc(row_count * sizeof(double)))) return no_memory();
  out->value = value;
  out->tolerance_local = 1;
  for (i = 0; i < row_count; ++i) {
    double gain = 0;
    const datamunge_status st = flip_gain(rows, row_sizes, side, (int)i, &work, &gain);
    if (st != DATAMUNGE_OK) {
      datamunge_algorithms_GraspCutCheck_free(out);
      return st;
    }
    out->flip_gains[out->n++] = gain;
    if (gain > 1e-12) out->tolerance_local = 0;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_grasp_exact_max_cut(const Neighbor* const* rows, const size_t* row_sizes,
                                                          size_t row_count, size_t max_partitions,
                                                          datamunge_algorithms_GraspExactCut* out) {
  Work work;
  size_t count, mask, v;
  int* side = NULL;
  memset(out, 0, sizeof(*out));
  memset(&work, 0, sizeof work);
  if (row_count > 24) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "exact MAX-CUT hard vertex bound");
  DATAMUNGE_TRY(datamunge_algorithms_grasp_validate((int)row_count, rows, row_sizes, row_count, 1, .3,
                                                     analysis_options()));
  count = (size_t)1 << (row_count ? row_count - 1 : 0);
  if (max_partitions && count > max_partitions)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "exact MAX-CUT partition cap");
  if (row_count && (!(side = (int*)datamunge_calloc(row_count, sizeof(int))) ||
                    !(out->side = (int*)datamunge_alloc(row_count * sizeof(int))))) {
    datamunge_free(side);
    return no_memory();
  }
  out->value = -INFINITY;
  for (mask = 0; mask < count; ++mask) {
    double value = 0;
    datamunge_status st;
    for (v = 1; v < row_count; ++v) side[v] = (int)((mask >> (v - 1)) & 1);
    st = cut_value(rows, row_sizes, row_count, side, &work, &value);
    if (st != DATAMUNGE_OK) {
      datamunge_free(side);
      datamunge_algorithms_GraspExactCut_free(out);
      return st;
    }
    ++out->partitions;
    if (value > out->value) {
      out->value = value;
      if (row_count) memcpy(out->side, side, row_count * sizeof(int));
      out->n = row_count;
    }
  }
  datamunge_free(side);
  return DATAMUNGE_OK;
}

/* ---- release ------------------------------------------------------------------------------- */

void datamunge_algorithms_GraspRun_free(datamunge_algorithms_GraspRun* run) {
  if (!run) return;
  datamunge_free(run->side);
  memset(run, 0, sizeof(*run));
}

void datamunge_algorithms_GraspTrace_free(Trace* trace) {
  if (!trace) return;
  datamunge_algorithms_GraspRun_free(&trace->run);
  datamunge_free(trace->construction);
  datamunge_free(trace->candidates);
  datamunge_free(trace->flips);
  datamunge_free(trace->restarts);
  datamunge_free(trace->constructed_sides);
  datamunge_free(trace->final_sides);
  memset(trace, 0, sizeof(*trace));
}

void datamunge_algorithms_GraspCutCheck_free(datamunge_algorithms_GraspCutCheck* check) {
  if (!check) return;
  datamunge_free(check->flip_gains);
  memset(check, 0, sizeof(*check));
}

void datamunge_algorithms_GraspExactCut_free(datamunge_algorithms_GraspExactCut* cut) {
  if (!cut) return;
  datamunge_free(cut->side);
  memset(cut, 0, sizeof(*cut));
}
