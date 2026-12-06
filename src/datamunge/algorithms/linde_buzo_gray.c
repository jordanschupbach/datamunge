/* Shared checked multiplicative LBG producer with Lloyd records and final nearest consistency. */
#include <datamunge/algorithms/linde_buzo_gray.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_LBGWork Work;
typedef datamunge_algorithms_LBGAnalysis Analysis;
typedef datamunge_algorithms_LBGTrace Trace;

static datamunge_status no_memory(void) {
  return (void)datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"), DATAMUNGE_NO_MEMORY;
}

static datamunge_status add(size_t* value, size_t amount) {
  if (amount > SIZE_MAX - *value)
    return (void)datamunge_error(DATAMUNGE_LENGTH_ERROR, "LBG count overflow"), DATAMUNGE_LENGTH_ERROR;
  *value += amount;
  return DATAMUNGE_OK;
}

static datamunge_status product(size_t a, size_t b, size_t* out) {
  if (a && b > SIZE_MAX / a)
    return (void)datamunge_error(DATAMUNGE_LENGTH_ERROR, "LBG complete geometry"), DATAMUNGE_LENGTH_ERROR;
  *out = a * b;
  return DATAMUNGE_OK;
}

static datamunge_status check_finite(double x, double* out) {
  if (!isfinite(x))
    return (void)datamunge_error(DATAMUNGE_OVERFLOW, "LBG produced arithmetic range"), DATAMUNGE_OVERFLOW;
  *out = x;
  return DATAMUNGE_OK;
}

static datamunge_status narrow(long double x, double* out) {
  if (!isfinite(x) || fabsl(x) > DBL_MAX)
    return (void)datamunge_error(DATAMUNGE_OVERFLOW, "LBG widened aggregate range"), DATAMUNGE_OVERFLOW;
  *out = (double)x;
  return DATAMUNGE_OK;
}

static void* dup_bytes(const void* p, size_t bytes) {
  void* out = datamunge_alloc(bytes ? bytes : 1);
  if (out && bytes) memcpy(out, p, bytes);
  return out;
}

datamunge_status datamunge_algorithms_lbg_shape(const double* data, size_t rows, size_t dim) {
  if (!rows) return DATAMUNGE_OK;
  if (!dim) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LBG positive point dimension");
  size_t t = 0;
  DATAMUNGE_TRY(product(rows, dim, &t));
  for (size_t k = 0; k < t; ++k)
    if (!isfinite(data[k])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LBG finite data");
  return DATAMUNGE_OK;
}

static datamunge_status distance(const double* x, const double* c, size_t d, Work* work, double* out) {
  double sum = 0;
  for (size_t j = 0; j < d; ++j) {
    double diff = 0, sq = 0;
    DATAMUNGE_TRY(check_finite(x[j] - c[j], &diff));
    DATAMUNGE_TRY(check_finite(diff * diff, &sq));
    DATAMUNGE_TRY(check_finite(sum + sq, &sum));
    DATAMUNGE_TRY(add(&work->coordinate_squares, 1));
  }
  DATAMUNGE_TRY(add(&work->distance_evaluations, 1));
  *out = sum;
  return DATAMUNGE_OK;
}

/* Nearest pass with earliest-index ties; writes n assignments and the mean distortion. */
static datamunge_status assign(const double* data, size_t n, size_t d, const double* codebook, size_t k, Work* work,
                               size_t* assignment, double* distortion) {
  double sum = 0;
  long double wide = 0;
  DATAMUNGE_TRY(add(&work->assignment_passes, 1));
  for (size_t i = 0; i < n; ++i) {
    double best = INFINITY;
    size_t index = 0;
    for (size_t c = 0; c < k; ++c) {
      double dist = 0;
      DATAMUNGE_TRY(distance(data + i * d, codebook + c * d, d, work, &dist));
      if (dist < best) {
        best = dist;
        index = c;
      }
    }
    assignment[i] = index;
    sum += best;
    wide += best;
    DATAMUNGE_TRY(add(&work->point_assignments, 1));
  }
  *distortion = 0;
  if (n) {
    if (isfinite(sum)) *distortion = sum / (double)n;
    else DATAMUNGE_TRY(narrow(wide / n, distortion));
  }
  return DATAMUNGE_OK;
}

typedef struct scratch {
  double* sum;      /* k x d */
  long double* wide; /* k x d */
} scratch;

/* Assigned means written over codebook (empty codewords keep their values); counts receives k counts. */
static datamunge_status means(const double* data, size_t n, size_t d, const size_t* assignment, double* codebook,
                              size_t k, Work* work, size_t* counts, scratch* s) {
  memset(counts, 0, k * sizeof(size_t));
  for (size_t x = 0; x < k * d; ++x) s->sum[x] = 0, s->wide[x] = 0;
  for (size_t i = 0; i < n; ++i) {
    const size_t c = assignment[i];
    ++counts[c];
    for (size_t j = 0; j < d; ++j) {
      s->sum[c * d + j] += data[i * d + j];
      s->wide[c * d + j] += data[i * d + j];
      DATAMUNGE_TRY(add(&work->centroid_reads, 1));
    }
  }
  for (size_t c = 0; c < k; ++c)
    if (counts[c])
      for (size_t j = 0; j < d; ++j) {
        const double v = s->sum[c * d + j];
        if (isfinite(v)) codebook[c * d + j] = v / (double)counts[c];
        else DATAMUNGE_TRY(narrow(s->wide[c * d + j] / counts[c], &codebook[c * d + j]));
        DATAMUNGE_TRY(add(&work->centroid_updates, 1));
      }
  return DATAMUNGE_OK;
}

static datamunge_status validate(const double* data, size_t n, size_t d, size_t requested, double epsilon,
                                 size_t iterations, double tol, size_t* target_out) {
  DATAMUNGE_TRY(datamunge_algorithms_lbg_shape(data, n, d));
  if (!isfinite(epsilon) || epsilon < 0 || iterations == 0 || !isfinite(tol) || tol < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LBG split/iteration/tolerance contract");
  *target_out = 0;
  if (!n || !requested) return DATAMUNGE_OK;
  size_t target = 1;
  while (target < requested) {
    if (target > SIZE_MAX / 2) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LBG rounded target overflow");
    target *= 2;
  }
  size_t td = 0;
  if (target > (size_t)PTRDIFF_MAX / 24) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LBG complete codebook geometry");
  DATAMUNGE_TRY(product(target, d, &td));
  if (td > (size_t)PTRDIFF_MAX / sizeof(double))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LBG complete codebook geometry");
  size_t passes = iterations, t = 0;
  DATAMUNGE_TRY(add(&passes, 1));
  const size_t stage_sum = target - 1 + target;
  DATAMUNGE_TRY(product(stage_sum, passes, &t));
  DATAMUNGE_TRY(product(t, n, &t));
  DATAMUNGE_TRY(product(t, d, &t));
  *target_out = target;
  return DATAMUNGE_OK;
}

typedef struct capture {
  Trace* trace;
  size_t cap;
  size_t stage_cap, iteration_cap;
} capture;

static datamunge_status admit(capture* c, size_t amount) {
  Trace* t = c->trace;
  if (!t) return DATAMUNGE_OK;
  if (c->cap && (t->captured_entries > c->cap || amount > c->cap - t->captured_entries))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LBG actual capture quota");
  return add(&t->captured_entries, amount);
}

static datamunge_status reserve(void** data, size_t* cap, size_t need, size_t elem) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t nc = *cap ? *cap : 8;
  while (nc < need) nc = nc > SIZE_MAX / 2 ? need : nc * 2;
  if (nc > SIZE_MAX / elem) return no_memory();
  void* p = datamunge_realloc(*data, nc * elem);
  if (!p) return no_memory();
  *data = p;
  *cap = nc;
  return DATAMUNGE_OK;
}

static datamunge_status record_size(size_t k, size_t d, size_t n, size_t extra, size_t* out) {
  size_t coords = 0, twice = 0, count = 1;
  DATAMUNGE_TRY(product(k, d, &coords));
  DATAMUNGE_TRY(product(2, coords, &twice));
  DATAMUNGE_TRY(add(&count, twice));
  DATAMUNGE_TRY(add(&count, n));
  DATAMUNGE_TRY(add(&count, extra));
  *out = count;
  return DATAMUNGE_OK;
}

typedef struct buffers {
  double* codebook; /* target x d */
  double* next;     /* target x d */
  size_t* assigned; /* n */
  size_t* counts;   /* target */
  scratch s;
} buffers;

static datamunge_status run(const double* data, size_t n, size_t d, size_t target, double epsilon, size_t iterations,
                            double tol, capture* c, Analysis* out, buffers* b) {
  datamunge_algorithms_LBGResult* r = &out->result;
  Trace* trace = c->trace;
  r->assignment = (size_t*)datamunge_alloc(n * sizeof(size_t));
  r->distortion_history = (double*)datamunge_alloc(65 * sizeof(double));
  if (!r->assignment || !r->distortion_history) return no_memory();
  r->dim = d;
  memset(b->codebook, 0, d * sizeof(double));
  memset(b->assigned, 0, n * sizeof(size_t));
  DATAMUNGE_TRY(means(data, n, d, b->assigned, b->codebook, 1, &out->work, b->counts, &b->s));
  size_t k = 1, stage_index = 0;
  for (;;) {
    size_t stage_count = 0;
    DATAMUNGE_TRY(record_size(k, d, n, 0, &stage_count));
    DATAMUNGE_TRY(admit(c, stage_count));
    datamunge_algorithms_LBGStage stage;
    memset(&stage, 0, sizeof stage);
    stage.size = k;
    if (trace) {
      DATAMUNGE_TRY(reserve((void**)&trace->stages, &c->stage_cap, trace->stage_count + 1, sizeof stage));
      trace->stages[trace->stage_count++] = stage; /* owned from here so failures release it */
      stage.initial = (double*)dup_bytes(b->codebook, k * d * sizeof(double));
      trace->stages[trace->stage_count - 1].initial = stage.initial;
      if (!stage.initial) return no_memory();
    }
    double previous = 0;
    bool have_previous = false;
    for (size_t it = 0; it < iterations; ++it) {
      size_t iteration_count = 0;
      DATAMUNGE_TRY(record_size(k, d, n, k, &iteration_count));
      DATAMUNGE_TRY(admit(c, iteration_count));
      datamunge_algorithms_LBGIteration* rec = NULL;
      if (trace) {
        DATAMUNGE_TRY(reserve((void**)&trace->iterations, &c->iteration_cap, trace->iteration_count + 1,
                              sizeof *trace->iterations));
        rec = &trace->iterations[trace->iteration_count++];
        memset(rec, 0, sizeof *rec);
        rec->stage = stage_index;
        rec->iteration = it;
        rec->codewords = k;
        rec->before = (double*)dup_bytes(b->codebook, k * d * sizeof(double));
        if (!rec->before) return no_memory();
      }
      double distortion = 0;
      DATAMUNGE_TRY(assign(data, n, d, b->codebook, k, &out->work, b->assigned, &distortion));
      DATAMUNGE_TRY(means(data, n, d, b->assigned, b->codebook, k, &out->work, b->counts, &b->s));
      DATAMUNGE_TRY(add(&out->work.lloyd_iterations, 1));
      ++stage.iterations;
      const bool stop = have_previous && (previous - distortion < tol * (previous + 1e-12));
      if (rec) {
        rec->assignment = (size_t*)dup_bytes(b->assigned, n * sizeof(size_t));
        rec->counts = (size_t*)dup_bytes(b->counts, k * sizeof(size_t));
        rec->after = (double*)dup_bytes(b->codebook, k * d * sizeof(double));
        if (!rec->assignment || !rec->counts || !rec->after) return no_memory();
        rec->before_distortion = distortion;
        rec->tolerance_stop = stop;
      }
      if (stop) {
        stage.tolerance_stop = true;
        break;
      }
      previous = distortion;
      have_previous = true;
    }
    double final_distortion = 0;
    DATAMUNGE_TRY(assign(data, n, d, b->codebook, k, &out->work, r->assignment, &final_distortion));
    r->point_count = n;
    r->distortion = final_distortion;
    r->distortion_history[r->history_count++] = final_distortion;
    if (trace) {
      datamunge_algorithms_LBGStage* s = &trace->stages[trace->stage_count - 1];
      s->iterations = stage.iterations;
      s->tolerance_stop = stage.tolerance_stop;
      s->final_codebook = (double*)dup_bytes(b->codebook, k * d * sizeof(double));
      s->assignment = (size_t*)dup_bytes(r->assignment, n * sizeof(size_t));
      if (!s->final_codebook || !s->assignment) return no_memory();
      s->distortion = final_distortion;
    }
    if (k == target) break;
    for (size_t cw = 0; cw < k; ++cw) {
      const double* src = b->codebook + cw * d;
      double* lo = b->next + 2 * cw * d;
      double* hi = lo + d;
      for (size_t j = 0; j < d; ++j) {
        DATAMUNGE_TRY(check_finite(src[j] * (1. - epsilon), &lo[j]));
        DATAMUNGE_TRY(check_finite(src[j] * (1. + epsilon), &hi[j]));
        DATAMUNGE_TRY(add(&out->work.split_writes, 2));
      }
    }
    double* t = b->codebook;
    b->codebook = b->next;
    b->next = t;
    k *= 2;
    ++stage_index;
  }
  r->codebook = (double*)dup_bytes(b->codebook, k * d * sizeof(double));
  if (!r->codebook) return no_memory();
  r->codewords = k;
  return DATAMUNGE_OK;
}

static datamunge_status produce(const double* data, size_t n, size_t d, size_t requested, double epsilon,
                                size_t iterations, double tol, Trace* trace, size_t cap, Analysis* out) {
  size_t target = 0;
  if (!n) d = 0;
  DATAMUNGE_TRY(validate(data, n, d, requested, epsilon, iterations, tol, &target));
  capture c = {trace, cap, 0, 0};
  if (trace) {
    DATAMUNGE_TRY(admit(&c, n * d));
    trace->data = (double*)dup_bytes(data, n * d * sizeof(double));
    if (!trace->data) return no_memory();
    trace->rows = n;
    trace->dim = d;
  }
  out->requested_size = requested;
  out->rounded_size = target;
  if (!target) return DATAMUNGE_OK;
  const size_t td = target * d;
  buffers b;
  b.codebook = (double*)datamunge_alloc(td * sizeof(double));
  b.next = (double*)datamunge_alloc(td * sizeof(double));
  b.assigned = (size_t*)datamunge_alloc(n * sizeof(size_t));
  b.counts = (size_t*)datamunge_alloc(target * sizeof(size_t));
  b.s.sum = (double*)datamunge_alloc(td * sizeof(double));
  b.s.wide = (long double*)datamunge_alloc(td * sizeof(long double));
  datamunge_status st = (b.codebook && b.next && b.assigned && b.counts && b.s.sum && b.s.wide)
                            ? run(data, n, d, target, epsilon, iterations, tol, &c, out, &b)
                            : no_memory();
  datamunge_free(b.codebook);
  datamunge_free(b.next);
  datamunge_free(b.assigned);
  datamunge_free(b.counts);
  datamunge_free(b.s.sum);
  datamunge_free(b.s.wide);
  return st;
}

void datamunge_algorithms_LBGQuantization_free(datamunge_algorithms_LBGQuantization* p) {
  if (!p) return;
  datamunge_free(p->assignment);
  memset(p, 0, sizeof *p);
}

void datamunge_algorithms_LBGAnalysis_free(Analysis* p) {
  if (!p) return;
  datamunge_free(p->result.codebook);
  datamunge_free(p->result.assignment);
  datamunge_free(p->result.distortion_history);
  memset(p, 0, sizeof *p);
}

void datamunge_algorithms_LBGTrace_free(Trace* p) {
  if (!p) return;
  datamunge_free(p->data);
  datamunge_algorithms_LBGAnalysis_free(&p->analysis);
  for (size_t k = 0; k < p->stage_count; ++k) {
    datamunge_free(p->stages[k].initial);
    datamunge_free(p->stages[k].final_codebook);
    datamunge_free(p->stages[k].assignment);
  }
  for (size_t k = 0; k < p->iteration_count; ++k) {
    datamunge_free(p->iterations[k].before);
    datamunge_free(p->iterations[k].assignment);
    datamunge_free(p->iterations[k].counts);
    datamunge_free(p->iterations[k].after);
  }
  datamunge_free(p->stages);
  datamunge_free(p->iterations);
  memset(p, 0, sizeof *p);
}

datamunge_status datamunge_algorithms_linde_buzo_gray_analyze(const double* data, size_t rows, size_t dim,
                                                              size_t codebook_size, double epsilon, size_t lloyd_iters,
                                                              double tol, Analysis* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = produce(data, rows, dim, codebook_size, epsilon, lloyd_iters, tol, NULL, 0, out);
  if (st) datamunge_algorithms_LBGAnalysis_free(out);
  return st;
}

datamunge_status datamunge_algorithms_linde_buzo_gray_trace(const double* data, size_t rows, size_t dim,
                                                            size_t codebook_size, double epsilon, size_t lloyd_iters,
                                                            double tol, size_t max_entries, Trace* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st =
      produce(data, rows, dim, codebook_size, epsilon, lloyd_iters, tol, out, max_entries, &out->analysis);
  if (st) datamunge_algorithms_LBGTrace_free(out);
  return st;
}

datamunge_status datamunge_algorithms_lbg_quantize(const double* data, size_t rows, size_t dim,
                                                   const double* codebook, size_t codewords, size_t codebook_dim,
                                                   datamunge_algorithms_LBGQuantization* out) {
  memset(out, 0, sizeof *out);
  if (!rows) dim = 0;
  if (!codewords) codebook_dim = 0;
  DATAMUNGE_TRY(datamunge_algorithms_lbg_shape(data, rows, dim));
  DATAMUNGE_TRY(datamunge_algorithms_lbg_shape(codebook, codewords, codebook_dim));
  if (!codewords || (rows && dim != codebook_dim))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LBG matched nonempty codebook required");
  size_t t = 0;
  DATAMUNGE_TRY(product(rows, codewords, &t));
  DATAMUNGE_TRY(product(t, codebook_dim, &t));
  out->assignment = (size_t*)datamunge_alloc(rows ? rows * sizeof(size_t) : 1);
  if (!out->assignment) return no_memory();
  datamunge_status st =
      assign(data, rows, codebook_dim, codebook, codewords, &out->work, out->assignment, &out->distortion);
  if (st) {
    datamunge_algorithms_LBGQuantization_free(out);
    return st;
  }
  out->point_count = rows;
  return DATAMUNGE_OK;
}

static datamunge_status mt_next(void* engine, uint64_t* out) {
  *out = datamunge_random_MersenneTwister64_next((datamunge_random_MersenneTwister64*)engine);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_lbg_demo_mixture(double out[1200]) {
  static const double centers[5][2] = {{0, 0}, {6, 1}, {2, 6}, {7, 7}, {3, 3}};
  datamunge_random_MersenneTwister64* engine =
      (datamunge_random_MersenneTwister64*)datamunge_alloc(sizeof(datamunge_random_MersenneTwister64));
  if (!engine) return no_memory();
  datamunge_random_MersenneTwister64_seed(engine, 12);
  datamunge_random_Source source = datamunge_random_source(mt_next, engine);
  datamunge_status st = DATAMUNGE_OK;
  size_t w = 0;
  for (int c = 0; c < 5 && !st; ++c)
    for (int i = 0; i < 120; ++i) {
      double a = 0, b = 0;
      if ((st = datamunge_random_normal_scaled(&source, 0, .6, &a))) break;
      if ((st = datamunge_random_normal_scaled(&source, 0, .6, &b))) break;
      out[w++] = centers[c][0] + a;
      out[w++] = centers[c][1] + b;
    }
  datamunge_free(engine);
  return st;
}
