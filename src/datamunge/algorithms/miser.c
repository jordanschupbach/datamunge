/** @file miser.c
 *  @brief Recursive stratified sampling producer with optional history capture.
 */
#include <datamunge/algorithms/miser.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <string.h>

/** @brief Shared state of one integration. */
typedef struct miser_ctx {
  datamunge_algorithms_MiserFunction f;
  void* user;
  size_t dim;
  uint64_t s;  /* xorshift state */
  double* pt;  /* reusable point */
  datamunge_algorithms_MiserTrace* out;
  size_t cap;
  size_t node_cap, sample_cap;
} miser_ctx;

static double miser_next(miser_ctx* c) {
  c->s ^= c->s << 13;
  c->s ^= c->s >> 7;
  c->s ^= c->s << 17;
  return (double)(c->s >> 11) * (1.0 / 9007199254740992.0);
}

static datamunge_status miser_admit(datamunge_algorithms_MiserTrace* out, size_t cap, size_t amount) {
  if (!out) return DATAMUNGE_OK;
  if (amount > SIZE_MAX - out->captured_entries ||
      (cap && (out->captured_entries > cap || amount > cap - out->captured_entries)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "MISER: capture quota exceeded");
  out->captured_entries += amount;
  return DATAMUNGE_OK;
}

static datamunge_status miser_validate(const double* a, const double* b, size_t dim, long calls) {
  if (dim == 0 || calls < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MISER: nonempty matching box and at least two calls required");
  double volume = 1;
  for (size_t i = 0; i < dim; ++i) {
    if (!isfinite(a[i]) || !isfinite(b[i]) || !(a[i] < b[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MISER: finite increasing bounds required");
    volume *= b[i] - a[i];
    if (!isfinite(volume) || volume == 0)
      return datamunge_error(DATAMUNGE_OVERFLOW, "MISER: unrepresentable box volume");
  }
  return DATAMUNGE_OK;
}

static datamunge_status miser_evaluate(miser_ctx* c, const double* a, const double* b, size_t id, bool pilot,
                                       double* value_out) {
  datamunge_algorithms_MiserTrace* out = c->out;
  const size_t dim = c->dim;
  if (out) {
    DATAMUNGE_TRY(miser_admit(out, c->cap, 1));
    DATAMUNGE_TRY(miser_admit(out, c->cap, dim));
  }
  for (size_t i = 0; i < dim; ++i) c->pt[i] = a[i] + (b[i] - a[i]) * miser_next(c);
  double value = 0;
  DATAMUNGE_TRY(c->f(c->pt, dim, c->user, &value));
  if (!isfinite(value)) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "MISER: nonfinite callback result");
  if (!isfinite(value * value)) return datamunge_error(DATAMUNGE_OVERFLOW, "MISER: squared callback overflow");
  if (out) {
    if (out->sample_count == c->sample_cap) {
      size_t nc = c->sample_cap ? c->sample_cap * 2 : 64;
      datamunge_algorithms_MiserSample* s =
          (datamunge_algorithms_MiserSample*)datamunge_realloc(out->samples, nc * sizeof *s);
      if (!s) return datamunge_error(DATAMUNGE_NO_MEMORY, "MISER: out of memory");
      out->samples = s;
      double* p = (double*)datamunge_realloc(out->points, nc * dim * sizeof(double));
      if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "MISER: out of memory");
      out->points = p;
      c->sample_cap = nc;
    }
    ++out->evaluations;
    datamunge_algorithms_MiserSample* s = &out->samples[out->sample_count];
    s->node = id;
    s->pilot = pilot;
    s->value = value;
    memcpy(out->points + out->sample_count * dim, c->pt, dim * sizeof(double));
    ++out->sample_count;
  }
  *value_out = value;
  return DATAMUNGE_OK;
}

static datamunge_status miser_sd(double sum, double sum2, long count, double* out) {
  if (count < 2) {
    *out = 0.;
    return DATAMUNGE_OK;
  }
  double mean = sum / count, var = sum2 / count - mean * mean;
  if (!isfinite(var)) return datamunge_error(DATAMUNGE_OVERFLOW, "MISER: pilot statistics overflow");
  *out = var > 0 ? sqrt(var) : 0.;
  return DATAMUNGE_OK;
}

static datamunge_status miser_rec(miser_ctx* c, double* a, double* b, long calls,
                                  datamunge_algorithms_MiserResult* result_out) {
  const size_t dim = c->dim;
  datamunge_algorithms_MiserTrace* out = c->out;
  double volume = 1;
  for (size_t i = 0; i < dim; ++i) volume *= b[i] - a[i];
  if (!isfinite(volume) || volume == 0)
    return datamunge_error(DATAMUNGE_OVERFLOW, "MISER: region volume unrepresentable");
  size_t id = 0;
  if (out) {
    DATAMUNGE_TRY(miser_admit(out, c->cap, 1));
    DATAMUNGE_TRY(miser_admit(out, c->cap, dim));
    DATAMUNGE_TRY(miser_admit(out, c->cap, dim));
    id = out->node_count;
    if (out->node_count == c->node_cap) {
      size_t nc = c->node_cap ? c->node_cap * 2 : 16;
      datamunge_algorithms_MiserNode* n = (datamunge_algorithms_MiserNode*)datamunge_realloc(out->nodes, nc * sizeof *n);
      if (!n) return datamunge_error(DATAMUNGE_NO_MEMORY, "MISER: out of memory");
      out->nodes = n;
      double* p = (double*)datamunge_realloc(out->node_bounds, nc * 2 * dim * sizeof(double));
      if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "MISER: out of memory");
      out->node_bounds = p;
      c->node_cap = nc;
    }
    datamunge_algorithms_MiserNode* node = &out->nodes[id];
    memset(node, 0, sizeof *node);
    node->calls = calls;
    memcpy(out->node_bounds + id * 2 * dim, a, dim * sizeof(double));
    memcpy(out->node_bounds + id * 2 * dim + dim, b, dim * sizeof(double));
    ++out->node_count;
  }
  datamunge_algorithms_MiserResult result;
  if (calls < 64) {
    double sum = 0, sum2 = 0;
    for (long k = 0; k < calls; ++k) {
      double value;
      DATAMUNGE_TRY(miser_evaluate(c, a, b, id, false, &value));
      sum += value;
      sum2 += value * value;
    }
    const double mean = sum / calls, var = (sum2 / calls - mean * mean) / calls;
    result.value = volume * mean;
    result.variance = volume * volume * (var > 0 ? var : 0);
  } else {
    long scaled = (long)(calls * .1);
    long pre = 16L < scaled ? scaled : 16L;
    double* scratch = (double*)datamunge_alloc(5 * dim * sizeof(double));
    long* counts = (long*)datamunge_alloc(2 * dim * sizeof(long));
    if (!scratch || !counts) {
      datamunge_free(scratch);
      datamunge_free(counts);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "MISER: out of memory");
    }
    double *mid = scratch, *sl = scratch + dim, *sl2 = scratch + 2 * dim, *sr = scratch + 3 * dim,
           *sr2 = scratch + 4 * dim;
    long *nl = counts, *nr = counts + dim;
    memset(scratch, 0, 5 * dim * sizeof(double));
    memset(counts, 0, 2 * dim * sizeof(long));
    datamunge_status st = DATAMUNGE_OK;
    for (size_t i = 0; i < dim; ++i) mid[i] = .5 * a[i] + .5 * b[i];
    for (long k = 0; k < pre; ++k) {
      double value;
      if ((st = miser_evaluate(c, a, b, id, true, &value)) != DATAMUNGE_OK) goto fail;
      for (size_t i = 0; i < dim; ++i)
        if (c->pt[i] < mid[i]) {
          sl[i] += value;
          sl2[i] += value * value;
          ++nl[i];
        } else {
          sr[i] += value;
          sr2[i] += value * value;
          ++nr[i];
        }
    }
    size_t axis = 0;
    double best = INFINITY, left_sd = 0, right_sd = 0;
    for (size_t i = 0; i < dim; ++i) {
      double l = 0, r = 0;
      if ((st = miser_sd(sl[i], sl2[i], nl[i], &l)) != DATAMUNGE_OK) goto fail;
      if ((st = miser_sd(sr[i], sr2[i], nr[i], &r)) != DATAMUNGE_OK) goto fail;
      if (l + r < best) {
        best = l + r;
        axis = i;
        left_sd = l;
        right_sd = r;
      }
    }
    {
      const long remain = calls - pre;
      const double fraction = best > 0 ? left_sd / best : .5;
      long left = (long)(remain * fraction);
      if (left < 32) left = 32;
      if (left > remain - 32) left = remain - 32;
      const long right = remain - left;
      if (out) {
        datamunge_algorithms_MiserNode* node = &out->nodes[id];
        node->pilot_calls = pre;
        node->split_dimension = axis;
        node->left_sd = left_sd;
        node->right_sd = right_sd;
        node->left_calls = left;
        node->right_calls = right;
      }
      const double midpoint = mid[axis];
      datamunge_free(scratch);
      datamunge_free(counts);
      datamunge_algorithms_MiserResult l, r;
      const double save = b[axis];
      b[axis] = midpoint;
      st = miser_rec(c, a, b, left, &l);
      b[axis] = save;
      if (st != DATAMUNGE_OK) return st;
      const double old = a[axis];
      a[axis] = midpoint;
      st = miser_rec(c, a, b, right, &r);
      a[axis] = old;
      if (st != DATAMUNGE_OK) return st;
      result.value = l.value + r.value;
      result.variance = l.variance + r.variance;
    }
    goto done;
  fail:
    datamunge_free(scratch);
    datamunge_free(counts);
    return st;
  done:;
  }
  if (!isfinite(result.value) || !isfinite(result.variance))
    return datamunge_error(DATAMUNGE_OVERFLOW, "MISER: result statistics overflow");
  if (out) out->nodes[id].result = result;
  *result_out = result;
  return DATAMUNGE_OK;
}

static datamunge_status miser_run(datamunge_algorithms_MiserFunction f, void* user, const double* lower,
                                  const double* upper, size_t dim, long calls, uint64_t seed,
                                  datamunge_algorithms_MiserTrace* out, size_t cap,
                                  datamunge_algorithms_MiserResult* result) {
  double* buf = (double*)datamunge_alloc(3 * dim * sizeof(double));
  if (!buf) return datamunge_error(DATAMUNGE_NO_MEMORY, "MISER: out of memory");
  memcpy(buf, lower, dim * sizeof(double));
  memcpy(buf + dim, upper, dim * sizeof(double));
  miser_ctx c;
  memset(&c, 0, sizeof c);
  c.f = f;
  c.user = user;
  c.dim = dim;
  c.s = seed ? seed : 0x2545F4914F6CDD1DULL;
  c.pt = buf + 2 * dim;
  c.out = out;
  c.cap = cap;
  datamunge_status st = miser_rec(&c, buf, buf + dim, calls, result);
  datamunge_free(buf);
  return st;
}

datamunge_status datamunge_algorithms_miser_integrate(datamunge_algorithms_MiserFunction f, void* user,
                                                      const double* lower, const double* upper, size_t dim,
                                                      long calls, uint64_t seed,
                                                      datamunge_algorithms_MiserResult* out) {
  DATAMUNGE_TRY(miser_validate(lower, upper, dim, calls));
  return miser_run(f, user, lower, upper, dim, calls, seed, NULL, 0, out);
}

void datamunge_algorithms_MiserTrace_free(datamunge_algorithms_MiserTrace* t) {
  if (!t) return;
  datamunge_free(t->nodes);
  datamunge_free(t->node_bounds);
  datamunge_free(t->samples);
  datamunge_free(t->points);
  memset(t, 0, sizeof *t);
}

datamunge_status datamunge_algorithms_miser_trace(datamunge_algorithms_MiserFunction f, void* user,
                                                  const double* lower, const double* upper, size_t dim, long calls,
                                                  uint64_t seed, size_t max_entries,
                                                  datamunge_algorithms_MiserTrace* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(miser_validate(lower, upper, dim, calls));
  out->dim = dim;
  datamunge_status st = miser_admit(out, max_entries, dim);
  if (st == DATAMUNGE_OK) st = miser_admit(out, max_entries, dim);
  if (st == DATAMUNGE_OK) st = miser_run(f, user, lower, upper, dim, calls, seed, out, max_entries, &out->result);
  if (st != DATAMUNGE_OK) datamunge_algorithms_MiserTrace_free(out);
  return st;
}

datamunge_status datamunge_algorithms_miser_gaussian(const double* p, size_t size, double* out) {
  if (size != 2 || !isfinite(p[0]) || !isfinite(p[1]))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "miser_gaussian: two finite coordinates required");
  double dx = p[0] - .5, dy = p[1] - .5;
  *out = exp(-200 * (dx * dx + dy * dy));
  return DATAMUNGE_OK;
}

double datamunge_algorithms_miser_gaussian_integral(void) {
  const double e = erf(sqrt(50.));
  return 3.141592653589793 / 200 * e * e;
}

static datamunge_status miser_gaussian_cb(const double* p, size_t dim, void* user, double* value) {
  (void)user;
  return datamunge_algorithms_miser_gaussian(p, dim, value);
}

datamunge_status datamunge_algorithms_miser_gaussian_comparison(const long* budgets, size_t count, int reps,
                                                                datamunge_algorithms_MiserComparison* out) {
  if (reps <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "miser_gaussian_comparison: positive replicates required");
  if (reps > 10000)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "miser_gaussian_comparison: replicate cap exceeded");
  for (size_t i = 0; i < count; ++i)
    if (budgets[i] < 2)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "miser_gaussian_comparison: at least two calls required");
  const double truth = datamunge_algorithms_miser_gaussian_integral();
  static const double lo[2] = {0, 0}, hi[2] = {1, 1};
  for (size_t i = 0; i < count; ++i) {
    const long n = budgets[i];
    double me = 0, pe = 0;
    for (int seed = 1; seed <= reps; ++seed) {
      datamunge_algorithms_MiserResult mr;
      DATAMUNGE_TRY(datamunge_algorithms_miser_integrate(miser_gaussian_cb, NULL, lo, hi, 2, n, (uint64_t)seed, &mr));
      const double mv = mr.value;
      me += (mv - truth) * (mv - truth);
      datamunge_random_MersenneTwister64 rng;
      datamunge_random_MersenneTwister64_seed(&rng, (uint64_t)(1000 + seed));
      double sum = 0;
      for (long k = 0; k < n; ++k) {
        double xy[2], g;
        xy[0] = (double)(datamunge_random_MersenneTwister64_next(&rng) >> 11) * (1.0 / 9007199254740992.0);
        xy[1] = (double)(datamunge_random_MersenneTwister64_next(&rng) >> 11) * (1.0 / 9007199254740992.0);
        DATAMUNGE_TRY(datamunge_algorithms_miser_gaussian(xy, 2, &g));
        sum += g;
      }
      const double pv = sum / n;
      pe += (pv - truth) * (pv - truth);
    }
    out[i].calls = n;
    out[i].replicates = reps;
    out[i].miser_rms = sqrt(me / reps);
    out[i].plain_rms = sqrt(pe / reps);
  }
  return DATAMUNGE_OK;
}
