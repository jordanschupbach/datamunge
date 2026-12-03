/** @file strassen.c
 *  @brief Seven-product recursion with checked scalar work and returned-block capture
 *         (C port of strassen.cpp). */
#include <datamunge/algorithms/strassen.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

datamunge_algorithms_StrassenOptions datamunge_algorithms_StrassenOptions_default(void) {
  datamunge_algorithms_StrassenOptions o = {64, 4194304, 100000000, 1000000000, 100000, 1000000};
  return o;
}

void datamunge_algorithms_StrassenRun_free(datamunge_algorithms_StrassenRun* run) {
  size_t k;
  if (!run) return;
  datamunge_free(run->product);
  for (k = 0; k < run->step_count; ++k) {
    datamunge_free(run->steps[k].path);
    datamunge_free(run->steps[k].result);
  }
  datamunge_free(run->steps);
  memset(run, 0, sizeof *run);
}

static datamunge_status nomem(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "Strassen: out of memory"); }

static datamunge_status overflow(void) { return datamunge_error(DATAMUNGE_OVERFLOW, "Strassen arithmetic overflow"); }

static datamunge_status multiply(size_t a, size_t b, size_t* out) {
  *out = 0;
  if (b && a > SIZE_MAX / b) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Strassen capacity");
  *out = a * b;
  return DATAMUNGE_OK;
}

static datamunge_status validate(const double* x, size_t count) {
  size_t i;
  for (i = 0; i < count; ++i)
    if (!isfinite(x[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Strassen finite operands required");
  return DATAMUNGE_OK;
}

typedef struct Ctx {
  datamunge_algorithms_StrassenOptions o;
  datamunge_algorithms_StrassenRun* run;
  int recording;
  size_t copied, step_cap;
} Ctx;

static double* square(size_t n) { return (double*)datamunge_calloc(n != 0 ? n * n : 1, sizeof(double)); }

static datamunge_status capture(Ctx* c, const char* path, size_t depth, const double* x, size_t order) {
  datamunge_algorithms_StrassenRun* r = c->run;
  datamunge_algorithms_StrassenStep s;
  size_t n, len;
  if (!c->recording) return DATAMUNGE_OK;
  DATAMUNGE_TRY(multiply(order, order, &n));
  if (n > SIZE_MAX - c->copied || (c->o.max_records && r->step_count >= c->o.max_records) ||
      (c->o.max_history_values && (c->copied > c->o.max_history_values || n > c->o.max_history_values - c->copied)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Strassen history");
  c->copied += n;
  if (r->step_count == c->step_cap) {
    size_t cap = c->step_cap ? 2 * c->step_cap : 16;
    datamunge_algorithms_StrassenStep* grown =
        (datamunge_algorithms_StrassenStep*)datamunge_realloc(r->steps, cap * sizeof *grown);
    if (!grown) return nomem();
    r->steps = grown;
    c->step_cap = cap;
  }
  len = strlen(path);
  s.path = (char*)datamunge_alloc(len + 1);
  s.result = square(order);
  if (!s.path || !s.result) {
    datamunge_free(s.path);
    datamunge_free(s.result);
    return nomem();
  }
  memcpy(s.path, path, len + 1);
  if (n) memcpy(s.result, x, n * sizeof(double));
  s.depth = depth;
  s.order = order;
  s.scalar_products = r->scalar_products;
  s.block_additions = r->block_additions;
  r->steps[r->step_count++] = s;
  return DATAMUNGE_OK;
}

/* out = A (+ or -) B, counting each scalar operation before it is evaluated. */
static datamunge_status combine(Ctx* c, const double* A, const double* B, size_t n, int subtract, double** out) {
  datamunge_algorithms_StrassenRun* r = c->run;
  size_t i;
  double* C = square(n);
  *out = NULL;
  if (!C) return nomem();
  for (i = 0; i < n * n; ++i) {
    double v;
    if (r->block_additions == SIZE_MAX || (c->o.max_block_additions && r->block_additions >= c->o.max_block_additions)) {
      datamunge_free(C);
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Strassen block work");
    }
    ++r->block_additions;
    v = subtract ? A[i] - B[i] : A[i] + B[i];
    if (!isfinite(v)) {
      datamunge_free(C);
      return overflow();
    }
    C[i] = v;
  }
  *out = C;
  return DATAMUNGE_OK;
}

static datamunge_status naive(Ctx* c, const double* A, const double* B, size_t n, double** out) {
  datamunge_algorithms_StrassenRun* r = c->run;
  size_t i, k, j;
  double* C = square(n);
  *out = NULL;
  if (!C) return nomem();
  for (i = 0; i < n; ++i)
    for (k = 0; k < n; ++k) {
      const double a = A[i * n + k];
      for (j = 0; j < n; ++j) {
        double prod, sum;
        ++r->scalar_products;
        ++r->leaf_accumulations;
        prod = a * B[k * n + j];
        if (!isfinite(prod)) goto bad;
        sum = C[i * n + j] + prod;
        if (!isfinite(sum)) goto bad;
        C[i * n + j] = sum;
      }
    }
  *out = C;
  return DATAMUNGE_OK;
bad:
  datamunge_free(C);
  return overflow();
}

static datamunge_status strassen_square(Ctx* c, const double* A, const double* B, size_t n, const char* path,
                                        size_t depth, double** out);

/* Child product number @p index; the operands are freed afterwards (they may be NULL-owned). */
static datamunge_status child(Ctx* c, const double* A, const double* B, size_t m, const char* path, int index,
                              size_t depth, double** out) {
  size_t len = strlen(path);
  datamunge_status st;
  char* p = (char*)datamunge_alloc(len + 3);
  *out = NULL;
  if (!p) return nomem();
  memcpy(p, path, len);
  p[len] = '/';
  p[len + 1] = (char)('0' + index);
  p[len + 2] = '\0';
  st = strassen_square(c, A, B, m, p, depth + 1, out);
  datamunge_free(p);
  return st;
}

static datamunge_status strassen_square(Ctx* c, const double* A, const double* B, size_t n, const char* path,
                                        size_t depth, double** out) {
  datamunge_status st = DATAMUNGE_OK;
  size_t m, i, j;
  double* q[8] = {NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL}; /* A11 A12 A21 A22 B11 B12 B21 B22 */
  double* M[7] = {NULL, NULL, NULL, NULL, NULL, NULL, NULL};
  double *ta = NULL, *tb = NULL, *C11 = NULL, *C12 = NULL, *C21 = NULL, *C22 = NULL, *C = NULL;
  *out = NULL;
  ++c->run->recursive_calls;
  if (n <= c->o.leaf_size) {
    ++c->run->leaf_calls;
    DATAMUNGE_TRY(naive(c, A, B, n, &C));
    st = capture(c, path, depth, C, n);
    if (st != DATAMUNGE_OK) {
      datamunge_free(C);
      return st;
    }
    *out = C;
    return DATAMUNGE_OK;
  }
  m = n / 2;
  for (i = 0; i < 8; ++i) {
    q[i] = square(m);
    if (!q[i]) {
      st = nomem();
      goto done;
    }
  }
  for (i = 0; i < m; ++i)
    for (j = 0; j < m; ++j) {
      q[0][i * m + j] = A[i * n + j];
      q[1][i * m + j] = A[i * n + j + m];
      q[2][i * m + j] = A[(i + m) * n + j];
      q[3][i * m + j] = A[(i + m) * n + j + m];
      q[4][i * m + j] = B[i * n + j];
      q[5][i * m + j] = B[i * n + j + m];
      q[6][i * m + j] = B[(i + m) * n + j];
      q[7][i * m + j] = B[(i + m) * n + j + m];
    }
#define TRY_(expr)                               \
  do {                                           \
    if ((st = (expr)) != DATAMUNGE_OK) goto done; \
  } while (0)
#define DROP_(x)        \
  do {                  \
    datamunge_free(x);  \
    x = NULL;           \
  } while (0)
  /* Operand temporaries are formed right to left, as GCC evaluates the C++ call arguments. */
  TRY_(combine(c, q[4], q[7], m, 0, &tb));
  TRY_(combine(c, q[0], q[3], m, 0, &ta));
  TRY_(child(c, ta, tb, m, path, 1, depth, &M[0]));
  DROP_(ta);
  DROP_(tb);
  TRY_(combine(c, q[2], q[3], m, 0, &ta));
  TRY_(child(c, ta, q[4], m, path, 2, depth, &M[1]));
  DROP_(ta);
  TRY_(combine(c, q[5], q[7], m, 1, &tb));
  TRY_(child(c, q[0], tb, m, path, 3, depth, &M[2]));
  DROP_(tb);
  TRY_(combine(c, q[6], q[4], m, 1, &tb));
  TRY_(child(c, q[3], tb, m, path, 4, depth, &M[3]));
  DROP_(tb);
  TRY_(combine(c, q[0], q[1], m, 0, &ta));
  TRY_(child(c, ta, q[7], m, path, 5, depth, &M[4]));
  DROP_(ta);
  TRY_(combine(c, q[4], q[5], m, 0, &tb));
  TRY_(combine(c, q[2], q[0], m, 1, &ta));
  TRY_(child(c, ta, tb, m, path, 6, depth, &M[5]));
  DROP_(ta);
  DROP_(tb);
  TRY_(combine(c, q[6], q[7], m, 0, &tb));
  TRY_(combine(c, q[1], q[3], m, 1, &ta));
  TRY_(child(c, ta, tb, m, path, 7, depth, &M[6]));
  DROP_(ta);
  DROP_(tb);
  /* C11 = ((M1 + M4) - M5) + M7 */
  TRY_(combine(c, M[0], M[3], m, 0, &ta));
  TRY_(combine(c, ta, M[4], m, 1, &tb));
  TRY_(combine(c, tb, M[6], m, 0, &C11));
  DROP_(ta);
  DROP_(tb);
  TRY_(combine(c, M[2], M[4], m, 0, &C12));
  TRY_(combine(c, M[1], M[3], m, 0, &C21));
  /* C22 = ((M1 - M2) + M3) + M6 */
  TRY_(combine(c, M[0], M[1], m, 1, &ta));
  TRY_(combine(c, ta, M[2], m, 0, &tb));
  TRY_(combine(c, tb, M[5], m, 0, &C22));
  C = square(n);
  if (!C) {
    st = nomem();
    goto done;
  }
  for (i = 0; i < m; ++i)
    for (j = 0; j < m; ++j) {
      C[i * n + j] = C11[i * m + j];
      C[i * n + j + m] = C12[i * m + j];
      C[(i + m) * n + j] = C21[i * m + j];
      C[(i + m) * n + j + m] = C22[i * m + j];
    }
  TRY_(capture(c, path, depth, C, n));
  *out = C;
  C = NULL;
#undef TRY_
#undef DROP_
done:
  for (i = 0; i < 8; ++i) datamunge_free(q[i]);
  for (i = 0; i < 7; ++i) datamunge_free(M[i]);
  datamunge_free(ta);
  datamunge_free(tb);
  datamunge_free(C11);
  datamunge_free(C12);
  datamunge_free(C21);
  datamunge_free(C22);
  datamunge_free(C);
  return st;
}

static datamunge_status execute(const double* a, size_t m, size_t k, const double* b, size_t b_rows, size_t n,
                                const datamunge_algorithms_StrassenOptions* options, int recording,
                                datamunge_algorithms_StrassenRun* out) {
  Ctx c;
  datamunge_algorithms_StrassenRun r;
  datamunge_status st;
  size_t s = 1, cells, leaves = 1, order, work, i, j, big;
  double *A = NULL, *B = NULL, *C = NULL;
  memset(out, 0, sizeof *out);
  memset(&r, 0, sizeof r);
  c.o = options ? *options : datamunge_algorithms_StrassenOptions_default();
  c.run = &r;
  c.recording = recording;
  c.copied = c.step_cap = 0;
  if (m && k) DATAMUNGE_TRY(validate(a, m * k));
  if (b_rows && n) DATAMUNGE_TRY(validate(b, b_rows * n));
  if (b_rows != k || !c.o.leaf_size) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Strassen dimensions/crossover");
  r.rows = m;
  r.cols = n;
  if (!m || !k || !n) {
    if (m * n != 0) {
      r.product = (double*)datamunge_calloc(m * n, sizeof(double));
      if (!r.product) return nomem();
    }
    *out = r;
    return DATAMUNGE_OK;
  }
  big = m < k ? k : m;
  big = big < n ? n : big;
  while (s < big) {
    if (s > SIZE_MAX / 2) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Strassen padding");
    s *= 2;
  }
  DATAMUNGE_TRY(multiply(s, s, &cells));
  if (c.o.max_padded_cells && cells > c.o.max_padded_cells)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Strassen square budget");
  order = s;
  while (order > c.o.leaf_size) {
    DATAMUNGE_TRY(multiply(leaves, 7, &leaves));
    order /= 2;
  }
  DATAMUNGE_TRY(multiply(order, order, &work));
  DATAMUNGE_TRY(multiply(work, order, &work));
  DATAMUNGE_TRY(multiply(leaves, work, &work));
  if (c.o.max_scalar_products && work > c.o.max_scalar_products)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Strassen complete leaf work");
  A = square(s);
  B = square(s);
  r.product = (double*)datamunge_alloc(m * n * sizeof(double));
  if (!A || !B || !r.product) {
    st = nomem();
    goto fail;
  }
  for (i = 0; i < m; ++i)
    for (j = 0; j < k; ++j) A[i * s + j] = a[i * k + j];
  for (i = 0; i < k; ++i)
    for (j = 0; j < n; ++j) B[i * s + j] = b[i * n + j];
  st = strassen_square(&c, A, B, s, "root", 0, &C);
  if (st != DATAMUNGE_OK) goto fail;
  r.padded_order = s;
  for (i = 0; i < m; ++i)
    for (j = 0; j < n; ++j) r.product[i * n + j] = C[i * s + j];
  datamunge_free(A);
  datamunge_free(B);
  datamunge_free(C);
  *out = r;
  return DATAMUNGE_OK;
fail:
  datamunge_free(A);
  datamunge_free(B);
  datamunge_free(C);
  datamunge_algorithms_StrassenRun_free(&r);
  return st;
}

datamunge_status datamunge_algorithms_strassen_run(const double* a, size_t a_rows, size_t a_cols, const double* b,
                                                   size_t b_rows, size_t b_cols,
                                                   const datamunge_algorithms_StrassenOptions* options,
                                                   datamunge_algorithms_StrassenRun* out) {
  return execute(a, a_rows, a_cols, b, b_rows, b_cols, options, 0, out);
}

datamunge_status datamunge_algorithms_strassen_trace(const double* a, size_t a_rows, size_t a_cols, const double* b,
                                                     size_t b_rows, size_t b_cols,
                                                     const datamunge_algorithms_StrassenOptions* options,
                                                     datamunge_algorithms_StrassenRun* out) {
  return execute(a, a_rows, a_cols, b, b_rows, b_cols, options, 1, out);
}

datamunge_status datamunge_algorithms_strassen_schoolbook_run(const double* a, size_t a_rows, size_t a_cols,
                                                              const double* b, size_t b_rows, size_t b_cols,
                                                              const datamunge_algorithms_StrassenOptions* options,
                                                              datamunge_algorithms_StrassenRun* out) {
  datamunge_algorithms_StrassenOptions o = options ? *options : datamunge_algorithms_StrassenOptions_default();
  datamunge_algorithms_StrassenRun r;
  size_t m = a_rows, k = a_cols, n = b_cols, work, i, p, j;
  memset(out, 0, sizeof *out);
  memset(&r, 0, sizeof r);
  if (m && k) DATAMUNGE_TRY(validate(a, m * k));
  if (b_rows && n) DATAMUNGE_TRY(validate(b, b_rows * n));
  if (b_rows != k) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "schoolbook dimensions");
  DATAMUNGE_TRY(multiply(m, k, &work));
  DATAMUNGE_TRY(multiply(work, n, &work));
  if (o.max_scalar_products && work > o.max_scalar_products)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "schoolbook work");
  r.rows = m;
  r.cols = n;
  if (m * n != 0) {
    r.product = (double*)datamunge_calloc(m * n, sizeof(double));
    if (!r.product) return nomem();
  }
  for (i = 0; i < m; ++i)
    for (p = 0; p < k; ++p)
      for (j = 0; j < n; ++j) {
        double prod, sum;
        ++r.scalar_products;
        ++r.leaf_accumulations;
        prod = a[i * k + p] * b[p * n + j];
        sum = r.product[i * n + j] + prod;
        if (!isfinite(prod) || !isfinite(sum)) {
          datamunge_algorithms_StrassenRun_free(&r);
          return overflow();
        }
        r.product[i * n + j] = sum;
      }
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_strassen_example_matrices(double** out) {
  const size_t count = 2 * 100 * 100;
  datamunge_random_MersenneTwister32* engine;
  datamunge_random_Source source;
  double* data;
  size_t i;
  *out = NULL;
  data = (double*)datamunge_alloc(count * sizeof(double));
  engine = (datamunge_random_MersenneTwister32*)datamunge_alloc(sizeof *engine);
  if (!data || !engine) {
    datamunge_free(data);
    datamunge_free(engine);
    return nomem();
  }
  datamunge_random_MersenneTwister32_seed(engine, 1);
  source = datamunge_random_MersenneTwister32_source(engine);
  for (i = 0; i < count; ++i) datamunge_random_uniform(&source, -1, 1, &data[i]);
  datamunge_free(engine);
  *out = data;
  return DATAMUNGE_OK;
}
