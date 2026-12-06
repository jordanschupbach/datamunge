/** @file freivalds.c
 *  @brief Checked Freivalds projection and audit kernels. */
#include <datamunge/algorithms/freivalds.h>
#include <datamunge/algorithms/strassen.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>
#include <limits.h>
#include <math.h>
#include <string.h>

/** @brief The three borrowed matrices and their validated geometry. */
typedef struct {
  datamunge_algorithms_FreivaldsMatrix a, b, c;
  size_t                               m, k, n, entries;
  bool                                 compatible;
} Problem;

/** @brief Checked count addition. */
static datamunge_status add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Freivalds count overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

/** @brief Checked count multiplication. */
static datamunge_status mul(size_t a, size_t b, size_t* out) {
  if (a && b > SIZE_MAX / a)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Freivalds count overflow");
  *out = a * b;
  return DATAMUNGE_OK;
}

/** @brief Read the first row's width, with zero for an empty matrix. */
static size_t width(datamunge_algorithms_FreivaldsMatrix matrix) {
  return matrix.count ? matrix.rows[0].size : 0;
}

/** @brief Validate all shapes before all values, preserving the diagnostic order. */
static datamunge_status prepare(
    Problem*                             p,
    datamunge_algorithms_FreivaldsMatrix a,
    datamunge_algorithms_FreivaldsMatrix b,
    datamunge_algorithms_FreivaldsMatrix c) {
  *p = (Problem){.a = a, .b = b, .c = c, .m = a.count, .k = width(a), .n = width(b)};
  const datamunge_algorithms_FreivaldsMatrix matrices[] = {a, b, c};
  for (size_t i = 0; i < 3; ++i) {
    const datamunge_algorithms_FreivaldsMatrix matrix = matrices[i];
    DATAMUNGE_TRY(add(p->entries, matrix.count, &p->entries));
    const size_t cols = width(matrix);
    for (size_t row = 0; row < matrix.count; ++row) {
      if (matrix.rows[row].size != cols)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Freivalds ragged matrix");
      DATAMUNGE_TRY(add(p->entries, cols, &p->entries));
    }
  }
  for (size_t i = 0; i < 3; ++i)
    for (size_t row = 0; row < matrices[i].count; ++row) {
      const datamunge_cvec_f64 data = matrices[i].rows[row];
      for (size_t col = 0; col < data.size; ++col)
        if (!isfinite(datamunge_cvec_f64_get(data, col)))
          return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Freivalds requires finite entries");
    }
  p->compatible = b.count == p->k && c.count == p->m && (!p->m || width(c) == p->n);
  return DATAMUNGE_OK;
}

/** @brief Work bounds across a batch, calculated before execution. */
static datamunge_status bounds(const Problem* p, size_t rounds, size_t calls) {
  if (!p->compatible)
    return DATAMUNGE_OK;
  size_t r = 0, br = 0, abr = 0, cr = 0, terms = 0, unused = 0;
  DATAMUNGE_TRY(mul(rounds, calls, &r));
  DATAMUNGE_TRY(mul(r, p->n, &unused));
  DATAMUNGE_TRY(mul(r, p->m, &unused));
  DATAMUNGE_TRY(mul(p->k, p->n, &br));
  DATAMUNGE_TRY(mul(p->m, p->k, &abr));
  DATAMUNGE_TRY(mul(p->m, p->n, &cr));
  DATAMUNGE_TRY(add(br, abr, &terms));
  DATAMUNGE_TRY(add(terms, cr, &terms));
  return mul(r, terms, &unused);
}

/** @brief Clamp a signed request to its nonnegative round count. */
static size_t positive(int rounds) {
  return rounds > 0 ? (size_t)rounds : 0;
}

/** @brief Forecast the conservative trace quota including retained inputs. */
static datamunge_status entries(const Problem* p, int rounds, size_t* out) {
  const size_t count = p->compatible ? positive(rounds) : 0;
  const size_t legacy_frame_bytes =
      sizeof(size_t) * 2 + sizeof(uint64_t) * 2 + sizeof(void*) * 15 + sizeof(size_t);
  if (count > (size_t)PTRDIFF_MAX / legacy_frame_bytes)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Freivalds frame capacity");
  size_t frame = 0, compared = 0, capture = 0;
  DATAMUNGE_TRY(bounds(p, count, 1));
  DATAMUNGE_TRY(add(1, p->n, &frame));
  DATAMUNGE_TRY(add(frame, p->k, &frame));
  DATAMUNGE_TRY(mul(3, p->m, &compared));
  DATAMUNGE_TRY(add(frame, compared, &frame));
  DATAMUNGE_TRY(mul(count, frame, &capture));
  return add(p->entries, capture, out);
}

/** @brief Apply an optional admission quota. */
static datamunge_status admit(size_t count, size_t cap) {
  if (cap && count > cap)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Freivalds admission quota exceeded");
  return DATAMUNGE_OK;
}

/** @brief Reject nonfinite intermediate or residual arithmetic. */
static datamunge_status finite_value(double x) {
  if (!isfinite(x))
    return datamunge_error(DATAMUNGE_OVERFLOW, "Freivalds nonfinite arithmetic");
  return DATAMUNGE_OK;
}

/** @brief Projection buffers reused across rounds. */
typedef struct {
  double *rv, *br, *abr, *cr, *difference;
} Workspace;

/** @brief Reserve one block for all actual projection vectors. */
static datamunge_status allocate_workspace(const Problem* p, bool capture, Workspace* out) {
  size_t size = 0, outputs = 0;
  DATAMUNGE_TRY(mul(capture ? 3 : 2, p->m, &outputs));
  DATAMUNGE_TRY(add(p->n, p->k, &size));
  DATAMUNGE_TRY(add(size, outputs, &size));
  if (size > (size_t)PTRDIFF_MAX / sizeof(double))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Freivalds count overflow");
  double* data = datamunge_alloc((size ? size : 1) * sizeof *data);
  if (!data)
    return DATAMUNGE_NO_MEMORY;
  *out = (Workspace){data,
                     data + p->n,
                     data + p->n + p->k,
                     data + p->n + p->k + p->m,
                     capture ? data + p->n + p->k + 2 * p->m : NULL};
  return DATAMUNGE_OK;
}

/** @brief Compute a single row's projection in its original summation order. */
static datamunge_status
project(datamunge_cvec_f64 row, const double* v, size_t* terms, double* out) {
  double value = 0.0;
  for (size_t i = 0; i < row.size; ++i) {
    value += datamunge_cvec_f64_get(row, i) * v[i];
    ++*terms;
    DATAMUNGE_TRY(finite_value(value));
  }
  *out = value;
  return DATAMUNGE_OK;
}

/** @brief Execute the original numerical loops using preflight-checked work bounds. */
static datamunge_status execute(
    const Problem*                         p,
    int                                    rounds,
    uint64_t                               seed,
    const datamunge_cvec_u8*               supplied,
    datamunge_algorithms_FreivaldsObserver observe,
    void*                                  userdata,
    Workspace                              x,
    datamunge_algorithms_FreivaldsResult*  out) {
  datamunge_algorithms_FreivaldsResult result = {
      .compatible   = p->compatible,
      .accepted     = p->compatible,
      .failed_round = SIZE_MAX,
      .failed_row   = SIZE_MAX,
      .work         = {
                  .rows             = p->m,
                  .inner            = p->k,
                  .columns          = p->n,
                  .requested_rounds = rounds,
                  .seeded           = !supplied,
                  .seed             = supplied ? 0 : seed,
                  .final_state      = supplied ? 0 : seed}};
  datamunge_algorithms_FreivaldsWork*   work   = &result.work;
  datamunge_algorithms_FreivaldsCounts* counts = &work->counts;
  if (p->compatible) {
    counts->kernel_calls            = 1;
    datamunge_random_SplitMix64 rng = {work->seed};
    for (int r = 0; r < rounds; ++r) {
      const uint64_t before = rng.state;
      for (size_t j = 0; j < p->n; ++j)
        x.rv[j] = supplied ? datamunge_cvec_u8_get(*supplied, j)
                           : (double)(datamunge_random_SplitMix64_next(&rng) & 1);
      if (supplied)
        counts->provided_bits += p->n;
      else
        counts->random_words += p->n;
      work->final_state = rng.state;
      for (size_t i = 0; i < p->k; ++i)
        DATAMUNGE_TRY(project(p->b.rows[i], x.rv, &counts->br_terms, &x.br[i]));
      for (size_t i = 0; i < p->m; ++i) {
        DATAMUNGE_TRY(project(p->a.rows[i], x.br, &counts->abr_terms, &x.abr[i]));
        DATAMUNGE_TRY(project(p->c.rows[i], x.rv, &counts->cr_terms, &x.cr[i]));
      }
      size_t compared = 0, failing = SIZE_MAX;
      for (size_t i = 0; i < p->m; ++i) {
        const double difference = fabs(x.abr[i] - x.cr[i]);
        DATAMUNGE_TRY(finite_value(difference));
        if (observe)
          x.difference[i] = difference;
        ++compared;
        if (difference > DATAMUNGE_FREIVALDS_TOLERANCE) {
          result.accepted     = false;
          result.failed_round = (size_t)r;
          result.failed_row = failing = i;
          break;
        }
      }
      counts->compared_rows += compared;
      ++counts->rounds_completed;
      if (observe) {
        const datamunge_algorithms_FreivaldsRound frame = {
            (size_t)r,
            before,
            rng.state,
            datamunge_cvec_f64_of(x.rv, p->n),
            datamunge_cvec_f64_of(x.br, p->k),
            datamunge_cvec_f64_of(x.abr, p->m),
            datamunge_cvec_f64_of(x.cr, p->m),
            datamunge_cvec_f64_of(x.difference, compared),
            result.accepted,
            failing};
        DATAMUNGE_TRY(observe(userdata, &frame));
      }
      if (!result.accepted)
        break;
    }
  }
  *out = result;
  return DATAMUNGE_OK;
}

/** @brief Run a single call, owning reusable projection storage across its rounds. */
static datamunge_status run(
    const Problem*                         p,
    int                                    rounds,
    uint64_t                               seed,
    const datamunge_cvec_u8*               supplied,
    datamunge_algorithms_FreivaldsObserver observe,
    void*                                  userdata,
    datamunge_algorithms_FreivaldsResult*  out) {
  DATAMUNGE_TRY(bounds(p, positive(rounds), 1));
  Workspace work = {0};
  if (p->compatible && rounds > 0)
    DATAMUNGE_TRY(allocate_workspace(p, observe != NULL, &work));
  const datamunge_status status = execute(p, rounds, seed, supplied, observe, userdata, work, out);
  datamunge_free(work.rv);
  return status;
}

/** @brief Preflight and run one requested capture without copying input matrices. */
static datamunge_status capture(
    const Problem*                         p,
    int                                    rounds,
    uint64_t                               seed,
    size_t                                 cap,
    const datamunge_cvec_u8*               bits,
    datamunge_algorithms_FreivaldsObserver observe,
    void*                                  userdata,
    datamunge_algorithms_FreivaldsResult*  out) {
  size_t count = 0;
  DATAMUNGE_TRY(entries(p, rounds, &count));
  DATAMUNGE_TRY(admit(count, cap));
  return run(p, rounds, seed, bits, observe, userdata, out);
}

datamunge_status datamunge_algorithms_freivalds_verify_work(
    datamunge_algorithms_FreivaldsMatrix  a,
    datamunge_algorithms_FreivaldsMatrix  b,
    datamunge_algorithms_FreivaldsMatrix  c,
    int                                   rounds,
    uint64_t                              seed,
    datamunge_algorithms_FreivaldsResult* out) {
  Problem p;
  DATAMUNGE_TRY(prepare(&p, a, b, c));
  return run(&p, rounds, seed, NULL, NULL, NULL, out);
}

datamunge_status datamunge_algorithms_freivalds_trace_entries(
    datamunge_algorithms_FreivaldsMatrix a,
    datamunge_algorithms_FreivaldsMatrix b,
    datamunge_algorithms_FreivaldsMatrix c,
    int                                  rounds,
    size_t*                              out) {
  Problem p;
  DATAMUNGE_TRY(prepare(&p, a, b, c));
  return entries(&p, rounds, out);
}

datamunge_status datamunge_algorithms_freivalds_trace(
    datamunge_algorithms_FreivaldsMatrix   a,
    datamunge_algorithms_FreivaldsMatrix   b,
    datamunge_algorithms_FreivaldsMatrix   c,
    int                                    rounds,
    uint64_t                               seed,
    size_t                                 max_entries,
    datamunge_algorithms_FreivaldsObserver observe,
    void*                                  userdata,
    datamunge_algorithms_FreivaldsResult*  out) {
  Problem p;
  DATAMUNGE_TRY(prepare(&p, a, b, c));
  return capture(&p, rounds, seed, max_entries, NULL, observe, userdata, out);
}

datamunge_status datamunge_algorithms_freivalds_probe(
    datamunge_algorithms_FreivaldsMatrix   a,
    datamunge_algorithms_FreivaldsMatrix   b,
    datamunge_algorithms_FreivaldsMatrix   c,
    datamunge_cvec_u8                      challenge,
    size_t                                 max_entries,
    datamunge_algorithms_FreivaldsObserver observe,
    void*                                  userdata,
    datamunge_algorithms_FreivaldsResult*  out) {
  Problem p;
  DATAMUNGE_TRY(prepare(&p, a, b, c));
  if (challenge.size != p.n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Freivalds challenge length");
  for (size_t i = 0; i < challenge.size; ++i)
    if (datamunge_cvec_u8_get(challenge, i) > 1)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Freivalds challenge is not binary");
  return capture(&p, 1, 0, max_entries, &challenge, observe, userdata, out);
}

datamunge_status datamunge_algorithms_freivalds_binary_vectors(size_t columns, size_t* out) {
  if (columns >= sizeof(size_t) * CHAR_BIT)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Freivalds binary vector count overflow");
  *out = (size_t)1 << columns;
  return DATAMUNGE_OK;
}

/** @brief Add actual counts after batch preflight establishes their representability. */
static void accumulate(
    datamunge_algorithms_FreivaldsCounts* dst,
    datamunge_algorithms_FreivaldsCounts  src) {
  dst->kernel_calls += src.kernel_calls;
  dst->rounds_completed += src.rounds_completed;
  dst->random_words += src.random_words;
  dst->provided_bits += src.provided_bits;
  dst->br_terms += src.br_terms;
  dst->abr_terms += src.abr_terms;
  dst->cr_terms += src.cr_terms;
  dst->compared_rows += src.compared_rows;
}

/** @brief Enumerate binary vectors in mask order on one workspace. */
static datamunge_status audit(
    const Problem*                             p,
    uint8_t*                                   bits,
    Workspace                                  work,
    datamunge_algorithms_FreivaldsBinaryAudit* result) {
  const datamunge_cvec_u8 challenge = datamunge_cvec_u8_of(bits, p->n);
  for (size_t mask = 0; mask < result->vectors; ++mask) {
    for (size_t j = 0; j < p->n; ++j)
      bits[j] = (uint8_t)((mask >> j) & 1);
    datamunge_algorithms_FreivaldsResult item = {0};
    DATAMUNGE_TRY(execute(p, 1, 0, &challenge, NULL, NULL, work, &item));
    result->accepted += item.accepted;
    result->rejected += !item.accepted;
    accumulate(&result->work, item.work.counts);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_freivalds_binary_audit(
    datamunge_algorithms_FreivaldsMatrix       a,
    datamunge_algorithms_FreivaldsMatrix       b,
    datamunge_algorithms_FreivaldsMatrix       c,
    size_t                                     max_vectors,
    datamunge_algorithms_FreivaldsBinaryAudit* out) {
  Problem p;
  DATAMUNGE_TRY(prepare(&p, a, b, c));
  datamunge_algorithms_FreivaldsBinaryAudit result = {.compatible = p.compatible};
  if (p.compatible) {
    DATAMUNGE_TRY(datamunge_algorithms_freivalds_binary_vectors(p.n, &result.vectors));
    DATAMUNGE_TRY(bounds(&p, 1, result.vectors));
    DATAMUNGE_TRY(admit(result.vectors, max_vectors));
    Workspace work;
    DATAMUNGE_TRY(allocate_workspace(&p, false, &work));
    uint8_t*         bits   = p.n ? datamunge_alloc(p.n) : NULL;
    datamunge_status status = DATAMUNGE_NO_MEMORY;
    if (!p.n || bits)
      status = audit(&p, bits, work, &result);
    datamunge_free(bits);
    datamunge_free(work.rv);
    if (status != DATAMUNGE_OK)
      return status;
  }
  *out = result;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_FreivaldsSeedSweep_free(datamunge_algorithms_FreivaldsSeedSweep* sweep) {
  if (!sweep)
    return;
  datamunge_free(sweep->rows);
  datamunge_free(sweep->seeds);
  *sweep = (datamunge_algorithms_FreivaldsSeedSweep){0};
}

/** @brief Record each longest request once, then count successful requested prefixes. */
static datamunge_status sweep(
    const Problem*                           p,
    int                                      maximum,
    uint64_t                                 first_seed,
    Workspace                                work,
    datamunge_algorithms_FreivaldsSeedSweep* result) {
  for (size_t i = 0; i < result->seed_count; ++i) {
    const uint64_t                       seed = first_seed + (uint64_t)i;
    datamunge_algorithms_FreivaldsResult item = {0};
    DATAMUNGE_TRY(execute(p, maximum, seed, NULL, NULL, NULL, work, &item));
    result->seeds[i] = (datamunge_algorithms_FreivaldsSeedTrial){
        seed, item.accepted, item.failed_round, item.failed_row, item.work.counts.rounds_completed};
    accumulate(&result->work, item.work.counts);
    for (size_t j = 0; j < result->row_count; ++j) {
      datamunge_algorithms_FreivaldsCurveRow* row = &result->rows[j];
      if (p->compatible &&
          (row->rounds <= 0 || item.accepted || (size_t)row->rounds <= item.failed_round))
        ++row->accepted;
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_freivalds_seed_sweep(
    datamunge_algorithms_FreivaldsMatrix     a,
    datamunge_algorithms_FreivaldsMatrix     b,
    datamunge_algorithms_FreivaldsMatrix     c,
    const int*                               prefixes,
    size_t                                   prefix_count,
    size_t                                   trials,
    uint64_t                                 first_seed,
    datamunge_algorithms_FreivaldsSeedSweep* out) {
  Problem p;
  DATAMUNGE_TRY(prepare(&p, a, b, c));
  datamunge_algorithms_FreivaldsSeedSweep result = {.compatible = p.compatible};
  if (trials && trials - 1 > UINT64_MAX - first_seed)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Freivalds seed range wraps");
  if (prefix_count > (size_t)PTRDIFF_MAX / sizeof *result.rows ||
      trials > (size_t)PTRDIFF_MAX / sizeof *result.seeds)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Freivalds sweep capacity");
  int maximum = 0;
  for (size_t i = 0; i < prefix_count; ++i)
    if (prefixes[i] > maximum)
      maximum = prefixes[i];
  DATAMUNGE_TRY(bounds(&p, positive(maximum), trials));
  if (!prefix_count) {
    *out = result;
    return DATAMUNGE_OK;
  }
  Workspace work = {0};
  if (p.compatible && trials && maximum > 0)
    DATAMUNGE_TRY(allocate_workspace(&p, false, &work));
  result.rows             = datamunge_alloc(prefix_count * sizeof *result.rows);
  result.seeds            = trials ? datamunge_alloc(trials * sizeof *result.seeds) : NULL;
  result.row_count        = prefix_count;
  result.seed_count       = trials;
  datamunge_status status = DATAMUNGE_NO_MEMORY;
  if (result.rows && (!trials || result.seeds)) {
    for (size_t i = 0; i < prefix_count; ++i)
      result.rows[i] = (datamunge_algorithms_FreivaldsCurveRow){prefixes[i], trials, 0};
    status = sweep(&p, maximum, first_seed, work, &result);
  }
  datamunge_free(work.rv);
  if (status != DATAMUNGE_OK) {
    datamunge_algorithms_FreivaldsSeedSweep_free(&result);
    return status;
  }
  *out = result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_freivalds_example_matrices(
    datamunge_algorithms_FreivaldsExampleDraw draw,
    void*                                     userdata,
    double*                                   a,
    double*                                   b,
    double*                                   product) {
  double* operands[] = {a, b};
  for (size_t i = 0; i < 2; ++i)
    for (size_t j = 0; j < 40 * 40; ++j) {
      int value = 0;
      DATAMUNGE_TRY(draw(userdata, &value));
      if (value < -9 || value > 9)
        return datamunge_error(
            DATAMUNGE_INVALID_ARGUMENT, "Freivalds example requires integers from -9 to 9");
      operands[i][j] = value;
    }
  datamunge_algorithms_StrassenRun           result = {0};
  const datamunge_algorithms_StrassenOptions options =
      datamunge_algorithms_StrassenOptions_default();
  DATAMUNGE_TRY(datamunge_algorithms_strassen_run(a, 40, 40, b, 40, 40, &options, &result));
  memcpy(product, result.product, 40 * 40 * sizeof *product);
  datamunge_algorithms_StrassenRun_free(&result);
  return DATAMUNGE_OK;
}
