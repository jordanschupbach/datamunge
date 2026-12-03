/** @file latent_class_analysis.c
 *  @brief Grouped response patterns and EM for latent class models in long double. */
#include <datamunge/stats/latent_class_analysis.h>

#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include "../base/u64map.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#define MISSING SIZE_MAX

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "latent class analysis: out of memory");
}

/* Distinct response patterns in first-appearance order. */
typedef struct {
  size_t* offsets;     /* items + 1 starts of each item's flattened category segment */
  size_t* values;      /* patterns x items flattened category indices or MISSING */
  size_t* counts;      /* rows per pattern */
  size_t* row_pattern; /* per input row: pattern index or MISSING */
  size_t patterns, items, rows, informative;
} Patterns;

static void patterns_free(Patterns* p) {
  datamunge_free(p->offsets);
  datamunge_free(p->values);
  datamunge_free(p->counts);
  datamunge_free(p->row_pattern);
}

static uint64_t hash_row(const size_t* row, size_t n) {
  uint64_t h = 1469598103934665603ULL;
  for (size_t j = 0; j < n; ++j) {
    h ^= (uint64_t)row[j];
    h *= 1099511628211ULL;
  }
  return h;
}

static datamunge_status group_responses(datamunge_cmat_i32 responses, const size_t* levels, size_t items, Patterns* out) {
  Patterns r;
  memset(&r, 0, sizeof r);
  r.items = items;
  r.rows = responses.rows;
  r.offsets = (size_t*)datamunge_alloc((items + 1) * sizeof(size_t));
  if (!r.offsets) return no_memory();
  r.offsets[0] = 0;
  for (size_t j = 0; j < items; ++j) {
    const size_t count = levels[j];
    if (count < 2 || count - 1 > (size_t)INT32_MAX) {
      patterns_free(&r);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "latent class analysis: invalid number of response levels");
    }
    if (count > MISSING - r.offsets[j]) {
      patterns_free(&r);
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "latent class analysis: too many response levels");
    }
    r.offsets[j + 1] = r.offsets[j] + count;
  }
  const size_t n = responses.rows;
  r.values = (size_t*)datamunge_calloc(n * items + 1, sizeof(size_t));
  r.counts = (size_t*)datamunge_calloc(n + 1, sizeof(size_t));
  r.row_pattern = (size_t*)datamunge_calloc(n + 1, sizeof(size_t));
  size_t* chain = (size_t*)datamunge_calloc(n + 1, sizeof(size_t)); /* next pattern with the same hash */
  size_t* row = (size_t*)datamunge_calloc(items + 1, sizeof(size_t));
  unsigned char* observed = (unsigned char*)datamunge_calloc(items + 1, 1);
  datamunge_u64map index;
  datamunge_u64map_init(&index);
  datamunge_status s = DATAMUNGE_OK;
  if (!r.values || !r.counts || !r.row_pattern || !chain || !row || !observed) {
    s = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i) {
    int informative = 0;
    for (size_t j = 0; j < items; ++j) {
      row[j] = MISSING;
      const int32_t value =
          responses.data[(ptrdiff_t)i * responses.row_stride + (ptrdiff_t)j * responses.col_stride];
      if (value == -1) continue;
      if (value < 0 || (size_t)value >= levels[j]) {
        s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "latent class analysis: response is outside its declared levels");
        goto done;
      }
      observed[j] = 1;
      informative = 1;
      row[j] = r.offsets[j] + (size_t)value;
    }
    if (!informative) {
      r.row_pattern[i] = MISSING;
      continue;
    }
    const uint64_t h = hash_row(row, items);
    size_t head = 0, found = MISSING, last = MISSING;
    if (datamunge_u64map_find(&index, h, &head)) {
      for (size_t p = head; p != MISSING; p = chain[p]) {
        if (memcmp(r.values + p * items, row, items * sizeof(size_t)) == 0) {
          found = p;
          break;
        }
        last = p;
      }
    }
    if (found == MISSING) {
      found = r.patterns++;
      memcpy(r.values + found * items, row, items * sizeof(size_t));
      r.counts[found] = 0;
      chain[found] = MISSING;
      if (last != MISSING) {
        chain[last] = found;
      } else {
        size_t existing = 0;
        int inserted = 0;
        s = datamunge_u64map_emplace(&index, h, found, &existing, &inserted);
        if (s != DATAMUNGE_OK) goto done;
      }
    }
    ++r.counts[found];
    ++r.informative;
    r.row_pattern[i] = found;
  }
  for (size_t j = 0; j < items; ++j)
    if (!observed[j]) {
      s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "latent class analysis: every item requires observed responses");
      goto done;
    }
done:
  datamunge_u64map_free(&index);
  datamunge_free(chain);
  datamunge_free(row);
  datamunge_free(observed);
  if (s != DATAMUNGE_OK) {
    patterns_free(&r);
    return s;
  }
  *out = r;
  return DATAMUNGE_OK;
}

/* EM state: proportions (classes), items (classes x categories), posterior (patterns x classes). */
typedef struct {
  long double* proportions;
  long double* items;
  long double* posterior;
  long double log_likelihood;
  size_t iterations;
  int converged;
} State;

typedef struct {
  const Patterns* data;
  size_t classes, categories;
  long double* priors;    /* classes */
  long double* log_items; /* classes x categories */
} Work;

static void state_reset(const Work* w, State* s) {
  memset(s->proportions, 0, w->classes * sizeof(long double));
  memset(s->items, 0, w->classes * w->categories * sizeof(long double));
  memset(s->posterior, 0, w->data->patterns * w->classes * sizeof(long double));
  s->log_likelihood = 0;
  s->iterations = 0;
  s->converged = 0;
}

static datamunge_status initialize(const Work* w, State* s, datamunge_random_Source* random) {
  const Patterns* d = w->data;
  state_reset(w, s);
  for (size_t k = 0; k < w->classes; ++k) s->proportions[k] = 1.0L / w->classes;
  for (size_t k = 0; k < w->classes; ++k)
    for (size_t j = 1; j <= d->items; ++j) {
      const size_t first = d->offsets[j - 1], last = d->offsets[j];
      long double* row = s->items + k * w->categories;
      long double total = 0;
      for (size_t c = first; c < last; ++c) {
        double e = 0;
        DATAMUNGE_TRY(datamunge_random_exponential(random, 1.0, &e));
        row[c] = (long double)e + LDBL_EPSILON;
        total += row[c];
      }
      for (size_t c = first; c < last; ++c) row[c] /= total;
    }
  return DATAMUNGE_OK;
}

static long double log_probability(long double p) { return p > 0 ? logl(p) : -HUGE_VALL; }

static void expectation(const Work* w, State* s) {
  const Patterns* d = w->data;
  const size_t classes = w->classes, categories = w->categories;
  for (size_t k = 0; k < classes; ++k) w->priors[k] = log_probability(s->proportions[k]);
  for (size_t c = 0; c < classes * categories; ++c) w->log_items[c] = log_probability(s->items[c]);
  s->log_likelihood = 0;
  for (size_t i = 0; i < d->patterns; ++i) {
    const size_t* values = d->values + i * d->items;
    long double* post = s->posterior + i * classes;
    long double peak = -HUGE_VALL;
    for (size_t k = 0; k < classes; ++k) {
      long double score = w->priors[k];
      for (size_t j = 0; j < d->items; ++j)
        if (values[j] != MISSING) score += w->log_items[k * categories + values[j]];
      post[k] = score;
      peak = peak < score ? score : peak;
    }
    if (!isfinite(peak)) {
      s->log_likelihood = peak;
      return;
    }
    long double sum = 0;
    for (size_t k = 0; k < classes; ++k) {
      post[k] = expl(post[k] - peak);
      sum += post[k];
    }
    for (size_t k = 0; k < classes; ++k) post[k] /= sum;
    s->log_likelihood += d->counts[i] * (peak + logl(sum));
  }
}

static void maximize(const Work* w, const State* current, State* next) {
  const Patterns* d = w->data;
  const size_t classes = w->classes, categories = w->categories;
  state_reset(w, next);
  for (size_t i = 0; i < d->patterns; ++i)
    for (size_t k = 0; k < classes; ++k) {
      const long double weight = d->counts[i] * current->posterior[i * classes + k];
      next->proportions[k] += weight;
      const size_t* values = d->values + i * d->items;
      for (size_t j = 0; j < d->items; ++j)
        if (values[j] != MISSING) next->items[k * categories + values[j]] += weight;
    }
  for (size_t k = 0; k < classes; ++k) {
    next->proportions[k] /= d->informative;
    long double* row = next->items + k * categories;
    const long double* old = current->items + k * categories;
    for (size_t j = 1; j <= d->items; ++j) {
      const size_t first = d->offsets[j - 1], last = d->offsets[j];
      long double total = 0;
      for (size_t c = first; c < last; ++c) total += row[c];
      for (size_t c = first; c < last; ++c) row[c] = total > 0 ? row[c] / total : old[c];
    }
  }
}

static void swap_states(State* a, State* b) {
  const State t = *a;
  *a = *b;
  *b = t;
}

/* One EM run; the result is left in *current. */
static datamunge_status fit_start(const Work* w, const datamunge_stats_LatentClassOptions* options,
                                  datamunge_random_Source* random, State* current, State* next) {
  DATAMUNGE_TRY(initialize(w, current, random));
  expectation(w, current);
  for (size_t iteration = 0; iteration < options->max_iterations; ++iteration) {
    maximize(w, current, next);
    expectation(w, next);
    const long double improvement = next->log_likelihood - current->log_likelihood;
    const long double scale = 1 + fabsl(current->log_likelihood);
    if (!isfinite(improvement)) break;
    if (improvement < 0) {
      const long double tol = (long double)options->relative_tolerance;
      const long double cap = 64 * LDBL_EPSILON;
      current->converged = -improvement <= (cap < tol ? cap : tol) * scale;
      break;
    }
    next->iterations = iteration + 1;
    next->converged = improvement <= options->relative_tolerance * scale;
    swap_states(current, next);
    if (current->converged) break;
  }
  return DATAMUNGE_OK;
}

void datamunge_stats_LatentClassFit_clear(datamunge_stats_LatentClassFit* fit) {
  if (!fit) return;
  datamunge_free(fit->class_probabilities);
  datamunge_free(fit->item_probabilities);
  datamunge_free(fit->posterior);
  memset(fit, 0, sizeof *fit);
}

static datamunge_status format_fit(const Work* w, const State* state, datamunge_stats_LatentClassFit* out) {
  const Patterns* d = w->data;
  const size_t classes = w->classes, categories = w->categories;
  datamunge_stats_LatentClassFit r;
  memset(&r, 0, sizeof r);
  size_t* order = (size_t*)datamunge_alloc(classes * sizeof(size_t));
  r.class_probabilities = (double*)datamunge_calloc(classes, sizeof(double));
  r.item_probabilities = (double*)datamunge_calloc(classes * categories, sizeof(double));
  r.posterior = (double*)datamunge_calloc(d->rows * classes + 1, sizeof(double));
  if (!order || !r.class_probabilities || !r.item_probabilities || !r.posterior) {
    datamunge_free(order);
    datamunge_stats_LatentClassFit_clear(&r);
    return no_memory();
  }
  /* Stable sort of the classes by decreasing proportion (insertion sort). */
  for (size_t k = 0; k < classes; ++k) {
    size_t m = k;
    while (m > 0 && state->proportions[k] > state->proportions[order[m - 1]]) {
      order[m] = order[m - 1];
      --m;
    }
    order[m] = k;
  }
  r.classes = classes;
  r.categories = categories;
  r.rows = d->rows;
  r.log_likelihood = (double)state->log_likelihood;
  r.iterations = state->iterations;
  r.converged = state->converged;
  for (size_t k = 0; k < classes; ++k) r.class_probabilities[k] = (double)state->proportions[order[k]];
  for (size_t j = 1; j <= d->items; ++j) {
    const size_t first = d->offsets[j - 1], count = d->offsets[j] - first;
    double* block = r.item_probabilities + classes * first;
    for (size_t k = 0; k < classes; ++k)
      for (size_t c = 0; c < count; ++c) block[k * count + c] = (double)state->items[order[k] * categories + first + c];
  }
  for (size_t i = 0; i < d->rows; ++i)
    for (size_t k = 0; k < classes; ++k) {
      const size_t pattern = d->row_pattern[i];
      r.posterior[i * classes + k] =
          pattern == MISSING ? r.class_probabilities[k] : (double)state->posterior[pattern * classes + order[k]];
    }
  datamunge_free(order);
  *out = r;
  return DATAMUNGE_OK;
}

/* "dense workspace exceeds storage capacity" unless rows * cols elements of `size` bytes fit a
 * std::vector (PTRDIFF_MAX / size elements). */
static datamunge_status check_storage(size_t rows, size_t cols, size_t size) {
  if (cols != 0 && rows > ((size_t)PTRDIFF_MAX / size) / cols)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "latent class analysis: dense workspace exceeds storage capacity");
  return DATAMUNGE_OK;
}

static datamunge_status state_alloc(const Work* w, State* s) {
  memset(s, 0, sizeof *s);
  s->proportions = (long double*)datamunge_calloc(w->classes, sizeof(long double));
  s->items = (long double*)datamunge_calloc(w->classes * w->categories, sizeof(long double));
  s->posterior = (long double*)datamunge_calloc(w->data->patterns * w->classes + 1, sizeof(long double));
  return s->proportions && s->items && s->posterior ? DATAMUNGE_OK : no_memory();
}

static void state_free(State* s) {
  datamunge_free(s->proportions);
  datamunge_free(s->items);
  datamunge_free(s->posterior);
}

datamunge_status datamunge_stats_fit_latent_class_analysis(datamunge_cmat_i32 responses, const size_t* levels,
                                                           size_t item_count,
                                                           const datamunge_stats_LatentClassOptions* options,
                                                           datamunge_stats_LatentClassFit* out) {
  if (responses.rows == 0 || responses.cols == 0 || responses.cols != item_count || options->classes == 0 ||
      options->starts == 0 || options->max_iterations == 0 ||
      !(options->relative_tolerance > 0 && options->relative_tolerance < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "latent class analysis: invalid dimensions or EM controls");
  Patterns data;
  DATAMUNGE_TRY(group_responses(responses, levels, item_count, &data));
  datamunge_status s = DATAMUNGE_OK;
  State best, current, next;
  memset(&best, 0, sizeof best);
  memset(&current, 0, sizeof current);
  memset(&next, 0, sizeof next);
  Work w = {&data, options->classes, data.offsets[item_count], NULL, NULL};
  if (options->classes > data.informative) {
    s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "latent class analysis: classes exceed informative rows");
    goto done;
  }
  if ((s = check_storage(responses.rows, options->classes, sizeof(double))) != DATAMUNGE_OK) goto done;
  if ((s = check_storage(data.patterns, options->classes, sizeof(long double))) != DATAMUNGE_OK) goto done;
  if ((s = check_storage(options->classes, w.categories, sizeof(long double))) != DATAMUNGE_OK) goto done;
  w.priors = (long double*)datamunge_calloc(w.classes, sizeof(long double));
  w.log_items = (long double*)datamunge_calloc(w.classes * w.categories, sizeof(long double));
  if (!w.priors || !w.log_items) {
    s = no_memory();
    goto done;
  }
  if ((s = state_alloc(&w, &best)) != DATAMUNGE_OK || (s = state_alloc(&w, &current)) != DATAMUNGE_OK ||
      (s = state_alloc(&w, &next)) != DATAMUNGE_OK)
    goto done;
  {
    datamunge_random_MersenneTwister64 engine;
    datamunge_random_MersenneTwister64_seed(&engine, options->seed);
    datamunge_random_Source random = datamunge_random_MersenneTwister64_source(&engine);
    best.log_likelihood = -HUGE_VALL;
    for (size_t start = 0; start < options->starts; ++start) {
      if ((s = fit_start(&w, options, &random, &current, &next)) != DATAMUNGE_OK) goto done;
      if (current.log_likelihood > best.log_likelihood ||
          (current.log_likelihood == best.log_likelihood && current.converged))
        swap_states(&best, &current);
      if (options->classes == 1) break;
    }
  }
  if (!isfinite(best.log_likelihood)) {
    s = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "latent class analysis: no finite observed likelihood");
    goto done;
  }
  s = format_fit(&w, &best, out);
done:
  state_free(&best);
  state_free(&current);
  state_free(&next);
  datamunge_free(w.priors);
  datamunge_free(w.log_items);
  patterns_free(&data);
  return s;
}
