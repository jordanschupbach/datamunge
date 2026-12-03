/** @file discrete_distribution_search.c
 *  @brief Categorical probability updates and binary dependency-model fitting (see
 *         discrete_distribution_search.h).
 */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/discrete_distribution_search.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

enum { CEM = DATAMUNGE_OPTIM_DISCRETE_DISTRIBUTION_CROSS_ENTROPY,
       UMDA = DATAMUNGE_OPTIM_DISCRETE_DISTRIBUTION_UMDA,
       PBIL = DATAMUNGE_OPTIM_DISCRETE_DISTRIBUTION_PBIL,
       CGA = DATAMUNGE_OPTIM_DISCRETE_DISTRIBUTION_COMPACT_GA,
       MIMIC = DATAMUNGE_OPTIM_DISCRETE_DISTRIBUTION_MIMIC,
       BOA = DATAMUNGE_OPTIM_DISCRETE_DISTRIBUTION_BOA };

enum { MAX_PARENTS = 3, MAX_ROWS = 1 << MAX_PARENTS };

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "discrete distribution search: out of memory");
}

datamunge_optim_DiscreteDistributionOptions datamunge_optim_DiscreteDistributionOptions_default(void) {
  datamunge_optim_DiscreteDistributionOptions o = {1000, 42, CEM, 32, 0.25, 0.3, 0.02, 0.05, 32, 2, 0.02};
  return o;
}

void datamunge_optim_DiscreteDistributionResult_free(datamunge_optim_DiscreteDistributionResult* r) {
  if (!r) return;
  datamunge_free(r->point);
  memset(r, 0, sizeof *r);
}

/* std::lerp for double, per the P0811R3 reference algorithm. */
static double lerp(double a, double b, double t) {
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  const double x = a + t * (b - a);
  return (t > 1) == (b > a) ? (b < x ? x : b) : (b > x ? x : b);
}

/* Categorical draw: one uniform u, the first category whose cumulative weight exceeds u*total
 * (zero-weight categories are never chosen; rounding falls back to the last positive one). */
static datamunge_status categorical(datamunge_random_Source* rng, const double* w, size_t k, size_t* out) {
  double total = 0, u;
  for (size_t i = 0; i < k; ++i) total += w[i];
  DATAMUNGE_TRY(datamunge_random_uniform01(rng, &u));
  const double target = u * total;
  double cumulative = 0;
  size_t last = k - 1;
  for (size_t i = 0; i < k; ++i) {
    if (!(w[i] > 0)) continue;
    cumulative += w[i];
    last = i;
    if (target < cumulative) {
      *out = i;
      return DATAMUNGE_OK;
    }
  }
  *out = last;
  return DATAMUNGE_OK;
}

static datamunge_status validate(datamunge_optim_CategoricalObjective objective, const size_t* sizes, size_t dimension,
                                 const datamunge_optim_DiscreteDistributionOptions* o) {
  bool sizes_valid = true;
  for (size_t j = 0; j < dimension && sizes_valid; ++j) sizes_valid = o->method == CEM ? sizes[j] != 0 : sizes[j] == 2;
  if (!objective || dimension == 0 || o->evaluations == 0 || !(o->exploration >= 0 && o->exploration <= 1) ||
      !sizes_valid)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid discrete distribution search domain or budget");
  const bool blend_valid = o->learning_rate > 0 && o->learning_rate <= 1;
  const bool elite_valid = o->population > 0 && o->elite_fraction > 0 && o->elite_fraction <= 1;
  bool valid = false;
  switch (o->method) {
    case CEM: valid = blend_valid && elite_valid; break;
    case UMDA:
    case MIMIC: valid = elite_valid; break;
    case BOA: valid = elite_valid && o->maximum_parents > 0 && o->maximum_parents <= MAX_PARENTS; break;
    case CGA: valid = o->virtual_population >= 2; break;
    case PBIL:
      valid = o->population > 0 && blend_valid && o->mutation_probability >= 0 && o->mutation_probability <= 1 &&
              o->mutation_strength >= 0 && o->mutation_strength <= 1;
      break;
    default: break;
  }
  if (!valid) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid discrete distribution update controls");
  return DATAMUNGE_OK;
}

/* Bernoulli entropy in nats. */
static double entropy(double fraction) {
  if (fraction == 0 || fraction == 1) return 0;
  return -fraction * log(fraction) - (1 - fraction) * log1p(-fraction);
}

/* Binary network node: probability of one for every parent assignment. */
typedef struct node {
  size_t coordinate;
  size_t parent_count;
  size_t parents[MAX_PARENTS];
  double one[MAX_ROWS];
} node;

/* Working state of one search. Samples are rows of `points`; `order` ranks them by loss. */
typedef struct search {
  size_t dimension;
  const size_t* sizes;
  size_t* points;  /* capacity x dimension */
  double* loss;    /* capacity */
  size_t* order;   /* ranked sample indices */
  size_t* scratch; /* merge-sort buffer */
  double* marginals;
  size_t* moff; /* marginal offsets, dimension + 1 */
  /* MIMIC chain */
  size_t chain_size;
  size_t* chain_coordinate;
  double* chain_one; /* 2 per position */
  double* one;
  bool* used;
  size_t* ones_by_parent; /* 2 per coordinate */
  /* BOA network */
  size_t network_size;
  node* network;
  node* parents; /* per-child parent lists (coordinate unused) */
  double* current;
  bool* forbidden;
  size_t* stack;
  bool* visited;
} search;

static const size_t* sample(const search* s, size_t rank) { return s->points + s->order[rank] * s->dimension; }

/* Stable merge sort of order[0..n) by ascending loss. */
static void rank_samples(search* s, size_t n) {
  for (size_t i = 0; i < n; ++i) s->order[i] = i;
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t a = lo, b = mid, k = lo;
      while (a < mid && b < hi) s->scratch[k++] = s->loss[s->order[b]] < s->loss[s->order[a]] ? s->order[b++] : s->order[a++];
      while (a < mid) s->scratch[k++] = s->order[a++];
      while (b < hi) s->scratch[k++] = s->order[b++];
    }
    memcpy(s->order, s->scratch, n * sizeof *s->order);
    if (width > SIZE_MAX / 2) break;
  }
}

/* MIMIC: root of minimum entropy, then successive coordinates of minimum conditional entropy. */
static void fit_chain(search* s, size_t count) {
  const size_t d = s->dimension;
  for (size_t j = 0; j < d; ++j) s->one[j] = 0;
  for (size_t i = 0; i < count; ++i) {
    const size_t* point = sample(s, i);
    for (size_t j = 0; j < d; ++j) s->one[j] += point[j];
  }
  for (size_t j = 0; j < d; ++j) s->one[j] /= count;
  size_t root = 0;
  for (size_t j = 1; j < d; ++j)
    if (entropy(s->one[j]) < entropy(s->one[root])) root = j;
  for (size_t j = 0; j < d; ++j) s->used[j] = false;
  s->used[root] = true;
  s->chain_size = 1;
  s->chain_coordinate[0] = root;
  s->chain_one[0] = s->chain_one[1] = s->one[root];
  while (s->chain_size < d) {
    const size_t parent = s->chain_coordinate[s->chain_size - 1];
    size_t totals[2] = {0, 0};
    for (size_t j = 0; j < 2 * d; ++j) s->ones_by_parent[j] = 0;
    for (size_t i = 0; i < count; ++i) {
      const size_t* point = sample(s, i);
      const size_t bit = point[parent];
      ++totals[bit];
      for (size_t j = 0; j < d; ++j)
        if (!s->used[j]) s->ones_by_parent[2 * j + bit] += point[j];
    }
    double best_entropy = INFINITY;
    size_t chosen = 0;
    double chosen_one[2] = {0, 0};
    for (size_t j = 0; j < d; ++j) {
      if (s->used[j]) continue;
      double conditional[2] = {0, 0};
      double expected_entropy = 0;
      for (size_t bit = 0; bit < 2; ++bit) {
        conditional[bit] =
            totals[bit] == 0 ? s->one[j] : (double)s->ones_by_parent[2 * j + bit] / (double)totals[bit];
        expected_entropy += (double)totals[bit] * entropy(conditional[bit]);
      }
      if (expected_entropy < best_entropy) {
        chosen = j;
        chosen_one[0] = conditional[0];
        chosen_one[1] = conditional[1];
        best_entropy = expected_entropy;
      }
    }
    s->chain_coordinate[s->chain_size] = chosen;
    s->chain_one[2 * s->chain_size] = chosen_one[0];
    s->chain_one[2 * s->chain_size + 1] = chosen_one[1];
    ++s->chain_size;
    s->used[chosen] = true;
  }
}

/* Parent-state index of a (partial) point. */
static size_t row_index(const size_t* point, const size_t* parents, size_t count) {
  size_t index = 0;
  for (size_t i = 0; i < count; ++i) index = 2 * index + point[parents[i]];
  return index;
}

/* Binary outcome counts per parent state over the elite prefix; returns the row count. */
static size_t conditional_counts(const search* s, size_t elites, size_t child, const size_t* parents, size_t count,
                                 size_t counts[MAX_ROWS][2]) {
  const size_t rows = (size_t)1 << count;
  memset(counts, 0, rows * sizeof counts[0]);
  for (size_t i = 0; i < elites; ++i) {
    const size_t* point = sample(s, i);
    ++counts[row_index(point, parents, count)][point[child]];
  }
  return rows;
}

/* Log likelihood less half the parameter count times log sample size. */
static double bic(size_t counts[MAX_ROWS][2], size_t rows, size_t n) {
  double value = -0.5 * (double)rows * log((double)n);
  for (size_t r = 0; r < rows; ++r) {
    const double total = (double)(counts[r][0] + counts[r][1]);
    for (size_t k = 0; k < 2; ++k) {
      const size_t observations = counts[r][k];
      if (observations != 0) value += (double)observations * log((double)observations / total);
    }
  }
  return value;
}

/* BOA: greedy acyclic edge additions by BIC gain, then tables in topological order. */
static void fit_network(search* s, size_t elites, size_t limit) {
  const size_t d = s->dimension;
  size_t counts[MAX_ROWS][2];
  for (size_t child = 0; child < d; ++child) {
    s->parents[child].parent_count = 0;
    const size_t rows = conditional_counts(s, elites, child, s->parents[child].parents, 0, counts);
    s->current[child] = bic(counts, rows, elites);
  }
  for (;;) {
    double improvement = 1e-12;
    size_t chosen_child = d, chosen_parent = 0;
    double chosen_score = 0;
    for (size_t child = 0; child < d; ++child) {
      const node* own = &s->parents[child];
      if (own->parent_count == limit) continue;
      size_t candidates[MAX_PARENTS + 1];
      memcpy(candidates, own->parents, own->parent_count * sizeof *candidates);
      /* A candidate parent may be neither the child nor a descendant of the child. */
      for (size_t v = 0; v < d; ++v) s->forbidden[v] = false;
      s->forbidden[child] = true;
      for (size_t k = 0; k < own->parent_count; ++k) s->forbidden[own->parents[k]] = true;
      size_t top = 0;
      s->stack[top++] = child;
      while (top) {
        const size_t ancestor = s->stack[--top];
        for (size_t v = 0; v < d; ++v) {
          if (s->forbidden[v]) continue;
          bool has = false;
          for (size_t k = 0; k < s->parents[v].parent_count && !has; ++k) has = s->parents[v].parents[k] == ancestor;
          if (has) {
            s->forbidden[v] = true;
            s->stack[top++] = v;
          }
        }
      }
      const size_t size = own->parent_count + 1;
      for (size_t parent = 0; parent < d; ++parent) {
        if (s->forbidden[parent]) continue;
        candidates[size - 1] = parent;
        const size_t rows = conditional_counts(s, elites, child, candidates, size, counts);
        const double value = bic(counts, rows, elites);
        const double gain = value - s->current[child];
        if (gain > improvement) {
          improvement = gain;
          chosen_score = value;
          chosen_child = child;
          chosen_parent = parent;
        }
      }
    }
    if (chosen_child == d) break;
    node* grown = &s->parents[chosen_child];
    grown->parents[grown->parent_count++] = chosen_parent;
    s->current[chosen_child] = chosen_score;
  }
  for (size_t v = 0; v < d; ++v) s->visited[v] = false;
  s->network_size = 0;
  while (s->network_size < d) {
    for (size_t child = 0; child < d; ++child) {
      if (s->visited[child]) continue;
      const node* own = &s->parents[child];
      bool ready = true;
      for (size_t k = 0; k < own->parent_count && ready; ++k) ready = s->visited[own->parents[k]];
      if (!ready) continue;
      node* out = &s->network[s->network_size++];
      out->coordinate = child;
      out->parent_count = own->parent_count;
      memcpy(out->parents, own->parents, sizeof out->parents);
      const size_t rows = conditional_counts(s, elites, child, own->parents, own->parent_count, counts);
      for (size_t r = 0; r < rows; ++r)
        out->one[r] = ((double)counts[r][1] + 0.5) / ((double)(counts[r][0] + counts[r][1]) + 1.0);
      s->visited[child] = true;
    }
  }
}

/* Blends product marginals toward the selected-prefix frequencies. */
static void fit_marginals(search* s, size_t count, double learning_rate, size_t* tally) {
  for (size_t j = 0; j < s->dimension; ++j) {
    double* prior = s->marginals + s->moff[j];
    const size_t k = s->sizes[j];
    for (size_t c = 0; c < k; ++c) tally[c] = 0;
    for (size_t i = 0; i < count; ++i) ++tally[sample(s, i)[j]];
    for (size_t c = 0; c < k; ++c) prior[c] = lerp(prior[c], (double)tally[c] / (double)count, learning_rate);
  }
}

static void search_free(search* s, size_t* tally) {
  datamunge_free(s->points);
  datamunge_free(s->loss);
  datamunge_free(s->order);
  datamunge_free(s->scratch);
  datamunge_free(s->marginals);
  datamunge_free(s->moff);
  datamunge_free(s->chain_coordinate);
  datamunge_free(s->chain_one);
  datamunge_free(s->one);
  datamunge_free(s->used);
  datamunge_free(s->ones_by_parent);
  datamunge_free(s->network);
  datamunge_free(s->parents);
  datamunge_free(s->current);
  datamunge_free(s->forbidden);
  datamunge_free(s->stack);
  datamunge_free(s->visited);
  datamunge_free(tally);
}

datamunge_status datamunge_optim_discrete_distribution_search(datamunge_optim_CategoricalObjective objective,
                                                              void* user, const size_t* cardinalities,
                                                              size_t dimension,
                                                              const datamunge_optim_DiscreteDistributionOptions* o,
                                                              datamunge_optim_DiscreteDistributionResult* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(validate(objective, cardinalities, dimension, o));
  const int method = o->method;
  const size_t limit = method == CGA ? 2 : o->population;
  const size_t capacity = limit < o->evaluations ? limit : o->evaluations;
  search s;
  memset(&s, 0, sizeof s);
  s.dimension = dimension;
  s.sizes = cardinalities;
  size_t total = 0, widest = 0;
  for (size_t j = 0; j < dimension; ++j) {
    if (cardinalities[j] > SIZE_MAX - total) return no_memory();
    total += cardinalities[j];
    if (widest < cardinalities[j]) widest = cardinalities[j];
  }
  if (dimension > SIZE_MAX / capacity || dimension == SIZE_MAX) return no_memory();
  size_t* tally = datamunge_calloc(widest, sizeof *tally);
  s.points = datamunge_calloc(capacity * dimension, sizeof *s.points);
  s.loss = datamunge_calloc(capacity, sizeof *s.loss);
  s.order = datamunge_calloc(capacity, sizeof *s.order);
  s.scratch = datamunge_calloc(capacity, sizeof *s.scratch);
  s.marginals = datamunge_calloc(total, sizeof *s.marginals);
  s.moff = datamunge_calloc(dimension + 1, sizeof *s.moff);
  out->point = datamunge_calloc(dimension, sizeof *out->point);
  datamunge_status st = DATAMUNGE_OK;
  if (!tally || !s.points || !s.loss || !s.order || !s.scratch || !s.marginals || !s.moff || !out->point) goto oom;
  if (method == MIMIC) {
    s.chain_coordinate = datamunge_calloc(dimension, sizeof *s.chain_coordinate);
    s.chain_one = datamunge_calloc(dimension, 2 * sizeof *s.chain_one);
    s.one = datamunge_calloc(dimension, sizeof *s.one);
    s.used = datamunge_calloc(dimension, sizeof *s.used);
    s.ones_by_parent = datamunge_calloc(dimension, 2 * sizeof *s.ones_by_parent);
    if (!s.chain_coordinate || !s.chain_one || !s.one || !s.used || !s.ones_by_parent) goto oom;
  } else if (method == BOA) {
    s.network = datamunge_calloc(dimension, sizeof *s.network);
    s.parents = datamunge_calloc(dimension, sizeof *s.parents);
    s.current = datamunge_calloc(dimension, sizeof *s.current);
    s.forbidden = datamunge_calloc(dimension, sizeof *s.forbidden);
    s.stack = datamunge_calloc(dimension, sizeof *s.stack);
    s.visited = datamunge_calloc(dimension, sizeof *s.visited);
    if (!s.network || !s.parents || !s.current || !s.forbidden || !s.stack || !s.visited) goto oom;
  }
  for (size_t j = 0; j < dimension; ++j) {
    s.moff[j + 1] = s.moff[j] + cardinalities[j];
    for (size_t c = 0; c < cardinalities[j]; ++c) s.marginals[s.moff[j] + c] = 1.0 / (double)cardinalities[j];
  }
  out->dimension = dimension;
  out->value = INFINITY;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_MersenneTwister64_seed(&engine, o->seed);
  datamunge_random_Source rng = datamunge_random_MersenneTwister64_source(&engine);
  bool have_best = false;
  while (out->evaluations < o->evaluations) {
    const size_t remaining = o->evaluations - out->evaluations;
    const size_t count = limit < remaining ? limit : remaining;
    for (size_t i = 0; i < count; ++i) {
      size_t* point = s.points + i * dimension;
      for (size_t j = 0; j < dimension; ++j) point[j] = 0;
      if (s.chain_size == 0 && s.network_size == 0) {
        for (size_t j = 0; j < dimension; ++j) {
          double u;
          if ((st = datamunge_random_uniform01(&rng, &u)) != DATAMUNGE_OK) goto done;
          if (u < o->exploration) {
            uint64_t v;
            if ((st = datamunge_random_uniform_u64(&rng, 0, cardinalities[j] - 1, &v)) != DATAMUNGE_OK) goto done;
            point[j] = (size_t)v;
          } else if ((st = categorical(&rng, s.marginals + s.moff[j], cardinalities[j], &point[j])) != DATAMUNGE_OK) {
            goto done;
          }
        }
      } else if (s.network_size != 0) {
        for (size_t k = 0; k < s.network_size; ++k) {
          const node* nd = &s.network[k];
          const double probability =
              lerp(nd->one[row_index(point, nd->parents, nd->parent_count)], 0.5, o->exploration);
          double u;
          if ((st = datamunge_random_uniform01(&rng, &u)) != DATAMUNGE_OK) goto done;
          point[nd->coordinate] = u < probability;
        }
      } else {
        size_t parent = 0;
        for (size_t k = 0; k < s.chain_size; ++k) {
          const double probability = lerp(s.chain_one[2 * k + parent], 0.5, o->exploration);
          double u;
          if ((st = datamunge_random_uniform01(&rng, &u)) != DATAMUNGE_OK) goto done;
          parent = u < probability;
          point[s.chain_coordinate[k]] = parent;
        }
      }
      double loss = 0;
      if ((st = objective(user, point, dimension, &loss)) != DATAMUNGE_OK) goto done;
      if (!isfinite(loss)) {
        st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, "Discrete distribution search requires finite loss");
        goto done;
      }
      ++out->evaluations;
      if (loss < out->value) {
        memcpy(out->point, point, dimension * sizeof *point);
        out->value = loss;
        have_best = true;
      }
      s.loss[i] = loss;
    }
    if (out->evaluations == o->evaluations) break;
    rank_samples(&s, count);
    if (method == CGA) {
      if (s.loss[s.order[0]] == s.loss[s.order[1]]) continue;
      const double step = 1.0 / (double)o->virtual_population;
      const size_t *winner = sample(&s, 0), *loser = sample(&s, 1);
      for (size_t j = 0; j < dimension; ++j) {
        double* axis = s.marginals + s.moff[j];
        const double direction = (double)winner[j] - (double)loser[j];
        const double v = axis[1] + step * direction;
        const double probability = v < 0.0 ? 0.0 : (1.0 < v ? 1.0 : v);
        axis[0] = 1 - probability;
        axis[1] = probability;
      }
    } else if (method == PBIL) {
      fit_marginals(&s, 1, o->learning_rate, tally);
      for (size_t j = 0; j < dimension; ++j) {
        double* axis = s.marginals + s.moff[j];
        double u;
        if ((st = datamunge_random_uniform01(&rng, &u)) != DATAMUNGE_OK) goto done;
        if (u < o->mutation_probability) {
          if ((st = datamunge_random_uniform01(&rng, &u)) != DATAMUNGE_OK) goto done;
          const double probability = lerp(axis[1], u < 0.5 ? 1.0 : 0.0, o->mutation_strength);
          axis[0] = 1 - probability;
          axis[1] = probability;
        }
      }
    } else {
      const double ceiled = ceil(o->elite_fraction * (double)count);
      const size_t elites = count < (size_t)ceiled ? count : (size_t)ceiled;
      if (method == MIMIC) {
        fit_chain(&s, elites);
      } else if (method == BOA) {
        fit_network(&s, elites, o->maximum_parents);
      } else {
        fit_marginals(&s, elites, method == UMDA ? 1 : o->learning_rate, tally);
      }
    }
  }
  if (!have_best) {
    datamunge_free(out->point);
    out->point = NULL;
    out->dimension = 0;
  }
done:
  search_free(&s, tally);
  if (st != DATAMUNGE_OK) datamunge_optim_DiscreteDistributionResult_free(out);
  return st;
oom:
  st = no_memory();
  goto done;
}
