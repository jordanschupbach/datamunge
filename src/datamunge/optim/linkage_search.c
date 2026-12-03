/** @file linkage_search.c
 *  @brief Mutual-information linkage trees and binary subset mixing (C port of the former
 *         linkage_search.cpp).
 *
 *  std::bernoulli_distribution, std::uniform_int_distribution and std::shuffle are replaced by
 *  datamunge_random_bernoulli, datamunge_random_uniform_u64 and a Fisher-Yates pass on the
 *  same MT19937-64 stream. */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/linkage_search.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <string.h>

datamunge_optim_LinkageSearchOptions datamunge_optim_LinkageSearchOptions_default(void) {
  datamunge_optim_LinkageSearchOptions o;
  o.evaluations = 1000;
  o.seed = 42;
  o.population = 24;
  o.method = DATAMUNGE_OPTIM_LINKAGE_GENE_POOL;
  return o;
}

/* std::lerp for double, per the P0811R3 reference algorithm (exact at the ends, monotonic,
 * bounded). */
static double lerp(double a, double b, double t) {
  double x;
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  x = a + t * (b - a);
  if ((t > 1) == (b > a)) return b < x ? x : b; /* max(b, x) */
  return x < b ? x : b;                         /* min(b, x) */
}

/** @brief Search state shared by the helpers. */
typedef struct Search {
  datamunge_optim_CategoricalObjective objective; /**< Loss callback. */
  void* user;                                     /**< Its data. */
  size_t dim;                                     /**< Bits per point. */
  datamunge_random_Source source;                 /**< MT19937-64 draws. */
  datamunge_optim_DiscreteDistributionResult* result; /**< Incumbent and call count. */
  size_t* scratch;                                /**< One trial point. */
} Search;

/** @brief Scores @p point (finite losses only) and keeps the earliest best. */
static datamunge_status evaluate(Search* s, const size_t* point, double* loss) {
  double v = 0.0;
  DATAMUNGE_TRY(s->objective(s->user, point, s->dim, &v));
  if (!isfinite(v)) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "Linkage search objective must be finite");
  ++s->result->evaluations;
  if (v < s->result->value) {
    s->result->value = v;
    memcpy(s->result->point, point, s->dim * sizeof(size_t));
  }
  *loss = v;
  return DATAMUNGE_OK;
}

/** @brief Independent fair bits. */
static datamunge_status random_point(Search* s, size_t* point) {
  size_t j;
  for (j = 0; j < s->dim; ++j) {
    int bit = 0;
    DATAMUNGE_TRY(datamunge_random_bernoulli(&s->source, 0.5, &bit));
    point[j] = (size_t)bit;
  }
  return DATAMUNGE_OK;
}

/** @brief Empirical mutual information (nats) between bits @p a and @p b of the population. */
static double mutual_information(const size_t* points, size_t size, size_t dim, size_t a, size_t b) {
  double counts[2][2] = {{0, 0}, {0, 0}}, first[2] = {0, 0}, second[2] = {0, 0};
  double n, info = 0;
  size_t m, x, y;
  for (m = 0; m < size; ++m) {
    x = points[m * dim + a];
    y = points[m * dim + b];
    ++counts[x][y];
    ++first[x];
    ++second[y];
  }
  n = (double)size;
  for (x = 0; x < 2; ++x)
    for (y = 0; y < 2; ++y)
      if (counts[x][y] != 0) info += counts[x][y] / n * log(counts[x][y] * n / (first[x] * second[y]));
  return info;
}

/** @brief Linkage tree storage: entries (offset, length) into a flat index list. */
typedef struct Tree {
  size_t* flat;    /**< Concatenated subsets (dim * dim + 1 capacity). */
  size_t* offset;  /**< Entry start (2 * dim capacity). */
  size_t* length;  /**< Entry size. */
  size_t* order;   /**< Shuffled entry order. */
  size_t count;    /**< Number of entries. */
  double* links;   /**< dim x dim linkage matrix. */
  size_t* head;    /**< Cluster list heads. */
  size_t* tail;    /**< Cluster list tails. */
  size_t* next;    /**< Cluster list links. */
  size_t* csize;   /**< Cluster sizes (0: merged away). */
} Tree;

/** @brief Learns the singleton and internal subsets (no full root when dim > 1) with average
 *         mutual-information linkage. */
static void build_tree(Tree* t, const size_t* points, size_t size, size_t dim) {
  size_t i, j, remaining, used = 0;
  double* links = t->links;
  t->count = 0;
  for (i = 0; i < dim; ++i) {
    t->head[i] = t->tail[i] = i;
    t->next[i] = (size_t)-1;
    t->csize[i] = 1;
    for (j = 0; j < i; ++j) links[i * dim + j] = links[j * dim + i] = mutual_information(points, size, dim, i, j);
    t->flat[used] = i;
    t->offset[t->count] = used++;
    t->length[t->count++] = 1;
  }
  for (remaining = dim; remaining > 2; --remaining) {
    size_t a = dim, b = dim, k;
    double best = -INFINITY, fraction;
    for (i = 0; i < dim; ++i) {
      if (!t->csize[i]) continue;
      for (j = i + 1; j < dim; ++j)
        if (t->csize[j] && links[i * dim + j] > best) {
          a = i;
          b = j;
          best = links[i * dim + j];
        }
    }
    if (a == dim) break; /* unreachable for finite links */
    fraction = (double)t->csize[b] / (double)(t->csize[b] + t->csize[a]);
    for (i = 0; i < dim; ++i) {
      if (i == a || i == b || !t->csize[i]) continue;
      links[a * dim + i] = links[i * dim + a] = lerp(links[a * dim + i], links[b * dim + i], fraction);
    }
    t->next[t->tail[a]] = t->head[b];
    t->tail[a] = t->tail[b];
    t->csize[a] += t->csize[b];
    t->csize[b] = 0;
    t->offset[t->count] = used;
    t->length[t->count++] = t->csize[a];
    for (k = t->head[a]; k != (size_t)-1; k = t->next[k]) t->flat[used++] = k;
  }
  for (i = 0; i < t->count; ++i) t->order[i] = i;
}

/** @brief Transfers subset @p e of @p donor into the child and keeps it when not worse (or
 *         strictly better with @p strict); identical transfers are not scored. */
static datamunge_status mix(Search* s, const Tree* t, size_t e, const size_t* donor, size_t* child_point,
                            double* child_value, int strict, int* accepted) {
  const size_t* subset = t->flat + t->offset[e];
  size_t k;
  double v = 0.0;
  *accepted = 0;
  memcpy(s->scratch, child_point, s->dim * sizeof(size_t));
  for (k = 0; k < t->length[e]; ++k) s->scratch[subset[k]] = donor[subset[k]];
  if (memcmp(s->scratch, child_point, s->dim * sizeof(size_t)) == 0) return DATAMUNGE_OK;
  DATAMUNGE_TRY(evaluate(s, s->scratch, &v));
  if (v < *child_value || (!strict && v == *child_value)) {
    memcpy(child_point, s->scratch, s->dim * sizeof(size_t));
    *child_value = v;
    *accepted = 1;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_linkage_search(datamunge_optim_CategoricalObjective objective, void* user,
                                                size_t dimension, const datamunge_optim_LinkageSearchOptions* options,
                                                datamunge_optim_DiscreteDistributionResult* out) {
  const datamunge_optim_LinkageSearchOptions o = *options;
  datamunge_random_MersenneTwister64 engine;
  datamunge_optim_DiscreteDistributionResult result = {NULL, 0, INFINITY, 0};
  Search s;
  Tree t;
  size_t size, dim = dimension, i, stall_limit;
  size_t *pop = NULL, *nxt = NULL, *stale_base = NULL, *pop_stale, *nxt_stale, *elite, *tmp;
  double *val_base = NULL, *pop_val, *nxt_val, *tmpd;
  int gene_pool;
  datamunge_status st = DATAMUNGE_OK;
  memset(&t, 0, sizeof t);
  if (!objective || dimension == 0 || o.evaluations == 0 || o.population < 2 ||
      (o.method != DATAMUNGE_OPTIM_LINKAGE_PARENT_PAIR && o.method != DATAMUNGE_OPTIM_LINKAGE_GENE_POOL))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid linkage search objective or controls");
  if (dimension > (size_t)-1 / dimension / sizeof(double))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Linkage matrix exceeds size limits");
  size = o.evaluations < o.population ? o.evaluations : o.population;
  if (size > (size_t)-1 / sizeof(size_t) / dim)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "Linkage search: out of memory");

  result.point = (size_t*)datamunge_alloc(dim * sizeof(size_t));
  result.dimension = dim;
  s.scratch = (size_t*)datamunge_alloc(2 * dim * sizeof(size_t));
  pop = (size_t*)datamunge_alloc(size * dim * sizeof(size_t));
  nxt = (size_t*)datamunge_alloc(size * dim * sizeof(size_t));
  stale_base = (size_t*)datamunge_alloc(2 * size * sizeof(size_t));
  val_base = (double*)datamunge_alloc(2 * size * sizeof(double));
  t.flat = (size_t*)datamunge_alloc((dim * dim + 1) * sizeof(size_t));
  t.offset = (size_t*)datamunge_alloc(8 * dim * sizeof(size_t));
  t.links = (double*)datamunge_alloc(dim * dim * sizeof(double));
  t.head = (size_t*)datamunge_alloc(4 * dim * sizeof(size_t));
  if (!result.point || !s.scratch || !pop || !nxt || !stale_base || !val_base || !t.flat || !t.offset || !t.links ||
      !t.head) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "Linkage search: out of memory");
    goto done;
  }
  elite = s.scratch + dim;
  pop_stale = stale_base;
  nxt_stale = stale_base + size;
  pop_val = val_base;
  nxt_val = val_base + size;
  t.length = t.offset + 2 * dim;
  t.order = t.length + 2 * dim;
  t.tail = t.head + dim;
  t.next = t.tail + dim;
  t.csize = t.next + dim;

  s.objective = objective;
  s.user = user;
  s.dim = dim;
  s.result = &result;
  datamunge_random_MersenneTwister64_seed(&engine, o.seed);
  s.source = datamunge_random_MersenneTwister64_source(&engine);

  for (i = 0; i < size; ++i) {
    if ((st = random_point(&s, pop + i * dim)) != DATAMUNGE_OK) goto done;
    if ((st = evaluate(&s, pop + i * dim, &pop_val[i])) != DATAMUNGE_OK) goto done;
    pop_stale[i] = 0;
  }
  gene_pool = o.method == DATAMUNGE_OPTIM_LINKAGE_GENE_POOL;
  stall_limit = 1 + (size_t)log10((double)size);
  while (result.evaluations < o.evaluations) {
    const size_t before = result.evaluations;
    build_tree(&t, pop, size, dim);
    memcpy(nxt, pop, size * dim * sizeof(size_t));
    memcpy(nxt_val, pop_val, size * sizeof(double));
    memcpy(nxt_stale, pop_stale, size * sizeof(size_t));
    for (i = 0; i < size && result.evaluations < o.evaluations; ++i) {
      size_t* child = nxt + i * dim;
      size_t fixed = i, k;
      int changed = 0, accepted = 0;
      uint64_t draw = 0;
      if (!gene_pool) { /* one donor other than the receiver */
        if ((st = datamunge_random_uniform_u64(&s.source, 0, (uint64_t)(size - 2), &draw)) != DATAMUNGE_OK) goto done;
        fixed = (size_t)draw + ((size_t)draw >= i);
      }
      for (k = t.count; k > 1; --k) { /* Fisher-Yates (replaces std::shuffle) */
        size_t swap;
        if ((st = datamunge_random_uniform_u64(&s.source, 0, (uint64_t)(k - 1), &draw)) != DATAMUNGE_OK) goto done;
        swap = t.order[k - 1];
        t.order[k - 1] = t.order[(size_t)draw];
        t.order[(size_t)draw] = swap;
      }
      for (k = 0; k < t.count; ++k) {
        size_t donor = fixed;
        if (result.evaluations == o.evaluations) break;
        if (gene_pool) {
          if ((st = datamunge_random_uniform_u64(&s.source, 0, (uint64_t)(size - 2), &draw)) != DATAMUNGE_OK) goto done;
          donor = (size_t)draw + ((size_t)draw >= i);
        }
        if ((st = mix(&s, &t, t.order[k], pop + donor * dim, child, &nxt_val[i], 0, &accepted)) != DATAMUNGE_OK)
          goto done;
        changed |= accepted;
      }
      nxt_stale[i] = nxt_val[i] < pop_val[i] ? 0 : pop_stale[i] + 1;
      if (gene_pool && (!changed || nxt_stale[i] > stall_limit) && result.evaluations < o.evaluations) {
        const double elite_loss = result.value;
        int improved = 0;
        memcpy(elite, result.point, dim * sizeof(size_t));
        for (k = 0; k < t.count; ++k) {
          if (result.evaluations == o.evaluations) break;
          if ((st = mix(&s, &t, t.order[k], elite, child, &nxt_val[i], 1, &accepted)) != DATAMUNGE_OK) goto done;
          if (accepted) {
            improved = 1;
            break;
          }
        }
        if (!improved && elite_loss < nxt_val[i]) {
          memcpy(child, elite, dim * sizeof(size_t));
          nxt_val[i] = elite_loss;
        }
      }
    }
    if (result.evaluations == before) { /* diversify: replace the (first) worst member */
      size_t worst = 0;
      for (i = 1; i < size; ++i)
        if (nxt_val[worst] < nxt_val[i]) worst = i;
      if ((st = random_point(&s, s.scratch)) != DATAMUNGE_OK) goto done;
      if ((st = evaluate(&s, s.scratch, &nxt_val[worst])) != DATAMUNGE_OK) goto done;
      memcpy(nxt + worst * dim, s.scratch, dim * sizeof(size_t));
      nxt_stale[worst] = 0;
    }
    tmp = pop;
    pop = nxt;
    nxt = tmp;
    tmpd = pop_val;
    pop_val = nxt_val;
    nxt_val = tmpd;
    tmp = pop_stale;
    pop_stale = nxt_stale;
    nxt_stale = tmp;
  }
  *out = result;
  result.point = NULL;
done:
  datamunge_free(result.point);
  datamunge_free(s.scratch);
  datamunge_free(pop);
  datamunge_free(nxt);
  datamunge_free(stale_base);
  datamunge_free(val_base);
  datamunge_free(t.flat);
  datamunge_free(t.offset);
  datamunge_free(t.links);
  datamunge_free(t.head);
  return st;
}
