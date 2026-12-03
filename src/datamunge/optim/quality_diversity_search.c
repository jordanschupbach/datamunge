/** @file quality_diversity_search.c
 *  @brief MAP-Elites and novelty search over type-erased states (see quality_diversity_search.h). */
#include <datamunge/optim/quality_diversity_search.h>

#include <datamunge/base/alloc.h>
#include <datamunge/optim/nsga2.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* ---- Type-erased objects (storage from object_type.h) ---------------------------------------- */

/** @brief The out-of-memory error. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "quality-diversity search: out of memory");
}

/** @brief A new object constructed by @p generate in *out. */
static datamunge_status obj_generate(const datamunge_optim_QDType* t,
                                     datamunge_status (*generate)(void*, datamunge_random_Source*, void*), void* user,
                                     datamunge_random_Source* rng, void** out) {
  void* p = datamunge_optim_object_alloc(t);
  datamunge_status st;
  *out = NULL;
  if (!p) return no_memory();
  st = generate(user, rng, p);
  if (st != DATAMUNGE_OK) {
    datamunge_optim_object_release(p);
    return st;
  }
  *out = p;
  return DATAMUNGE_OK;
}

datamunge_optim_MapElitesOptions datamunge_optim_MapElitesOptions_default(void) {
  datamunge_optim_MapElitesOptions o;
  o.evaluations = 1000;
  o.seed = 42;
  o.cells = 64;
  o.initial_samples = 16;
  return o;
}

datamunge_optim_NoveltyOptions datamunge_optim_NoveltyOptions_default(void) {
  datamunge_optim_NoveltyOptions o;
  o.evaluations = 1000;
  o.seed = 42;
  o.population = 24;
  o.neighbors = 8;
  o.archive_capacity = 256;
  o.archive_probability = 0.1;
  o.local_competition = 0;
  return o;
}

void datamunge_optim_MapElitesResult_free(datamunge_optim_MapElitesResult* result) {
  if (!result) return;
  if (result->states)
    for (size_t i = 0; i < result->cells; ++i) datamunge_optim_object_delete(&result->type, result->states[i]);
  datamunge_free((void*)result->states);
  datamunge_free(result->losses);
  datamunge_free(result->evaluation);
  memset(result, 0, sizeof *result);
}

void datamunge_optim_NoveltyResult_free(datamunge_optim_NoveltyResult* result) {
  if (!result) return;
  datamunge_optim_object_delete(&result->type, result->best);
  memset(result, 0, sizeof *result);
}

/* ---- MAP-Elites ---------------------------------------------------------------------------- */

datamunge_status datamunge_optim_map_elites_search(const datamunge_optim_QDType* type,
                                                   const datamunge_optim_MapElitesCallbacks* cb,
                                                   const datamunge_optim_MapElitesOptions* options,
                                                   datamunge_random_Source* rng, datamunge_optim_MapElitesResult* out) {
  datamunge_optim_MapElitesResult result;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source own;
  size_t* occupied = NULL;
  size_t occupied_count = 0;
  double best = INFINITY;
  datamunge_status st = DATAMUNGE_OK;
  memset(out, 0, sizeof *out);
  if (options->evaluations == 0 || options->cells == 0 || options->initial_samples == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid MAP-Elites options");
  memset(&result, 0, sizeof result);
  result.type = *type;
  result.cells = options->cells;
  result.states = (void**)datamunge_calloc(options->cells, sizeof(void*));
  result.losses = (double*)datamunge_calloc(options->cells, sizeof(double));
  result.evaluation = (size_t*)datamunge_calloc(options->cells, sizeof(size_t));
  occupied = (size_t*)datamunge_alloc(options->cells * sizeof(size_t));
  if (!result.states || !result.losses || !result.evaluation || !occupied) {
    st = no_memory();
    goto done;
  }
  if (!rng) {
    datamunge_random_MersenneTwister64_seed(&engine, options->seed);
    own = datamunge_random_MersenneTwister64_source(&engine);
    rng = &own;
  }
  while (result.evaluations < options->evaluations) {
    const int initial = result.evaluations < options->initial_samples;
    void* candidate = NULL;
    size_t index = 0;
    double loss = 0;
    if (initial) {
      st = obj_generate(type, cb->generate, cb->user, rng, &candidate);
      if (st != DATAMUNGE_OK) goto done;
    } else {
      uint64_t k = 0;
      st = datamunge_random_uniform_u64(rng, 0, occupied_count - 1, &k);
      if (st != DATAMUNGE_OK) goto done;
      st = datamunge_optim_object_clone(type, result.states[occupied[k]], &candidate);
      if (st != DATAMUNGE_OK) goto done;
      st = cb->mutate(cb->user, candidate, rng);
    }
    if (st == DATAMUNGE_OK) st = cb->cell(cb->user, candidate, &index);
    if (st == DATAMUNGE_OK && index >= options->cells)
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MAP-Elites behavior cell is out of range");
    if (st == DATAMUNGE_OK) st = cb->score(cb->user, candidate, &loss);
    if (st == DATAMUNGE_OK && !isfinite(loss))
      st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, "MAP-Elites loss must be finite");
    if (st != DATAMUNGE_OK) {
      datamunge_optim_object_delete(type, candidate);
      goto done;
    }
    if (!result.states[index]) occupied[occupied_count++] = index;
    if (!result.states[index] || loss < result.losses[index]) {
      datamunge_optim_object_delete(type, result.states[index]);
      result.states[index] = candidate;
      result.losses[index] = loss;
      result.evaluation[index] = result.evaluations;
    } else {
      datamunge_optim_object_delete(type, candidate);
    }
    if (loss < best) {
      best = loss;
      result.best_cell = index;
    }
    ++result.evaluations;
  }
done:
  datamunge_free(occupied);
  if (st != DATAMUNGE_OK) {
    datamunge_optim_MapElitesResult_free(&result);
    return st;
  }
  *out = result;
  return DATAMUNGE_OK;
}

/* ---- Novelty search ------------------------------------------------------------------------ */

/** @brief A scored behavioral record. */
typedef struct Record {
  void* behavior; /**< Descriptor object. */
  double loss;    /**< Scored quality. */
  size_t id;      /**< Unique evaluation index. */
} Record;

/** @brief One population member. */
typedef struct Candidate {
  void* state;        /**< State object. */
  Record record;      /**< Its record. */
  double novelty;     /**< Mean distance to nearest references. */
  double competition; /**< Fraction of nearest neighbors beaten on quality. */
  size_t rank;        /**< Pareto rank (local competition). */
  double crowding;    /**< Crowding tie-break (local competition). */
} Candidate;

/** @brief A neighbor distance and its loss. */
typedef struct Neighbor {
  double distance; /**< Behavioral distance. */
  double loss;     /**< Neighbor quality. */
} Neighbor;

/** @brief Search state shared by the helpers. */
typedef struct Novelty {
  const datamunge_optim_QDType* state_type;    /**< State type. */
  const datamunge_optim_QDType* behavior_type; /**< Descriptor type. */
  const datamunge_optim_NoveltyCallbacks* cb;  /**< Callbacks. */
  const datamunge_optim_NoveltyOptions* o;     /**< Controls. */
  datamunge_random_Source* rng;                /**< Random source. */
  Record* archive;      /**< Archive records, oldest first. */
  size_t archive_count; /**< Their number. */
  size_t archive_cap;   /**< Allocated records. */
  void* best;           /**< Copy of the best state. */
  double best_loss;     /**< Its loss. */
  size_t evaluations;   /**< Score calls. */
  Candidate* population; /**< Members. */
  size_t count;          /**< Members in use. */
  Candidate* scratch;    /**< Merge-sort buffer for members. */
  Neighbor* nearest;     /**< Neighbor buffer. */
  Neighbor* nearest_tmp; /**< Its merge-sort buffer. */
  double* objectives;    /**< Local-competition objectives (2 per member). */
  const double** rows;   /**< Their row pointers. */
  size_t* sizes;         /**< Their lengths (2). */
} Novelty;

/** @brief Whether @p a is preferred to @p b. */
static int preferred(const Novelty* s, const Candidate* a, const Candidate* b) {
  if (!s->o->local_competition) return a->novelty > b->novelty;
  return a->rank != b->rank ? a->rank < b->rank : a->crowding > b->crowding;
}

/** @brief Stable merge sort of neighbors by distance. */
static void sort_neighbors(Neighbor* a, Neighbor* tmp, size_t n) {
  if (n < 2) return;
  {
    const size_t mid = n / 2;
    size_t i = 0, j = mid, k = 0;
    sort_neighbors(a, tmp, mid);
    sort_neighbors(a + mid, tmp, n - mid);
    while (i < mid && j < n) tmp[k++] = a[j].distance < a[i].distance ? a[j++] : a[i++];
    while (i < mid) tmp[k++] = a[i++];
    while (j < n) tmp[k++] = a[j++];
    memcpy(a, tmp, n * sizeof *a);
  }
}

/** @brief Stable merge sort of members, preferred first. */
static void sort_candidates(const Novelty* s, Candidate* a, Candidate* tmp, size_t n) {
  if (n < 2) return;
  {
    const size_t mid = n / 2;
    size_t i = 0, j = mid, k = 0;
    sort_candidates(s, a, tmp, mid);
    sort_candidates(s, a + mid, tmp, n - mid);
    while (i < mid && j < n) tmp[k++] = preferred(s, &a[j], &a[i]) ? a[j++] : a[i++];
    while (i < mid) tmp[k++] = a[i++];
    while (j < n) tmp[k++] = a[j++];
    memcpy(a, tmp, n * sizeof *a);
  }
}

/** @brief Appends the distance from @p point to @p other (skipping the point itself). */
static datamunge_status add_neighbor(Novelty* s, const Candidate* point, const Record* other, size_t* m) {
  double delta = 0;
  if (point->record.id == other->id) return DATAMUNGE_OK;
  DATAMUNGE_TRY(s->cb->distance(s->cb->user, point->record.behavior, other->behavior, &delta));
  if (!(delta >= 0 && isfinite(delta))) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "Invalid behavioral distance");
  s->nearest[*m].distance = delta;
  s->nearest[*m].loss = other->loss;
  ++*m;
  return DATAMUNGE_OK;
}

/** @brief Novelty, local competition and (optionally) Pareto ranks of the population. */
static datamunge_status novelty_metrics(Novelty* s) {
  for (size_t p = 0; p < s->count; ++p) {
    Candidate* point = &s->population[p];
    size_t m = 0, n, wins = 0;
    long double total = 0;
    for (size_t q = 0; q < s->count; ++q) DATAMUNGE_TRY(add_neighbor(s, point, &s->population[q].record, &m));
    for (size_t r = 0; r < s->archive_count; ++r) {
      int active = 0;
      for (size_t q = 0; q < s->count && !active; ++q) active = s->population[q].record.id == s->archive[r].id;
      if (!active) DATAMUNGE_TRY(add_neighbor(s, point, &s->archive[r], &m));
    }
    n = m < s->o->neighbors ? m : s->o->neighbors; /* std::min(neighbors, size) */
    sort_neighbors(s->nearest, s->nearest_tmp, m);
    for (size_t i = 0; i < n; ++i) {
      total += (long double)s->nearest[i].distance / n;
      wins += point->record.loss < s->nearest[i].loss;
    }
    point->novelty = (double)total;
    point->competition = n == 0 ? 0 : (double)wins / n;
  }
  if (s->o->local_competition) {
    double maximum = 1;
    datamunge_optim_NSGA2Ranking ranking;
    for (size_t p = 0; p < s->count; ++p)
      maximum = maximum < s->population[p].novelty ? s->population[p].novelty : maximum;
    for (size_t p = 0; p < s->count; ++p) {
      s->objectives[2 * p] = -s->population[p].novelty / maximum;
      s->objectives[2 * p + 1] = -s->population[p].competition;
      s->rows[p] = &s->objectives[2 * p];
      s->sizes[p] = 2;
    }
    DATAMUNGE_TRY(datamunge_optim_nsga2_rank(s->rows, s->sizes, NULL, NULL, s->count, &ranking));
    for (size_t p = 0; p < s->count; ++p) {
      s->population[p].rank = ranking.ranks[p];
      s->population[p].crowding = ranking.crowding[p];
    }
    datamunge_optim_NSGA2Ranking_free(&ranking);
  }
  return DATAMUNGE_OK;
}

/** @brief Scores @p state (owned by the caller until success) into a new member at the end of
 *         the population, updating the best copy and the archive. */
static datamunge_status evaluate(Novelty* s, void* state) {
  const datamunge_optim_NoveltyCallbacks* cb = s->cb;
  double value = 0;
  void* behavior;
  Candidate* c;
  DATAMUNGE_TRY(cb->score(cb->user, state, &value));
  if (!isfinite(value)) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "Novelty search loss must be finite");
  behavior = datamunge_optim_object_alloc(s->behavior_type);
  if (!behavior) return no_memory();
  {
    const datamunge_status st = cb->describe(cb->user, state, behavior);
    if (st != DATAMUNGE_OK) {
      datamunge_optim_object_release(behavior);
      return st;
    }
  }
  if (value < s->best_loss) {
    void* copy = NULL;
    const datamunge_status st = datamunge_optim_object_clone(s->state_type, state, &copy);
    if (st != DATAMUNGE_OK) {
      datamunge_optim_object_delete(s->behavior_type, behavior);
      return st;
    }
    datamunge_optim_object_delete(s->state_type, s->best);
    s->best = copy;
    s->best_loss = value;
  }
  {
    const size_t id = s->evaluations++;
    if (s->o->archive_capacity != 0) {
      int admit = 0;
      datamunge_status st = datamunge_random_bernoulli(s->rng, s->o->archive_probability, &admit);
      if (st == DATAMUNGE_OK && admit) {
        void* kept = NULL;
        if (s->archive_count == s->o->archive_capacity) {
          datamunge_optim_object_delete(s->behavior_type, s->archive[0].behavior);
          memmove(s->archive, s->archive + 1, (s->archive_count - 1) * sizeof *s->archive);
          --s->archive_count;
        }
        if (s->archive_count == s->archive_cap) {
          const size_t next = s->archive_cap ? s->archive_cap * 2 : 16;
          Record* grown = (Record*)datamunge_realloc(s->archive, next * sizeof *grown);
          if (!grown)
            st = no_memory();
          else {
            s->archive = grown;
            s->archive_cap = next;
          }
        }
        if (st == DATAMUNGE_OK) st = datamunge_optim_object_clone(s->behavior_type, behavior, &kept);
        if (st == DATAMUNGE_OK) {
          s->archive[s->archive_count].behavior = kept;
          s->archive[s->archive_count].loss = value;
          s->archive[s->archive_count].id = id;
          ++s->archive_count;
        }
      }
      if (st != DATAMUNGE_OK) {
        datamunge_optim_object_delete(s->behavior_type, behavior);
        return st;
      }
    }
    c = &s->population[s->count++];
    memset(c, 0, sizeof *c);
    c->state = state;
    c->record.behavior = behavior;
    c->record.loss = value;
    c->record.id = id;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_novelty_search(const datamunge_optim_QDType* state_type,
                                                const datamunge_optim_QDType* behavior_type,
                                                const datamunge_optim_NoveltyCallbacks* cb,
                                                const datamunge_optim_NoveltyOptions* o, datamunge_random_Source* rng,
                                                datamunge_optim_NoveltyResult* out) {
  Novelty s;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source own;
  datamunge_status st = DATAMUNGE_OK;
  size_t size;
  memset(out, 0, sizeof *out);
  if (o->evaluations == 0 || o->population < 2 || o->neighbors == 0 ||
      !(o->archive_probability >= 0 && o->archive_probability <= 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid novelty search controls");
  memset(&s, 0, sizeof s);
  s.state_type = state_type;
  s.behavior_type = behavior_type;
  s.cb = cb;
  s.o = o;
  s.best_loss = INFINITY;
  if (!rng) {
    datamunge_random_MersenneTwister64_seed(&engine, o->seed);
    own = datamunge_random_MersenneTwister64_source(&engine);
    rng = &own;
  }
  s.rng = rng;
  size = o->evaluations < o->population ? o->evaluations : o->population; /* std::min(population, evaluations) */
  {
    /* Members never exceed 2 size; neighbors are other members plus archive records, and the
     * archive never holds more records than evaluations. */
    const size_t members = 2 * size;
    const size_t archive_max = o->archive_capacity < o->evaluations ? o->archive_capacity : o->evaluations;
    s.population = (Candidate*)datamunge_alloc(members * sizeof *s.population);
    s.scratch = (Candidate*)datamunge_alloc(members * sizeof *s.scratch);
    s.nearest = (Neighbor*)datamunge_alloc((members + archive_max) * sizeof *s.nearest);
    s.nearest_tmp = (Neighbor*)datamunge_alloc((members + archive_max) * sizeof *s.nearest_tmp);
    s.objectives = (double*)datamunge_alloc(2 * members * sizeof(double));
    s.rows = (const double**)datamunge_alloc(members * sizeof(double*));
    s.sizes = (size_t*)datamunge_alloc(members * sizeof(size_t));
    if (!s.population || !s.scratch || !s.nearest || !s.nearest_tmp || !s.objectives || !s.rows || !s.sizes) {
      st = no_memory();
      goto done;
    }
  }
  for (size_t i = 0; i < size; ++i) {
    void* state = NULL;
    st = obj_generate(state_type, cb->generate, cb->user, rng, &state);
    if (st != DATAMUNGE_OK) goto done;
    st = evaluate(&s, state);
    if (st != DATAMUNGE_OK) {
      datamunge_optim_object_delete(state_type, state);
      goto done;
    }
  }
  while (s.evaluations < o->evaluations) {
    const size_t parents = s.count;
    const size_t left = o->evaluations - s.evaluations;
    const size_t children = left < size ? left : size; /* std::min(size, left) */
    st = novelty_metrics(&s);
    if (st != DATAMUNGE_OK) goto done;
    for (size_t i = 0; i < children; ++i) {
      uint64_t a = 0, b = 0;
      void* child = NULL;
      st = datamunge_random_uniform_u64(rng, 0, parents - 1, &a);
      if (st == DATAMUNGE_OK) st = datamunge_random_uniform_u64(rng, 0, parents - 1, &b);
      if (st != DATAMUNGE_OK) goto done;
      st = datamunge_optim_object_clone(state_type,
                     preferred(&s, &s.population[a], &s.population[b]) ? s.population[a].state : s.population[b].state,
                     &child);
      if (st != DATAMUNGE_OK) goto done;
      st = cb->mutate(cb->user, child, rng);
      if (st == DATAMUNGE_OK) st = evaluate(&s, child);
      if (st != DATAMUNGE_OK) {
        datamunge_optim_object_delete(state_type, child);
        goto done;
      }
    }
    if (s.evaluations == o->evaluations) break;
    st = novelty_metrics(&s);
    if (st != DATAMUNGE_OK) goto done;
    sort_candidates(&s, s.population, s.scratch, s.count);
    while (s.count > size) {
      --s.count;
      datamunge_optim_object_delete(state_type, s.population[s.count].state);
      datamunge_optim_object_delete(behavior_type, s.population[s.count].record.behavior);
    }
  }
  out->best = s.best;
  out->loss = s.best_loss;
  out->evaluations = s.evaluations;
  out->archive_size = s.archive_count;
  out->type = *state_type;
  s.best = NULL;
done:
  if (s.population)
    for (size_t i = 0; i < s.count; ++i) {
      datamunge_optim_object_delete(state_type, s.population[i].state);
      datamunge_optim_object_delete(behavior_type, s.population[i].record.behavior);
    }
  for (size_t i = 0; i < s.archive_count; ++i) datamunge_optim_object_delete(behavior_type, s.archive[i].behavior);
  datamunge_optim_object_delete(state_type, s.best);
  datamunge_free(s.archive);
  datamunge_free(s.population);
  datamunge_free(s.scratch);
  datamunge_free(s.nearest);
  datamunge_free(s.nearest_tmp);
  datamunge_free(s.objectives);
  datamunge_free((void*)s.rows);
  datamunge_free(s.sizes);
  return st;
}
