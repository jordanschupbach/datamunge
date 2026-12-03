/** @file schreier_sims.c
 *  @brief Checked Schreier-Sims closure with invocation-owned work counters and histories. */
#include <datamunge/algorithms/schreier_sims.h>
#include <datamunge/base/alloc.h>

#include <limits.h>
#include <stdint.h>
#include <string.h>

/* Whether p (n ints) is a bijection of 0..n-1; seen is scratch of n bytes. */
static bool valid_perm(const int* p, int n, unsigned char* seen) {
  memset(seen, 0, (size_t)n);
  for (int i = 0; i < n; ++i) {
    const int x = p[i];
    if (x < 0 || x >= n || seen[x]) return false;
    seen[x] = 1;
  }
  return true;
}

typedef struct ss_level {
  int point;
  int* gens; /* gens_size rows of n */
  size_t gens_size, gens_cap;
  int* orbit; /* n capacity */
  size_t orbit_size;
  int* reps; /* reps_cap rows of n */
  size_t reps_cap;
  int* slot; /* n entries: orbit slot of a point, or -1 */
} ss_level;

typedef struct ss_worker {
  int n;
  size_t un;
  datamunge_algorithms_SchreierSimsOptions o;
  int capture;
  datamunge_algorithms_SchreierSimsRun* out;
  size_t retained;
  ss_level* chain;
  size_t chain_size, chain_cap;
  size_t disc_cap, disc_rep_cap, sift_cap, sift_in_cap, sift_res_cap;
  int *t0, *t2, *t3, *res, *sub, *sch, *inv, *ub; /* scratch permutations of n ints */
} ss_worker;

static datamunge_status nomem(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

static datamunge_status reserve(void** data, size_t* cap, size_t need, size_t elem) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t c = *cap ? *cap : 4;
  while (c < need) c *= 2;
  void* p = datamunge_realloc(*data, c * elem);
  if (!p) return nomem();
  *data = p;
  *cap = c;
  return DATAMUNGE_OK;
}

static datamunge_status point(ss_worker* w) {
  if (w->out->point_operations == SIZE_MAX ||
      (w->o.max_point_operations && w->out->point_operations >= w->o.max_point_operations))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Schreier-Sims: work policy");
  ++w->out->point_operations;
  return DATAMUNGE_OK;
}

static datamunge_status admit(ss_worker* w, size_t n) {
  if (n > SIZE_MAX - w->retained ||
      (w->o.max_trace_entries && (w->retained > w->o.max_trace_entries || n > w->o.max_trace_entries - w->retained)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Schreier-Sims: capture policy");
  w->retained += n;
  return DATAMUNGE_OK;
}

static datamunge_status identity(ss_worker* w, int* dst) {
  for (int i = 0; i < w->n; ++i) {
    DATAMUNGE_TRY(point(w));
    dst[i] = i;
  }
  return DATAMUNGE_OK;
}

/* dst = a . b (apply b, then a); dst must not alias a or b. */
static datamunge_status compose(ss_worker* w, const int* a, const int* b, int* dst) {
  ++w->out->compositions;
  for (size_t i = 0; i < w->un; ++i) {
    DATAMUNGE_TRY(point(w));
    dst[i] = a[b[i]];
  }
  return DATAMUNGE_OK;
}

static datamunge_status inverse(ss_worker* w, const int* a, int* dst) {
  ++w->out->inversions;
  for (size_t i = 0; i < w->un; ++i) {
    DATAMUNGE_TRY(point(w));
    dst[a[i]] = (int)i;
  }
  return DATAMUNGE_OK;
}

static datamunge_status is_identity(ss_worker* w, const int* a, bool* result) {
  for (size_t i = 0; i < w->un; ++i) {
    DATAMUNGE_TRY(point(w));
    if (a[i] != (int)i) {
      *result = false;
      return DATAMUNGE_OK;
    }
  }
  *result = true;
  return DATAMUNGE_OK;
}

static datamunge_status first_moved(ss_worker* w, const int* g, int* result) {
  for (size_t i = 0; i < w->un; ++i) {
    DATAMUNGE_TRY(point(w));
    if (g[i] != (int)i) {
      *result = (int)i;
      return DATAMUNGE_OK;
    }
  }
  *result = -1;
  return DATAMUNGE_OK;
}

static void level_free(ss_level* lv) {
  datamunge_free(lv->gens);
  datamunge_free(lv->orbit);
  datamunge_free(lv->reps);
  datamunge_free(lv->slot);
}

static datamunge_status push_level(ss_worker* w, int base_point) {
  DATAMUNGE_TRY(reserve((void**)&w->chain, &w->chain_cap, w->chain_size + 1, sizeof *w->chain));
  ss_level* lv = &w->chain[w->chain_size];
  memset(lv, 0, sizeof *lv);
  lv->point = base_point;
  lv->orbit = (int*)datamunge_alloc(w->un * sizeof(int));
  lv->slot = (int*)datamunge_alloc(w->un * sizeof(int));
  if (!lv->orbit || !lv->slot) {
    level_free(lv);
    return nomem();
  }
  for (size_t i = 0; i < w->un; ++i) lv->slot[i] = -1;
  ++w->chain_size;
  return DATAMUNGE_OK;
}

static datamunge_status add_gen(ss_worker* w, ss_level* lv, const int* g) {
  DATAMUNGE_TRY(reserve((void**)&lv->gens, &lv->gens_cap, (lv->gens_size + 1) * w->un, sizeof(int)));
  memcpy(lv->gens + lv->gens_size * w->un, g, w->un * sizeof(int));
  ++lv->gens_size;
  return DATAMUNGE_OK;
}

static datamunge_status build_transversal(ss_worker* w, size_t level_index) {
  ss_level* lv = &w->chain[level_index];
  const size_t n = w->un;
  ++w->out->orbit_builds;
  for (size_t k = 0; k < lv->orbit_size; ++k) lv->slot[lv->orbit[k]] = -1;
  lv->orbit_size = 0;
  DATAMUNGE_TRY(reserve((void**)&lv->reps, &lv->reps_cap, n, sizeof(int)));
  DATAMUNGE_TRY(identity(w, lv->reps));
  lv->orbit[0] = lv->point;
  lv->slot[lv->point] = 0;
  lv->orbit_size = 1;
  for (size_t qi = 0; qi < lv->orbit_size; ++qi) {
    const int b = lv->orbit[qi];
    for (size_t gi = 0; gi < lv->gens_size; ++gi) {
      const int* s = lv->gens + gi * n;
      DATAMUNGE_TRY(point(w));
      const int g = s[b];
      if (lv->slot[g] < 0) {
        DATAMUNGE_TRY(reserve((void**)&lv->reps, &lv->reps_cap, (lv->orbit_size + 1) * n, sizeof(int)));
        int* rep = lv->reps + lv->orbit_size * n;
        DATAMUNGE_TRY(compose(w, s, lv->reps + (size_t)lv->slot[b] * n, rep));
        lv->slot[g] = (int)lv->orbit_size;
        lv->orbit[lv->orbit_size++] = g;
        if (w->capture) {
          datamunge_algorithms_SchreierSimsRun* out = w->out;
          DATAMUNGE_TRY(admit(w, 1 + n));
          DATAMUNGE_TRY(reserve((void**)&out->discoveries, &w->disc_cap, out->discoveries_size + 1, sizeof *out->discoveries));
          DATAMUNGE_TRY(reserve((void**)&out->discovery_representatives, &w->disc_rep_cap, (out->discoveries_size + 1) * n,
                                sizeof(int)));
          datamunge_algorithms_SchreierOrbitStep* d = &out->discoveries[out->discoveries_size];
          d->level = level_index;
          d->generator_index = gi;
          d->base = lv->point;
          d->source = b;
          d->target = g;
          memcpy(out->discovery_representatives + out->discoveries_size * n, rep, n * sizeof(int));
          ++out->discoveries_size;
        }
      }
    }
  }
  return DATAMUNGE_OK;
}

/* Sifts g through levels [start, chain_size); residue receives the result. */
static datamunge_status strip(ss_worker* w, const int* g_in, size_t start, int* residue, size_t* level_out) {
  const size_t n = w->un;
  datamunge_algorithms_SchreierSimsRun* out = w->out;
  ++out->sifts;
  if (w->capture) {
    DATAMUNGE_TRY(admit(w, 1 + 2 * n));
    memcpy(w->t0, g_in, n * sizeof(int));
  }
  int* g = residue;
  memmove(g, g_in, n * sizeof(int));
  size_t i = start;
  for (; i < w->chain_size; ++i) {
    DATAMUNGE_TRY(point(w));
    const ss_level* lv = &w->chain[i];
    const int b = g[lv->point];
    if (lv->slot[b] < 0) break;
    DATAMUNGE_TRY(inverse(w, lv->reps + (size_t)lv->slot[b] * n, w->t2));
    DATAMUNGE_TRY(compose(w, w->t2, g, w->t3));
    memcpy(g, w->t3, n * sizeof(int));
  }
  if (w->capture) {
    DATAMUNGE_TRY(reserve((void**)&out->sift_steps, &w->sift_cap, out->sift_steps_size + 1, sizeof *out->sift_steps));
    DATAMUNGE_TRY(reserve((void**)&out->sift_inputs, &w->sift_in_cap, (out->sift_steps_size + 1) * n, sizeof(int)));
    DATAMUNGE_TRY(reserve((void**)&out->sift_residues, &w->sift_res_cap, (out->sift_steps_size + 1) * n, sizeof(int)));
    out->sift_steps[out->sift_steps_size].start_level = start;
    out->sift_steps[out->sift_steps_size].failed_level = i;
    if (n) {
      memcpy(out->sift_inputs + out->sift_steps_size * n, w->t0, n * sizeof(int));
      memcpy(out->sift_residues + out->sift_steps_size * n, g, n * sizeof(int));
    }
    ++out->sift_steps_size;
  }
  *level_out = i;
  return DATAMUNGE_OK;
}

/* Pushes residue (w->res) as a new strong generator to levels [from, level] and rebuilds them. */
static datamunge_status extend(ss_worker* w, size_t from, size_t level) {
  if (level == w->chain_size) {
    int moved;
    DATAMUNGE_TRY(first_moved(w, w->res, &moved));
    DATAMUNGE_TRY(push_level(w, moved));
  }
  for (size_t j = from; j <= level && j < w->chain_size; ++j) {
    DATAMUNGE_TRY(add_gen(w, &w->chain[j], w->res));
    DATAMUNGE_TRY(build_transversal(w, j));
  }
  return DATAMUNGE_OK;
}

static void sort_ints(int* a, size_t n) {
  for (size_t i = 1; i < n; ++i) {
    const int key = a[i];
    size_t j = i;
    while (j > 0 && key < a[j - 1]) {
      a[j] = a[j - 1];
      --j;
    }
    a[j] = key;
  }
}

static datamunge_status run_closure(ss_worker* w, const int* generators, size_t count) {
  const size_t n = w->un;
  for (size_t k = 0; k < count; ++k) {
    const int* g = generators + k * n;
    bool ident;
    DATAMUNGE_TRY(is_identity(w, g, &ident));
    if (ident) continue;
    size_t level;
    DATAMUNGE_TRY(strip(w, g, 0, w->res, &level));
    DATAMUNGE_TRY(is_identity(w, w->res, &ident));
    if (ident) continue;
    DATAMUNGE_TRY(extend(w, 0, level));
  }
  datamunge_status st = DATAMUNGE_OK;
  int* orbit = NULL;
  int* snapshot = NULL;
  size_t i = w->chain_size;
  while (i-- > 0) {
    bool restart = false;
    const ss_level* lv = &w->chain[i];
    const size_t orbit_size = lv->orbit_size, gens_size = lv->gens_size;
    orbit = (int*)datamunge_alloc(orbit_size * sizeof(int));
    snapshot = (int*)datamunge_alloc((gens_size ? gens_size : 1) * n * sizeof(int));
    if (!orbit || !snapshot) {
      st = nomem();
      goto done;
    }
    memcpy(orbit, lv->orbit, orbit_size * sizeof(int));
    sort_ints(orbit, orbit_size);
    memcpy(snapshot, lv->gens, gens_size * n * sizeof(int));
    for (size_t ob = 0; ob < orbit_size && !restart; ++ob) {
      lv = &w->chain[i];
      memcpy(w->ub, lv->reps + (size_t)lv->slot[orbit[ob]] * n, n * sizeof(int));
      for (size_t sg = 0; sg < gens_size; ++sg) {
        lv = &w->chain[i];
        const int* s = snapshot + sg * n;
        if ((st = compose(w, s, w->ub, w->sub)) != DATAMUNGE_OK) goto done;
        const int target = w->sub[lv->point];
        ++w->out->schreier_generators;
        if (lv->slot[target] < 0) {
          st = datamunge_error(DATAMUNGE_LOGIC_ERROR, "Schreier-Sims: internal orbit");
          goto done;
        }
        if ((st = inverse(w, lv->reps + (size_t)lv->slot[target] * n, w->inv)) != DATAMUNGE_OK) goto done;
        if ((st = compose(w, w->inv, w->sub, w->sch)) != DATAMUNGE_OK) goto done;
        size_t level;
        if ((st = strip(w, w->sch, i + 1, w->res, &level)) != DATAMUNGE_OK) goto done;
        bool ident;
        if ((st = is_identity(w, w->res, &ident)) != DATAMUNGE_OK) goto done;
        if (!ident) {
          if ((st = extend(w, i + 1, level)) != DATAMUNGE_OK) goto done;
          i = level;
          restart = true;
          break;
        }
      }
    }
    datamunge_free(orbit);
    datamunge_free(snapshot);
    orbit = NULL;
    snapshot = NULL;
    if (restart) ++i;
  }
done:
  datamunge_free(orbit);
  datamunge_free(snapshot);
  return st;
}

static datamunge_status make_group(ss_worker* w, datamunge_algorithms_BSGS* group) {
  const size_t n = w->un;
  group->n = w->n;
  group->order = 1;
  group->levels = 0;
  group->level = NULL;
  if (w->chain_size) {
    group->level = (datamunge_algorithms_BSGSLevel*)datamunge_alloc(w->chain_size * sizeof *group->level);
    if (!group->level) return nomem();
  }
  for (size_t i = 0; i < w->chain_size; ++i) {
    const ss_level* lv = &w->chain[i];
    datamunge_algorithms_BSGSLevel* out = &group->level[group->levels];
    out->point = lv->point;
    out->orbit_size = lv->orbit_size;
    out->orbit = (int*)datamunge_alloc(lv->orbit_size * sizeof(int));
    out->representatives = (int*)datamunge_alloc(lv->orbit_size * n * sizeof(int));
    ++group->levels;
    if (!out->orbit || !out->representatives) return nomem();
    memcpy(out->orbit, lv->orbit, lv->orbit_size * sizeof(int));
    memcpy(out->representatives, lv->reps, lv->orbit_size * n * sizeof(int));
    const unsigned long long count = (unsigned long long)lv->orbit_size;
    if (count && group->order > ULLONG_MAX / count)
      return datamunge_error(DATAMUNGE_OVERFLOW, "Schreier-Sims: order overflow");
    group->order *= count;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_schreier_sims_run(int n, const int* generators, size_t count,
                                                        datamunge_algorithms_SchreierSimsOptions o, int capture,
                                                        datamunge_algorithms_SchreierSimsRun* out) {
  if (n < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Schreier-Sims: negative degree");
  if ((o.max_degree && (size_t)n > o.max_degree) || (o.max_generators && count > o.max_generators))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Schreier-Sims: input policy");
  const size_t un = (size_t)n;
  if (count) {
    unsigned char* seen = (unsigned char*)datamunge_alloc(un ? un : 1);
    if (!seen) return nomem();
    for (size_t k = 0; k < count; ++k)
      if (!valid_perm(generators + k * un, n, seen)) {
        datamunge_free(seen);
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Schreier-Sims: generator is not a bijection");
      }
    datamunge_free(seen);
  }
  memset(out, 0, sizeof *out);
  ss_worker w;
  memset(&w, 0, sizeof w);
  w.n = n;
  w.un = un;
  w.o = o;
  w.capture = capture;
  w.out = out;
  int* scratch = (int*)datamunge_alloc(8 * (un ? un : 1) * sizeof(int));
  if (!scratch) return nomem();
  int** slots[8] = {&w.t0, &w.t2, &w.t3, &w.res, &w.sub, &w.sch, &w.inv, &w.ub};
  for (size_t k = 0; k < 8; ++k) *slots[k] = scratch + k * (un ? un : 1);
  datamunge_status st = run_closure(&w, generators, count);
  if (st == DATAMUNGE_OK) st = make_group(&w, &out->group);
  for (size_t i = 0; i < w.chain_size; ++i) level_free(&w.chain[i]);
  datamunge_free(w.chain);
  datamunge_free(scratch);
  if (st != DATAMUNGE_OK) datamunge_algorithms_SchreierSimsRun_free(out);
  return st;
}

void datamunge_algorithms_BSGS_free(datamunge_algorithms_BSGS* group) {
  if (!group) return;
  for (size_t i = 0; i < group->levels; ++i) {
    datamunge_free(group->level[i].orbit);
    datamunge_free(group->level[i].representatives);
  }
  datamunge_free(group->level);
  group->level = NULL;
  group->levels = 0;
}

void datamunge_algorithms_SchreierSimsRun_free(datamunge_algorithms_SchreierSimsRun* run) {
  if (!run) return;
  datamunge_algorithms_BSGS_free(&run->group);
  datamunge_free(run->discoveries);
  datamunge_free(run->discovery_representatives);
  datamunge_free(run->sift_steps);
  datamunge_free(run->sift_inputs);
  datamunge_free(run->sift_residues);
  memset(run, 0, sizeof *run);
}

static datamunge_status bsgs_error(const char* what) { return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", what); }

static const int* find_rep(const datamunge_algorithms_BSGSLevel* lv, int key, size_t n) {
  for (size_t k = 0; k < lv->orbit_size; ++k)
    if (lv->orbit[k] == key) return lv->representatives + k * n;
  return NULL;
}

datamunge_status datamunge_algorithms_bsgs_contains(const datamunge_algorithms_BSGS* g, const int* p, size_t size,
                                                    bool* result) {
  if (g->n < 0 || g->levels > (size_t)g->n) return bsgs_error("BSGS: shape");
  const size_t n = (size_t)g->n;
  unsigned char* seen = (unsigned char*)datamunge_alloc(n ? n : 1);
  unsigned char* scratch = (unsigned char*)datamunge_alloc(n ? n : 1);
  int* buf = (int*)datamunge_alloc(3 * (n ? n : 1) * sizeof(int));
  datamunge_status st = DATAMUNGE_OK;
  if (!seen || !scratch || !buf) {
    st = nomem();
    goto done;
  }
  memset(seen, 0, n);
  unsigned long long order = 1;
  for (size_t i = 0; i < g->levels; ++i) {
    const datamunge_algorithms_BSGSLevel* lv = &g->level[i];
    const int base = lv->point;
    if (base < 0 || base >= g->n || seen[base] || lv->orbit_size == 0) {
      st = bsgs_error("BSGS: base/orbit");
      goto done;
    }
    seen[base] = 1;
    const size_t osize = lv->orbit_size;
    if (osize > n || order > ULLONG_MAX / osize) {
      st = bsgs_error("BSGS: order capacity");
      goto done;
    }
    order *= osize;
    if (!find_rep(lv, base, n)) {
      st = bsgs_error("BSGS: missing base representative");
      goto done;
    }
    for (size_t k = 0; k < osize; ++k) {
      const int key = lv->orbit[k];
      const int* rep = lv->representatives + k * n;
      if (key < 0 || key >= g->n || !valid_perm(rep, g->n, scratch) || rep[base] != key) {
        st = bsgs_error("BSGS: representative");
        goto done;
      }
      for (size_t j = 0; j < i; ++j)
        if (rep[g->level[j].point] != g->level[j].point) {
          st = bsgs_error("BSGS: stabilizer");
          goto done;
        }
    }
  }
  if (order != g->order) {
    st = bsgs_error("BSGS: order metadata");
    goto done;
  }
  *result = false;
  if (size != n || !valid_perm(p, g->n, scratch)) goto done;
  int* h = buf;
  int* next = buf + n;
  if (n) memcpy(h, p, n * sizeof(int));
  for (size_t i = 0; i < g->levels; ++i) {
    const int* rep = find_rep(&g->level[i], h[g->level[i].point], n);
    if (!rep) goto done;
    int* inv = buf + 2 * n;
    for (size_t j = 0; j < n; ++j) inv[rep[j]] = (int)j;
    for (size_t j = 0; j < n; ++j) next[j] = inv[h[j]];
    int* t = h;
    h = next;
    next = t;
  }
  for (size_t j = 0; j < n; ++j)
    if (h[j] != (int)j) goto done;
  *result = true;
done:
  datamunge_free(seen);
  datamunge_free(scratch);
  datamunge_free(buf);
  return st;
}

datamunge_status datamunge_algorithms_symmetric_group_generators(int n, int* swap, int* cycle) {
  if (n < 2 || n > 64) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "symmetric group: degree [2,64]");
  for (int i = 0; i < n; ++i) swap[i] = i;
  swap[0] = 1;
  swap[1] = 0;
  for (int i = 0; i < n; ++i) cycle[i] = (i + 1) % n;
  return DATAMUNGE_OK;
}
