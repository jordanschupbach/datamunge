/** @file bakery.c
 *  @brief Lamport's bakery lock, an exhaustive model checker for the protocol and a random
 *         simulator (see bakery.h).
 */
#include <datamunge/algorithms/bakery.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include "../base/platform/atomic.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "bakery: out of memory"); }

/* ---- ticket helpers ---- */

static int ticket_less(const datamunge_algorithms_BakeryTicket* a, const datamunge_algorithms_BakeryTicket* b) {
  if (a->number != b->number) return a->number < b->number;
  return a->id < b->id;
}

static int cmp_ticket(const void* x, const void* y) {
  const datamunge_algorithms_BakeryTicket* a = x;
  const datamunge_algorithms_BakeryTicket* b = y;
  return ticket_less(a, b) ? -1 : (ticket_less(b, a) ? 1 : 0);
}

/* Requesting tickets, sorted by (number, id). */
static datamunge_status sorted_requests(const datamunge_algorithms_BakeryTicket* tickets, size_t count,
                                        datamunge_algorithms_BakeryTicket** out, size_t* size) {
  *out = datamunge_alloc((count ? count : 1) * sizeof **out);
  if (!*out) return no_memory();
  size_t k = 0;
  for (size_t i = 0; i < count; ++i)
    if (tickets[i].number > 0) (*out)[k++] = tickets[i];
  qsort(*out, k, sizeof **out, cmp_ticket);
  *size = k;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_bakery_service_order(const datamunge_algorithms_BakeryTicket* tickets,
                                                           size_t count, size_t* out, size_t* out_size) {
  datamunge_algorithms_BakeryTicket* req = NULL;
  size_t k = 0;
  DATAMUNGE_TRY(sorted_requests(tickets, count, &req, &k));
  for (size_t i = 0; i < k; ++i) out[i] = req[i].id;
  *out_size = k;
  datamunge_free(req);
  return DATAMUNGE_OK;
}

size_t datamunge_algorithms_bakery_next(const datamunge_algorithms_BakeryTicket* tickets, size_t count) {
  const datamunge_algorithms_BakeryTicket* best = NULL;
  for (size_t i = 0; i < count; ++i)
    if (tickets[i].number > 0 && (!best || ticket_less(&tickets[i], best))) best = &tickets[i];
  return best ? best->id : SIZE_MAX;
}

datamunge_status datamunge_algorithms_bakery_mutual_exclusion_holds(const datamunge_algorithms_BakeryTicket* tickets,
                                                                    size_t count, bool* out) {
  datamunge_algorithms_BakeryTicket* req = NULL;
  size_t k = 0;
  DATAMUNGE_TRY(sorted_requests(tickets, count, &req, &k));
  bool ok = true;
  for (size_t i = 1; i < k && ok; ++i)
    if (req[i].number == req[i - 1].number && req[i].id == req[i - 1].id) ok = false;
  datamunge_free(req);
  *out = ok;
  return DATAMUNGE_OK;
}

/* ---- lock ---- */

struct datamunge_algorithms_BakeryLock {
  size_t n;
  atomic_bool* choosing;
  DATAMUNGE_ATOMIC(uint64_t)* number;
  DATAMUNGE_ATOMIC(uint64_t) max_ticket;
};

datamunge_status datamunge_algorithms_BakeryLock_create(size_t threads, datamunge_algorithms_BakeryLock** out) {
  *out = NULL;
  if (threads == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "BakeryLock: need at least one thread");
  datamunge_algorithms_BakeryLock* l = datamunge_alloc(sizeof *l);
  if (!l) return no_memory();
  l->n = threads;
  l->choosing = datamunge_alloc(threads * sizeof *l->choosing);
  l->number = datamunge_alloc(threads * sizeof *l->number);
  if (!l->choosing || !l->number) {
    datamunge_algorithms_BakeryLock_free(l);
    return no_memory();
  }
  for (size_t i = 0; i < threads; ++i) {
    atomic_init(&l->choosing[i], false);
    atomic_init(&l->number[i], 0);
  }
  atomic_init(&l->max_ticket, 0);
  *out = l;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_BakeryLock_free(datamunge_algorithms_BakeryLock* l) {
  if (!l) return;
  datamunge_free((void*)l->choosing);
  datamunge_free((void*)l->number);
  datamunge_free(l);
}

datamunge_status datamunge_algorithms_BakeryLock_lock(datamunge_algorithms_BakeryLock* l, size_t id) {
  if (id >= l->n) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "BakeryLock: thread id out of range");
  atomic_store(&l->choosing[id], true);
  uint64_t m = 0;
  for (size_t j = 0; j < l->n; ++j) {
    const uint64_t v = atomic_load(&l->number[j]);
    m = m < v ? v : m;
  }
  atomic_store(&l->number[id], m + 1);
  uint64_t seen = atomic_load(&l->max_ticket);
  while (m + 1 > seen && !atomic_compare_exchange_weak(&l->max_ticket, &seen, m + 1)) {
  }
  atomic_store(&l->choosing[id], false);
  for (size_t j = 0; j < l->n; ++j) {
    if (j == id) continue;
    while (atomic_load(&l->choosing[j])) {
    }
    for (;;) {
      const uint64_t nj = atomic_load(&l->number[j]), ni = atomic_load(&l->number[id]);
      if (nj == 0 || nj > ni || (nj == ni && j > id)) break;
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_BakeryLock_unlock(datamunge_algorithms_BakeryLock* l, size_t id) {
  if (id >= l->n) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "BakeryLock: thread id out of range");
  atomic_store(&l->number[id], 0);
  return DATAMUNGE_OK;
}

size_t datamunge_algorithms_BakeryLock_size(const datamunge_algorithms_BakeryLock* l) { return l->n; }

uint64_t datamunge_algorithms_BakeryLock_max_ticket(const datamunge_algorithms_BakeryLock* l) {
  return atomic_load((DATAMUNGE_ATOMIC(uint64_t)*)&l->max_ticket);
}

/* ---- protocol state machine ---- */

/* pc: 0 idle, 1 read max, 2 write ticket, 3 clear flag, 4 wait flag, 5 wait ticket, 6 critical. */
typedef struct proc {
  uint8_t pc;
  uint8_t j;
  uint32_t tmp;
  bool choosing;
  uint32_t number;
} proc;

static uint8_t phase_of(uint8_t pc) {
  if (pc == 0) return DATAMUNGE_ALGORITHMS_BAKERY_IDLE;
  if (pc <= 3) return DATAMUNGE_ALGORITHMS_BAKERY_DOORWAY;
  if (pc <= 5) return DATAMUNGE_ALGORITHMS_BAKERY_WAITING;
  return DATAMUNGE_ALGORITHMS_BAKERY_CRITICAL;
}

static void normalize(proc* s, size_t n, size_t i, bool use_choosing) {
  proc* p = &s[i];
  if (p->pc != 4) return;
  if (p->j == i) ++p->j;
  if (p->j >= n) {
    p->pc = 6;
    return;
  }
  if (!use_choosing) p->pc = 5;
}

/* One atomic step of process i; false for a pure wait. action (may be NULL) receives the text. */
static bool step(proc* s, size_t n, size_t i, bool use_choosing, char* action, uint32_t* drew) {
  proc* p = &s[i];
  const size_t size = DATAMUNGE_ALGORITHMS_BAKERY_ACTION_SIZE;
  switch (p->pc) {
    case 0:
      p->pc = 1;
      p->j = 0;
      p->tmp = 0;
      if (use_choosing) {
        p->choosing = true;
        if (action) snprintf(action, size, "choosing[%zu] = true", i);
      } else if (action) {
        snprintf(action, size, "start doorway");
      }
      return true;
    case 1: {
      const uint32_t v = s[p->j].number;
      if (action) snprintf(action, size, "read number[%d] = %u", (int)p->j, (unsigned)v);
      p->tmp = p->tmp < v ? v : p->tmp;
      if (++p->j == n) p->pc = 2;
      return true;
    }
    case 2:
      p->number = p->tmp + 1;
      if (drew) *drew = p->number;
      if (action) snprintf(action, size, "number[%zu] = %u", i, (unsigned)p->number);
      if (use_choosing) {
        p->pc = 3;
      } else {
        p->pc = 4;
        p->j = 0;
        normalize(s, n, i, use_choosing);
      }
      return true;
    case 3:
      p->choosing = false;
      p->pc = 4;
      p->j = 0;
      if (action) snprintf(action, size, "choosing[%zu] = false", i);
      normalize(s, n, i, use_choosing);
      return true;
    case 4:
      if (s[p->j].choosing) return false;
      if (action) snprintf(action, size, "read choosing[%d] = false", (int)p->j);
      p->pc = 5;
      return true;
    case 5: {
      const proc* q = &s[p->j];
      if (q->number != 0 && (q->number < p->number || (q->number == p->number && p->j < i))) return false;
      if (action) snprintf(action, size, "read number[%d] = %u, pass", (int)p->j, (unsigned)q->number);
      ++p->j;
      p->pc = 4;
      normalize(s, n, i, use_choosing);
      if (p->pc == 6 && action) {
        const size_t len = strlen(action);
        snprintf(action + len, size - len, ", enter critical section");
      }
      return true;
    }
    default:
      p->pc = 0;
      p->number = 0;
      if (action) snprintf(action, size, "number[%zu] = 0, leave critical section", i);
      return true;
  }
}

static size_t critical_count(const proc* s, size_t n) {
  size_t c = 0;
  for (size_t i = 0; i < n; ++i) c += s[i].pc == 6;
  return c;
}

/* ---- model checker: 23-bit packed processes, two per 64-bit word ---- */

typedef struct key128 {
  uint64_t lo, hi;
} key128;

static uint64_t pack_proc(const proc* p) {
  return (uint64_t)p->pc | ((uint64_t)p->j << 3) | ((uint64_t)(p->choosing ? 1 : 0) << 6) |
         ((uint64_t)(uint8_t)p->tmp << 7) | ((uint64_t)(uint8_t)p->number << 15);
}

static void unpack_proc(uint64_t w, proc* p) {
  p->pc = (uint8_t)(w & 7u);
  p->j = (uint8_t)((w >> 3) & 7u);
  p->choosing = ((w >> 6) & 1u) != 0;
  p->tmp = (uint32_t)((w >> 7) & 0xFFu);
  p->number = (uint32_t)((w >> 15) & 0xFFu);
}

static key128 key_of(const proc* s, size_t n) {
  key128 k = {0, 0};
  for (size_t i = 0; i < n; ++i) {
    const uint64_t w = pack_proc(&s[i]);
    if (i < 2) k.lo |= w << (32 * i);
    else k.hi |= w << (32 * (i - 2));
  }
  return k;
}

static void state_of(key128 k, size_t n, proc* s) {
  for (size_t i = 0; i < n; ++i) unpack_proc(i < 2 ? k.lo >> (32 * i) : k.hi >> (32 * (i - 2)), &s[i]);
}

typedef struct visited {
  key128* keys;      /* insertion (BFS) order */
  size_t* parent;    /* index of the parent state */
  uint8_t* process;  /* process that moved into the state */
  size_t count, cap;
  size_t* slots;     /* hash table of index + 1 (0 = empty) */
  size_t slot_count; /* power of two */
} visited;

static uint64_t hash_key(key128 k) {
  uint64_t h = k.lo * 0x9E3779B97F4A7C15ull ^ (k.hi + 0x632BE59BD9B4E019ull) * 0xC2B2AE3D27D4EB4Full;
  h ^= h >> 29;
  h *= 0xBF58476D1CE4E5B9ull;
  return h ^ (h >> 32);
}

static datamunge_status rehash(visited* v, size_t slot_count) {
  size_t* slots = datamunge_calloc(slot_count, sizeof *slots);
  if (!slots) return no_memory();
  for (size_t idx = 0; idx < v->count; ++idx) {
    size_t s = (size_t)hash_key(v->keys[idx]) & (slot_count - 1);
    while (slots[s]) s = (s + 1) & (slot_count - 1);
    slots[s] = idx + 1;
  }
  datamunge_free(v->slots);
  v->slots = slots;
  v->slot_count = slot_count;
  return DATAMUNGE_OK;
}

/* Inserts k unless present; *inserted reports which. */
static datamunge_status visit_state(visited* v, key128 k, size_t parent, uint8_t process, bool* inserted) {
  *inserted = false;
  size_t s = (size_t)hash_key(k) & (v->slot_count - 1);
  while (v->slots[s]) {
    const key128 o = v->keys[v->slots[s] - 1];
    if (o.lo == k.lo && o.hi == k.hi) return DATAMUNGE_OK;
    s = (s + 1) & (v->slot_count - 1);
  }
  if (v->count == v->cap) {
    const size_t ncap = v->cap ? 2 * v->cap : 1024;
    key128* keys = datamunge_realloc(v->keys, ncap * sizeof *keys);
    if (keys) v->keys = keys;
    size_t* par = datamunge_realloc(v->parent, ncap * sizeof *par);
    if (par) v->parent = par;
    uint8_t* pro = datamunge_realloc(v->process, ncap * sizeof *pro);
    if (pro) v->process = pro;
    if (!keys || !par || !pro) return no_memory();
    v->cap = ncap;
  }
  v->keys[v->count] = k;
  v->parent[v->count] = parent;
  v->process[v->count] = process;
  v->slots[s] = ++v->count;
  *inserted = true;
  if (2 * v->count > v->slot_count) return rehash(v, 2 * v->slot_count);
  return DATAMUNGE_OK;
}

void datamunge_algorithms_BakeryCheck_free(datamunge_algorithms_BakeryCheck* c) {
  if (!c) return;
  datamunge_free(c->counterexample);
  c->counterexample = NULL;
  c->counterexample_size = 0;
}

datamunge_status datamunge_algorithms_bakery_model_check(const datamunge_algorithms_BakeryModelOptions* options,
                                                         datamunge_algorithms_BakeryCheck* out) {
  memset(out, 0, sizeof *out);
  out->mutual_exclusion = true;
  const size_t n = options->processes;
  if (n == 0 || n > 4) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bakery_model_check: processes must be 1 to 4");
  if (options->max_ticket == 0 || options->max_ticket > 200)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bakery_model_check: max_ticket must be 1 to 200");
  visited v;
  memset(&v, 0, sizeof v);
  datamunge_status st = rehash(&v, 2048);
  if (st != DATAMUNGE_OK) return st;
  proc s[4], t[4];
  memset(s, 0, sizeof s);
  bool inserted = false;
  st = visit_state(&v, key_of(s, n), 0, 0, &inserted);
  size_t violation = SIZE_MAX;
  for (size_t head = 0; st == DATAMUNGE_OK && head < v.count; ++head) {
    state_of(v.keys[head], n, s);
    const size_t crit = critical_count(s, n);
    out->max_critical = out->max_critical < crit ? crit : out->max_critical;
    if (crit > 1 && violation == SIZE_MAX) {
      out->mutual_exclusion = false;
      violation = head;
    }
    for (size_t i = 0; i < n && st == DATAMUNGE_OK; ++i) {
      memcpy(t, s, sizeof s);
      uint32_t drew = 0;
      if (!step(t, n, i, options->use_choosing, NULL, &drew)) continue;
      ++out->transitions;
      if (drew > options->max_ticket) {
        ++out->cut_by_bound;
        continue;
      }
      st = visit_state(&v, key_of(t, n), head, (uint8_t)i, &inserted);
    }
  }
  if (st == DATAMUNGE_OK) {
    out->states = v.count;
    if (violation != SIZE_MAX) {
      size_t len = 0;
      for (size_t k = violation; k != 0; k = v.parent[k]) ++len;
      out->counterexample = datamunge_alloc((len ? len : 1) * sizeof *out->counterexample);
      if (!out->counterexample) {
        st = no_memory();
      } else {
        out->counterexample_size = len;
        size_t pos = len;
        for (size_t k = violation; k != 0; k = v.parent[k]) {
          datamunge_algorithms_BakeryStep* bs = &out->counterexample[--pos];
          bs->process = v.process[k];
          state_of(v.keys[v.parent[k]], n, t);
          step(t, n, bs->process, options->use_choosing, bs->action, NULL);
        }
      }
    }
  }
  datamunge_free(v.keys);
  datamunge_free(v.parent);
  datamunge_free(v.process);
  datamunge_free(v.slots);
  if (st != DATAMUNGE_OK) datamunge_algorithms_BakeryCheck_free(out);
  return st;
}

/* ---- simulator ---- */

static datamunge_status mt_next(void* engine, uint64_t* out) {
  *out = datamunge_random_MersenneTwister64_next((datamunge_random_MersenneTwister64*)engine);
  return DATAMUNGE_OK;
}

void datamunge_algorithms_BakerySimulation_free(datamunge_algorithms_BakerySimulation* r) {
  if (!r) return;
  datamunge_free(r->phase);
  datamunge_free(r->number);
  datamunge_free(r->entries);
  datamunge_free(r->order);
  memset(r, 0, sizeof *r);
}

datamunge_status datamunge_algorithms_bakery_simulate(const datamunge_algorithms_BakeryModelOptions* options,
                                                      size_t steps, uint64_t seed,
                                                      datamunge_algorithms_BakerySimulation* out) {
  memset(out, 0, sizeof *out);
  const size_t n = options->processes;
  if (n == 0 || n > 64) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bakery_simulate: processes must be 1 to 64");
  if (steps > SIZE_MAX / sizeof(uint32_t) / n) return no_memory();
  datamunge_status st = DATAMUNGE_OK;
  proc* s = datamunge_calloc(n, sizeof *s);
  datamunge_random_MersenneTwister64* engine = datamunge_alloc(sizeof *engine);
  out->phase = datamunge_alloc((steps ? steps * n : 1) * sizeof *out->phase);
  out->number = datamunge_alloc((steps ? steps * n : 1) * sizeof *out->number);
  out->entries = datamunge_calloc(n, sizeof *out->entries);
  out->order = datamunge_alloc((steps ? steps : 1) * sizeof *out->order);
  if (!s || !engine || !out->phase || !out->number || !out->entries || !out->order) {
    st = no_memory();
    goto done;
  }
  out->processes = n;
  datamunge_random_MersenneTwister64_seed(engine, seed);
  datamunge_random_Source source = datamunge_random_source(mt_next, engine);
  for (size_t t = 0; t < steps; ++t) {
    uint64_t pick = 0;
    datamunge_random_uniform_u64(&source, 0, n - 1, &pick);
    const size_t i = (size_t)pick;
    const bool before = s[i].pc == 6;
    step(s, n, i, options->use_choosing, NULL, NULL);
    if (!before && s[i].pc == 6) {
      ++out->entries[i];
      out->order[out->order_size++] = i;
    }
    out->violations += critical_count(s, n) > 1;
    for (size_t k = 0; k < n; ++k) {
      out->phase[t * n + k] = phase_of(s[k].pc);
      out->number[t * n + k] = s[k].number;
    }
    out->steps = t + 1;
  }
done:
  datamunge_free(s);
  datamunge_free(engine);
  if (st != DATAMUNGE_OK) datamunge_algorithms_BakerySimulation_free(out);
  return st;
}
