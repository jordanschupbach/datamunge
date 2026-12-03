/** @file kosaraju.c
 *  @brief Checked iterative two-pass SCC producer with operation capture (see kosaraju.h). */
#include <datamunge/algorithms/kosaraju.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>
#include <string.h>

/** @brief Checked addition. */
static datamunge_status scc_add(size_t* count, size_t amount) {
  if (amount > SIZE_MAX - *count) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SCC count overflow");
  *count += amount;
  return DATAMUNGE_OK;
}

/** @brief Validates shape and targets; @p original receives n + E. */
static datamunge_status scc_validate(int n, const size_t* off, size_t rows, const int* targets, size_t* original) {
  if (n < 0 || rows != (size_t)n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SCC graph shape");
  size_t count = rows;
  for (size_t u = 0; u < rows; ++u) {
    DATAMUNGE_TRY(scc_add(&count, off[u + 1] - off[u]));
    for (size_t k = off[u]; k < off[u + 1]; ++k)
      if (targets[k] < 0 || targets[k] >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SCC target");
  }
  *original = count;
  return DATAMUNGE_OK;
}

/** @brief Work plus optional capture. */
typedef struct scc_observer {
  datamunge_algorithms_KosarajuTrace* trace; /**< Target, NULL without history. */
  size_t cap;                                /**< Record ceiling, zero off. */
  size_t event_cap;                          /**< Event storage capacity. */
  datamunge_algorithms_KosarajuWork work;    /**< Counters. */
} scc_observer;

/** @brief Admits records. */
static datamunge_status scc_admit(scc_observer* o, size_t amount) {
  if (!o->trace) return DATAMUNGE_OK;
  size_t next = o->trace->captured_entries;
  DATAMUNGE_TRY(scc_add(&next, amount));
  if (o->cap && next > o->cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SCC trace quota");
  o->trace->captured_entries = next;
  return DATAMUNGE_OK;
}

/** @brief Records one operation. */
static datamunge_status scc_event(scc_observer* o, datamunge_algorithms_SCCEventKind kind, int u, int v, int c) {
  if (!o->trace) return DATAMUNGE_OK;
  DATAMUNGE_TRY(scc_admit(o, 1));
  datamunge_algorithms_KosarajuTrace* t = o->trace;
  if (t->event_count == o->event_cap) {
    const size_t cap = o->event_cap ? 2 * o->event_cap : 64;
    void* p = cap > (size_t)PTRDIFF_MAX / sizeof *t->events ? NULL : datamunge_realloc(t->events, cap * sizeof *t->events);
    if (!p) return DATAMUNGE_NO_MEMORY;
    t->events = p;
    o->event_cap = cap;
  }
  const datamunge_algorithms_SCCEvent e = {kind, u, v, c};
  t->events[t->event_count++] = e;
  return DATAMUNGE_OK;
}

/** @brief Both passes; @p comp receives n labels. */
static datamunge_status scc_run(int n, const size_t* off, const int* tg, size_t original, scc_observer* o, int* comp) {
  DATAMUNGE_TRY(scc_admit(o, original));
  const size_t nn = (size_t)n;
  const size_t edges = nn ? off[nn] - off[0] : 0;
  const size_t slots = nn ? nn : 1;
  char* vis = datamunge_alloc(slots);
  int* order = datamunge_alloc(slots * sizeof(int));
  int* su = datamunge_alloc(slots * sizeof(int));
  size_t* si = datamunge_alloc(slots * sizeof(size_t));
  size_t* roff = datamunge_alloc((nn + 1) * sizeof(size_t));
  int* radj = datamunge_alloc((edges ? edges : 1) * sizeof(int));
  datamunge_status st = DATAMUNGE_OK;
  size_t norder = 0;
  if (!vis || !order || !su || !si || !roff || !radj) {
    st = DATAMUNGE_NO_MEMORY;
    goto done;
  }
#define SCC_CHECK(expr)                            \
  do {                                             \
    if ((st = (expr)) != DATAMUNGE_OK) goto done;  \
  } while (0)
  memset(vis, 0, slots);
  for (int root = 0; root < n; ++root) {
    if (vis[root]) continue;
    SCC_CHECK(scc_add(&o->work.first_roots, 1));
    SCC_CHECK(scc_event(o, DATAMUNGE_ALGORITHMS_SCC_DISCOVER, root, -1, -1));
    vis[root] = 1;
    size_t top = 0;
    su[top] = root;
    si[top] = 0;
    ++top;
    while (top) {
      const int u = su[top - 1];
      size_t* i = &si[top - 1];
      if (*i < off[u + 1] - off[u]) {
        const int v = tg[off[u] + *i];
        SCC_CHECK(scc_event(o, DATAMUNGE_ALGORITHMS_SCC_FIRST_EDGE, u, v, -1));
        ++*i;
        SCC_CHECK(scc_add(&o->work.first_edge_tests, 1));
        if (!vis[v]) {
          SCC_CHECK(scc_event(o, DATAMUNGE_ALGORITHMS_SCC_DISCOVER, v, -1, -1));
          vis[v] = 1;
          su[top] = v;
          si[top] = 0;
          ++top;
        }
      } else {
        SCC_CHECK(scc_event(o, DATAMUNGE_ALGORITHMS_SCC_FINISH, u, -1, -1));
        order[norder++] = u;
        SCC_CHECK(scc_add(&o->work.finishes, 1));
        --top;
      }
    }
  }
  /* transpose rows: sources in ascending order, entries in original order */
  for (size_t v = 0; v <= nn; ++v) roff[v] = 0;
  for (size_t u = 0; u < nn; ++u)
    for (size_t k = off[u]; k < off[u + 1]; ++k) ++roff[(size_t)tg[k] + 1];
  for (size_t v = 0; v < nn; ++v) roff[v + 1] += roff[v];
  for (size_t v = 0; v < nn; ++v) si[v] = roff[v];
  for (size_t u = 0; u < nn; ++u)
    for (size_t k = off[u]; k < off[u + 1]; ++k) radj[si[tg[k]]++] = (int)u;
  for (size_t v = 0; v < nn; ++v) comp[v] = -1;
  int c = 0;
  for (size_t r = norder; r-- > 0;) {
    const int root = order[r];
    if (comp[root] != -1) continue;
    SCC_CHECK(scc_add(&o->work.second_roots, 1));
    SCC_CHECK(scc_event(o, DATAMUNGE_ALGORITHMS_SCC_ASSIGN, root, -1, c));
    comp[root] = c;
    SCC_CHECK(scc_add(&o->work.assignments, 1));
    size_t top = 0;
    su[top++] = root;
    while (top) {
      const int u = su[--top];
      for (size_t k = roff[u]; k < roff[u + 1]; ++k) {
        const int v = radj[k];
        SCC_CHECK(scc_event(o, DATAMUNGE_ALGORITHMS_SCC_TRANSPOSE_EDGE, u, v, c));
        SCC_CHECK(scc_add(&o->work.second_edge_tests, 1));
        if (comp[v] == -1) {
          SCC_CHECK(scc_event(o, DATAMUNGE_ALGORITHMS_SCC_ASSIGN, v, -1, c));
          comp[v] = c;
          SCC_CHECK(scc_add(&o->work.assignments, 1));
          su[top++] = v;
        }
      }
    }
    ++c;
  }
#undef SCC_CHECK
  if (o->trace) {
    o->trace->transpose_offsets = roff;
    o->trace->transpose_targets = radj;
    o->trace->finish_order = order;
    roff = NULL;
    radj = NULL;
    order = NULL;
  }
done:
  datamunge_free(vis);
  datamunge_free(order);
  datamunge_free(su);
  datamunge_free(si);
  datamunge_free(roff);
  datamunge_free(radj);
  return st;
}

datamunge_status datamunge_algorithms_kosaraju_scc(int n, const size_t* row_offsets, size_t row_count,
                                                   const int* targets, int* component,
                                                   datamunge_algorithms_KosarajuWork* work) {
  size_t original = 0;
  DATAMUNGE_TRY(scc_validate(n, row_offsets, row_count, targets, &original));
  scc_observer o;
  memset(&o, 0, sizeof o);
  DATAMUNGE_TRY(scc_run(n, row_offsets, targets, original, &o, component));
  if (work) *work = o.work;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_kosaraju_trace(int n, const size_t* row_offsets, size_t row_count,
                                                     const int* targets, size_t max_entries,
                                                     datamunge_algorithms_KosarajuTrace* out) {
  memset(out, 0, sizeof *out);
  size_t original = 0;
  DATAMUNGE_TRY(scc_validate(n, row_offsets, row_count, targets, &original));
  out->vertex_count = (size_t)n;
  out->component = datamunge_alloc(n ? (size_t)n * sizeof(int) : 1);
  if (!out->component) return DATAMUNGE_NO_MEMORY;
  scc_observer o;
  memset(&o, 0, sizeof o);
  o.trace = out;
  o.cap = max_entries;
  const datamunge_status st = scc_run(n, row_offsets, targets, original, &o, out->component);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_KosarajuTrace_free(out);
    return st;
  }
  out->work = o.work;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_KosarajuTrace_free(datamunge_algorithms_KosarajuTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->transpose_offsets);
  datamunge_free(trace->transpose_targets);
  datamunge_free(trace->finish_order);
  datamunge_free(trace->component);
  datamunge_free(trace->events);
  memset(trace, 0, sizeof *trace);
}
