/** @file jaro_winkler.c
 *  @brief Greedy byte matching with phase events and checked bounds (jaro_winkler.h). */
#include <datamunge/algorithms/jaro_winkler.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <string.h>

/* libstdc++ vector<JaroWinklerEvent>::max_size() of the C++ API. */
#define EVENTS_MAX ((size_t)PTRDIFF_MAX / 32)

#define INC(x)                                                                         \
  do {                                                                                 \
    if ((x) == SIZE_MAX) {                                                             \
      st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "Jaro count overflow");             \
      goto done;                                                                       \
    }                                                                                  \
    ++(x);                                                                             \
  } while (0)

typedef struct events {
  datamunge_algorithms_JaroWinklerEvent* data;
  size_t size, cap, quota;
} events;

static datamunge_status admit(const events* e) {
  if (e && ((e->quota && e->size >= e->quota) || e->size == EVENTS_MAX))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Jaro actual event cap");
  return DATAMUNGE_OK;
}

static datamunge_status push(events* e, const datamunge_algorithms_JaroWinklerEvent* x) {
  if (!e) return DATAMUNGE_OK;
  if (e->size == e->cap) {
    size_t nc = e->cap ? 2 * e->cap : 64;
    datamunge_algorithms_JaroWinklerEvent* d =
        (datamunge_algorithms_JaroWinklerEvent*)datamunge_realloc(e->data, nc * sizeof(*d));
    if (!d) return datamunge_error(DATAMUNGE_NO_MEMORY, "Jaro: out of memory");
    e->data = d;
    e->cap = nc;
  }
  e->data[e->size++] = *x;
  return DATAMUNGE_OK;
}

static void set_event(datamunge_algorithms_JaroWinklerEvent* e, datamunge_algorithms_JaroWinklerPhase phase, size_t i,
                      size_t j, int occupied, int compared, uint8_t ab, uint8_t bb, int equal) {
  e->phase = phase;
  e->first_index = i;
  e->second_index = j;
  e->occupied = occupied;
  e->compared = compared;
  e->first_byte = ab;
  e->second_byte = bb;
  e->equal = equal;
}

static datamunge_status execute(datamunge_text a, datamunge_text b, double scale,
                                datamunge_algorithms_JaroWinklerOptions options, events* ev, int prefix,
                                datamunge_algorithms_JaroWinklerRun* r) {
  size_t la = a.size, lb = b.size, i;
  char *am = NULL, *bm = NULL;
  datamunge_status st = DATAMUNGE_OK;
  memset(r, 0, sizeof(*r));
  if (prefix && (!isfinite(scale) || scale < 0 || scale > .25))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Winkler finite scale in [0,.25] required");
  if (la > SIZE_MAX - lb || (options.max_total_bytes && la + lb > options.max_total_bytes))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Jaro complete input bytes");
  if (la == 0 || lb == 0) {
    r->jaro = r->winkler = la == 0 && lb == 0 ? 1 : 0;
    return DATAMUNGE_OK;
  }
  r->window = (la < lb ? lb : la) / 2;
  if (r->window) --r->window;
  am = (char*)datamunge_calloc(la, 1);
  bm = (char*)datamunge_calloc(lb, 1);
  if (!am || !bm) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "Jaro: out of memory");
    goto done;
  }
  for (i = 0; i < la; ++i) {
    const size_t lo = i > r->window ? i - r->window : 0;
    const size_t hi = i >= lb || r->window >= lb - i - 1 ? lb : i + r->window + 1;
    size_t j;
    for (j = lo; j < hi; ++j) {
      datamunge_algorithms_JaroWinklerEvent event;
      if ((st = admit(ev)) != DATAMUNGE_OK) goto done;
      INC(r->work.candidate_slots);
      set_event(&event, DATAMUNGE_ALGORITHMS_JARO_WINKLER_CANDIDATE, i, j, bm[j] != 0, 0, 0, 0, 0);
      if (!event.occupied) {
        INC(r->work.candidate_byte_tests);
        event.compared = 1;
        event.first_byte = (uint8_t)a.data[i];
        event.second_byte = (uint8_t)b.data[j];
        event.equal = event.first_byte == event.second_byte;
        if (event.equal) {
          am[i] = 1;
          bm[j] = 1;
          ++r->matches;
        }
      }
      if ((st = push(ev, &event)) != DATAMUNGE_OK) goto done;
      if (event.compared && event.equal) break;
    }
  }
  if (r->matches) {
    size_t k = 0;
    double m;
    for (i = 0; i < la; ++i) {
      uint8_t ac, bc;
      int equal;
      datamunge_algorithms_JaroWinklerEvent event;
      if (!am[i]) continue;
      while (k < lb && !bm[k]) ++k;
      if (k == lb) {
        st = datamunge_error(DATAMUNGE_LOGIC_ERROR, "Jaro matched-count invariant");
        goto done;
      }
      if ((st = admit(ev)) != DATAMUNGE_OK) goto done;
      INC(r->work.order_byte_tests);
      ac = (uint8_t)a.data[i];
      bc = (uint8_t)b.data[k];
      equal = ac == bc;
      if (!equal) ++r->order_mismatches;
      set_event(&event, DATAMUNGE_ALGORITHMS_JARO_WINKLER_ORDER, i, k, 0, 1, ac, bc, equal);
      if ((st = push(ev, &event)) != DATAMUNGE_OK) goto done;
      ++k;
    }
    m = (double)r->matches;
    r->jaro = (m / (double)la + m / (double)lb + (m - (double)r->order_mismatches / 2.0) / m) / 3.0;
  }
  if (prefix) {
    size_t limit = la < lb ? la : lb;
    if (4 < limit) limit = 4;
    while (r->prefix < limit) {
      const size_t p = r->prefix;
      uint8_t ac, bc;
      int equal;
      datamunge_algorithms_JaroWinklerEvent event;
      if ((st = admit(ev)) != DATAMUNGE_OK) goto done;
      INC(r->work.prefix_byte_tests);
      ac = (uint8_t)a.data[p];
      bc = (uint8_t)b.data[p];
      equal = ac == bc;
      set_event(&event, DATAMUNGE_ALGORITHMS_JARO_WINKLER_PREFIX, p, p, 0, 1, ac, bc, equal);
      if ((st = push(ev, &event)) != DATAMUNGE_OK) goto done;
      if (!equal) break;
      ++r->prefix;
    }
    r->winkler = r->jaro + (double)r->prefix * scale * (1.0 - r->jaro);
  } else
    r->winkler = r->jaro;
done:
  datamunge_free(am);
  datamunge_free(bm);
  return st;
}

static const datamunge_algorithms_JaroWinklerOptions no_caps = {0, 0};

datamunge_status datamunge_algorithms_jaro_similarity(datamunge_text a, datamunge_text b, double* out) {
  datamunge_algorithms_JaroWinklerRun r;
  DATAMUNGE_TRY(execute(a, b, 0, no_caps, NULL, 0, &r));
  *out = r.jaro;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_jaro_winkler_similarity(datamunge_text a, datamunge_text b, double prefix_scale,
                                                              double* out) {
  datamunge_algorithms_JaroWinklerRun r;
  DATAMUNGE_TRY(execute(a, b, prefix_scale, no_caps, NULL, 1, &r));
  *out = r.winkler;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_jaro_winkler_run(datamunge_text a, datamunge_text b, double prefix_scale,
                                                       datamunge_algorithms_JaroWinklerOptions options,
                                                       datamunge_algorithms_JaroWinklerRun* out) {
  datamunge_algorithms_JaroWinklerRun r;
  DATAMUNGE_TRY(execute(a, b, prefix_scale, options, NULL, 1, &r));
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_jaro_winkler_trace(datamunge_text a, datamunge_text b, double prefix_scale,
                                                         datamunge_algorithms_JaroWinklerOptions options,
                                                         datamunge_algorithms_JaroWinklerTrace* out) {
  events ev;
  datamunge_status st;
  memset(out, 0, sizeof(*out));
  ev.data = NULL;
  ev.size = 0;
  ev.cap = 0;
  ev.quota = options.max_events;
  st = execute(a, b, prefix_scale, options, &ev, 1, &out->run);
  if (st == DATAMUNGE_OK) st = datamunge_text_dup(a, &out->first);
  if (st == DATAMUNGE_OK) st = datamunge_text_dup(b, &out->second);
  out->first_size = a.size;
  out->second_size = b.size;
  out->events = ev.data;
  out->event_count = ev.size;
  if (st != DATAMUNGE_OK) datamunge_algorithms_JaroWinklerTrace_free(out);
  return st;
}

void datamunge_algorithms_JaroWinklerTrace_free(datamunge_algorithms_JaroWinklerTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->first);
  datamunge_free(trace->second);
  datamunge_free(trace->events);
  memset(trace, 0, sizeof(*trace));
}
