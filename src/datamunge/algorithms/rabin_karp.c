/** @file rabin_karp.c
 *  @brief Checked bytewise rolling-hash matcher (see rabin_karp.h). */
#include <datamunge/algorithms/rabin_karp.h>
#include <datamunge/base/alloc.h>
#include <string.h>

static datamunge_status rk_oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "rabin_karp: out of memory"); }

typedef struct rk_state {
  const datamunge_algorithms_RabinKarpOptions* o;
  bool capture;
  datamunge_algorithms_RabinKarpResult* r;
  size_t match_cap, window_cap;
} rk_state;

static datamunge_status rk_grow(void** p, size_t* cap, size_t need, size_t elem) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t grow = *cap ? *cap : 16;
  while (grow < need) {
    if (grow > SIZE_MAX / 2) return rk_oom();
    grow *= 2;
  }
  if (grow > SIZE_MAX / elem) return rk_oom();
  void* q = datamunge_realloc(*p, grow * elem);
  if (!q) return rk_oom();
  *p = q;
  *cap = grow;
  return DATAMUNGE_OK;
}

static datamunge_status rk_tick(rk_state* s, size_t* counter) {
  if (s->r->operations == SIZE_MAX || (s->o->max_operations && s->r->operations >= s->o->max_operations))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "rabin_karp: work policy");
  ++s->r->operations;
  ++*counter;
  return DATAMUNGE_OK;
}

static datamunge_status rk_admit(rk_state* s) {
  if (s->capture && s->o->max_trace_entries && s->r->window_count >= s->o->max_trace_entries)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "rabin_karp: window history policy");
  return rk_tick(s, &s->r->visited_windows);
}

static datamunge_status rk_match(rk_state* s, size_t i) {
  datamunge_algorithms_RabinKarpResult* r = s->r;
  DATAMUNGE_TRY(rk_grow((void**)&r->matches, &s->match_cap, r->match_count + 1, sizeof *r->matches));
  r->matches[r->match_count++] = i;
  return DATAMUNGE_OK;
}

static datamunge_status rk_window(rk_state* s, size_t start, uint64_t hash, bool candidate, bool matched,
                                  size_t compared) {
  if (!s->capture) return DATAMUNGE_OK;
  datamunge_algorithms_RabinKarpResult* r = s->r;
  DATAMUNGE_TRY(rk_grow((void**)&r->windows, &s->window_cap, r->window_count + 1, sizeof *r->windows));
  datamunge_algorithms_RabinKarpWindow* w = &r->windows[r->window_count++];
  w->start = start;
  w->hash = hash;
  w->candidate = candidate;
  w->matched = matched;
  w->compared_bytes = compared;
  return DATAMUNGE_OK;
}

static datamunge_status rk_solve(rk_state* s, const unsigned char* text, size_t n, const unsigned char* pattern,
                                 size_t m) {
  const datamunge_algorithms_RabinKarpOptions* o = s->o;
  datamunge_algorithms_RabinKarpResult* r = s->r;
  if (m == 0) {
    if (n == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "rabin_karp: position capacity");
    for (size_t i = 0;; ++i) {
      DATAMUNGE_TRY(rk_admit(s));
      DATAMUNGE_TRY(rk_match(s, i));
      DATAMUNGE_TRY(rk_window(s, i, 0, true, true, 0));
      if (i == n) break;
    }
    return DATAMUNGE_OK;
  }
  if (m > n) return DATAMUNGE_OK;
  r->high = 1;
  for (size_t i = 1; i < m; ++i) {
    DATAMUNGE_TRY(rk_tick(s, &r->hash_updates));
    r->high = r->high * o->base % o->modulus;
  }
  uint64_t hash = 0;
  for (size_t i = 0; i < m; ++i) {
    DATAMUNGE_TRY(rk_tick(s, &r->hash_updates));
    r->pattern_hash = (r->pattern_hash * o->base + pattern[i]) % o->modulus;
    DATAMUNGE_TRY(rk_tick(s, &r->hash_updates));
    hash = (hash * o->base + text[i]) % o->modulus;
  }
  for (size_t start = 0;; ++start) {
    DATAMUNGE_TRY(rk_admit(s));
    const bool candidate = hash == r->pattern_hash;
    bool match = candidate;
    size_t compared = 0;
    if (candidate)
      for (size_t i = 0; i < m; ++i) {
        DATAMUNGE_TRY(rk_tick(s, &r->compared_bytes));
        ++compared;
        if (text[start + i] != pattern[i]) {
          match = false;
          break;
        }
      }
    if (match) DATAMUNGE_TRY(rk_match(s, start));
    DATAMUNGE_TRY(rk_window(s, start, hash, candidate, match, compared));
    if (start == n - m) break;
    DATAMUNGE_TRY(rk_tick(s, &r->hash_updates));
    const uint64_t leading = text[start], incoming = text[start + m];
    hash = (hash + o->modulus - leading * r->high % o->modulus) % o->modulus;
    hash = (hash * o->base + incoming) % o->modulus;
  }
  return DATAMUNGE_OK;
}

void datamunge_algorithms_RabinKarpResult_free(datamunge_algorithms_RabinKarpResult* result) {
  if (!result) return;
  datamunge_free(result->matches);
  datamunge_free(result->windows);
  memset(result, 0, sizeof *result);
}

datamunge_status datamunge_algorithms_rabin_karp(const char* text, size_t text_len, const char* pattern,
                                                 size_t pattern_len,
                                                 const datamunge_algorithms_RabinKarpOptions* options, bool capture,
                                                 datamunge_algorithms_RabinKarpResult* out) {
  memset(out, 0, sizeof *out);
  if (options->modulus < 2 || options->base == 0 || options->base >= options->modulus)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rabin_karp: hash parameters");
  rk_state s = {options, capture, out, 0, 0};
  const datamunge_status st =
      rk_solve(&s, (const unsigned char*)text, text_len, (const unsigned char*)pattern, pattern_len);
  if (st != DATAMUNGE_OK) datamunge_algorithms_RabinKarpResult_free(out);
  return st;
}
