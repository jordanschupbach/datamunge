/** @file wildcard.c
 *  @brief Shared last-star matcher, work counters, transition traces, prefix DP and its plot
 *         (C port of the C++ wildcard.cpp). */

#include <datamunge/algorithms/wildcard.h>

#include <datamunge/base/alloc.h>

#include <stdint.h>

const char* datamunge_algorithms_wildcard_action_name(datamunge_algorithms_WildcardAction action) {
  switch (action) {
    case DATAMUNGE_ALGORITHMS_WILDCARD_STAR_EMPTY: return "star-empty";
    case DATAMUNGE_ALGORITHMS_WILDCARD_QUESTION: return "question";
    case DATAMUNGE_ALGORITHMS_WILDCARD_LITERAL: return "literal";
    case DATAMUNGE_ALGORITHMS_WILDCARD_EXPAND_STAR: return "expand-star";
    case DATAMUNGE_ALGORITHMS_WILDCARD_REJECT: return "reject";
    case DATAMUNGE_ALGORITHMS_WILDCARD_TRAILING_STAR: return "trailing-star";
    case DATAMUNGE_ALGORITHMS_WILDCARD_ACCEPT: return "accept";
    case DATAMUNGE_ALGORITHMS_WILDCARD_REJECT_END: return "reject-end";
  }
  return "";
}

/* Trace storage of one scan. */
typedef struct trace {
  datamunge_algorithms_WildcardEvent* events;
  size_t count, capacity, max_events;
} trace;

typedef struct scan {
  size_t i, j, star, mark;
  datamunge_algorithms_WildcardMatchStats r;
  trace* t; /* NULL: no recording */
} scan;

static datamunge_status emit(scan* s, datamunge_algorithms_WildcardAction action, size_t before_i, size_t before_j) {
  trace* t = s->t;
  datamunge_algorithms_WildcardEvent* e;
  if (!t) return DATAMUNGE_OK;
  if (t->count >= t->max_events)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "wildcard_match_trace: event budget exceeded");
  if (t->count == t->capacity) {
    const size_t cap = t->capacity ? 2 * t->capacity : 16;
    datamunge_algorithms_WildcardEvent* grown =
        (datamunge_algorithms_WildcardEvent*)datamunge_realloc(t->events, cap * sizeof *grown);
    if (!grown) return datamunge_error(DATAMUNGE_NO_MEMORY, "wildcard_match_trace: out of memory");
    t->events = grown, t->capacity = cap;
  }
  e = &t->events[t->count++];
  e->action = action, e->before_i = before_i, e->before_j = before_j, e->after_i = s->i, e->after_j = s->j;
  e->star = s->star, e->mark = s->mark, e->literal_tests = s->r.literal_tests;
  return DATAMUNGE_OK;
}

/* The canonical greedy last-star scan; counters are always kept (they cost nothing). */
static datamunge_status run(datamunge_text text, datamunge_text pattern, scan* s) {
  const unsigned char *tx = (const unsigned char*)text.data, *pt = (const unsigned char*)pattern.data;
  const size_t n = text.size, m = pattern.size;
  s->i = 0, s->j = 0, s->star = SIZE_MAX, s->mark = 0;
  s->r.matched = false, s->r.steps = 0, s->r.literal_tests = 0, s->r.question_matches = 0, s->r.star_steps = 0,
  s->r.retries = 0;
  while (s->i < n) {
    const size_t before_i = s->i, before_j = s->j;
    bool equal = false;
    ++s->r.steps;
    if (s->j < m && pt[s->j] == '*') {
      s->star = s->j;
      s->mark = s->i;
      ++s->j;
      ++s->r.star_steps;
      DATAMUNGE_TRY(emit(s, DATAMUNGE_ALGORITHMS_WILDCARD_STAR_EMPTY, before_i, before_j));
      continue;
    }
    if (s->j < m) {
      if (pt[s->j] == '?') equal = true;
      else {
        ++s->r.literal_tests;
        equal = pt[s->j] == tx[s->i];
      }
    }
    if (equal) {
      const bool question = pt[s->j] == '?';
      ++s->i;
      ++s->j;
      if (question) ++s->r.question_matches;
      DATAMUNGE_TRY(emit(s, question ? DATAMUNGE_ALGORITHMS_WILDCARD_QUESTION : DATAMUNGE_ALGORITHMS_WILDCARD_LITERAL,
                         before_i, before_j));
    } else if (s->star != SIZE_MAX) {
      s->j = s->star + 1;
      s->i = ++s->mark;
      ++s->r.retries;
      DATAMUNGE_TRY(emit(s, DATAMUNGE_ALGORITHMS_WILDCARD_EXPAND_STAR, before_i, before_j));
    } else {
      return emit(s, DATAMUNGE_ALGORITHMS_WILDCARD_REJECT, before_i, before_j);
    }
  }
  while (s->j < m && pt[s->j] == '*') {
    const size_t before_j = s->j;
    ++s->j;
    ++s->r.steps;
    ++s->r.star_steps;
    DATAMUNGE_TRY(emit(s, DATAMUNGE_ALGORITHMS_WILDCARD_TRAILING_STAR, s->i, before_j));
  }
  s->r.matched = s->j == m;
  return emit(s, s->r.matched ? DATAMUNGE_ALGORITHMS_WILDCARD_ACCEPT : DATAMUNGE_ALGORITHMS_WILDCARD_REJECT_END, s->i,
              s->j);
}

bool datamunge_algorithms_wildcard_match(datamunge_text text, datamunge_text pattern) {
  scan s;
  s.t = NULL;
  (void)run(text, pattern, &s);
  return s.r.matched;
}

void datamunge_algorithms_wildcard_match_stats(datamunge_text text, datamunge_text pattern,
                                              datamunge_algorithms_WildcardMatchStats* out) {
  scan s;
  s.t = NULL;
  (void)run(text, pattern, &s);
  *out = s.r;
}

datamunge_status datamunge_algorithms_wildcard_match_trace(datamunge_text text, datamunge_text pattern,
                                                          size_t max_events, datamunge_algorithms_WildcardEvent** out,
                                                          size_t* count) {
  trace t = {NULL, 0, 0, 0};
  scan s;
  datamunge_status st;
  *out = NULL, *count = 0;
  if (max_events == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "wildcard_match_trace: zero event budget");
  t.max_events = max_events;
  s.t = &t;
  st = run(text, pattern, &s);
  if (st != DATAMUNGE_OK) {
    datamunge_free(t.events);
    return st;
  }
  *out = t.events, *count = t.count;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_wildcard_dp_table(datamunge_text text, datamunge_text pattern,
                                                       size_t max_cells, unsigned char** out, size_t* cells) {
  const unsigned char *tx = (const unsigned char*)text.data, *pt = (const unsigned char*)pattern.data;
  const size_t n = text.size, m = pattern.size, stride = m + 1;
  unsigned char* r;
  size_t i, j, total;
  *out = NULL, *cells = 0;
  if (max_cells == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "wildcard_dp_table: zero cell budget");
  if (n == SIZE_MAX || m == SIZE_MAX || n + 1 > max_cells / (m + 1))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "wildcard_dp_table: cell budget exceeded");
  total = (n + 1) * (m + 1);
  r = (unsigned char*)datamunge_calloc(total, 1);
  if (!r) return datamunge_error(DATAMUNGE_NO_MEMORY, "wildcard_dp_table: out of memory");
  r[0] = 1;
  for (j = 1; j <= m; ++j) r[j] = pt[j - 1] == '*' && r[j - 1];
  for (i = 1; i <= n; ++i)
    for (j = 1; j <= m; ++j) {
      if (pt[j - 1] == '*') r[i * stride + j] = r[i * stride + j - 1] || r[(i - 1) * stride + j];
      else if (pt[j - 1] == '?' || pt[j - 1] == tx[i - 1]) r[i * stride + j] = r[(i - 1) * stride + j - 1];
    }
  *out = r, *cells = total;
  return DATAMUNGE_OK;
}

/* Visible ASCII, "space", or "0x%02x" for other bytes (no UTF-8 decoding). */
static datamunge_text byte_label(unsigned char byte, char* buf, size_t size) {
  if (byte == ' ') return datamunge_text_of("space");
  if (byte >= 33 && byte <= 126) {
    buf[0] = (char)byte, buf[1] = '\0';
    return datamunge_text_n(buf, 1);
  }
  datamunge_text_snprintf(buf, size, "0x%02x", (unsigned)byte);
  return datamunge_text_of(buf);
}

datamunge_status datamunge_algorithms_wildcard_dp_plot(datamunge_plot_PlotBuilder* p, datamunge_text text,
                                                      datamunge_text pattern, size_t max_cells) {
  static const datamunge_plot_RGB no_c = {203, 213, 225, 1.0}, yes_c = {22, 163, 74, 1.0},
                                  gold = {202, 138, 4, 1.0}, red = {220, 38, 38, 1.0}, pat_c = {37, 99, 235, 1.0},
                                  txt_c = {100, 116, 139, 1.0};
  const size_t n = text.size, m = pattern.size;
  unsigned char* r = NULL;
  double *buf = NULL, *yes_x, *yes_y, *no_x, *no_y;
  size_t cells, ny = 0, nn = 0, a, b, k;
  datamunge_status st;
  char lab[8];
  DATAMUNGE_TRY(datamunge_algorithms_wildcard_dp_table(text, pattern, max_cells, &r, &cells));
  buf = (double*)datamunge_alloc(4 * cells * sizeof *buf);
  if (!buf) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "wildcard_dp_plot: out of memory");
    goto done;
  }
  yes_x = buf, yes_y = yes_x + cells, no_x = yes_y + cells, no_y = no_x + cells;
  for (k = 0, a = 0; a <= n; ++a)
    for (b = 0; b <= m; ++b, ++k) {
      if (r[k]) yes_x[ny] = (double)b, yes_y[ny++] = -(double)a;
      else no_x[nn] = (double)b, no_y[nn++] = -(double)a;
    }
#define CHECK(expr)                    \
  do {                                 \
    st = (expr);                       \
    if (st != DATAMUNGE_OK) goto done; \
  } while (0)
  CHECK(datamunge_plot_points(p, no_x, nn, no_y, nn, datamunge_text_n(NULL, 0), no_c, 5));
  CHECK(datamunge_plot_points(p, yes_x, ny, yes_y, ny, datamunge_text_n(NULL, 0), yes_c, 6));
  {
    const double fx = (double)m, fy = -(double)n;
    CHECK(datamunge_plot_points(p, &fx, 1, &fy, 1, datamunge_text_n(NULL, 0), r[cells - 1] ? gold : red, 10));
  }
  for (b = 0; b < m; ++b)
    CHECK(datamunge_plot_text(p, (double)(b + 1), 0.8, byte_label((unsigned char)pattern.data[b], lab, sizeof lab),
                              pat_c, 11, 0.5));
  for (a = 0; a < n; ++a)
    CHECK(datamunge_plot_text(p, -0.8, -(double)(a + 1), byte_label((unsigned char)text.data[a], lab, sizeof lab),
                              txt_c, 10, 0.5));
  CHECK(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), -1.6, (double)m + 0.6));
  CHECK(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), -(double)n - 0.6, 1.6));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("pattern prefix (bytes)")));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("text prefix (bytes, downwards)")));
  datamunge_plot_settings(p)->show_grid = false;
#undef CHECK
  st = DATAMUNGE_OK;
done:
  datamunge_free(r);
  datamunge_free(buf);
  return st;
}

void datamunge_algorithms_wildcard_summary(const datamunge_text* texts, size_t n, datamunge_text pattern,
                                          datamunge_algorithms_WildcardSummary* out) {
  size_t i;
  out->evaluated = 0, out->matches = 0, out->text_bytes = 0, out->steps = 0, out->literal_tests = 0, out->retries = 0;
  for (i = 0; i < n; ++i) {
    datamunge_algorithms_WildcardMatchStats r;
    datamunge_algorithms_wildcard_match_stats(texts[i], pattern, &r);
    ++out->evaluated;
    out->matches += r.matched;
    out->text_bytes += texts[i].size;
    out->steps += r.steps;
    out->literal_tests += r.literal_tests;
    out->retries += r.retries;
  }
}
