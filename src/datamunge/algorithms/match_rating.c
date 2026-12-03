/* Canonical Match Rating Approach codices and comparison with capture. */
#include <datamunge/algorithms/match_rating.h>
#include <datamunge/base/alloc.h>

#include <ctype.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct budget {
  size_t count;
  size_t limit;
} budget;

static datamunge_status admit(budget* b, size_t n) {
  if (n > SIZE_MAX - b->count || (b->limit && (b->count > b->limit || n > b->limit - b->count)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "MRA complete capture");
  b->count += n;
  return DATAMUNGE_OK;
}

static datamunge_status no_memory(void) {
  return (void)datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"), DATAMUNGE_NO_MEMORY;
}

static datamunge_status codex(const char* name, size_t n, datamunge_algorithms_MatchRatingCodexTrace* trace, budget* bud,
                              datamunge_algorithms_MatchRatingCodexAnalysis* out) {
  const size_t start = bud ? bud->count : 0;
  if (trace) {
    DATAMUNGE_TRY(admit(bud, n));
    trace->input = (char*)datamunge_alloc(n + 1);
    if (!trace->input) return no_memory();
    if (n) memcpy(trace->input, name, n);
    trace->input[n] = '\0';
    trace->input_size = n;
    trace->steps = (datamunge_algorithms_MatchRatingCodexStep*)datamunge_alloc(n * sizeof *trace->steps);
    if (!trace->steps) return no_memory();
  }
  out->normalized = (char*)datamunge_alloc(n + 1);
  out->stripped = (char*)datamunge_alloc(n + 1);
  if (!out->normalized || !out->stripped) return no_memory();
  unsigned char previous = 0;
  bool first = true;
  for (size_t i = 0; i < n; ++i) {
    const unsigned char raw = (unsigned char)name[i];
    const bool letter = raw != ' ' && isalpha(raw);
    const unsigned char upper = letter ? (unsigned char)toupper(raw) : 0;
    const unsigned char oldprevious = previous;
    const bool oldfirst = first;
    const size_t before = out->stripped_size;
    bool kept = false;
    if (trace) DATAMUNGE_TRY(admit(bud, 1));
    if (letter) {
      kept = first || ((upper != 'A' && upper != 'E' && upper != 'I' && upper != 'O' && upper != 'U') &&
                       upper != previous);
      if (trace) DATAMUNGE_TRY(admit(bud, kept ? 2 : 1));
      out->normalized[out->normalized_size++] = (char)upper;
      if (kept) out->stripped[out->stripped_size++] = (char)upper;
      previous = upper;
      first = false;
    }
    if (trace) {
      datamunge_algorithms_MatchRatingCodexStep s = {i, raw, letter, upper, oldprevious, oldfirst, kept, before,
                                                     out->stripped_size};
      trace->steps[trace->step_count++] = s;
    }
  }
  out->normalized[out->normalized_size] = '\0';
  out->stripped[out->stripped_size] = '\0';
  const size_t length = out->stripped_size < 6 ? out->stripped_size : 6;
  if (trace) DATAMUNGE_TRY(admit(bud, length));
  if (out->stripped_size > 6) {
    memcpy(out->codex, out->stripped, 3);
    memcpy(out->codex + 3, out->stripped + out->stripped_size - 3, 3);
  } else {
    memcpy(out->codex, out->stripped, out->stripped_size);
  }
  out->codex_size = length;
  out->codex[length] = '\0';
  if (trace) trace->captured_entries = bud->count - start;
  return DATAMUNGE_OK;
}

static datamunge_status compare(const char* a1, size_t n_a, const char* b1, size_t n_b,
                                datamunge_algorithms_MatchRatingTrace* trace, budget* bud,
                                datamunge_algorithms_MatchRatingAnalysis* out) {
  memset(out, 0, sizeof *out);
  memcpy(out->codex_a, a1, n_a);
  memcpy(out->codex_b, b1, n_b);
  const int n = (int)n_a, m = (int)n_b;
  if (abs(n - m) >= 3) return DATAMUNGE_OK;
  out->result.comparable = true;
  const int total = n + m;
  out->result.min_rating = total <= 4 ? 5 : total <= 7 ? 4 : total <= 11 ? 3 : 2;
  size_t ra = 0, rb = 0;
  const size_t forward = n_a < n_b ? n_b : n_a;
  for (size_t i = 0; i < forward; ++i) {
    const unsigned char x = i < n_a ? (unsigned char)a1[i] : 0, y = i < n_b ? (unsigned char)b1[i] : 0;
    const size_t beforea = ra, beforeb = rb;
    const bool equal = x == y;
    if (trace) DATAMUNGE_TRY(admit(bud, 1 + (!equal && x ? 1 : 0) + (!equal && y ? 1 : 0)));
    if (!equal) {
      if (x) out->residual_a[ra++] = (char)x;
      if (y) out->residual_b[rb++] = (char)y;
    }
    if (trace) {
      datamunge_algorithms_MatchRatingCancellation c = {false, i, x, y, equal, beforea, beforeb, ra, rb};
      trace->cancellations[trace->cancellation_count++] = c;
    }
  }
  const size_t backward = ra < rb ? rb : ra;
  for (size_t i = 0; i < backward; ++i) {
    const unsigned char x = i < ra ? (unsigned char)out->residual_a[ra - 1 - i] : 0,
                        y = i < rb ? (unsigned char)out->residual_b[rb - 1 - i] : 0;
    const size_t beforea = (size_t)out->unmatched_a, beforeb = (size_t)out->unmatched_b;
    const bool equal = x == y;
    if (trace) DATAMUNGE_TRY(admit(bud, 1));
    if (!equal) {
      out->unmatched_a += x != 0;
      out->unmatched_b += y != 0;
    }
    if (trace) {
      datamunge_algorithms_MatchRatingCancellation c = {true,    i,       x,
                                                        y,       equal,   beforea,
                                                        beforeb, (size_t)out->unmatched_a, (size_t)out->unmatched_b};
      trace->cancellations[trace->cancellation_count++] = c;
    }
  }
  out->result.similarity = 6 - (out->unmatched_a < out->unmatched_b ? out->unmatched_b : out->unmatched_a);
  out->result.match = out->result.similarity >= out->result.min_rating;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_MatchRatingCodexAnalysis_free(datamunge_algorithms_MatchRatingCodexAnalysis* p) {
  if (!p) return;
  datamunge_free(p->normalized);
  datamunge_free(p->stripped);
  memset(p, 0, sizeof *p);
}

void datamunge_algorithms_MatchRatingCodexTrace_free(datamunge_algorithms_MatchRatingCodexTrace* p) {
  if (!p) return;
  datamunge_free(p->input);
  datamunge_free(p->steps);
  datamunge_algorithms_MatchRatingCodexAnalysis_free(&p->analysis);
  memset(p, 0, sizeof *p);
}

void datamunge_algorithms_MatchRatingTrace_free(datamunge_algorithms_MatchRatingTrace* p) {
  if (!p) return;
  datamunge_algorithms_MatchRatingCodexTrace_free(&p->a);
  datamunge_algorithms_MatchRatingCodexTrace_free(&p->b);
  memset(p, 0, sizeof *p);
}

datamunge_status datamunge_algorithms_match_rating_codex_analyze(const char* name, size_t n,
                                                                 datamunge_algorithms_MatchRatingCodexAnalysis* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = codex(name, n, NULL, NULL, out);
  if (st) datamunge_algorithms_MatchRatingCodexAnalysis_free(out);
  return st;
}

datamunge_status datamunge_algorithms_match_rating_codex_trace(const char* name, size_t n, size_t max_entries,
                                                               datamunge_algorithms_MatchRatingCodexTrace* out) {
  memset(out, 0, sizeof *out);
  budget b = {0, max_entries};
  datamunge_status st = codex(name, n, out, &b, &out->analysis);
  if (st) datamunge_algorithms_MatchRatingCodexTrace_free(out);
  return st;
}

datamunge_status datamunge_algorithms_match_rating_analyze(const char* a, size_t na, const char* b, size_t nb,
                                                           datamunge_algorithms_MatchRatingAnalysis* out) {
  datamunge_algorithms_MatchRatingCodexAnalysis c1, c2;
  memset(&c1, 0, sizeof c1);
  memset(&c2, 0, sizeof c2);
  datamunge_status st = codex(a, na, NULL, NULL, &c1);
  if (!st) st = codex(b, nb, NULL, NULL, &c2);
  if (!st) st = compare(c1.codex, c1.codex_size, c2.codex, c2.codex_size, NULL, NULL, out);
  datamunge_algorithms_MatchRatingCodexAnalysis_free(&c1);
  datamunge_algorithms_MatchRatingCodexAnalysis_free(&c2);
  return st;
}

datamunge_status datamunge_algorithms_match_rating_trace(const char* a, size_t na, const char* b, size_t nb,
                                                         size_t max_entries, datamunge_algorithms_MatchRatingTrace* out) {
  memset(out, 0, sizeof *out);
  budget bud = {0, max_entries};
  datamunge_status st = codex(a, na, &out->a, &bud, &out->a.analysis);
  if (!st) st = codex(b, nb, &out->b, &bud, &out->b.analysis);
  if (!st)
    st = compare(out->a.analysis.codex, out->a.analysis.codex_size, out->b.analysis.codex, out->b.analysis.codex_size,
                 out, &bud, &out->analysis);
  if (st) {
    datamunge_algorithms_MatchRatingTrace_free(out);
    return st;
  }
  out->captured_entries = bud.count;
  return DATAMUNGE_OK;
}

static const datamunge_algorithms_MatchRatingPair demo_pairs[] = {
    {"Byrne", "Boern"},     {"Smith", "Smyth"},         {"Catherine", "Kathryn"}, {"Robert", "Rupert"},
    {"Steven", "Stephen"},  {"Karen", "Caren"},         {"Sean", "Shaun"},        {"Margaret", "Marguerite"},
    {"Alice", "Zachary"},   {"Jackson", "Johnson"},     {"Baker", "Barker"},      {"Nelson", "Wilson"}};

const datamunge_algorithms_MatchRatingPair* datamunge_algorithms_match_rating_demo_pairs(size_t* count) {
  *count = sizeof demo_pairs / sizeof demo_pairs[0];
  return demo_pairs;
}
