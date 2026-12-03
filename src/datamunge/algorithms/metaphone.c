/* Canonical Metaphone producer with optional rule capture. */
#include <datamunge/algorithms/metaphone.h>
#include <datamunge/base/alloc.h>

#include <ctype.h>
#include <stdint.h>
#include <string.h>

typedef struct budget {
  size_t count;
  size_t limit;
} budget;

static datamunge_status admit(budget* b, size_t n) {
  if (n > SIZE_MAX - b->count || (b->limit && (b->count > b->limit || n > b->limit - b->count)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Metaphone complete capture");
  b->count += n;
  return DATAMUNGE_OK;
}

static datamunge_status no_memory(void) {
  return (void)datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"), DATAMUNGE_NO_MEMORY;
}

static bool lower_in(const char* set, char ch) { return ch != '\0' && strchr(set, ch) != NULL; }

typedef struct context {
  datamunge_algorithms_MetaphoneTrace* trace;
  budget* bud;
  const char* out;
  size_t step_cap;
} context;

static datamunge_status record(context* cx, size_t begin, size_t end, char c, char nx, char nnx, bool has_next,
                               bool has_next2, const char* rule, size_t before, size_t after) {
  DATAMUNGE_TRY(admit(cx->bud, 1));
  DATAMUNGE_TRY(admit(cx->bud, after - before));
  datamunge_algorithms_MetaphoneTrace* t = cx->trace;
  if (t->step_count == cx->step_cap) {
    const size_t nc = cx->step_cap ? 2 * cx->step_cap : 16;
    if (nc > SIZE_MAX / sizeof *t->steps) return no_memory();
    void* p = datamunge_realloc(t->steps, nc * sizeof *t->steps);
    if (!p) return no_memory();
    t->steps = (datamunge_algorithms_MetaphoneStep*)p;
    cx->step_cap = nc;
  }
  datamunge_algorithms_MetaphoneStep s;
  memset(&s, 0, sizeof s);
  s.begin = begin;
  s.end = end;
  s.current = (unsigned char)c;
  s.next = (unsigned char)nx;
  s.next2 = (unsigned char)nnx;
  s.has_next = has_next;
  s.has_next2 = has_next2;
  s.rule = rule;
  s.emitted_size = after - before;
  memcpy(s.emitted, cx->out + before, after - before);
  s.emitted[after - before] = '\0';
  s.output_before = before;
  s.output_after = after;
  t->steps[t->step_count++] = s;
  return DATAMUNGE_OK;
}

static datamunge_status produce(const char* name, size_t nn, datamunge_algorithms_MetaphoneTrace* trace, budget* bud,
                                datamunge_algorithms_MetaphoneAnalysis* analysis) {
  if (trace) {
    DATAMUNGE_TRY(admit(bud, nn));
    trace->input = (char*)datamunge_alloc(nn + 1);
    if (!trace->input) return no_memory();
    if (nn) memcpy(trace->input, name, nn);
    trace->input[nn] = '\0';
    trace->input_size = nn;
  }
  char* s = (char*)datamunge_alloc(nn + 1);
  if (!s) return no_memory();
  analysis->normalized = s;
  for (size_t i = 0; i < nn; ++i) s[i] = (char)tolower((unsigned char)name[i]);
  size_t n = nn;
  static const char* const onsets[] = {"kn", "gn", "pn", "wr", "ae"};
  for (size_t o = 0; o < 5; ++o)
    if (n >= 2 && memcmp(s, onsets[o], 2) == 0) {
      memmove(s, s + 1, n - 1);
      --n;
      analysis->onset_removed = 1;
      break;
    }
  s[n] = '\0';
  analysis->normalized_size = n;
  if (n > (SIZE_MAX - 1) / 2) return no_memory();
  char* out = (char*)datamunge_alloc(2 * n + 1);
  if (!out) return no_memory();
  analysis->key = out;
  size_t len = 0;
  if (trace) DATAMUNGE_TRY(admit(bud, n));
  context cx = {trace, bud, out, 0};
  for (size_t i = 0; i < n; ++i) {
    const size_t start = i, before = len;
    const char* rule = "unhandled byte";
    const char c = s[i];
    const char nx = (i + 1 < n) ? s[i + 1] : '\0';
    const char nnx = (i + 2 < n) ? s[i + 2] : '\0';
    if (c == nx && c != 'c') {
      ++analysis->iterations;
      ++analysis->consumed;
      if (trace) DATAMUNGE_TRY(record(&cx, start, i + 1, c, nx, nnx, i + 1 < n, i + 2 < n, "duplicate", before, len));
      continue;
    }
    if (lower_in("aeiou", c)) {
      rule = "vowel context";
      if (i == 0 || s[i - 1] == ' ') out[len++] = c;
    } else if (c == 'b') {
      rule = "letter b context";
      if (!(i != 0 && s[i - 1] == 'm' && nx == '\0')) out[len++] = 'b';
    } else if (c == 'c') {
      rule = "letter c context";
      if ((nx == 'i' && nnx == 'a') || nx == 'h') {
        out[len++] = 'x';
        ++i;
      } else if (lower_in("iey", nx)) {
        out[len++] = 's';
        ++i;
      } else {
        out[len++] = 'k';
      }
    } else if (c == 'd') {
      rule = "letter d context";
      if (nx == 'g' && lower_in("iey", nnx)) {
        out[len++] = 'j';
        i += 2;
      } else {
        out[len++] = 't';
      }
    } else if (lower_in("fjlmnr", c)) {
      rule = "direct consonant";
      out[len++] = c;
    } else if (c == 'g') {
      rule = "letter g context";
      if (lower_in("iey", nx)) {
        out[len++] = 'j';
      } else if (nx == 'h' && nnx != '\0' && !lower_in("aeiou", nnx)) {
        ++i;
      } else if (nx == 'n' && nnx == '\0') {
        ++i;
      } else {
        out[len++] = 'k';
      }
    } else if (c == 'h') {
      rule = "letter h context";
      if (i == 0 || lower_in("aeiou", nx) || !lower_in("aeiou", s[i - 1])) out[len++] = 'h';
    } else if (c == 'k') {
      rule = "letter k context";
      if (i == 0 || s[i - 1] != 'c') out[len++] = 'k';
    } else if (c == 'p') {
      rule = "letter p context";
      if (nx == 'h') {
        out[len++] = 'f';
        ++i;
      } else {
        out[len++] = 'p';
      }
    } else if (c == 'q') {
      rule = "letter q context";
      out[len++] = 'k';
    } else if (c == 's') {
      rule = "letter s context";
      if (nx == 'h') {
        out[len++] = 'x';
        ++i;
      } else if (nx == 'i' && (nnx == 'o' || nnx == 'a')) {
        out[len++] = 'x';
        i += 2;
      } else {
        out[len++] = 's';
      }
    } else if (c == 't') {
      rule = "letter t context";
      if (nx == 'i' && (nnx == 'o' || nnx == 'a')) {
        out[len++] = 'x';
      } else if (nx == 'h') {
        out[len++] = '0';
        ++i;
      } else if (nx != 'c' || nnx != 'h') {
        out[len++] = 't';
      }
    } else if (c == 'v') {
      rule = "letter v context";
      out[len++] = 'f';
    } else if (c == 'w') {
      rule = "letter w context";
      if (i == 0 && nx == 'h') {
        ++i;
        out[len++] = 'w';
      } else if (lower_in("aeiou", nx)) {
        out[len++] = 'w';
      }
    } else if (c == 'x') {
      rule = "letter x context";
      if (i == 0) {
        if (nx == 'h' || (nx == 'i' && (nnx == 'o' || nnx == 'a'))) out[len++] = 'x';
        else out[len++] = 's';
      } else {
        out[len++] = 'k';
        out[len++] = 's';
      }
    } else if (c == 'y') {
      rule = "letter y context";
      if (lower_in("aeiou", nx)) out[len++] = 'y';
    } else if (c == 'z') {
      rule = "letter z context";
      out[len++] = 's';
    } else if (c == ' ') {
      rule = "space context";
      if (len && out[len - 1] != ' ') out[len++] = ' ';
    }
    ++analysis->iterations;
    analysis->consumed += i + 1 - start;
    if (trace) DATAMUNGE_TRY(record(&cx, start, i + 1, c, nx, nnx, start + 1 < n, start + 2 < n, rule, before, len));
  }
  if (trace) DATAMUNGE_TRY(admit(bud, len));
  for (size_t k = 0; k < len; ++k) out[k] = (char)toupper((unsigned char)out[k]);
  out[len] = '\0';
  analysis->key_size = len;
  analysis->emitted = len;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_MetaphoneAnalysis_free(datamunge_algorithms_MetaphoneAnalysis* p) {
  if (!p) return;
  datamunge_free(p->normalized);
  datamunge_free(p->key);
  memset(p, 0, sizeof *p);
}

void datamunge_algorithms_MetaphoneTrace_free(datamunge_algorithms_MetaphoneTrace* p) {
  if (!p) return;
  datamunge_free(p->input);
  datamunge_free(p->steps);
  datamunge_algorithms_MetaphoneAnalysis_free(&p->analysis);
  memset(p, 0, sizeof *p);
}

datamunge_status datamunge_algorithms_metaphone_analyze(const char* name, size_t n,
                                                        datamunge_algorithms_MetaphoneAnalysis* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = produce(name, n, NULL, NULL, out);
  if (st) datamunge_algorithms_MetaphoneAnalysis_free(out);
  return st;
}

datamunge_status datamunge_algorithms_metaphone_trace(const char* name, size_t n, size_t max_entries,
                                                      datamunge_algorithms_MetaphoneTrace* out) {
  memset(out, 0, sizeof *out);
  budget b = {0, max_entries};
  datamunge_status st = produce(name, n, out, &b, &out->analysis);
  if (st) {
    datamunge_algorithms_MetaphoneTrace_free(out);
    return st;
  }
  out->captured_entries = b.count;
  return DATAMUNGE_OK;
}

static const char* const demo_words[] = {"Knight", "Wright",   "Thompson",   "Xavier",    "sign",  "eight",
                                         "comb",   "Pneumonia", "psychology", "Wednesday", "Gnome", "phlegm"};

const char* const* datamunge_algorithms_metaphone_demo_words(size_t* count) {
  *count = sizeof demo_words / sizeof demo_words[0];
  return demo_words;
}
