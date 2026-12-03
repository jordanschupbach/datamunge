/* Shared bounded-residue Luhn producer and exhaustive error controls. */
#include <datamunge/algorithms/luhn.h>
#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <string.h>

static datamunge_status validate(const char* digits, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    const unsigned char c = (unsigned char)digits[i];
    if (c < '0' || c > '9')
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Luhn: only ASCII decimal bytes are accepted");
  }
  return DATAMUNGE_OK;
}

static datamunge_status add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return (void)datamunge_error(DATAMUNGE_LENGTH_ERROR, "Luhn: count overflow"), DATAMUNGE_LENGTH_ERROR;
  *out = a + b;
  return DATAMUNGE_OK;
}

static datamunge_status multiply(size_t a, size_t b, size_t* out) {
  if (a && b > SIZE_MAX / a) return (void)datamunge_error(DATAMUNGE_LENGTH_ERROR, "Luhn: count overflow"), DATAMUNGE_LENGTH_ERROR;
  *out = a * b;
  return DATAMUNGE_OK;
}

static char* dup_bytes(const char* s, size_t n) {
  char* p = (char*)datamunge_alloc(n + 1);
  if (!p) return NULL;
  if (n) memcpy(p, s, n);
  p[n] = '\0';
  return p;
}

static datamunge_status produce(const char* digits, size_t n, int mode, datamunge_algorithms_LuhnTrace* trace,
                                size_t quota, datamunge_algorithms_LuhnAnalysis* res) {
  if (mode != DATAMUNGE_ALGORITHMS_LUHN_FULL && mode != DATAMUNGE_ALGORITHMS_LUHN_PAYLOAD)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Luhn: invalid mode");
  DATAMUNGE_TRY(validate(digits, n));
  if (trace) {
    size_t entries = 0;
    DATAMUNGE_TRY(multiply(n, 2, &entries));
    if (quota && entries > quota) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Luhn: trace quota");
    trace->captured_entries = entries;
    trace->input = dup_bytes(digits, n);
    trace->steps = (datamunge_algorithms_LuhnStep*)datamunge_alloc(n * sizeof *trace->steps);
    if (!trace->input || !trace->steps) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    trace->input_size = n;
  }
  datamunge_algorithms_LuhnAnalysis out;
  memset(&out, 0, sizeof out);
  out.mode = mode;
  out.digits = n;
  out.check_digit = -1;
  bool doubled = mode == DATAMUNGE_ALGORITHMS_LUHN_PAYLOAD;
  for (size_t i = n; i-- > 0;) {
    const int digit = digits[i] - '0';
    const int raw = doubled ? 2 * digit : digit;
    const bool reduced = raw > 9;
    const int contribution = reduced ? raw - 9 : raw;
    const int before = out.remainder;
    out.remainder = (before + contribution) % 10;
    out.doubled += doubled;
    out.reductions += reduced;
    if (trace) {
      datamunge_algorithms_LuhnStep s = {i, digit, doubled, raw, reduced, contribution, before, out.remainder};
      trace->steps[trace->step_count++] = s;
    }
    doubled = !doubled;
  }
  if (mode == DATAMUNGE_ALGORITHMS_LUHN_PAYLOAD) out.check_digit = (10 - out.remainder) % 10;
  else out.valid = n != 0 && out.remainder == 0;
  *res = out;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_luhn_analyze(const char* digits, size_t n, int mode,
                                                   datamunge_algorithms_LuhnAnalysis* out) {
  return produce(digits, n, mode, NULL, 0, out);
}

datamunge_status datamunge_algorithms_luhn_check_digit(const char* payload, size_t n, int* out) {
  datamunge_algorithms_LuhnAnalysis a;
  DATAMUNGE_TRY(produce(payload, n, DATAMUNGE_ALGORITHMS_LUHN_PAYLOAD, NULL, 0, &a));
  *out = a.check_digit;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_luhn_validate(const char* full, size_t n, bool* out) {
  datamunge_algorithms_LuhnAnalysis a;
  DATAMUNGE_TRY(produce(full, n, DATAMUNGE_ALGORITHMS_LUHN_FULL, NULL, 0, &a));
  *out = a.valid;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_LuhnTrace_free(datamunge_algorithms_LuhnTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->input);
  datamunge_free(trace->steps);
  memset(trace, 0, sizeof *trace);
}

datamunge_status datamunge_algorithms_luhn_trace(const char* digits, size_t n, int mode, size_t max_entries,
                                                 datamunge_algorithms_LuhnTrace* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = produce(digits, n, mode, out, max_entries, &out->analysis);
  if (st) datamunge_algorithms_LuhnTrace_free(out);
  return st;
}

void datamunge_algorithms_LuhnErrorStudy_free(datamunge_algorithms_LuhnErrorStudy* study) {
  if (!study) return;
  datamunge_free(study->payload);
  datamunge_free(study->full);
  for (size_t i = 0; i < study->case_count; ++i) datamunge_free(study->cases[i].changed);
  datamunge_free(study->cases);
  memset(study, 0, sizeof *study);
}

static datamunge_status push_case(datamunge_algorithms_LuhnErrorStudy* out, int kind, size_t index, char* changed,
                                  size_t n) {
  datamunge_algorithms_LuhnAnalysis actual;
  datamunge_status st = produce(changed, n, DATAMUNGE_ALGORITHMS_LUHN_FULL, NULL, 0, &actual);
  if (st) {
    datamunge_free(changed);
    return st;
  }
  datamunge_algorithms_LuhnErrorCase c = {kind, index, changed, !actual.valid, actual.remainder};
  out->cases[out->case_count++] = c;
  if (kind == DATAMUNGE_ALGORITHMS_LUHN_SUBSTITUTION) {
    ++out->substitutions;
    out->substitutions_detected += !actual.valid;
  } else {
    ++out->swaps;
    out->swaps_detected += !actual.valid;
  }
  return DATAMUNGE_OK;
}

static datamunge_status error_study(const char* payload, size_t pn, size_t max_entries,
                                    datamunge_algorithms_LuhnErrorStudy* out) {
  int digit = 0;
  DATAMUNGE_TRY(datamunge_algorithms_luhn_check_digit(payload, pn, &digit));
  size_t n = 0;
  DATAMUNGE_TRY(add(pn, 1, &n));
  char* full = (char*)datamunge_alloc(n + 1);
  if (!full) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  if (pn) memcpy(full, payload, pn);
  full[pn] = (char)('0' + digit);
  full[n] = '\0';
  out->full = full;
  out->full_size = n;
  size_t swaps = 0;
  for (size_t i = 0; i + 1 < n; ++i) swaps += full[i] != full[i + 1];
  size_t cases = 0, entries = 0, t1 = 0, t2 = 0, t3 = 0;
  DATAMUNGE_TRY(multiply(n, 9, &t1));
  DATAMUNGE_TRY(add(t1, swaps, &cases));
  DATAMUNGE_TRY(add(pn, n, &t1));
  DATAMUNGE_TRY(add(n, 1, &t2));
  DATAMUNGE_TRY(multiply(cases, t2, &t3));
  DATAMUNGE_TRY(add(t1, t3, &entries));
  if (max_entries && entries > max_entries)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Luhn: complete error-study quota");
  out->payload = dup_bytes(payload, pn);
  if (!out->payload) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  out->payload_size = pn;
  out->captured_entries = entries;
  if (cases > SIZE_MAX / sizeof *out->cases) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  out->cases = (datamunge_algorithms_LuhnErrorCase*)datamunge_alloc(cases * sizeof *out->cases);
  if (!out->cases) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  for (size_t i = 0; i < n; ++i)
    for (char c = '0'; c <= '9'; ++c) {
      if (c == full[i]) continue;
      char* changed = dup_bytes(full, n);
      if (!changed) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
      changed[i] = c;
      DATAMUNGE_TRY(push_case(out, DATAMUNGE_ALGORITHMS_LUHN_SUBSTITUTION, i, changed, n));
    }
  for (size_t i = 0; i + 1 < n; ++i) {
    if (full[i] == full[i + 1]) continue;
    char* changed = dup_bytes(full, n);
    if (!changed) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    changed[i] = full[i + 1];
    changed[i + 1] = full[i];
    DATAMUNGE_TRY(push_case(out, DATAMUNGE_ALGORITHMS_LUHN_ADJACENT_SWAP, i, changed, n));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_luhn_error_study(const char* payload, size_t n, size_t max_entries,
                                                       datamunge_algorithms_LuhnErrorStudy* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = error_study(payload, n, max_entries, out);
  if (st) datamunge_algorithms_LuhnErrorStudy_free(out);
  return st;
}
