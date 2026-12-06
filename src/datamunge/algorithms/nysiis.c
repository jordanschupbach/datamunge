/** @file nysiis.c
 *  @brief NYSIIS byte-rule producer with optional observations at the actual rewrite sites. */
#include <datamunge/algorithms/nysiis.h>
#include <datamunge/algorithms/soundex.h>
#include <datamunge/base/alloc.h>

#include <ctype.h>
#include <stdlib.h>

#define VIEW datamunge_text_n
#define TEXT datamunge_text_of

/** @brief Trace quota, callback and scratch storage for the pre-decision bytes. */
typedef struct {
  char* before;
  size_t cap, used;
  datamunge_algorithms_NysiisObserver observer;
  void* userdata;
} Trace;

/** @brief Admit a group of retained byte counts, checking overflow before policy. */
static datamunge_status admit(Trace* trace, const size_t* counts, size_t size) {
  size_t sum = trace->used;
  for (size_t i = 0; i < size; ++i) {
    if (counts[i] > SIZE_MAX - sum)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "NYSIIS: capture count overflow");
    sum += counts[i];
  }
  if (trace->cap && sum > trace->cap)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "NYSIIS: actual capture quota");
  trace->used = sum;
  return DATAMUNGE_OK;
}

/** @brief Check a pre-decision record and copy bytes that will be overwritten. */
static datamunge_status begin(Trace* trace, datamunge_algorithms_NysiisStep* step, datamunge_text before) {
  const size_t counts[] = {1, step->stage.size, step->rule.size, before.size, step->token.size};
  DATAMUNGE_TRY(admit(trace, counts, sizeof counts / sizeof *counts));
  if (trace->observer && before.size) memcpy(trace->before, before.data, before.size);
  step->before = VIEW(trace->before, before.size);
  return DATAMUNGE_OK;
}

/** @brief Check the post-decision bytes and send the observation. */
static datamunge_status finish(Trace* trace, datamunge_algorithms_NysiisStep* step, datamunge_text after) {
  DATAMUNGE_TRY(admit(trace, &after.size, 1));
  step->after = after;
  return trace->observer ? trace->observer(trace->userdata, step) : DATAMUNGE_OK;
}

/** @brief Actual prefix or suffix substitution. An empty pattern leaves bytes unchanged. */
typedef struct {
  const char* pattern;
  const char* replacement;
  size_t pattern_size;
  size_t replacement_size;
} Rewrite;

/** @brief Apply the first matching affix rule, or record an unchanged stage. */
static datamunge_status affix(char* text, size_t* size, const Rewrite* rules, size_t count, bool suffix, Trace* trace) {
  const Rewrite* match = NULL;
  for (size_t i = 0; i < count; ++i) {
    const size_t length = rules[i].pattern_size;
    if (*size >= length && memcmp(text + (suffix ? *size - length : 0), rules[i].pattern, length) == 0) {
      match = &rules[i];
      break;
    }
  }
  datamunge_algorithms_NysiisStep step = {
      .stage = TEXT(suffix ? "suffix" : "prefix"), .rule = TEXT(match ? match->pattern : "none"),
      .token = match ? VIEW(match->replacement, match->replacement_size) : VIEW(NULL, 0)};
  if (trace) DATAMUNGE_TRY(begin(trace, &step, VIEW(text, *size)));
  if (match) {
    if (suffix) {
      memcpy(text + *size - match->pattern_size, match->replacement, match->replacement_size);
    } else {
      memmove(text + match->replacement_size, text + match->pattern_size, *size - match->pattern_size);
      memcpy(text, match->replacement, match->replacement_size);
    }
    *size = *size - match->pattern_size + match->replacement_size;
    text[*size] = '\0';
  }
  return trace ? finish(trace, &step, VIEW(text, *size)) : DATAMUNGE_OK;
}

/** @brief Whether a byte is one of the five native uppercase vowels. */
static bool vowel(char c) {
  return c == 'A' || c == 'E' || c == 'I' || c == 'O' || c == 'U';
}

/** @brief Form an interior token using the actual rewritten neighbors and advance as needed. */
static datamunge_text token_at(const char* s, size_t size, size_t* i, const char** rule) {
  const size_t pos = *i;
  const char c = s[pos], next = pos + 1 < size ? s[pos + 1] : '\0';
  if (c == 'E' && next == 'V') { ++*i; *rule = "EV"; return VIEW("AF", 2); }
  if (vowel(c)) { *rule = "vowel"; return VIEW("A", 1); }
  if (c == 'Q') { *rule = "Q"; return VIEW("G", 1); }
  if (c == 'Z') { *rule = "Z"; return VIEW("S", 1); }
  if (c == 'M') { *rule = "M"; return VIEW("N", 1); }
  if (c == 'K') {
    *rule = next == 'N' ? "KN" : "K";
    return VIEW(next == 'N' ? "N" : "C", 1);
  }
  if (c == 'S' && next == 'C' && pos + 2 < size && s[pos + 2] == 'H') {
    *i += 2;
    *rule = "SCH";
    return VIEW("SS", 2);
  }
  if (c == 'P' && next == 'H') { ++*i; *rule = "PH"; return VIEW("F", 1); }
  if (c == 'H' && (!vowel(s[pos - 1]) || pos + 1 == size || !vowel(next))) {
    *rule = "H-neighbor";
    return VIEW(vowel(s[pos - 1]) ? "A" : s + pos - 1, 1);
  }
  if (c == 'W' && vowel(s[pos - 1])) { *rule = "W-previous"; return VIEW(s + pos - 1, 1); }
  *rule = "literal";
  return VIEW(s + pos, 1);
}

/** @brief Emit one actual key decision and append the entire token when eligible. */
static datamunge_status append(char* key, size_t* size, datamunge_algorithms_NysiisStep step, Trace* trace) {
  if (trace) DATAMUNGE_TRY(begin(trace, &step, VIEW(key, *size)));
  if (step.appended) {
    memcpy(key + *size, step.token.data, step.token.size);
    *size += step.token.size;
  }
  return trace ? finish(trace, &step, VIEW(key, *size)) : DATAMUNGE_OK;
}

/** @brief Emit a cleanup decision and remove a byte if its rule matched. */
static datamunge_status clean(char* key, size_t* size, const char* rule, size_t remove_at, Trace* trace) {
  datamunge_algorithms_NysiisStep step = {.stage = TEXT("cleanup"), .rule = TEXT(rule ? rule : "none")};
  if (trace) DATAMUNGE_TRY(begin(trace, &step, VIEW(key, *size)));
  if (rule) {
    if (remove_at + 1 < *size) key[remove_at] = key[remove_at + 1];
    --*size;
  }
  return trace ? finish(trace, &step, VIEW(key, *size)) : DATAMUNGE_OK;
}

/** @brief Duplicate a byte view into a result-owned NUL-terminated string. */
static datamunge_status copy_text(datamunge_text text, datamunge_text* out) {
  char* owned = NULL;
  DATAMUNGE_TRY(datamunge_text_dup(text, &owned));
  *out = VIEW(owned, text.size);
  return DATAMUNGE_OK;
}

/** @brief Execute all rewrite stages on preallocated buffers. */
static datamunge_status encode(char* name, size_t size, char* key, Trace* trace,
                               datamunge_algorithms_NysiisRun* result) {
  const Rewrite prefixes[] = {{"MAC", "MCC", 3, 3}, {"KN", "N", 2, 1}, {"K", "C", 1, 1},
                              {"PH", "FF", 2, 2}, {"PF", "FF", 2, 2}, {"SCH", "SSS", 3, 3}};
  const Rewrite suffixes[] = {{"IE", "Y", 2, 1}, {"EE", "Y", 2, 1}, {"DT", "D", 2, 1},
                              {"RT", "D", 2, 1}, {"RD", "D", 2, 1}, {"NT", "D", 2, 1}, {"ND", "D", 2, 1}};
  for (size_t i = 0; i < size; ++i) name[i] = (char)toupper((unsigned char)name[i]);
  if (trace) DATAMUNGE_TRY(copy_text(VIEW(name, size), &result->uppercase));
  DATAMUNGE_TRY(affix(name, &size, prefixes, sizeof prefixes / sizeof *prefixes, false, trace));
  DATAMUNGE_TRY(affix(name, &size, suffixes, sizeof suffixes / sizeof *suffixes, true, trace));
  if (trace) {
    DATAMUNGE_TRY(admit(trace, &size, 1));
    DATAMUNGE_TRY(copy_text(VIEW(name, size), &result->rewritten));
  }
  size_t used = 0;
  DATAMUNGE_TRY(append(key, &used, (datamunge_algorithms_NysiisStep){
      .stage = VIEW("first", 5), .rule = VIEW("first-byte", 10), .end = 1, .token = VIEW(name, 1),
      .appended = true}, trace));
  for (size_t i = 1; i < size; ++i) {
    const size_t first = i;
    const char* rule = NULL;
    const datamunge_text token = token_at(name, size, &i, &rule);
    const bool appended = token.data[token.size - 1] != key[used - 1];
    ++result->interior_tokens;
    result->suppressed_tokens += !appended;
    DATAMUNGE_TRY(append(key, &used, (datamunge_algorithms_NysiisStep){
        .stage = VIEW("interior", 8), .rule = TEXT(rule), .begin = first, .end = i + 1,
        .token = token, .appended = appended}, trace));
  }
  DATAMUNGE_TRY(clean(key, &used, used > 1 && key[used - 1] == 'S' ? "trim-S" : NULL, used - 1, trace));
  const bool fold = used >= 2 && memcmp(key + used - 2, "AY", 2) == 0;
  DATAMUNGE_TRY(clean(key, &used, fold ? "fold-AY" : NULL, fold ? used - 2 : used - 1, trace));
  DATAMUNGE_TRY(clean(key, &used, used > 1 && key[used - 1] == 'A' ? "trim-A" : NULL, used - 1, trace));
  if (trace) DATAMUNGE_TRY(admit(trace, &used, 1));
  key[used] = '\0';
  result->key = VIEW(key, used);
  return DATAMUNGE_OK;
}

/** @brief Own temporary buffers across the encoder's early exits. */
static datamunge_status run(datamunge_text name, Trace* trace, datamunge_algorithms_NysiisRun* out) {
  datamunge_algorithms_NysiisRun result = {.input_bytes = name.size};
  if (!name.size) {
    *out = result;
    return DATAMUNGE_OK;
  }
  if (trace) DATAMUNGE_TRY(admit(trace, (size_t[]){name.size, name.size}, 2));
  if (name.size >= (size_t)PTRDIFF_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "NYSIIS: input size exceeds storage capacity");
  char* work = NULL;
  DATAMUNGE_TRY(datamunge_text_dup(name, &work));
  char* key = datamunge_alloc(name.size + 1);
  if (trace && trace->observer) trace->before = datamunge_alloc(name.size);
  datamunge_status status = DATAMUNGE_NO_MEMORY;
  if (key && (!trace || !trace->observer || trace->before)) status = encode(work, name.size, key, trace, &result);
  datamunge_free(work);
  if (trace) {
    datamunge_free(trace->before);
    result.captured_entries = trace->used;
  }
  if (status != DATAMUNGE_OK) {
    datamunge_free(key);
    datamunge_algorithms_NysiisRun_free(&result);
    return status;
  }
  *out = result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_nysiis(datamunge_text name, datamunge_algorithms_NysiisRun* out) {
  return run(name, NULL, out);
}

datamunge_status datamunge_algorithms_nysiis_trace(datamunge_text name, size_t max_entries,
                                                  datamunge_algorithms_NysiisObserver observer, void* userdata,
                                                  datamunge_algorithms_NysiisRun* out) {
  Trace trace = {.cap = max_entries, .observer = observer, .userdata = userdata};
  return run(name, &trace, out);
}

void datamunge_algorithms_NysiisRun_free(datamunge_algorithms_NysiisRun* run) {
  if (!run) return;
  datamunge_free((void*)run->key.data);
  datamunge_free((void*)run->uppercase.data);
  datamunge_free((void*)run->rewritten.data);
  *run = (datamunge_algorithms_NysiisRun){0};
}

/** @brief Compare complete byte keys, including embedded NULs. */
static int key_compare(const void* lhs, const void* rhs) {
  const datamunge_text* a = lhs;
  const datamunge_text* b = rhs;
  const size_t common = a->size < b->size ? a->size : b->size;
  const int order = common ? memcmp(a->data, b->data, common) : 0;
  if (order) return order;
  return (a->size > b->size) - (a->size < b->size);
}

/** @brief Count each key and the prior equal rows from a sorted copy of borrowed views. */
static datamunge_status count_pairs(datamunge_text* sorted, const datamunge_text* keys, size_t size,
                                    size_t* distinct, uint64_t* pairs) {
  memcpy(sorted, keys, size * sizeof *sorted);
  qsort(sorted, size, sizeof *sorted, key_compare);
  uint64_t prior_equal = 0;
  for (size_t i = 0; i < size; ++i) {
    if (i && key_compare(&sorted[i - 1], &sorted[i]) == 0) {
      if (prior_equal == UINT64_MAX || prior_equal + 1 > UINT64_MAX - *pairs)
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "NYSIIS cohort: pair geometry");
      *pairs += ++prior_equal;
    } else {
      prior_equal = 0;
      ++*distinct;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Free byte keys in one array, including a partially filled array. */
static void free_keys(datamunge_text* keys, size_t count) {
  if (!keys) return;
  for (size_t i = 0; i < count; ++i) datamunge_free((void*)keys[i].data);
  datamunge_free(keys);
}

void datamunge_algorithms_NysiisComparison_free(datamunge_algorithms_NysiisComparison* comparison) {
  if (!comparison) return;
  free_keys(comparison->soundex_keys, comparison->count);
  free_keys(comparison->nysiis_keys, comparison->count);
  *comparison = (datamunge_algorithms_NysiisComparison){0};
}

/** @brief Produce keys in input order, then collect the equality statistics. */
static datamunge_status compare_names(const datamunge_text* names, datamunge_text* sorted,
                                      datamunge_algorithms_NysiisComparison* result) {
  for (size_t i = 0; i < result->count; ++i) {
    char soundex[5];
    datamunge_algorithms_soundex(names[i], soundex);
    DATAMUNGE_TRY(copy_text(VIEW(soundex, names[i].size ? 4 : 0), &result->soundex_keys[i]));
    datamunge_algorithms_NysiisRun encoded = {0};
    DATAMUNGE_TRY(datamunge_algorithms_nysiis(names[i], &encoded));
    result->nysiis_keys[i] = encoded.key;
  }
  DATAMUNGE_TRY(count_pairs(sorted, result->soundex_keys, result->count, &result->distinct_soundex,
                            &result->equal_soundex_pairs));
  return count_pairs(sorted, result->nysiis_keys, result->count, &result->distinct_nysiis, &result->equal_nysiis_pairs);
}

datamunge_status datamunge_algorithms_nysiis_compare_names(
    const datamunge_text* names, size_t count, size_t max_names, datamunge_algorithms_NysiisComparison* out) {
  if (max_names && count > max_names)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "NYSIIS cohort: row cap");
  if (count > (size_t)PTRDIFF_MAX / sizeof(datamunge_text))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "NYSIIS cohort: row geometry");
  datamunge_algorithms_NysiisComparison result = {.count = count};
  if (count) {
    result.soundex_keys = datamunge_calloc(count, sizeof *result.soundex_keys);
    result.nysiis_keys = datamunge_calloc(count, sizeof *result.nysiis_keys);
    datamunge_text* sorted = datamunge_alloc(count * sizeof *sorted);
    datamunge_status status = DATAMUNGE_NO_MEMORY;
    if (result.soundex_keys && result.nysiis_keys && sorted) status = compare_names(names, sorted, &result);
    datamunge_free(sorted);
    if (status != DATAMUNGE_OK) {
      datamunge_algorithms_NysiisComparison_free(&result);
      return status;
    }
  }
  *out = result;
  return DATAMUNGE_OK;
}

const char* const* datamunge_algorithms_nysiis_demo_names(size_t* count) {
  static const char* const names[] = {
      "Anderson", "Andrews", "Ashcraft", "Ashcroft", "Baker", "Barker", "Brown", "Braun", "Carter", "Cartwright",
      "Davidson", "Davis", "Edwards", "Evans", "Fisher", "Fischer", "Gauss", "Gaus", "Harris", "Harrison", "Jackson",
      "Johnson", "Johnston", "Kelly", "Kelley", "Miller", "Mueller", "Nelson", "Nielsen", "Peterson", "Pearson",
      "Robinson"};
  *count = sizeof names / sizeof *names;
  return names;
}

const char* const* datamunge_algorithms_nysiis_demo_examples(size_t* count) {
  static const char* const names[] = {"MacDonald", "Catherine", "Ashcraft", "Ashcroft", "Mueller", "Miller"};
  *count = sizeof names / sizeof *names;
  return names;
}
