/** @file mixed_model_formula.c
 *  @brief Random-effects term grammar for mixed models (mixed_model_formula.h). */
#include <ctype.h>
#include <datamunge/base/alloc.h>
#include <datamunge/stats/detail/mixed_model_formula.h>
#include <string.h>

datamunge_text datamunge_stats_detail_mixed_model_trim(datamunge_text s) {
  size_t         begin = 0, end = s.size;
  datamunge_text out;
  while (begin < s.size && isspace((unsigned char)s.data[begin])) ++begin;
  while (end > begin && isspace((unsigned char)s.data[end - 1])) --end;
  out.data = s.data + begin;
  out.size = end - begin;
  return out;
}

/** @brief The unbalanced-parentheses error; like the C++ what(), the message ends at an embedded NUL. */
static datamunge_status mmf_unbalanced(datamunge_text text) {
  const char* nul = text.size ? (const char*)memchr(text.data, '\0', text.size) : NULL;
  if (nul)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "mixed model: unbalanced parentheses in formula '%.*s",
                           (int)(nul - text.data), text.data);
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "mixed model: unbalanced parentheses in formula '%.*s'",
                         (int)text.size, text.data);
}

datamunge_status datamunge_stats_detail_find_random_effect_span(datamunge_text text, int* found,
                                                                datamunge_stats_RandomTermSpan* span) {
  size_t *stack = NULL, depth = 0, i;
  *found        = 0;
  if (text.size) {
    stack = (size_t*)datamunge_alloc(text.size * sizeof(size_t));
    if (!stack) return datamunge_error(DATAMUNGE_NO_MEMORY, "mixed model: out of memory");
  }
  for (i = 0; i < text.size; ++i) {
    if (text.data[i] == '(') {
      stack[depth++] = i;
    } else if (text.data[i] == ')') {
      size_t start;
      if (depth == 0) {
        datamunge_free(stack);
        return mmf_unbalanced(text);
      }
      start = stack[--depth];
      if (depth == 0 && memchr(text.data + start + 1, '|', i - start - 1) != NULL) {
        if (*found) {
          datamunge_free(stack);
          return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                                 "mixed model: only a single random-effects term '(... | group)' is supported");
        }
        *found      = 1;
        span->start = start;
        span->end   = i;
      }
    }
  }
  datamunge_free(stack);
  if (depth != 0)
    return mmf_unbalanced(text);
  return DATAMUNGE_OK;
}

/** @brief Whether @p t equals the NUL-terminated @p s. */
static int mmf_is(datamunge_text t, const char* s) {
  const size_t n = strlen(s);
  return t.size == n && memcmp(t.data, s, n) == 0;
}

datamunge_status datamunge_stats_detail_parse_random_effect_rhs(datamunge_text rhs,
                                                                datamunge_stats_RandomEffectSpec* out) {
  size_t i, begin = 0, terms = 1;
  int    suppress_intercept = 0;
  out->intercept          = 1;
  out->slope_vars         = NULL;
  out->count              = 0;
  for (i = 0; i < rhs.size; ++i)
    if (rhs.data[i] == '+') ++terms;
  out->slope_vars = (datamunge_text*)datamunge_alloc(terms * sizeof(datamunge_text));
  if (!out->slope_vars) return datamunge_error(DATAMUNGE_NO_MEMORY, "mixed model: out of memory");
  for (i = 0; i <= rhs.size; ++i) {
    if (i == rhs.size || rhs.data[i] == '+') {
      datamunge_text raw, t;
      raw.data = rhs.data + begin;
      raw.size = i - begin;
      t        = datamunge_stats_detail_mixed_model_trim(raw);
      begin    = i + 1;
      if (t.size == 0) continue;
      if (mmf_is(t, "0") || mmf_is(t, "-1")) suppress_intercept = 1;
      else if (!mmf_is(t, "1")) out->slope_vars[out->count++] = t;
    }
  }
  out->intercept = !suppress_intercept;
  return DATAMUNGE_OK;
}

void datamunge_stats_RandomEffectSpec_free(datamunge_stats_RandomEffectSpec* spec) {
  if (!spec) return;
  datamunge_free(spec->slope_vars);
  spec->slope_vars = NULL;
  spec->count      = 0;
}

datamunge_status datamunge_stats_detail_build_lambda(const double* theta, size_t theta_size, size_t q,
                                                     datamunge_mat_f64 lambda) {
  size_t i, j, idx = 0;
  if (lambda.rows != q || lambda.cols != q)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "build_lambda: lambda must be q x q");
  if (q > theta_size || theta_size < q * (q + 1) / 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "build_lambda: theta has fewer than q(q+1)/2 entries");
  for (i = 0; i < q; ++i)
    for (j = 0; j < q; ++j) *datamunge_mat_f64_at(lambda, i, j) = j <= i ? theta[idx++] : 0.0;
  return DATAMUNGE_OK;
}
