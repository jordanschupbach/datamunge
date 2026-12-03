/** @file verhoeff.c
 *  @brief D5 multiplication, position permutation and inverse tables with checked drivers. */
#include <datamunge/algorithms/verhoeff.h>
#include <datamunge/base/alloc.h>
#include <string.h>

/** @brief Dihedral-group D5 multiplication. */
static const int D[10][10] = {{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, {1, 2, 3, 4, 0, 6, 7, 8, 9, 5},
                              {2, 3, 4, 0, 1, 7, 8, 9, 5, 6}, {3, 4, 0, 1, 2, 8, 9, 5, 6, 7},
                              {4, 0, 1, 2, 3, 9, 5, 6, 7, 8}, {5, 9, 8, 7, 6, 0, 4, 3, 2, 1},
                              {6, 5, 9, 8, 7, 1, 0, 4, 3, 2}, {7, 6, 5, 9, 8, 2, 1, 0, 4, 3},
                              {8, 7, 6, 5, 9, 3, 2, 1, 0, 4}, {9, 8, 7, 6, 5, 4, 3, 2, 1, 0}};
/** @brief Position-dependent permutation. */
static const int P[8][10] = {{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, {1, 5, 7, 6, 2, 8, 3, 0, 9, 4},
                             {5, 8, 0, 3, 7, 9, 6, 1, 4, 2}, {8, 9, 1, 6, 0, 4, 3, 5, 2, 7},
                             {9, 4, 5, 3, 1, 2, 6, 8, 7, 0}, {4, 2, 8, 6, 5, 7, 3, 9, 0, 1},
                             {2, 7, 9, 3, 8, 0, 6, 4, 1, 5}, {7, 0, 4, 6, 9, 1, 3, 2, 5, 8}};
/** @brief Multiplicative inverse in D5. */
static const int INV[10] = {0, 4, 3, 2, 1, 5, 6, 7, 8, 9};

/** @brief Checks size then digits. */
static datamunge_status check_text(datamunge_text t) {
  if (t.size > 1000000) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Verhoeff size");
  for (size_t i = 0; i < t.size; ++i)
    if (t.data[i] < '0' || t.data[i] > '9') return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Verhoeff decimal text");
  return DATAMUNGE_OK;
}

/** @brief Residue of validated digits, optionally recording steps. */
static int residue(const char* s, size_t n, int validation, datamunge_algorithms_VerhoeffStep* steps) {
  int c = 0;
  for (size_t i = 0; i < n; ++i) {
    int digit = s[n - 1 - i] - '0';
    int permuted = P[(i + (validation ? 0 : 1)) % 8][digit];
    int next = D[c][permuted];
    if (steps) {
      steps[i].position = i;
      steps[i].digit = digit;
      steps[i].permuted = permuted;
      steps[i].before = c;
      steps[i].after = next;
    }
    c = next;
  }
  return c;
}

void datamunge_algorithms_VerhoeffWork_free(datamunge_algorithms_VerhoeffWork* w) {
  if (!w) return;
  datamunge_free(w->steps);
  memset(w, 0, sizeof *w);
}

datamunge_status datamunge_algorithms_verhoeff_trace(datamunge_text text, int validation,
                                                     datamunge_algorithms_VerhoeffWork* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(check_text(text));
  datamunge_algorithms_VerhoeffWork r;
  memset(&r, 0, sizeof r);
  if (text.size) {
    r.steps = (datamunge_algorithms_VerhoeffStep*)datamunge_alloc(text.size * sizeof *r.steps);
    if (!r.steps) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  r.step_count = text.size;
  int c = residue(text.data, text.size, validation, r.steps);
  r.residue = c;
  r.check_digit = INV[c];
  r.valid = validation && text.size != 0 && c == 0;
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_verhoeff_check_digit(datamunge_text payload, int* out) {
  DATAMUNGE_TRY(check_text(payload));
  *out = INV[residue(payload.data, payload.size, 0, NULL)];
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_verhoeff_validate(datamunge_text full, int* out) {
  *out = 0;
  if (!full.size) return DATAMUNGE_OK;
  for (size_t i = 0; i < full.size; ++i)
    if (full.data[i] < '0' || full.data[i] > '9') return DATAMUNGE_OK;
  DATAMUNGE_TRY(check_text(full));
  *out = residue(full.data, full.size, 1, NULL) == 0;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_VerhoeffDetection_free(datamunge_algorithms_VerhoeffDetection* d) {
  if (!d) return;
  datamunge_free(d->full);
  memset(d, 0, sizeof *d);
}

datamunge_status datamunge_algorithms_verhoeff_detection(datamunge_text payload,
                                                         datamunge_algorithms_VerhoeffDetection* out) {
  memset(out, 0, sizeof *out);
  if (payload.size > 10000) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "detection cohort");
  int digit = 0;
  DATAMUNGE_TRY(datamunge_algorithms_verhoeff_check_digit(payload, &digit));
  datamunge_algorithms_VerhoeffDetection r;
  memset(&r, 0, sizeof r);
  const size_t n = payload.size + 1;
  r.full = (char*)datamunge_alloc(n + 1);
  char* changed = (char*)datamunge_alloc(n);
  if (!r.full || !changed) {
    datamunge_free(changed);
    datamunge_free(r.full);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  if (payload.size) memcpy(r.full, payload.data, payload.size);
  r.full[n - 1] = (char)('0' + digit);
  r.full[n] = '\0';
  r.full_size = n;
  memcpy(changed, r.full, n);
  for (size_t i = 0; i < n; ++i) {
    for (char c = '0'; c <= '9'; ++c)
      if (c != r.full[i]) {
        changed[i] = c;
        ++r.substitutions;
        if (residue(changed, n, 1, NULL) != 0) ++r.substitutions_caught;
        changed[i] = r.full[i];
      }
    if (i + 1 < n && r.full[i] != r.full[i + 1]) {
      changed[i] = r.full[i + 1];
      changed[i + 1] = r.full[i];
      ++r.transpositions;
      if (residue(changed, n, 1, NULL) != 0) ++r.transpositions_caught;
      changed[i] = r.full[i];
      changed[i + 1] = r.full[i + 1];
    }
  }
  datamunge_free(changed);
  *out = r;
  return DATAMUNGE_OK;
}
