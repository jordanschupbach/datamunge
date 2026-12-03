/** @file move_to_front.c
 *  @brief Checked alphabet movement and rank diagnostics.
 */
#include <datamunge/algorithms/move_to_front.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

datamunge_status datamunge_algorithms_mtf_validate(const int* indices, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (indices[i] < 0 || indices[i] > 255)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MTF: rank must lie in0..255");
  return DATAMUNGE_OK;
}

static datamunge_status mtf_add(size_t* count, size_t amount) {
  if (amount > SIZE_MAX - *count) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "MTF: work count overflow");
  *count += amount;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_mtf_trace_quota(size_t n, size_t cap, size_t* out) {
  if (n > SIZE_MAX / 3) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "MTF: capture geometry overflow");
  size_t count = 3 * n;
  if (cap && count > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "MTF: capture quota exceeded");
  *out = count;
  return DATAMUNGE_OK;
}

/** @brief Shared encoder (data != NULL) or decoder kernel. */
static datamunge_status mtf_run(const char* data, const int* indices, size_t n, int* out_indices, char* out_bytes,
                                datamunge_algorithms_MTFWork* work, datamunge_algorithms_MTFStep* steps) {
  unsigned char alphabet[256];
  for (int i = 0; i < 256; ++i) alphabet[i] = (unsigned char)i;
  datamunge_algorithms_MTFWork w = {0, 0};
  for (size_t i = 0; i < n; ++i) {
    int rank = 0;
    unsigned char byte;
    size_t comparisons = 0;
    if (data) {
      byte = (unsigned char)data[i];
      for (;;) {
        ++comparisons;
        if (alphabet[rank] == byte) break;
        ++rank;
      }
      out_indices[i] = rank;
    } else {
      rank = indices[i];
      byte = alphabet[rank];
      out_bytes[i] = (char)byte;
    }
    unsigned char before = alphabet[0];
    DATAMUNGE_TRY(mtf_add(&w.comparisons, comparisons));
    DATAMUNGE_TRY(mtf_add(&w.shifts, (size_t)rank));
    for (int j = rank; j > 0; --j) alphabet[j] = alphabet[j - 1];
    alphabet[0] = byte;
    if (steps) {
      steps[i].index = i;
      steps[i].byte = byte;
      steps[i].rank = rank;
      steps[i].front_before = before;
      steps[i].comparisons = comparisons;
      steps[i].shifts = (size_t)rank;
    }
  }
  if (work) *work = w;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_mtf_encode(const char* data, size_t n, int* indices,
                                                 datamunge_algorithms_MTFWork* work,
                                                 datamunge_algorithms_MTFStep* steps) {
  static const char empty = 0;
  return mtf_run(data ? data : &empty, NULL, n, indices, NULL, work, steps);
}

datamunge_status datamunge_algorithms_mtf_decode(const int* indices, size_t n, char* bytes,
                                                 datamunge_algorithms_MTFWork* work,
                                                 datamunge_algorithms_MTFStep* steps) {
  DATAMUNGE_TRY(datamunge_algorithms_mtf_validate(indices, n));
  return mtf_run(NULL, indices, n, NULL, bytes, work, steps);
}

datamunge_status datamunge_algorithms_mtf_index_summary(const int* indices, size_t n,
                                                        datamunge_algorithms_MTFIndexSummary* s) {
  DATAMUNGE_TRY(datamunge_algorithms_mtf_validate(indices, n));
  memset(s, 0, sizeof *s);
  s->count = n;
  long double total = 0;
  for (size_t i = 0; i < n; ++i) {
    ++s->histogram[indices[i]];
    total += indices[i];
  }
  s->zeros = s->histogram[0];
  for (int i = 1; i <= 3; ++i) s->one_to_three += s->histogram[i];
  s->four_or_more = s->count - s->zeros - s->one_to_three;
  if (!s->count) return DATAMUNGE_OK;
  s->mean = (double)(total / s->count);
  size_t cumulative = 0;
  int low = -1, high = 0;
  const size_t first = (s->count - 1) / 2, last = s->count / 2;
  for (int i = 0; i < 256; ++i) {
    const size_t count = s->histogram[i];
    cumulative += count;
    if (low < 0 && cumulative > first) low = i;
    if (cumulative > last) {
      high = i;
      break;
    }
  }
  s->median = (low + high) / 2.;
  for (int i = 0; i < 256; ++i)
    if (s->histogram[i]) {
      double probability = (double)s->histogram[i] / s->count;
      s->entropy_bits -= probability * log2(probability);
    }
  return DATAMUNGE_OK;
}

const char* datamunge_algorithms_mtf_demo_text(void) {
  return "the quick brown fox the quick brown fox the quick brown fox the quick brown fox";
}
