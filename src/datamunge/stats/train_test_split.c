/** @file train_test_split.c
 *  @brief Seeded, optionally stratified row split (see train_test_split.h).
 */
#include <datamunge/stats/train_test_split.h>

#include <datamunge/base/alloc.h>
#include <datamunge/dstruct/dataframe.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <string.h>

/** @brief FNV-1a hash of a byte string. */
static uint64_t text_hash(const char* data, size_t size) {
  uint64_t h = 1469598103934665603ULL;
  for (size_t i = 0; i < size; ++i) {
    h ^= (unsigned char)data[i];
    h *= 1099511628211ULL;
  }
  return h;
}

/** @brief Numbers each row's stratum key by first appearance (null cells share the key
 *         "\x01NA", as in the C++ original). */
static datamunge_status number_strata(const datamunge_dstruct_ColumnView* strata, size_t nrows, size_t* group_of_row,
                                      size_t* ngroups) {
  static const char null_key[] = "\x01NA";
  size_t capacity = 16;
  while (capacity < 2 * nrows) capacity *= 2;
  size_t* slots = (size_t*)datamunge_alloc(capacity * sizeof(size_t)); /* first row of the key + 1, 0 = empty */
  if (!slots) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  memset(slots, 0, capacity * sizeof(size_t));
  size_t groups = 0;
  for (size_t r = 0; r < nrows; ++r) {
    const int is_null = strata->valid && !strata->valid[r];
    const char* key = is_null ? null_key : strata->strings[r].data;
    const size_t key_size = is_null ? sizeof null_key - 1 : strata->strings[r].size;
    size_t s = (size_t)text_hash(key, key_size) & (capacity - 1);
    for (;;) {
      if (slots[s] == 0) {
        slots[s] = r + 1;
        group_of_row[r] = groups++;
        break;
      }
      const size_t q = slots[s] - 1;
      const int q_null = strata->valid && !strata->valid[q];
      const char* qkey = q_null ? null_key : strata->strings[q].data;
      const size_t qsize = q_null ? sizeof null_key - 1 : strata->strings[q].size;
      if (qsize == key_size && (key_size == 0 || memcmp(qkey, key, key_size) == 0)) {
        group_of_row[r] = group_of_row[q];
        break;
      }
      s = (s + 1) & (capacity - 1);
    }
  }
  datamunge_free(slots);
  *ngroups = groups;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_train_test_split(size_t nrows, double test_fraction, uint64_t seed,
                                                  const char* stratify, size_t stratify_size,
                                                  const datamunge_dstruct_ColumnView* strata, size_t* train,
                                                  size_t* ntrain, size_t* test, size_t* ntest) {
  if (!(test_fraction > 0.0 && test_fraction < 1.0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "train_test_split: test_fraction must be in (0, 1)");
  const int stratified = stratify != NULL && stratify_size > 0;
  if (stratified) {
    if (!strata)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "train_test_split: no column named '%.*s'", (int)stratify_size,
                             stratify);
    if (!strata->is_string)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "train_test_split: stratify column '%.*s' must be a string column", (int)stratify_size,
                             stratify);
  }
  const size_t n = nrows ? nrows : 1;
  size_t* group_of_row = (size_t*)datamunge_alloc(n * sizeof(size_t));
  size_t* offsets = (size_t*)datamunge_alloc((n + 1) * sizeof(size_t));
  size_t* rows = (size_t*)datamunge_alloc(n * sizeof(size_t));
  unsigned char* is_test = (unsigned char*)datamunge_alloc(n);
  datamunge_status st = DATAMUNGE_OK;
  if (!group_of_row || !offsets || !rows || !is_test) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    goto done;
  }
  size_t ngroups = 1;
  if (stratified) {
    if ((st = number_strata(strata, nrows, group_of_row, &ngroups)) != DATAMUNGE_OK) goto done;
  } else {
    for (size_t r = 0; r < nrows; ++r) group_of_row[r] = 0;
  }
  datamunge_dstruct_frame_group_rows(group_of_row, nrows, ngroups, offsets, rows);
  memset(is_test, 0, n);

  datamunge_random_SplitMix64 engine;
  datamunge_random_SplitMix64_seed(&engine, seed);
  datamunge_random_Source rng = datamunge_random_SplitMix64_source(&engine);
  for (size_t g = 0; g < ngroups; ++g) {
    size_t* group = rows + offsets[g];
    const size_t size = offsets[g + 1] - offsets[g];
    for (size_t i = size; i > 1; --i) {
      uint64_t pick = 0;
      if ((st = datamunge_random_uniform_u64(&rng, 0, i - 1, &pick)) != DATAMUNGE_OK) goto done;
      const size_t t = group[i - 1];
      group[i - 1] = group[pick];
      group[pick] = t;
    }
    const size_t n_test = (size_t)lround(test_fraction * (double)size);
    for (size_t k = 0; k < n_test; ++k) is_test[group[k]] = 1;
  }
  size_t a = 0, b = 0;
  for (size_t r = 0; r < nrows; ++r) {
    if (is_test[r])
      test[b++] = r;
    else
      train[a++] = r;
  }
  *ntrain = a;
  *ntest = b;
done:
  datamunge_free(group_of_row);
  datamunge_free(offsets);
  datamunge_free(rows);
  datamunge_free(is_test);
  return st;
}
