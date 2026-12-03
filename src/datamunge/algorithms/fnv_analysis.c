/** @file fnv_analysis.c
 *  @brief FNV bucket censuses, summaries, plot, key sets and bit flips (see fnv_analysis.h). */
#include <datamunge/algorithms/fnv_analysis.h>
#include <datamunge/algorithms/fnv_hash.h>
#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <string.h>

void datamunge_algorithms_FNVBucketProfile_free(datamunge_algorithms_FNVBucketProfile* p) {
  if (!p) return;
  datamunge_free(p->counts);
  memset(p, 0, sizeof *p);
}

/** @brief The requested full-width hash, zero-extended. */
static uint64_t fnv_hash(datamunge_text t, unsigned bits) {
  return bits == 32 ? (uint64_t)datamunge_algorithms_fnv1a_32(t) : datamunge_algorithms_fnv1a_64(t);
}

/** @brief std::string ordering: bytes as unsigned char, then length. */
static int fnv_cmp_text(datamunge_text a, datamunge_text b) {
  const size_t n = a.size < b.size ? a.size : b.size;
  const int c = n ? memcmp(a.data, b.data, n) : 0;
  if (c) return c;
  return a.size < b.size ? -1 : (b.size < a.size ? 1 : 0);
}

/** @brief Sort context: records ordered by (hash, key bytes, index). */
typedef struct fnv_rec {
  uint64_t hash;
  size_t index;
} fnv_rec;

static int fnv_rec_less(const fnv_rec* a, const fnv_rec* b, const datamunge_text* keys) {
  if (a->hash != b->hash) return a->hash < b->hash;
  const int c = fnv_cmp_text(keys[a->index], keys[b->index]);
  if (c) return c < 0;
  return a->index < b->index;
}

/** @brief Bottom-up merge sort (keys are unique, so any correct sort gives this order). */
static void fnv_sort(fnv_rec* v, fnv_rec* tmp, size_t n, const datamunge_text* keys) {
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = fnv_rec_less(&v[j], &v[i], keys) ? v[j++] : v[i++];
      while (i < mid) tmp[k++] = v[i++];
      while (j < hi) tmp[k++] = v[j++];
    }
    memcpy(v, tmp, n * sizeof *v);
  }
}

datamunge_status datamunge_algorithms_fnv_bucket_profile(const datamunge_text* keys, size_t nkeys, size_t buckets,
                                                         unsigned bits, datamunge_algorithms_FNVBucketProfile* out) {
  memset(out, 0, sizeof *out);
  if (!buckets || (bits != 32 && bits != 64))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fnv_bucket_profile: width or bucket count");
  if (buckets > (size_t)PTRDIFF_MAX / sizeof(size_t)) /* std::vector<size_t>::max_size() */
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "fnv_bucket_profile: bucket capacity");
  size_t* counts = (size_t*)datamunge_alloc(buckets * sizeof(size_t));
  if (!counts) return datamunge_error(DATAMUNGE_NO_MEMORY, "fnv_bucket_profile");
  memset(counts, 0, buckets * sizeof(size_t));
  /* previous[i]: SIZE_MAX for a repeated key, else the number of distinct keys with the same
     hash first seen before record i (what the original's ordered set held at insertion). */
  fnv_rec* recs = nkeys ? (fnv_rec*)datamunge_alloc(2 * nkeys * sizeof(fnv_rec)) : NULL;
  size_t* previous = nkeys ? (size_t*)datamunge_alloc(2 * nkeys * sizeof(size_t)) : NULL;
  if (nkeys && (!recs || !previous)) {
    datamunge_free(counts);
    datamunge_free(recs);
    datamunge_free(previous);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "fnv_bucket_profile");
  }
  for (size_t i = 0; i < nkeys; ++i) {
    recs[i].hash = fnv_hash(keys[i], bits);
    recs[i].index = i;
  }
  fnv_sort(recs, recs + nkeys, nkeys, keys);
  size_t* firsts = previous ? previous + nkeys : NULL; /* scratch: first indices of one hash group */
  for (size_t lo = 0; lo < nkeys;) {
    size_t hi = lo + 1;
    while (hi < nkeys && recs[hi].hash == recs[lo].hash) ++hi;
    size_t m = 0;
    for (size_t k = lo; k < hi; ++k) {
      if (k > lo && fnv_cmp_text(keys[recs[k].index], keys[recs[k - 1].index]) == 0) {
        previous[recs[k].index] = SIZE_MAX;
      } else {
        firsts[m++] = recs[k].index;
      }
    }
    /* Rank the first occurrences by record index (merge sort; the second half of recs, no
       longer needed by fnv_sort, is the scratch). */
    for (size_t w = 1; w < m; w *= 2) {
      for (size_t a = 0; a < m; a += 2 * w) {
        const size_t mid = a + w < m ? a + w : m, end = a + 2 * w < m ? a + 2 * w : m;
        size_t i = a, j = mid, k = a;
        size_t* tmp = (size_t*)(void*)(recs + nkeys); /* nkeys fnv_rec >= m size_t */
        while (i < mid && j < end) tmp[k++] = firsts[j] < firsts[i] ? firsts[j++] : firsts[i++];
        while (i < mid) tmp[k++] = firsts[i++];
        while (j < end) tmp[k++] = firsts[j++];
      }
      memcpy(firsts, (size_t*)(void*)(recs + nkeys), m * sizeof(size_t));
    }
    for (size_t r = 0; r < m; ++r) previous[firsts[r]] = r;
    lo = hi;
  }
  datamunge_algorithms_FNVBucketProfile p;
  memset(&p, 0, sizeof p);
  p.bits = bits;
  p.keys = nkeys;
  p.counts = counts;
  p.buckets = buckets;
  datamunge_status s = DATAMUNGE_OK;
  for (size_t i = 0; i < nkeys; ++i) {
    if (keys[i].size > SIZE_MAX - p.bytes) {
      s = datamunge_error(DATAMUNGE_LENGTH_ERROR, "fnv_bucket_profile: byte count");
      break;
    }
    p.bytes += keys[i].size;
    const uint64_t h = fnv_hash(keys[i], bits);
    size_t* n = &counts[h % buckets];
    if (*n > UINT64_MAX - p.bucket_pairs) {
      s = datamunge_error(DATAMUNGE_LENGTH_ERROR, "fnv_bucket_profile: bucket pairs");
      break;
    }
    p.bucket_pairs += (*n)++;
    if (previous[i] != SIZE_MAX) {
      if (previous[i] > UINT64_MAX - p.hash_pairs) {
        s = datamunge_error(DATAMUNGE_LENGTH_ERROR, "fnv_bucket_profile: hash pairs");
        break;
      }
      p.hash_pairs += previous[i];
      ++p.distinct_keys;
    }
  }
  datamunge_free(recs);
  datamunge_free(previous);
  if (s != DATAMUNGE_OK) {
    datamunge_free(counts);
    return s;
  }
  *out = p;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_fnv_bucket_summary(const datamunge_algorithms_FNVBucketProfile* p, double out[11]) {
  const double b = (double)p->buckets, n = (double)p->keys;
  size_t occupied = 0, maximum = 0;
  for (size_t i = 0; i < p->buckets; ++i) {
    occupied += p->counts[i] != 0;
    maximum = maximum < p->counts[i] ? p->counts[i] : maximum;
  }
  out[0] = (double)p->bits;
  out[1] = n;
  out[2] = (double)p->distinct_keys;
  out[3] = (double)p->bytes;
  out[4] = b;
  out[5] = (double)occupied;
  out[6] = (double)maximum;
  out[7] = b != 0 ? n / b : 0;
  out[8] = (double)p->bucket_pairs;
  out[9] = (double)p->hash_pairs;
  out[10] = b != 0 && n > 1 ? n * (n - 1) / (2 * b) : 0;
}

datamunge_status datamunge_algorithms_fnv_bucket_plot(datamunge_plot_PlotBuilder* p,
                                                      const datamunge_algorithms_FNVBucketProfile* profile) {
  const size_t nb = profile->buckets;
  if (nb == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "FNVBucketProfile::plot: no buckets");
  double* xy = (double*)datamunge_alloc(2 * nb * sizeof(double));
  if (!xy) return datamunge_error(DATAMUNGE_NO_MEMORY, "FNVBucketProfile::plot");
  size_t maximum = profile->counts[0];
  for (size_t i = 0; i < nb; ++i) {
    xy[i] = (double)i;
    xy[nb + i] = (double)profile->counts[i];
    maximum = maximum < profile->counts[i] ? profile->counts[i] : maximum;
  }
  const datamunge_plot_RGB blue = {37, 99, 235, 1.0}, red = {220, 38, 38, 1.0};
  datamunge_status s = datamunge_plot_bars(p, xy, nb, xy + nb, nb, datamunge_text_of("observed keys"), blue, 0.8);
  datamunge_free(xy);
  DATAMUNGE_TRY(s);
  DATAMUNGE_TRY(datamunge_plot_abline(p, (double)profile->keys / (double)nb, 0, red, 1.5));
  char title[96];
  const int len = datamunge_text_snprintf(title, sizeof title, "FNV-1a-%u: %zu keys, %zu buckets", profile->bits,
                                          profile->keys, nb);
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_n(title, (size_t)len)));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("bucket (integer hash modulo B)")));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("records")));
  return datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), 0, (double)maximum * 1.35 + 1);
}

static const char* const kWords[32] = {"the",  "quick", "brown",     "fox",   "jumps",     "over",   "lazy",   "dog",
                                       "hash", "table", "algorithm", "data",  "structure", "vector", "matrix", "graph",
                                       "tree", "heap",  "queue",     "stack", "alpha",     "beta",   "gamma",  "delta",
                                       "one",  "two",   "three",     "four",  "five",      "six",    "seven",  "eight"};

const char* const* datamunge_algorithms_fnv_example_words(size_t* count) {
  *count = 32;
  return kWords;
}

datamunge_status datamunge_algorithms_fnv_byte_keys(unsigned low_bits, unsigned residue, unsigned char* out,
                                                    size_t* count) {
  *count = 0;
  if (low_bits > 8 || residue >= (1u << low_bits))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fnv_byte_keys: residue or bit count");
  for (unsigned byte = 0; byte < 256; ++byte)
    if ((byte & ((1u << low_bits) - 1)) == residue) out[(*count)++] = (unsigned char)byte;
  return DATAMUNGE_OK;
}

/** @brief Number of set bits. */
static unsigned fnv_popcount(uint64_t v) {
  unsigned c = 0;
  for (; v; v &= v - 1) ++c;
  return c;
}

datamunge_status datamunge_algorithms_fnv_bit_flips(const unsigned char* data, size_t n, unsigned bits,
                                                    size_t max_rows, double** out, size_t* rows) {
  *out = NULL;
  *rows = 0;
  if (bits != 32 && bits != 64) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fnv_bit_flips: width");
  if (n > SIZE_MAX / 8) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "fnv_bit_flips: row count");
  const size_t total = n * 8;
  if ((max_rows && total > max_rows) || total > (size_t)PTRDIFF_MAX / sizeof(double)) /* vector<double>::max_size() */
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "fnv_bit_flips: whole row quota");
  if (total == 0) return DATAMUNGE_OK;
  if (total > SIZE_MAX / (4 * sizeof(double))) return datamunge_error(DATAMUNGE_NO_MEMORY, "fnv_bit_flips");
  double* t = (double*)datamunge_alloc(4 * total * sizeof(double));
  unsigned char* copy = (unsigned char*)datamunge_alloc(n);
  if (!t || !copy) {
    datamunge_free(t);
    datamunge_free(copy);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "fnv_bit_flips");
  }
  memcpy(copy, data, n);
  const uint64_t baseline = fnv_hash(datamunge_text_n((const char*)data, n), bits);
  size_t r = 0;
  for (size_t i = 0; i < n; ++i)
    for (unsigned j = 0; j < 8; ++j, ++r) {
      copy[i] = (unsigned char)(data[i] ^ (1u << j));
      const uint64_t h = fnv_hash(datamunge_text_n((const char*)copy, n), bits);
      copy[i] = data[i];
      t[r] = (double)(i * 8 + j);
      t[total + r] = (double)i;
      t[2 * total + r] = j;
      t[3 * total + r] = fnv_popcount(baseline ^ h);
    }
  datamunge_free(copy);
  *out = t;
  *rows = total;
  return DATAMUNGE_OK;
}
