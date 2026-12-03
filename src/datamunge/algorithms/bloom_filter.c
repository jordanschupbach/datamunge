/** @file bloom_filter.c
 *  @brief Packed Bloom filter with SplitMix64 double-hash probes and FNV-1a key hashing. */
#include <datamunge/algorithms/bloom_filter.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <string.h>

struct datamunge_algorithms_BloomFilter {
  uint64_t* bits; /* ceil(m/64) words; padding bits stay zero. */
  size_t words;
  int m;
  int k;
  size_t set; /* Distinct set bits. */
};

/* SplitMix64 output transformation (Vigna 2015, public domain). */
static uint64_t splitmix(uint64_t z) {
  z += 0x9E3779B97F4A7C15ull;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

static size_t probe_index(const datamunge_algorithms_BloomFilter* f, uint64_t h1, uint64_t h2, int i) {
  return (size_t)((h1 + (uint64_t)i * h2) % (uint64_t)f->m);
}

static int bit_unchecked(const datamunge_algorithms_BloomFilter* f, size_t position) {
  return (int)((f->bits[position / 64] >> (position % 64)) & 1ull);
}

datamunge_status datamunge_algorithms_BloomFilter_create(int num_bits, int num_hashes,
                                                         datamunge_algorithms_BloomFilter** out) {
  *out = NULL;
  if (num_bits <= 0 || num_hashes <= 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Bloom dimensions must be positive");
  const size_t words = ((size_t)num_bits + 63) / 64;
  datamunge_algorithms_BloomFilter* f = (datamunge_algorithms_BloomFilter*)datamunge_alloc(sizeof *f);
  if (!f) return datamunge_error(DATAMUNGE_NO_MEMORY, "Bloom filter: out of memory");
  f->bits = (uint64_t*)datamunge_calloc(words, sizeof(uint64_t));
  if (!f->bits) {
    datamunge_free(f);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "Bloom filter: out of memory");
  }
  f->words = words;
  f->m = num_bits;
  f->k = num_hashes;
  f->set = 0;
  *out = f;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_BloomFilter_clone(const datamunge_algorithms_BloomFilter* filter,
                                                        datamunge_algorithms_BloomFilter** out) {
  datamunge_status s = datamunge_algorithms_BloomFilter_create(filter->m, filter->k, out);
  if (s != DATAMUNGE_OK) return s;
  memcpy((*out)->bits, filter->bits, filter->words * sizeof(uint64_t));
  (*out)->set = filter->set;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_BloomFilter_free(datamunge_algorithms_BloomFilter* filter) {
  if (!filter) return;
  datamunge_free(filter->bits);
  datamunge_free(filter);
}

void datamunge_algorithms_BloomFilter_add(datamunge_algorithms_BloomFilter* filter, uint64_t key) {
  const uint64_t h1 = splitmix(key), h2 = splitmix(key ^ 0x9E3779B97F4A7C15ull) | 1ull;
  for (int i = 0; i < filter->k; ++i) {
    const size_t position = probe_index(filter, h1, h2, i), word = position / 64;
    const uint64_t mask = (uint64_t)1 << (position % 64);
    if (!(filter->bits[word] & mask)) {
      filter->bits[word] |= mask;
      ++filter->set;
    }
  }
}

bool datamunge_algorithms_BloomFilter_maybe_contains(const datamunge_algorithms_BloomFilter* filter, uint64_t key) {
  const uint64_t h1 = splitmix(key), h2 = splitmix(key ^ 0x9E3779B97F4A7C15ull) | 1ull;
  for (int i = 0; i < filter->k; ++i)
    if (!bit_unchecked(filter, probe_index(filter, h1, h2, i))) return false;
  return true;
}

void datamunge_algorithms_BloomFilter_probe_positions(const datamunge_algorithms_BloomFilter* filter, uint64_t key,
                                                      int* positions) {
  const uint64_t h1 = splitmix(key), h2 = splitmix(key ^ 0x9E3779B97F4A7C15ull) | 1ull;
  for (int i = 0; i < filter->k; ++i) positions[i] = (int)probe_index(filter, h1, h2, i);
}

datamunge_status datamunge_algorithms_BloomFilter_bit_is_set(const datamunge_algorithms_BloomFilter* filter, int position,
                                                             bool* out) {
  if (position < 0 || position >= filter->m) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "Bloom bit position out of range");
  *out = bit_unchecked(filter, (size_t)position) != 0;
  return DATAMUNGE_OK;
}

double datamunge_algorithms_BloomFilter_fill_ratio(const datamunge_algorithms_BloomFilter* filter) {
  return (double)filter->set / filter->m;
}

datamunge_status datamunge_algorithms_BloomFilter_expected_false_positive_rate(const datamunge_algorithms_BloomFilter* filter,
                                                                               int n, double* out) {
  if (n < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Bloom insertion count must be nonnegative");
  const double exponent = -(double)filter->k * n / filter->m;
  *out = pow(-expm1(exponent), filter->k);
  return DATAMUNGE_OK;
}

int datamunge_algorithms_BloomFilter_num_bits(const datamunge_algorithms_BloomFilter* filter) { return filter->m; }
int datamunge_algorithms_BloomFilter_num_hashes(const datamunge_algorithms_BloomFilter* filter) { return filter->k; }
size_t datamunge_algorithms_BloomFilter_num_set_bits(const datamunge_algorithms_BloomFilter* filter) { return filter->set; }
size_t datamunge_algorithms_BloomFilter_storage_bytes(const datamunge_algorithms_BloomFilter* filter) {
  return filter->words * sizeof(uint64_t);
}

datamunge_status datamunge_algorithms_BloomFilter_optimal_num_hashes(int m, int n, int* out) {
  if (m <= 0 || n < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Bloom sizing requires m>0 and n>=0");
  if (n == 0) {
    *out = 1;
    return DATAMUNGE_OK;
  }
  const int k = (int)round((double)m / n * 0.6931471805599453);
  *out = k < 1 ? 1 : k;
  return DATAMUNGE_OK;
}

uint64_t datamunge_algorithms_bloom_hash64(datamunge_text s) {
  uint64_t h = 14695981039346656037ull;
  for (size_t i = 0; i < s.size; ++i) {
    h ^= (unsigned char)s.data[i];
    h *= 1099511628211ull;
  }
  return h;
}
