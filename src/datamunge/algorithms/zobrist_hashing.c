/** @file zobrist_hashing.c
 *  @brief Zobrist keys, hashes, update traces and collision profiles behind
 *         datamunge/algorithms/zobrist_hashing.h. */
#include <datamunge/algorithms/zobrist_hashing.h>
#include <datamunge/base/alloc.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/** @brief The std::vector::at range-check failure. */
static datamunge_status range_error(size_t n, size_t size) {
  return datamunge_error(DATAMUNGE_OUT_OF_RANGE,
                         "vector::_M_range_check: __n (which is %zu) >= this->size() (which is %zu)", n, size);
}

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "zobrist: out of memory"); }

datamunge_status datamunge_algorithms_zobrist_seed(datamunge_random_MersenneTwister64* rng, size_t num_pieces,
                                                   uint64_t seed) {
  if (num_pieces == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "zobrist_init: no categories");
  datamunge_random_MersenneTwister64_seed(rng, seed);
  return DATAMUNGE_OK;
}

void datamunge_algorithms_zobrist_fill_row(datamunge_random_MersenneTwister64* rng, size_t num_pieces,
                                           uint64_t* row) {
  for (size_t p = 0; p < num_pieces; ++p) row[p] = (p == 0) ? 0ULL : datamunge_random_MersenneTwister64_next(rng);
}

datamunge_status datamunge_algorithms_zobrist_init(size_t num_cells, size_t num_pieces, uint64_t seed,
                                                   uint64_t* keys) {
  datamunge_random_MersenneTwister64 rng;
  DATAMUNGE_TRY(datamunge_algorithms_zobrist_seed(&rng, num_pieces, seed));
  for (size_t c = 0; c < num_cells; ++c) datamunge_algorithms_zobrist_fill_row(&rng, num_pieces, keys + c * num_pieces);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_zobrist_key(const datamunge_algorithms_ZobristTable* table, size_t cell,
                                                  int piece, uint64_t* out) {
  if (cell >= table->row_count) return range_error(cell, table->row_count);
  const size_t p = (size_t)piece;
  if (p >= table->row_sizes[cell]) return range_error(p, table->row_sizes[cell]);
  *out = table->rows[cell][p];
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_zobrist_hash(const datamunge_algorithms_ZobristTable* table, const int* board,
                                                   size_t size, uint64_t* out) {
  if (size != table->num_cells) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "zobrist_hash: board size mismatch");
  uint64_t h = 0;
  for (size_t c = 0; c < size; ++c) {
    uint64_t k = 0;
    DATAMUNGE_TRY(datamunge_algorithms_zobrist_key(table, c, board[c], &k));
    h ^= k;
  }
  *out = h;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_zobrist_update(const datamunge_algorithms_ZobristTable* table, uint64_t hash,
                                                     size_t cell, int old_piece, int new_piece, uint64_t* out) {
  uint64_t k = 0;
  DATAMUNGE_TRY(datamunge_algorithms_zobrist_key(table, cell, old_piece, &k));
  hash ^= k;
  DATAMUNGE_TRY(datamunge_algorithms_zobrist_key(table, cell, new_piece, &k));
  hash ^= k;
  *out = hash;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_zobrist_hash_hex(uint64_t value, char out[19]) {
  snprintf(out, DATAMUNGE_ALGORITHMS_ZOBRIST_HEX_SIZE, "0x%016" PRIx64, value);
}

/** @brief Set bits by Kernighan's recurrence. */
static int changed_bits(uint64_t value) {
  int n = 0;
  while (value) {
    value &= value - 1;
    ++n;
  }
  return n;
}

datamunge_status datamunge_algorithms_zobrist_boards(const double* const* columns, const uint8_t* const* valid,
                                                     size_t ncols, size_t nrows, size_t num_pieces, int* out) {
  if (num_pieces == 0 || num_pieces > (size_t)INT_MAX)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "zobrist_boards: invalid category count");
  for (size_t c = 0; c < ncols; ++c)
    for (size_t r = 0; r < nrows; ++r) {
      if (valid && valid[c] && !valid[c][r])
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NullableColumn::at cannot access null value");
      const double value = columns[c][r];
      if (!isfinite(value) || value < 0 || value >= (double)num_pieces || value != floor(value))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "zobrist_boards: expected finite integer category");
      out[r * ncols + c] = (int)value;
    }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_zobrist_transition(const datamunge_algorithms_ZobristTable* table,
                                                         const int* before, size_t before_size, const int* after,
                                                         size_t after_size, datamunge_algorithms_ZobristStep** steps,
                                                         size_t* count) {
  *steps = NULL;
  *count = 0;
  uint64_t hash = 0, ignored = 0;
  DATAMUNGE_TRY(datamunge_algorithms_zobrist_hash(table, before, before_size, &hash));
  DATAMUNGE_TRY(datamunge_algorithms_zobrist_hash(table, after, after_size, &ignored));
  size_t changed = 0;
  for (size_t c = 0; c < before_size; ++c) changed += before[c] != after[c];
  if (changed == 0) return DATAMUNGE_OK;
  int* board = (int*)datamunge_alloc(before_size * sizeof(int));
  datamunge_algorithms_ZobristStep* out =
      (datamunge_algorithms_ZobristStep*)datamunge_alloc(changed * sizeof(datamunge_algorithms_ZobristStep));
  if (!board || !out) {
    datamunge_free(board);
    datamunge_free(out);
    return no_memory();
  }
  memcpy(board, before, before_size * sizeof(int));
  size_t k = 0;
  for (size_t c = 0; c < before_size; ++c) {
    if (before[c] == after[c]) continue;
    uint64_t next = 0, full = 0;
    /* Both boards were validated above, so these lookups cannot fail. */
    (void)datamunge_algorithms_zobrist_update(table, hash, c, before[c], after[c], &next);
    board[c] = after[c];
    (void)datamunge_algorithms_zobrist_hash(table, board, before_size, &full);
    datamunge_algorithms_ZobristStep* s = &out[k++];
    s->cell = c;
    s->old_piece = before[c];
    s->new_piece = after[c];
    s->flipped_bits = changed_bits(hash ^ next);
    s->verified = next == full ? 1 : 0;
    s->incremental = next;
    s->full = full;
    hash = next;
  }
  datamunge_free(board);
  *steps = out;
  *count = changed;
  return DATAMUNGE_OK;
}

/** @brief std::vector<int> operator< (lexicographic, shorter prefix first). */
static int board_less(const int* a, size_t na, const int* b, size_t nb) {
  const size_t n = na < nb ? na : nb;
  for (size_t i = 0; i < n; ++i) {
    if (a[i] < b[i]) return 1;
    if (b[i] < a[i]) return 0;
  }
  return na < nb;
}

/** @brief Stable merge sort of board indices. */
static void sort_boards(size_t* idx, size_t* tmp, size_t n, const int* const* boards, const size_t* sizes) {
  if (n < 2) return;
  const size_t h = n / 2;
  sort_boards(idx, tmp, h, boards, sizes);
  sort_boards(idx + h, tmp, n - h, boards, sizes);
  size_t i = 0, j = h, k = 0;
  while (i < h && j < n) {
    if (board_less(boards[idx[j]], sizes[idx[j]], boards[idx[i]], sizes[idx[i]])) tmp[k++] = idx[j++];
    else tmp[k++] = idx[i++];
  }
  while (i < h) tmp[k++] = idx[i++];
  while (j < n) tmp[k++] = idx[j++];
  memcpy(idx, tmp, n * sizeof(size_t));
}

static int cmp_u64(const void* a, const void* b) {
  const uint64_t x = *(const uint64_t*)a, y = *(const uint64_t*)b;
  return (x > y) - (x < y);
}

datamunge_status datamunge_algorithms_zobrist_collision_profile(const int* const* boards, const size_t* sizes,
                                                                size_t nboards, size_t num_pieces, const int* widths,
                                                                size_t nwidths, size_t repetitions, uint64_t seed,
                                                                double* out) {
  if (repetitions == 0 || num_pieces == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "zobrist_collision_profile: counts must be positive");
  for (size_t j = 0; j < nwidths; ++j)
    if (widths[j] < 1 || widths[j] > 64)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "zobrist_collision_profile: width outside [1,64]");
  const size_t cells = nboards == 0 ? 0 : sizes[0];
  if (cells != 0 && num_pieces > SIZE_MAX / sizeof(uint64_t) / cells) return no_memory();
  size_t* idx = (size_t*)datamunge_alloc((nboards ? nboards : 1) * sizeof(size_t));
  size_t* tmp = (size_t*)datamunge_alloc((nboards ? nboards : 1) * sizeof(size_t));
  uint64_t* keys = (uint64_t*)datamunge_alloc((cells != 0 && num_pieces != 0 ? cells * num_pieces : 1) * sizeof(uint64_t));
  uint64_t* hashes = (uint64_t*)datamunge_alloc((nboards ? nboards : 1) * sizeof(uint64_t));
  uint64_t* masked = (uint64_t*)datamunge_alloc((nboards ? nboards : 1) * sizeof(uint64_t));
  datamunge_status st = DATAMUNGE_OK;
  if (!idx || !tmp || !keys || !hashes || !masked) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < nboards; ++i) idx[i] = i;
  sort_boards(idx, tmp, nboards, boards, sizes);
  size_t distinct = 0; /* unique boards, in std::set order */
  for (size_t i = 0; i < nboards; ++i)
    if (distinct == 0 || board_less(boards[idx[distinct - 1]], sizes[idx[distinct - 1]], boards[idx[i]], sizes[idx[i]]))
      idx[distinct++] = idx[i];
  double* bits = out;
  double* total = out + nwidths;
  double* minimum = out + 2 * nwidths;
  double* maximum = out + 3 * nwidths;
  double* expected = out + 4 * nwidths;
  for (size_t j = 0; j < nwidths; ++j) {
    total[j] = 0;
    minimum[j] = INFINITY;
    maximum[j] = 0;
  }
  for (size_t rep = 0; rep < repetitions; ++rep) {
    st = datamunge_algorithms_zobrist_init(cells, num_pieces, seed + rep, keys);
    if (st != DATAMUNGE_OK) goto done;
    for (size_t i = 0; i < distinct; ++i) {
      const int* b = boards[idx[i]];
      if (sizes[idx[i]] != cells) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "zobrist_hash: board size mismatch");
        goto done;
      }
      uint64_t h = 0;
      for (size_t c = 0; c < cells; ++c) {
        const size_t p = (size_t)b[c];
        if (p >= num_pieces) {
          st = range_error(p, num_pieces);
          goto done;
        }
        h ^= keys[c * num_pieces + p];
      }
      hashes[i] = h;
    }
    for (size_t j = 0; j < nwidths; ++j) {
      const uint64_t mask = widths[j] == 64 ? ~(uint64_t)0 : ((uint64_t)1 << widths[j]) - 1;
      for (size_t i = 0; i < distinct; ++i) masked[i] = hashes[i] & mask;
      qsort(masked, distinct, sizeof(uint64_t), cmp_u64);
      /* Each group of k equal masked hashes contributes 0 + 1 + ... + (k - 1) pairs (exact). */
      double pairs = 0;
      for (size_t i = 0; i < distinct;) {
        size_t k = i + 1;
        while (k < distinct && masked[k] == masked[i]) ++k;
        for (size_t c = 0; c < k - i; ++c) pairs += (double)c;
        i = k;
      }
      total[j] += pairs;
      minimum[j] = pairs < minimum[j] ? pairs : minimum[j];
      maximum[j] = maximum[j] < pairs ? pairs : maximum[j];
    }
  }
  {
    const double n = (double)distinct;
    for (size_t j = 0; j < nwidths; ++j) {
      bits[j] = widths[j];
      total[j] /= (double)repetitions;
      expected[j] = ldexp(n * (n - 1) / 2, -widths[j]);
    }
  }
done:
  datamunge_free(idx);
  datamunge_free(tmp);
  datamunge_free(keys);
  datamunge_free(hashes);
  datamunge_free(masked);
  return st;
}
