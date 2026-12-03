/** @file zobrist_hashing.h
 *  @brief Zobrist hashing: random (cell, piece) keys, XOR board hashes, O(1) updates, update
 *         traces and masked-width collision profiles.
 *
 *  Keys come from MT19937-64 raw outputs (the stream of std::mt19937_64 with a full-range
 *  std::uniform_int_distribution<uint64_t>); piece 0 has key 0.
 *
 *  C++: datamunge/algorithms/zobrist_hashing.hpp wraps this API (DataFrame assembly and the
 *  nested-vector ZobristTable stay C++).
 *
 *  Reference: A. L. Zobrist (1970), A New Hashing Method With Application for Game Playing,
 *  Wisconsin TR88.
 */
#ifndef DATAMUNGE_ALGORITHMS_ZOBRIST_HASHING_H
#define DATAMUNGE_ALGORITHMS_ZOBRIST_HASHING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/random/random.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Number of numeric columns of datamunge_algorithms_zobrist_collision_profile(). */
#define DATAMUNGE_ALGORITHMS_ZOBRIST_PROFILE_COLUMNS 5
/** @brief Buffer size of datamunge_algorithms_zobrist_hash_hex() including the terminator. */
#define DATAMUNGE_ALGORITHMS_ZOBRIST_HEX_SIZE 19

/** @brief Borrowed view of a key table: row c holds row_sizes[c] keys of cell c.
 *
 *  Lookups check the cell against row_count and the piece against the row size, like
 *  std::vector::at (DATAMUNGE_OUT_OF_RANGE). Boards must have num_cells entries. */
typedef struct datamunge_algorithms_ZobristTable {
  size_t num_cells;              /**< Cells per board. */
  size_t num_pieces;             /**< Categories, including the empty piece 0. */
  const uint64_t* const* rows;   /**< Key rows (row_count). */
  const size_t* row_sizes;       /**< Keys per row (row_count). */
  size_t row_count;              /**< Number of rows. */
} datamunge_algorithms_ZobristTable;

/** @brief One changed cell of datamunge_algorithms_zobrist_transition(). */
typedef struct datamunge_algorithms_ZobristStep {
  size_t cell;          /**< Changed cell. */
  int old_piece;        /**< Piece before. */
  int new_piece;        /**< Piece after. */
  int flipped_bits;     /**< Hash bits changed by this update. */
  int verified;         /**< 1 if the incremental hash equals a full rehash. */
  uint64_t incremental; /**< Hash after the incremental update. */
  uint64_t full;        /**< Full rehash of the partially updated board. */
} datamunge_algorithms_ZobristStep;

/** @brief Seeds @p rng for key generation after checking @p num_pieces.
 *  @param rng The engine to seed (MT19937-64 with @p seed).
 *  @param num_pieces Categories per cell (positive).
 *  @param seed Engine seed.
 *  @return DATAMUNGE_INVALID_ARGUMENT if num_pieces is zero. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_zobrist_seed(datamunge_random_MersenneTwister64* rng,
                                                                   size_t num_pieces, uint64_t seed);

/** @brief Fills the keys of one cell: 0 for piece 0, then one raw engine word per piece.
 *  @param rng Seeded engine (advanced by num_pieces - 1 words).
 *  @param num_pieces Keys to write.
 *  @param row Receives num_pieces keys. */
DATAMUNGE_C_API void datamunge_algorithms_zobrist_fill_row(datamunge_random_MersenneTwister64* rng,
                                                           size_t num_pieces, uint64_t* row);

/** @brief A complete row-major key table (cell c at keys + c * num_pieces).
 *  @param num_cells Cells.
 *  @param num_pieces Categories (positive).
 *  @param seed Engine seed.
 *  @param keys Caller buffer of num_cells * num_pieces keys.
 *  @return DATAMUNGE_INVALID_ARGUMENT if num_pieces is zero. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_zobrist_init(size_t num_cells, size_t num_pieces,
                                                                   uint64_t seed, uint64_t* keys);

/** @brief Key of (cell, piece), checked like std::vector::at.
 *  @param table The table.
 *  @param cell Cell index.
 *  @param piece Piece (negative values are out of range).
 *  @param out Receives the key.
 *  @return DATAMUNGE_OUT_OF_RANGE for a bad cell or piece. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_zobrist_key(const datamunge_algorithms_ZobristTable* table,
                                                                  size_t cell, int piece, uint64_t* out);

/** @brief XOR of the keys of a board.
 *  @param table The table.
 *  @param board Pieces per cell.
 *  @param size Board length (must equal num_cells).
 *  @param out Receives the hash.
 *  @return DATAMUNGE_INVALID_ARGUMENT on a size mismatch, DATAMUNGE_OUT_OF_RANGE for a bad piece. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_zobrist_hash(const datamunge_algorithms_ZobristTable* table,
                                                                   const int* board, size_t size, uint64_t* out);

/** @brief O(1) update of @p hash when @p cell changes from @p old_piece to @p new_piece.
 *  @param table The table.
 *  @param hash Current hash.
 *  @param cell Changed cell.
 *  @param old_piece Piece removed.
 *  @param new_piece Piece added.
 *  @param out Receives the updated hash.
 *  @return DATAMUNGE_OUT_OF_RANGE for a bad cell or piece. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_zobrist_update(const datamunge_algorithms_ZobristTable* table,
                                                                     uint64_t hash, size_t cell, int old_piece,
                                                                     int new_piece, uint64_t* out);

/** @brief Formats a hash as "0x" and sixteen lowercase hexadecimal digits.
 *  @param value The hash.
 *  @param out Receives DATAMUNGE_ALGORITHMS_ZOBRIST_HEX_SIZE bytes including the terminator. */
DATAMUNGE_C_API void datamunge_algorithms_zobrist_hash_hex(uint64_t value, char out[19]);

/** @brief Converts numeric columns into boards (row r, column c at out[r * ncols + c]).
 *
 *  Columns are checked in order; each value must be a finite integer in [0, num_pieces).
 *  @param columns Column values (ncols pointers of nrows values).
 *  @param valid Per-column validity flags (NULL, or entries that may be NULL for no nulls).
 *  @param ncols Columns.
 *  @param nrows Rows.
 *  @param num_pieces Categories, in [1, INT_MAX].
 *  @param out Caller buffer of nrows * ncols ints.
 *  @return DATAMUNGE_INVALID_ARGUMENT for a bad category count, null or category. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_zobrist_boards(const double* const* columns,
                                                                     const uint8_t* const* valid, size_t ncols,
                                                                     size_t nrows, size_t num_pieces, int* out);

/** @brief Replays the changed cells of @p before -> @p after one update at a time.
 *  @param table The table.
 *  @param before Initial board.
 *  @param before_size Its length (must equal num_cells).
 *  @param after Target board.
 *  @param after_size Its length (must equal num_cells).
 *  @param steps Receives the library-allocated steps (NULL when none); free with datamunge_free().
 *  @param count Receives the number of steps.
 *  @return As datamunge_algorithms_zobrist_hash() for either board, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_zobrist_transition(
    const datamunge_algorithms_ZobristTable* table, const int* before, size_t before_size, const int* after,
    size_t after_size, datamunge_algorithms_ZobristStep** steps, size_t* count);

/** @brief Colliding pairs of the distinct boards' hashes masked to each width, over
 *         @p repetitions fresh tables seeded seed, seed + 1, ...
 *
 *  Column-major output (column k at out + k * nwidths): bits, mean_pairs, min_pairs,
 *  max_pairs, expected_pairs (= n(n-1)/2 * 2^-bits for n distinct boards).
 *  @param boards Boards (nboards pointers).
 *  @param sizes Board lengths; the first board fixes the cell count.
 *  @param nboards Number of boards.
 *  @param num_pieces Categories (positive).
 *  @param widths Mask widths in [1,64].
 *  @param nwidths Number of widths.
 *  @param repetitions Tables to draw (positive).
 *  @param seed First seed.
 *  @param out Caller buffer of 5 * nwidths doubles.
 *  @return DATAMUNGE_INVALID_ARGUMENT for bad counts, widths or board sizes, DATAMUNGE_OUT_OF_RANGE
 *          for a bad piece, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_zobrist_collision_profile(
    const int* const* boards, const size_t* sizes, size_t nboards, size_t num_pieces, const int* widths,
    size_t nwidths, size_t repetitions, uint64_t seed, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_ZOBRIST_HASHING_H */
