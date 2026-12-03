/** @file zobrist_hashing_test.c
 *  @brief The C Zobrist API: keys, hashes, updates, transitions, boards and collision profiles. */
#include <datamunge/algorithms/zobrist_hashing.h>
#include <datamunge/base/alloc.h>
#include <math.h>

#include "../check.h"

int main(void) {
  uint64_t keys[3 * 4];
  CHECK_OK(datamunge_algorithms_zobrist_init(3, 4, 42, keys));
  datamunge_random_MersenneTwister64 rng;
  datamunge_random_MersenneTwister64_seed(&rng, 42);
  CHECK(keys[0] == 0 && keys[4] == 0 && keys[8] == 0);
  CHECK(keys[1] == datamunge_random_MersenneTwister64_next(&rng)); /* raw MT19937-64 words */
  CHECK_STATUS(datamunge_algorithms_zobrist_init(3, 0, 42, keys), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "zobrist_init: no categories");

  const uint64_t* rows[3] = {keys, keys + 4, keys + 8};
  const size_t sizes[3] = {4, 4, 4};
  datamunge_algorithms_ZobristTable t = {3, 4, rows, sizes, 3};
  const int board[3] = {1, 0, 3};
  uint64_t h = 0, u = 0, full = 0;
  CHECK_OK(datamunge_algorithms_zobrist_hash(&t, board, 3, &h));
  CHECK(h == (keys[1] ^ keys[11]));
  CHECK_OK(datamunge_algorithms_zobrist_update(&t, h, 1, 0, 2, &u));
  const int board2[3] = {1, 2, 3};
  CHECK_OK(datamunge_algorithms_zobrist_hash(&t, board2, 3, &full));
  CHECK(u == full);
  CHECK_STATUS(datamunge_algorithms_zobrist_hash(&t, board, 2, &h), DATAMUNGE_INVALID_ARGUMENT);
  const int bad[3] = {1, 4, 0};
  CHECK_STATUS(datamunge_algorithms_zobrist_hash(&t, bad, 3, &h), DATAMUNGE_OUT_OF_RANGE);

  char hex[DATAMUNGE_ALGORITHMS_ZOBRIST_HEX_SIZE];
  datamunge_algorithms_zobrist_hash_hex(0xabcULL, hex);
  CHECK_STR(hex, "0x0000000000000abc");

  datamunge_algorithms_ZobristStep* steps = NULL;
  size_t count = 0;
  const int after[3] = {2, 2, 3};
  CHECK_OK(datamunge_algorithms_zobrist_transition(&t, board, 3, after, 3, &steps, &count));
  CHECK(count == 2 && steps[0].cell == 0 && steps[1].cell == 1);
  CHECK(steps[0].verified == 1 && steps[1].verified == 1);
  CHECK(steps[0].old_piece == 1 && steps[0].new_piece == 2);
  datamunge_free(steps);
  CHECK_OK(datamunge_algorithms_zobrist_transition(&t, board, 3, board, 3, &steps, &count));
  CHECK(count == 0 && steps == NULL);

  const double c0[] = {0, 1, 2}, c1[] = {1, 1, 0};
  const double* cols[] = {c0, c1};
  int out[6];
  CHECK_OK(datamunge_algorithms_zobrist_boards(cols, NULL, 2, 3, 3, out));
  CHECK(out[0] == 0 && out[1] == 1 && out[4] == 2 && out[5] == 0);
  CHECK_STATUS(datamunge_algorithms_zobrist_boards(cols, NULL, 2, 3, 2, out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "zobrist_boards: expected finite integer category");
  CHECK_STATUS(datamunge_algorithms_zobrist_boards(cols, NULL, 2, 3, 0, out), DATAMUNGE_INVALID_ARGUMENT);

  /* Four distinct boards (one duplicate): 64-bit hashes never collide; 1 bit gives >= 2 pairs. */
  const int b0[] = {0, 0}, b1[] = {0, 1}, b2[] = {1, 0}, b3[] = {1, 1};
  const int* boards[] = {b3, b0, b1, b2, b0};
  const size_t bs[] = {2, 2, 2, 2, 2};
  const int widths[] = {1, 64};
  double prof[10];
  CHECK_OK(datamunge_algorithms_zobrist_collision_profile(boards, bs, 5, 2, widths, 2, 8, 2024, prof));
  CHECK(prof[0] == 1 && prof[1] == 64);
  CHECK(prof[3] == 0);       /* mean pairs at 64 bits */
  CHECK(prof[4] >= 2);       /* min pairs at 1 bit: pigeonhole over 4 hashes */
  CHECK(prof[8] == 3 && prof[9] == ldexp(6.0, -64));
  const int wbad[] = {65};
  CHECK_STATUS(datamunge_algorithms_zobrist_collision_profile(boards, bs, 5, 2, wbad, 1, 8, 1, prof),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_zobrist_collision_profile(boards, bs, 5, 2, widths, 2, 0, 1, prof),
               DATAMUNGE_INVALID_ARGUMENT);
  const int* boards2[] = {b0, b1};
  const size_t bs2[] = {2, 1};
  CHECK_STATUS(datamunge_algorithms_zobrist_collision_profile(boards2, bs2, 2, 2, widths, 2, 1, 1, prof),
               DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
