/** @file permutation_moves.c
 *  @brief 2-opt and 3-opt moves on permutation tours. */
#include <datamunge/optim/permutation_moves.h>

/** @brief Reverses t[first, last). */
static void reverse(size_t* t, size_t first, size_t last) {
  while (first + 1 < last) {
    const size_t tmp = t[first];
    t[first] = t[last - 1];
    t[last - 1] = tmp;
    ++first;
    --last;
  }
}

datamunge_status datamunge_optim_sample_two_opt(size_t size, datamunge_random_Source* source, int* found,
                                                datamunge_optim_TwoOptMove* out) {
  *found = 0;
  if (size < 4) return DATAMUNGE_OK;
  for (;;) {
    uint64_t a, b;
    DATAMUNGE_TRY(datamunge_random_uniform_u64(source, 1, size, &a));
    DATAMUNGE_TRY(datamunge_random_uniform_u64(source, 1, size, &b));
    size_t first = (size_t)a, last = (size_t)b;
    if (first > last) {
      const size_t tmp = first;
      first = last;
      last = tmp;
    }
    if (last - first >= 2 && last - first <= size - 2) {
      out->first = first;
      out->last = last;
      *found = 1;
      return DATAMUNGE_OK;
    }
  }
}

datamunge_status datamunge_optim_apply_two_opt(size_t* tour, size_t size, datamunge_optim_TwoOptMove move) {
  if (size < 4 || move.first == 0 || move.last > size || move.first >= move.last || move.last - move.first < 2 ||
      move.last - move.first > size - 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "2-opt requires two nonadjacent edges");
  reverse(tour, move.first, move.last);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_sample_three_opt(size_t size, datamunge_random_Source* source, int* found,
                                                  datamunge_optim_ThreeOptMove* out) {
  *found = 0;
  if (size < 6) return DATAMUNGE_OK;
  for (;;) {
    uint64_t c[3];
    for (int i = 0; i < 3; ++i) DATAMUNGE_TRY(datamunge_random_uniform_u64(source, 1, size, &c[i]));
    /* Sort the three cuts. */
    for (int i = 1; i < 3; ++i)
      for (int j = i; j > 0 && c[j] < c[j - 1]; --j) {
        const uint64_t tmp = c[j];
        c[j] = c[j - 1];
        c[j - 1] = tmp;
      }
    const size_t c0 = (size_t)c[0], c1 = (size_t)c[1], c2 = (size_t)c[2];
    if (c1 - c0 >= 2 && c2 - c1 >= 2 && c2 - c0 <= size - 2) {
      uint64_t pattern;
      DATAMUNGE_TRY(datamunge_random_uniform_u64(source, 0, 3, &pattern));
      out->first = c0;
      out->middle = c1;
      out->last = c2;
      out->pattern = (int)pattern;
      *found = 1;
      return DATAMUNGE_OK;
    }
  }
}

datamunge_status datamunge_optim_apply_three_opt(size_t* tour, size_t size, datamunge_optim_ThreeOptMove move) {
  if (size < 6 || move.first == 0 || move.last > size || move.first >= move.middle || move.middle >= move.last ||
      move.middle - move.first < 2 || move.last - move.middle < 2 || move.last - move.first > size - 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "3-opt requires three pairwise nonadjacent edges");
  switch (move.pattern) {
    case DATAMUNGE_OPTIM_THREE_OPT_REVERSE_BOTH:
      reverse(tour, move.first, move.middle);
      reverse(tour, move.middle, move.last);
      return DATAMUNGE_OK;
    case DATAMUNGE_OPTIM_THREE_OPT_EXCHANGE:
      break;
    case DATAMUNGE_OPTIM_THREE_OPT_EXCHANGE_FIRST:
      reverse(tour, move.first, move.middle);
      break;
    case DATAMUNGE_OPTIM_THREE_OPT_EXCHANGE_SECOND:
      reverse(tour, move.middle, move.last);
      break;
    default:
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Unknown 3-opt reconnection");
  }
  /* Rotate [first, last) left so that [middle, last) comes first: three reversals. */
  reverse(tour, move.first, move.middle);
  reverse(tour, move.middle, move.last);
  reverse(tour, move.first, move.last);
  return DATAMUNGE_OK;
}
