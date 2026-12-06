/** @file bead_sort.c
 *  @brief Bead sort through conjugate partitions and explicit gravity simulation. */
#include <datamunge/algorithms/bead_sort.h>
#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <string.h>

/** @brief Return the largest part, treating an empty partition as zero. */
static unsigned largest_part(const unsigned* parts, size_t count) {
  unsigned largest = 0;
  for (size_t i = 0; i < count; ++i)
    if (largest < parts[i]) largest = parts[i];
  return largest;
}

datamunge_status datamunge_algorithms_conjugate_partition(const unsigned* parts, size_t count,
                                                         unsigned** columns, size_t* width) {
  const size_t largest = largest_part(parts, count);
  if (!largest) {
    *columns = NULL;
    *width = 0;
    return DATAMUNGE_OK;
  }
  if (largest >= (size_t)PTRDIFF_MAX / sizeof(unsigned))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "cannot create std::vector larger than max_size()");
  unsigned* histogram = datamunge_calloc((size_t)largest + 1, sizeof *histogram);
  if (!histogram) return DATAMUNGE_NO_MEMORY;
  unsigned* result = datamunge_alloc((size_t)largest * sizeof *result);
  if (!result) {
    datamunge_free(histogram);
    return DATAMUNGE_NO_MEMORY;
  }
  for (size_t i = 0; i < count; ++i) ++histogram[parts[i]];
  unsigned above = 0;
  for (size_t j = largest; j > 0; --j) {
    above += histogram[j];
    result[j - 1] = above;
  }
  datamunge_free(histogram);
  *columns = result;
  *width = largest;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_bead_sort(unsigned* values, size_t count) {
  unsigned *columns = NULL, *rows = NULL;
  size_t width = 0, row_count = 0;
  DATAMUNGE_TRY(datamunge_algorithms_conjugate_partition(values, count, &columns, &width));
  const datamunge_status status = datamunge_algorithms_conjugate_partition(columns, width, &rows, &row_count);
  datamunge_free(columns);
  if (status != DATAMUNGE_OK) return status;
  for (size_t i = 0; i < count; ++i) values[count - 1 - i] = i < row_count ? rows[i] : 0;
  datamunge_free(rows);
  return DATAMUNGE_OK;
}

void datamunge_algorithms_BeadFall_free(datamunge_algorithms_BeadFall* fall) {
  if (!fall) return;
  datamunge_free(fall->before);
  datamunge_free(fall->after);
  datamunge_free(fall->moves_per_tick);
  *fall = (datamunge_algorithms_BeadFall){0};
}

/** @brief Advance the settled-grid candidate by a tick and count moved beads. */
static long long fall_tick(unsigned char* grid, size_t rows, size_t cols) {
  long long moved = 0;
  for (size_t r = rows; r-- > 1;) {
    unsigned char* previous = grid + (r - 1) * cols;
    unsigned char* current = previous + cols;
    for (size_t c = 0; c < cols; ++c)
      if (current[c] == 0 && previous[c] == 1) {
        current[c] = 2;
        previous[c] = 0;
        ++moved;
      }
  }
  for (size_t i = 0; i < rows * cols; ++i)
    if (grid[i] == 2) grid[i] = 1;
  return moved;
}

datamunge_status datamunge_algorithms_bead_sort_gravity(const unsigned* values, size_t count,
                                                       datamunge_algorithms_BeadFall* out) {
  const unsigned largest = largest_part(values, count);
  if (largest && count > 100000000u / largest)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bead_sort_gravity: grid larger than 1e8 cells");
  datamunge_algorithms_BeadFall fall = {.rows = count, .cols = largest};
  const size_t cells = count * largest;
  if (cells) {
    fall.before = datamunge_calloc(cells, 1);
    fall.after = datamunge_alloc(cells);
    if (!fall.before || !fall.after) goto no_memory;
    for (size_t r = 0; r < count; ++r) memset(fall.before + r * largest, 1, values[r]);
    memcpy(fall.after, fall.before, cells);

    size_t capacity = 0;
    for (long long moved; (moved = fall_tick(fall.after, count, largest));) {
      if ((size_t)fall.ticks == capacity) {
        capacity = capacity ? capacity * 2 : 1;
        void* buffer = datamunge_realloc(fall.moves_per_tick, capacity * sizeof *fall.moves_per_tick);
        if (!buffer) goto no_memory;
        fall.moves_per_tick = buffer;
      }
      fall.moves_per_tick[fall.ticks++] = moved;
      fall.bead_moves += moved;
    }
  }
  *out = fall;
  return DATAMUNGE_OK;

no_memory:
  datamunge_algorithms_BeadFall_free(&fall);
  return DATAMUNGE_NO_MEMORY;
}
