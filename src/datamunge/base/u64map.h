/** @file u64map.h
 *  @brief Private open-addressing map from uint64_t keys to size_t values (first-insertion
 *         wins), for orbit/cycle detection and similar library-internal bookkeeping.
 *  Library-internal (not installed).
 */
#ifndef DATAMUNGE_BASE_U64MAP_H
#define DATAMUNGE_BASE_U64MAP_H

#include <datamunge/base/alloc.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

typedef struct datamunge_u64map {
  uint64_t* keys;
  size_t* values;
  unsigned char* used;
  size_t capacity; /* power of two, or 0 */
  size_t size;
} datamunge_u64map;

static inline void datamunge_u64map_init(datamunge_u64map* m) {
  m->keys = NULL;
  m->values = NULL;
  m->used = NULL;
  m->capacity = 0;
  m->size = 0;
}

static inline void datamunge_u64map_free(datamunge_u64map* m) {
  datamunge_free(m->keys);
  datamunge_free(m->values);
  datamunge_free(m->used);
  datamunge_u64map_init(m);
}

static inline size_t datamunge_u64map_slot(uint64_t key, size_t mask) {
  key ^= key >> 33;
  key *= 0xff51afd7ed558ccdULL;
  key ^= key >> 33;
  return (size_t)key & mask;
}

/** @brief Finds @p key; returns 1 and sets *value when present. */
static inline int datamunge_u64map_find(const datamunge_u64map* m, uint64_t key, size_t* value) {
  if (!m->capacity) return 0;
  const size_t mask = m->capacity - 1;
  for (size_t i = datamunge_u64map_slot(key, mask);; i = (i + 1) & mask) {
    if (!m->used[i]) return 0;
    if (m->keys[i] == key) {
      *value = m->values[i];
      return 1;
    }
  }
}

static inline datamunge_status datamunge_u64map_grow(datamunge_u64map* m) {
  const size_t capacity = m->capacity ? m->capacity * 2 : 64;
  uint64_t* keys = (uint64_t*)datamunge_alloc(capacity * sizeof *keys);
  size_t* values = (size_t*)datamunge_alloc(capacity * sizeof *values);
  unsigned char* used = (unsigned char*)datamunge_alloc(capacity);
  if (!keys || !values || !used) {
    datamunge_free(keys);
    datamunge_free(values);
    datamunge_free(used);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  for (size_t i = 0; i < capacity; ++i) used[i] = 0;
  for (size_t i = 0; i < m->capacity; ++i)
    if (m->used[i]) {
      size_t j = datamunge_u64map_slot(m->keys[i], capacity - 1);
      while (used[j]) j = (j + 1) & (capacity - 1);
      used[j] = 1;
      keys[j] = m->keys[i];
      values[j] = m->values[i];
    }
  datamunge_free(m->keys);
  datamunge_free(m->values);
  datamunge_free(m->used);
  m->keys = keys;
  m->values = values;
  m->used = used;
  m->capacity = capacity;
  return DATAMUNGE_OK;
}

/** @brief Inserts key -> value unless present; *existing receives the stored value and
 *  *inserted whether this call inserted. */
static inline datamunge_status datamunge_u64map_emplace(datamunge_u64map* m, uint64_t key, size_t value,
                                                        size_t* existing, int* inserted) {
  if (datamunge_u64map_find(m, key, existing)) {
    *inserted = 0;
    return DATAMUNGE_OK;
  }
  if ((m->size + 1) * 4 > m->capacity * 3) DATAMUNGE_TRY(datamunge_u64map_grow(m));
  const size_t mask = m->capacity - 1;
  size_t i = datamunge_u64map_slot(key, mask);
  while (m->used[i]) i = (i + 1) & mask;
  m->used[i] = 1;
  m->keys[i] = key;
  m->values[i] = value;
  ++m->size;
  *existing = value;
  *inserted = 1;
  return DATAMUNGE_OK;
}

#endif /* DATAMUNGE_BASE_U64MAP_H */
