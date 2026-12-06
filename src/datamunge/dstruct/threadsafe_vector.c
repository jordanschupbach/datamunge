/** @file threadsafe_vector.c
 *  @brief ThreadSafeVector and the block-parallel loop of threadsafe_vector.h. */
#include <datamunge/base/alloc.h>
#include <datamunge/dstruct/threadsafe_vector.h>

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "../base/platform/alignment.h"

#include "../base/platform/atomic.h"
#include "../base/platform/thread.h"

struct datamunge_dstruct_ThreadSafeVector {
  datamunge_rwlock* lock;
  datamunge_dstruct_DynamicArray* data;
  datamunge_dstruct_ElementType type;
};

datamunge_status datamunge_dstruct_ThreadSafeVector_create(const datamunge_dstruct_ElementType* type,
                                                           datamunge_dstruct_ThreadSafeVector** out) {
  *out = NULL;
  datamunge_dstruct_ThreadSafeVector* v =
      (datamunge_dstruct_ThreadSafeVector*)datamunge_calloc(1, sizeof *v);
  if (!v) return datamunge_error(DATAMUNGE_NO_MEMORY, "ThreadSafeVector: out of memory");
  datamunge_status status = datamunge_dstruct_DynamicArray_create(type, &v->data);
  if (status == DATAMUNGE_OK) status = datamunge_rwlock_create(&v->lock);
  if (status != DATAMUNGE_OK) {
    datamunge_dstruct_ThreadSafeVector_free(v);
    return status;
  }
  v->type = *type;
  *out = v;
  return DATAMUNGE_OK;
}

void datamunge_dstruct_ThreadSafeVector_free(datamunge_dstruct_ThreadSafeVector* v) {
  if (!v) return;
  datamunge_dstruct_DynamicArray_free(v->data);
  datamunge_rwlock_free(v->lock);
  datamunge_free(v);
}

datamunge_status datamunge_dstruct_ThreadSafeVector_copy(datamunge_dstruct_ThreadSafeVector* v,
                                                         datamunge_dstruct_ThreadSafeVector** out) {
  *out = NULL;
  datamunge_dstruct_ThreadSafeVector* c = (datamunge_dstruct_ThreadSafeVector*)datamunge_calloc(1, sizeof *c);
  if (!c) return datamunge_error(DATAMUNGE_NO_MEMORY, "ThreadSafeVector: out of memory");
  c->type = v->type;
  datamunge_status status = datamunge_rwlock_create(&c->lock);
  if (status == DATAMUNGE_OK) {
    datamunge_rwlock_read_lock(v->lock);
    status = datamunge_dstruct_DynamicArray_copy(v->data, &c->data);
    datamunge_rwlock_read_unlock(v->lock);
  }
  if (status != DATAMUNGE_OK) {
    datamunge_dstruct_ThreadSafeVector_free(c);
    return status;
  }
  *out = c;
  return DATAMUNGE_OK;
}

void datamunge_dstruct_ThreadSafeVector_swap(datamunge_dstruct_ThreadSafeVector* a,
                                             datamunge_dstruct_ThreadSafeVector* b) {
  if (a == b) return;
  datamunge_dstruct_ThreadSafeVector* first = (uintptr_t)a < (uintptr_t)b ? a : b;
  datamunge_dstruct_ThreadSafeVector* second = first == a ? b : a;
  datamunge_rwlock_write_lock(first->lock);
  datamunge_rwlock_write_lock(second->lock);
  datamunge_dstruct_DynamicArray* t = a->data;
  a->data = b->data;
  b->data = t;
  datamunge_rwlock_write_unlock(second->lock);
  datamunge_rwlock_write_unlock(first->lock);
}

size_t datamunge_dstruct_ThreadSafeVector_size(datamunge_dstruct_ThreadSafeVector* v) {
  datamunge_rwlock_read_lock(v->lock);
  const size_t n = datamunge_dstruct_DynamicArray_size(v->data);
  datamunge_rwlock_read_unlock(v->lock);
  return n;
}

datamunge_status datamunge_dstruct_ThreadSafeVector_reserve(datamunge_dstruct_ThreadSafeVector* v, size_t capacity) {
  datamunge_rwlock_write_lock(v->lock);
  const datamunge_status status = datamunge_dstruct_DynamicArray_reserve(v->data, capacity);
  datamunge_rwlock_write_unlock(v->lock);
  return status;
}

void datamunge_dstruct_ThreadSafeVector_clear(datamunge_dstruct_ThreadSafeVector* v) {
  datamunge_rwlock_write_lock(v->lock);
  datamunge_dstruct_DynamicArray_clear(v->data);
  datamunge_rwlock_write_unlock(v->lock);
}

datamunge_status datamunge_dstruct_ThreadSafeVector_push_back(datamunge_dstruct_ThreadSafeVector* v, void* value) {
  datamunge_rwlock_write_lock(v->lock);
  const datamunge_status status = datamunge_dstruct_DynamicArray_push_back(v->data, value);
  datamunge_rwlock_write_unlock(v->lock);
  return status;
}

static datamunge_status tsv_copy_element(const datamunge_dstruct_ElementType* t, void* dst, const void* src) {
  if (t->copy) return t->copy(dst, src, t->context);
  memcpy(dst, src, t->size);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_dstruct_ThreadSafeVector_append(datamunge_dstruct_ThreadSafeVector* v, const void* values,
                                                           size_t count) {
  if (count == 0) return DATAMUNGE_OK;
  const size_t align = v->type.align ? v->type.align : _Alignof(datamunge_max_align_t);
  void* raw = datamunge_alloc(v->type.size + align);
  if (!raw) return datamunge_error(DATAMUNGE_NO_MEMORY, "ThreadSafeVector: out of memory");
  unsigned char* slot = (unsigned char*)(((uintptr_t)raw + align - 1) & ~(uintptr_t)(align - 1));
  datamunge_rwlock_write_lock(v->lock);
  const size_t n = datamunge_dstruct_DynamicArray_size(v->data);
  size_t capacity = datamunge_dstruct_DynamicArray_capacity(v->data);
  datamunge_status status = DATAMUNGE_OK;
  if (n + count > capacity) { /* std::vector-like growth: max(2 * capacity, size + count) */
    capacity = 2 * capacity > n + count ? 2 * capacity : n + count;
    status = datamunge_dstruct_DynamicArray_reserve(v->data, capacity);
  }
  for (size_t i = 0; status == DATAMUNGE_OK && i < count; ++i) {
    status = tsv_copy_element(&v->type, slot, (const unsigned char*)values + i * v->type.size);
    if (status != DATAMUNGE_OK) break;
    status = datamunge_dstruct_DynamicArray_push_back(v->data, slot);
    if (status != DATAMUNGE_OK && v->type.destroy) v->type.destroy(slot, v->type.context);
  }
  if (status != DATAMUNGE_OK) /* all or nothing: drop what this call appended */
    while (datamunge_dstruct_DynamicArray_size(v->data) > n)
      if (datamunge_dstruct_DynamicArray_pop_back(v->data, slot) && v->type.destroy)
        v->type.destroy(slot, v->type.context);
  datamunge_rwlock_write_unlock(v->lock);
  datamunge_free(raw);
  return status;
}

datamunge_status datamunge_dstruct_ThreadSafeVector_get(datamunge_dstruct_ThreadSafeVector* v, size_t index, void* out) {
  datamunge_rwlock_read_lock(v->lock);
  datamunge_status status = DATAMUNGE_OK;
  if (index >= datamunge_dstruct_DynamicArray_size(v->data))
    status = datamunge_error(DATAMUNGE_OUT_OF_RANGE, "ThreadSafeVector::at index out of range");
  else
    status = tsv_copy_element(&v->type, out,
                              (unsigned char*)datamunge_dstruct_DynamicArray_data(v->data) + index * v->type.size);
  datamunge_rwlock_read_unlock(v->lock);
  return status;
}

datamunge_status datamunge_dstruct_ThreadSafeVector_set(datamunge_dstruct_ThreadSafeVector* v, size_t index,
                                                        void* value) {
  datamunge_rwlock_write_lock(v->lock);
  datamunge_status status = DATAMUNGE_OK;
  if (index >= datamunge_dstruct_DynamicArray_size(v->data)) {
    status = datamunge_error(DATAMUNGE_OUT_OF_RANGE, "ThreadSafeVector::set index out of range");
  } else {
    unsigned char* slot = (unsigned char*)datamunge_dstruct_DynamicArray_data(v->data) + index * v->type.size;
    if (v->type.destroy) v->type.destroy(slot, v->type.context);
    if (v->type.relocate)
      v->type.relocate(slot, value, v->type.context);
    else
      memcpy(slot, value, v->type.size);
  }
  datamunge_rwlock_write_unlock(v->lock);
  return status;
}

int datamunge_dstruct_ThreadSafeVector_pop_back(datamunge_dstruct_ThreadSafeVector* v, void* out) {
  datamunge_rwlock_write_lock(v->lock);
  const int popped = datamunge_dstruct_DynamicArray_pop_back(v->data, out);
  datamunge_rwlock_write_unlock(v->lock);
  return popped;
}

datamunge_status datamunge_dstruct_ThreadSafeVector_snapshot(datamunge_dstruct_ThreadSafeVector* v,
                                                             datamunge_dstruct_DynamicArray** out) {
  datamunge_rwlock_read_lock(v->lock);
  const datamunge_status status = datamunge_dstruct_DynamicArray_copy(v->data, out);
  datamunge_rwlock_read_unlock(v->lock);
  return status;
}

/* ------------------------------------------------------------------ parallel blocks */

typedef struct pb_shared {
  size_t count, blocksize;
  datamunge_dstruct_BlockBody body;
  void* context;
  atomic_size_t next;
  atomic_int failed;
  datamunge_mutex* lock; /* guards status and its message */
  datamunge_status status;
  char message[512];
} pb_shared;

static void pb_record(pb_shared* s, datamunge_status status) {
  datamunge_mutex_lock(s->lock);
  if (s->status == DATAMUNGE_OK) {
    s->status = status;
    strncpy(s->message, datamunge_last_error(), sizeof s->message - 1);
    s->message[sizeof s->message - 1] = '\0';
  }
  datamunge_mutex_unlock(s->lock);
  atomic_store(&s->failed, 1);
}

static int pb_worker(void* arg) {
  pb_shared* s = (pb_shared*)arg;
  while (!atomic_load_explicit(&s->failed, memory_order_relaxed)) {
    const size_t start = atomic_fetch_add_explicit(&s->next, s->blocksize, memory_order_relaxed);
    if (start >= s->count) break;
    const size_t end = s->count - start < s->blocksize ? s->count : start + s->blocksize;
    const datamunge_status status = s->body(start, end, s->context);
    if (status != DATAMUNGE_OK) {
      pb_record(s, status);
      break;
    }
  }
  return 0;
}

datamunge_status datamunge_dstruct_parallel_blocks(size_t count, size_t ncores, size_t blocksize,
                                                   datamunge_dstruct_BlockBody body, void* context) {
  if (count == 0) return DATAMUNGE_OK;
  const size_t chunk = blocksize ? blocksize : 1;
  const size_t blocks = count / chunk + (count % chunk != 0);
  const size_t cores = ncores ? ncores : 1;
  const size_t workers = cores < blocks ? cores : blocks;
  pb_shared s;
  memset(&s, 0, sizeof s);
  s.count = count;
  s.blocksize = chunk;
  s.body = body;
  s.context = context;
  atomic_init(&s.next, 0);
  atomic_init(&s.failed, 0);
  DATAMUNGE_TRY(datamunge_mutex_create(&s.lock));
  datamunge_thread** threads = NULL;
  size_t started = 0;
  if (workers > 1) {
    threads = (datamunge_thread**)datamunge_calloc(workers, sizeof *threads);
    if (!threads) {
      datamunge_mutex_free(s.lock);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "parallel_blocks: out of memory");
    }
    for (; started < workers; ++started) {
      const datamunge_status status = datamunge_thread_start(&threads[started], pb_worker, &s);
      if (status != DATAMUNGE_OK) {
        pb_record(&s, status);
        break;
      }
    }
    for (size_t i = 0; i < started; ++i) (void)datamunge_thread_join(threads[i], NULL);
    datamunge_free(threads);
  } else {
    pb_worker(&s);
  }
  datamunge_mutex_free(s.lock);
  if (s.status != DATAMUNGE_OK) return datamunge_error(s.status, "%s", s.message);
  return DATAMUNGE_OK;
}
