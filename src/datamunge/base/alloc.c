/** @file alloc.c
 *  @brief Library allocations through a replaceable allocator. */
#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static void* system_allocate(size_t size, void* userdata) {
  (void)userdata;
  return malloc(size);
}
static void* system_reallocate(void* pointer, size_t size, void* userdata) {
  (void)userdata;
  return realloc(pointer, size);
}
static void system_release(void* pointer, void* userdata) {
  (void)userdata;
  free(pointer);
}

static datamunge_allocator current = {system_allocate, system_reallocate, system_release, NULL};

void datamunge_set_allocator(const datamunge_allocator* allocator) {
  if (allocator && allocator->allocate && allocator->reallocate && allocator->release) {
    current = *allocator;
  } else {
    current.allocate = system_allocate;
    current.reallocate = system_reallocate;
    current.release = system_release;
    current.userdata = NULL;
  }
}

void* datamunge_alloc(size_t size) { return current.allocate(size ? size : 1, current.userdata); }

void* datamunge_calloc(size_t count, size_t size) {
  if (size && count > SIZE_MAX / size) return NULL;
  void* p = datamunge_alloc(count * size);
  if (p) memset(p, 0, count * size);
  return p;
}

void* datamunge_realloc(void* pointer, size_t size) {
  if (!pointer) return datamunge_alloc(size);
  return current.reallocate(pointer, size ? size : 1, current.userdata);
}

void datamunge_free(void* pointer) {
  if (pointer) current.release(pointer, current.userdata);
}
