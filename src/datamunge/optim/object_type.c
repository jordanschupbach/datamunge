/** @file object_type.c
 *  @brief Type-erased object storage (see object_type.h). */
#include <datamunge/optim/object_type.h>

#include <datamunge/base/alloc.h>

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "../base/platform/alignment.h"

datamunge_status datamunge_optim_object_no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "optim object: out of memory");
}

/* The original allocation is kept just before the returned, aligned address. */
void* datamunge_optim_object_alloc(const datamunge_optim_ObjectType* type) {
  const size_t align = type->align ? type->align : _Alignof(datamunge_max_align_t);
  unsigned char* raw;
  uintptr_t p;
  if (type->size > SIZE_MAX - align - sizeof(void*)) return NULL;
  raw = (unsigned char*)datamunge_alloc(type->size + align + sizeof(void*));
  if (!raw) return NULL;
  p = ((uintptr_t)(raw + sizeof(void*)) + (align - 1)) & ~(uintptr_t)(align - 1);
  memcpy((unsigned char*)p - sizeof(void*), &raw, sizeof raw);
  return (void*)p;
}

void datamunge_optim_object_release(void* storage) {
  void* raw;
  if (!storage) return;
  memcpy(&raw, (unsigned char*)storage - sizeof(void*), sizeof raw);
  datamunge_free(raw);
}

void datamunge_optim_object_delete(const datamunge_optim_ObjectType* type, void* object) {
  if (!object) return;
  if (type->destroy) type->destroy(type->ctx, object);
  datamunge_optim_object_release(object);
}

datamunge_status datamunge_optim_object_clone(const datamunge_optim_ObjectType* type, const void* src, void** out) {
  void* p = datamunge_optim_object_alloc(type);
  *out = NULL;
  if (!p) return datamunge_optim_object_no_memory();
  if (type->copy) {
    const datamunge_status st = type->copy(type->ctx, p, src);
    if (st != DATAMUNGE_OK) {
      datamunge_optim_object_release(p);
      return st;
    }
  } else {
    memcpy(p, src, type->size);
  }
  *out = p;
  return DATAMUNGE_OK;
}
