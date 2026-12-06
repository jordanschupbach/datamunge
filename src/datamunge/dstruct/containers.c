/** @file containers.c
 *  @brief Type-erased containers of containers.h (literal ports of the dstruct C++ templates). */
#include <datamunge/base/alloc.h>
#include <datamunge/dstruct/containers.h>

#include <stdalign.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "../base/platform/alignment.h"

/* ------------------------------------------------------------------ element helpers */

#define DM_MAX_ALIGN alignof(datamunge_max_align_t)

static size_t dm_align_of(const datamunge_dstruct_ElementType* t) { return t->align ? t->align : DM_MAX_ALIGN; }

static size_t dm_round_up(size_t n, size_t align) { return (n + align - 1) / align * align; }

static datamunge_status dm_check_type(const datamunge_dstruct_ElementType* t) {
  if (!t || t->size == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "element size must be positive");
  if (t->align & (t->align - 1)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "element alignment must be a power of two");
  return DATAMUNGE_OK;
}

static datamunge_status dm_init(const datamunge_dstruct_ElementType* t, void* dst) {
  if (t->init) return t->init(dst, t->context);
  memset(dst, 0, t->size);
  return DATAMUNGE_OK;
}

static datamunge_status dm_copy(const datamunge_dstruct_ElementType* t, void* dst, const void* src) {
  if (t->copy) return t->copy(dst, src, t->context);
  memcpy(dst, src, t->size);
  return DATAMUNGE_OK;
}

static void dm_relocate(const datamunge_dstruct_ElementType* t, void* dst, void* src) {
  if (t->relocate)
    t->relocate(dst, src, t->context);
  else
    memcpy(dst, src, t->size);
}

static void dm_destroy(const datamunge_dstruct_ElementType* t, void* object) {
  if (t->destroy) t->destroy(object, t->context);
}

static datamunge_status dm_no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "dstruct: out of memory"); }

/* Allocates count elements of type t aligned; *raw receives the pointer to free. */
static unsigned char* dm_alloc_elements(const datamunge_dstruct_ElementType* t, size_t count, void** raw) {
  const size_t align = dm_align_of(t);
  *raw = NULL;
  if (count && t->size > (SIZE_MAX - align) / count) return NULL;
  const size_t bytes = count * t->size;
  if (align <= DM_MAX_ALIGN) {
    *raw = datamunge_alloc(bytes ? bytes : 1);
    return (unsigned char*)*raw;
  }
  *raw = datamunge_alloc(bytes + align);
  if (!*raw) return NULL;
  return (unsigned char*)(((uintptr_t)*raw + align - 1) & ~(uintptr_t)(align - 1));
}

/* A node: header (link pointers) followed by payloads at aligned offsets. */
static void* dm_alloc_node(size_t header, size_t payload_offset, size_t payload_bytes, size_t align, void** raw) {
  (void)header;
  if (align <= DM_MAX_ALIGN) {
    *raw = datamunge_calloc(1, payload_offset + payload_bytes);
    return *raw;
  }
  *raw = datamunge_calloc(1, payload_offset + payload_bytes + align);
  if (!*raw) return NULL;
  /* Place the node so that node + payload_offset is aligned (payload_offset is a multiple of align). */
  return (void*)(((uintptr_t)*raw + align - 1) & ~(uintptr_t)(align - 1));
}

/* ------------------------------------------------------------------ DynamicArray */

struct datamunge_dstruct_DynamicArray {
  datamunge_dstruct_ElementType type;
  void* raw;
  unsigned char* data;
  size_t size;
  size_t capacity;
};

#define DA_AT(a, i) ((a)->data + (i) * (a)->type.size)

datamunge_status datamunge_dstruct_DynamicArray_create(const datamunge_dstruct_ElementType* type,
                                                       datamunge_dstruct_DynamicArray** out) {
  *out = NULL;
  DATAMUNGE_TRY(dm_check_type(type));
  datamunge_dstruct_DynamicArray* a = (datamunge_dstruct_DynamicArray*)datamunge_calloc(1, sizeof *a);
  if (!a) return dm_no_memory();
  a->type = *type;
  *out = a;
  return DATAMUNGE_OK;
}

void datamunge_dstruct_DynamicArray_free(datamunge_dstruct_DynamicArray* a) {
  if (!a) return;
  datamunge_dstruct_DynamicArray_clear(a);
  datamunge_free(a->raw);
  datamunge_free(a);
}

size_t datamunge_dstruct_DynamicArray_size(const datamunge_dstruct_DynamicArray* a) { return a->size; }
size_t datamunge_dstruct_DynamicArray_capacity(const datamunge_dstruct_DynamicArray* a) { return a->capacity; }
void* datamunge_dstruct_DynamicArray_data(datamunge_dstruct_DynamicArray* a) { return a->data; }

datamunge_status datamunge_dstruct_DynamicArray_at(datamunge_dstruct_DynamicArray* a, size_t index, void** out) {
  if (index >= a->size) {
    *out = NULL;
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "DynamicArray index out of range");
  }
  *out = DA_AT(a, index);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_dstruct_DynamicArray_reserve(datamunge_dstruct_DynamicArray* a, size_t capacity) {
  if (capacity <= a->capacity) return DATAMUNGE_OK;
  void* raw = NULL;
  unsigned char* data = dm_alloc_elements(&a->type, capacity, &raw);
  if (!data) return dm_no_memory();
  for (size_t i = 0; i < a->size; ++i) dm_relocate(&a->type, data + i * a->type.size, DA_AT(a, i));
  datamunge_free(a->raw);
  a->raw = raw;
  a->data = data;
  a->capacity = capacity;
  return DATAMUNGE_OK;
}

static datamunge_status da_grow(datamunge_dstruct_DynamicArray* a) {
  if (a->size != a->capacity) return DATAMUNGE_OK;
  if (a->capacity > SIZE_MAX / 2) return dm_no_memory();
  return datamunge_dstruct_DynamicArray_reserve(a, a->capacity == 0 ? 4 : a->capacity * 2);
}

datamunge_status datamunge_dstruct_DynamicArray_copy(const datamunge_dstruct_DynamicArray* a,
                                                     datamunge_dstruct_DynamicArray** out) {
  datamunge_dstruct_DynamicArray* c = NULL;
  DATAMUNGE_TRY(datamunge_dstruct_DynamicArray_create(&a->type, &c));
  size_t capacity = 0;
  while (capacity < a->size) capacity = capacity == 0 ? 4 : (capacity > SIZE_MAX / 2 ? a->size : capacity * 2);
  datamunge_status status = datamunge_dstruct_DynamicArray_reserve(c, capacity);
  for (size_t i = 0; status == DATAMUNGE_OK && i < a->size; ++i) {
    status = dm_copy(&a->type, DA_AT(c, i), DA_AT(a, i));
    if (status == DATAMUNGE_OK) ++c->size;
  }
  if (status != DATAMUNGE_OK) {
    datamunge_dstruct_DynamicArray_free(c);
    c = NULL;
  }
  *out = c;
  return status;
}

datamunge_status datamunge_dstruct_DynamicArray_resize(datamunge_dstruct_DynamicArray* a, size_t size) {
  if (size <= a->size) {
    while (a->size > size) dm_destroy(&a->type, DA_AT(a, --a->size));
    return DATAMUNGE_OK;
  }
  DATAMUNGE_TRY(datamunge_dstruct_DynamicArray_reserve(a, size));
  while (a->size < size) {
    DATAMUNGE_TRY(dm_init(&a->type, DA_AT(a, a->size)));
    ++a->size;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_dstruct_DynamicArray_push_back(datamunge_dstruct_DynamicArray* a, void* value) {
  DATAMUNGE_TRY(da_grow(a));
  dm_relocate(&a->type, DA_AT(a, a->size), value);
  ++a->size;
  return DATAMUNGE_OK;
}

int datamunge_dstruct_DynamicArray_pop_back(datamunge_dstruct_DynamicArray* a, void* out) {
  if (a->size == 0) return 0;
  --a->size;
  dm_relocate(&a->type, out, DA_AT(a, a->size));
  return 1;
}

void datamunge_dstruct_DynamicArray_clear(datamunge_dstruct_DynamicArray* a) {
  while (a->size) dm_destroy(&a->type, DA_AT(a, --a->size));
}

/* Swap through a temporary slot. */
static void da_swap_with(datamunge_dstruct_DynamicArray* a, size_t i, size_t j, unsigned char* tmp) {
  if (i == j) return;
  dm_relocate(&a->type, tmp, DA_AT(a, i));
  dm_relocate(&a->type, DA_AT(a, i), DA_AT(a, j));
  dm_relocate(&a->type, DA_AT(a, j), tmp);
}

datamunge_status datamunge_dstruct_DynamicArray_swap(datamunge_dstruct_DynamicArray* a, size_t i, size_t j) {
  if (i == j) return DATAMUNGE_OK;
  void* raw = NULL;
  unsigned char* tmp = dm_alloc_elements(&a->type, 1, &raw);
  if (!tmp) return dm_no_memory();
  da_swap_with(a, i, j, tmp);
  datamunge_free(raw);
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ heap and sorted kernels */

datamunge_status datamunge_dstruct_heap_push(datamunge_dstruct_DynamicArray* a, size_t arity,
                                             datamunge_dstruct_Less less, void* context, void* value) {
  if (arity < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DaryHeap requires arity of at least two");
  void* raw = NULL;
  unsigned char* tmp = dm_alloc_elements(&a->type, 1, &raw);
  if (!tmp) return dm_no_memory();
  datamunge_status status = datamunge_dstruct_DynamicArray_push_back(a, value);
  size_t index = a->size - 1;
  while (status == DATAMUNGE_OK && index > 0) {
    const size_t parent = (index - 1) / arity;
    int lt = 0;
    status = less(DA_AT(a, parent), DA_AT(a, index), &lt, context);
    if (status != DATAMUNGE_OK || !lt) break;
    da_swap_with(a, parent, index, tmp);
    index = parent;
  }
  datamunge_free(raw);
  return status;
}

datamunge_status datamunge_dstruct_heap_pop(datamunge_dstruct_DynamicArray* a, size_t arity,
                                            datamunge_dstruct_Less less, void* context, void* out, int* popped) {
  *popped = 0;
  if (arity < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DaryHeap requires arity of at least two");
  if (a->size == 0) return DATAMUNGE_OK;
  void* raw = NULL;
  unsigned char* tmp = dm_alloc_elements(&a->type, 1, &raw);
  if (!tmp) return dm_no_memory();
  dm_relocate(&a->type, out, DA_AT(a, 0));
  --a->size;
  *popped = 1;
  datamunge_status status = DATAMUNGE_OK;
  if (a->size) {
    dm_relocate(&a->type, DA_AT(a, 0), DA_AT(a, a->size));
    size_t index = 0;
    for (;;) {
      size_t best = index;
      const size_t first = index * arity + 1;
      for (size_t child = first; child < first + arity && child < a->size; ++child) {
        int lt = 0;
        status = less(DA_AT(a, best), DA_AT(a, child), &lt, context);
        if (status != DATAMUNGE_OK) break;
        if (lt) best = child;
      }
      if (status != DATAMUNGE_OK || best == index) break;
      da_swap_with(a, index, best, tmp);
      index = best;
    }
  }
  datamunge_free(raw);
  return status;
}

datamunge_status datamunge_dstruct_sorted_insert(datamunge_dstruct_DynamicArray* a, datamunge_dstruct_Less less,
                                                 void* context, void* value, int* inserted) {
  *inserted = 0;
  size_t index = 0;
  int lt = 1;
  while (index < a->size) {
    DATAMUNGE_TRY(less(DA_AT(a, index), value, &lt, context));
    if (!lt) break;
    ++index;
  }
  if (index < a->size) {
    DATAMUNGE_TRY(less(value, DA_AT(a, index), &lt, context));
    if (!lt) return DATAMUNGE_OK;
  }
  void* raw = NULL;
  unsigned char* tmp = dm_alloc_elements(&a->type, 1, &raw);
  if (!tmp) return dm_no_memory();
  const datamunge_status status = datamunge_dstruct_DynamicArray_push_back(a, value);
  if (status == DATAMUNGE_OK) {
    for (size_t i = a->size - 1; i > index; --i) da_swap_with(a, i, i - 1, tmp);
    *inserted = 1;
  }
  datamunge_free(raw);
  return status;
}

datamunge_status datamunge_dstruct_sorted_contains(const datamunge_dstruct_DynamicArray* a, datamunge_dstruct_Less less,
                                                   void* context, const void* value, int* found) {
  *found = 0;
  size_t low = 0, high = a->size;
  while (low < high) {
    const size_t mid = low + (high - low) / 2;
    int lt = 0;
    DATAMUNGE_TRY(less(DA_AT(a, mid), value, &lt, context));
    if (lt)
      low = mid + 1;
    else
      high = mid;
  }
  if (low < a->size) {
    int lt = 0;
    DATAMUNGE_TRY(less(value, DA_AT(a, low), &lt, context));
    *found = !lt;
  }
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ DoublyLinkedList */

typedef struct dm_list_node {
  struct dm_list_node* prev;
  struct dm_list_node* next;
  void* raw;
} dm_list_node;

struct datamunge_dstruct_DoublyLinkedList {
  datamunge_dstruct_ElementType type;
  size_t offset; /* payload offset within a node */
  dm_list_node* head;
  dm_list_node* tail;
  size_t size;
};

#define LIST_VALUE(l, n) ((void*)((unsigned char*)(n) + (l)->offset))
#define LIST_NODE(l, v) ((dm_list_node*)((unsigned char*)(v) - (l)->offset))

datamunge_status datamunge_dstruct_DoublyLinkedList_create(const datamunge_dstruct_ElementType* type,
                                                           datamunge_dstruct_DoublyLinkedList** out) {
  *out = NULL;
  DATAMUNGE_TRY(dm_check_type(type));
  datamunge_dstruct_DoublyLinkedList* l = (datamunge_dstruct_DoublyLinkedList*)datamunge_calloc(1, sizeof *l);
  if (!l) return dm_no_memory();
  l->type = *type;
  l->offset = dm_round_up(sizeof(dm_list_node), dm_align_of(type));
  *out = l;
  return DATAMUNGE_OK;
}

static void list_free_node(dm_list_node* n) { datamunge_free(n->raw); }

void datamunge_dstruct_DoublyLinkedList_free(datamunge_dstruct_DoublyLinkedList* l) {
  if (!l) return;
  for (dm_list_node* n = l->head; n;) {
    dm_list_node* next = n->next;
    dm_destroy(&l->type, LIST_VALUE(l, n));
    list_free_node(n);
    n = next;
  }
  datamunge_free(l);
}

size_t datamunge_dstruct_DoublyLinkedList_size(const datamunge_dstruct_DoublyLinkedList* l) { return l->size; }

static dm_list_node* list_new_node(datamunge_dstruct_DoublyLinkedList* l, void* value) {
  void* raw = NULL;
  dm_list_node* n = (dm_list_node*)dm_alloc_node(sizeof(dm_list_node), l->offset, l->type.size,
                                                 dm_align_of(&l->type), &raw);
  if (!n) return NULL;
  n->raw = raw;
  dm_relocate(&l->type, LIST_VALUE(l, n), value);
  return n;
}

static void list_link_front(datamunge_dstruct_DoublyLinkedList* l, dm_list_node* n) {
  n->prev = NULL;
  n->next = l->head;
  if (l->head)
    l->head->prev = n;
  else
    l->tail = n;
  l->head = n;
  ++l->size;
}

static void list_unlink(datamunge_dstruct_DoublyLinkedList* l, dm_list_node* n) {
  if (n->prev)
    n->prev->next = n->next;
  else
    l->head = n->next;
  if (n->next)
    n->next->prev = n->prev;
  else
    l->tail = n->prev;
  --l->size;
}

datamunge_status datamunge_dstruct_DoublyLinkedList_push_front(datamunge_dstruct_DoublyLinkedList* l, void* value) {
  dm_list_node* n = list_new_node(l, value);
  if (!n) return dm_no_memory();
  list_link_front(l, n);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_dstruct_DoublyLinkedList_push_back(datamunge_dstruct_DoublyLinkedList* l, void* value) {
  dm_list_node* n = list_new_node(l, value);
  if (!n) return dm_no_memory();
  n->next = NULL;
  n->prev = l->tail;
  if (l->tail)
    l->tail->next = n;
  else
    l->head = n;
  l->tail = n;
  ++l->size;
  return DATAMUNGE_OK;
}

static int list_pop(datamunge_dstruct_DoublyLinkedList* l, dm_list_node* n, void* out) {
  if (!n) return 0;
  list_unlink(l, n);
  dm_relocate(&l->type, out, LIST_VALUE(l, n));
  list_free_node(n);
  return 1;
}

int datamunge_dstruct_DoublyLinkedList_pop_front(datamunge_dstruct_DoublyLinkedList* l, void* out) {
  return list_pop(l, l->head, out);
}

int datamunge_dstruct_DoublyLinkedList_pop_back(datamunge_dstruct_DoublyLinkedList* l, void* out) {
  return list_pop(l, l->tail, out);
}

void* datamunge_dstruct_DoublyLinkedList_front(const datamunge_dstruct_DoublyLinkedList* l) {
  return l->head ? LIST_VALUE(l, l->head) : NULL;
}

void* datamunge_dstruct_DoublyLinkedList_back(const datamunge_dstruct_DoublyLinkedList* l) {
  return l->tail ? LIST_VALUE(l, l->tail) : NULL;
}

void* datamunge_dstruct_DoublyLinkedList_next(const datamunge_dstruct_DoublyLinkedList* l, const void* element) {
  const dm_list_node* n = LIST_NODE(l, element);
  return n->next ? LIST_VALUE(l, n->next) : NULL;
}

void* datamunge_dstruct_DoublyLinkedList_prev(const datamunge_dstruct_DoublyLinkedList* l, const void* element) {
  const dm_list_node* n = LIST_NODE(l, element);
  return n->prev ? LIST_VALUE(l, n->prev) : NULL;
}

datamunge_status datamunge_dstruct_DoublyLinkedList_find_to_front(datamunge_dstruct_DoublyLinkedList* l,
                                                                  const void* value, datamunge_dstruct_Equal equal,
                                                                  void* context, void* out, int* found) {
  *found = 0;
  for (dm_list_node* n = l->head; n; n = n->next) {
    int eq = 0;
    DATAMUNGE_TRY(equal(LIST_VALUE(l, n), value, &eq, context));
    if (!eq) continue;
    DATAMUNGE_TRY(dm_copy(&l->type, out, LIST_VALUE(l, n)));
    list_unlink(l, n);
    list_link_front(l, n);
    *found = 1;
    return DATAMUNGE_OK;
  }
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ CircularBuffer */

struct datamunge_dstruct_CircularBuffer {
  datamunge_dstruct_ElementType type;
  void* raw;
  unsigned char* data;
  size_t capacity, head, size;
};

datamunge_status datamunge_dstruct_CircularBuffer_create(const datamunge_dstruct_ElementType* type, size_t capacity,
                                                         datamunge_dstruct_CircularBuffer** out) {
  *out = NULL;
  DATAMUNGE_TRY(dm_check_type(type));
  datamunge_dstruct_CircularBuffer* c = (datamunge_dstruct_CircularBuffer*)datamunge_calloc(1, sizeof *c);
  if (!c) return dm_no_memory();
  c->type = *type;
  c->capacity = capacity;
  if (capacity) {
    c->data = dm_alloc_elements(type, capacity, &c->raw);
    if (!c->data) {
      datamunge_free(c);
      return dm_no_memory();
    }
  }
  *out = c;
  return DATAMUNGE_OK;
}

void datamunge_dstruct_CircularBuffer_free(datamunge_dstruct_CircularBuffer* c) {
  if (!c) return;
  for (size_t i = 0; i < c->size; ++i) dm_destroy(&c->type, c->data + ((c->head + i) % c->capacity) * c->type.size);
  datamunge_free(c->raw);
  datamunge_free(c);
}

size_t datamunge_dstruct_CircularBuffer_size(const datamunge_dstruct_CircularBuffer* c) { return c->size; }
size_t datamunge_dstruct_CircularBuffer_capacity(const datamunge_dstruct_CircularBuffer* c) { return c->capacity; }

int datamunge_dstruct_CircularBuffer_push(datamunge_dstruct_CircularBuffer* c, void* value) {
  if (c->size == c->capacity) return 0;
  dm_relocate(&c->type, c->data + ((c->head + c->size) % c->capacity) * c->type.size, value);
  ++c->size;
  return 1;
}

int datamunge_dstruct_CircularBuffer_pop(datamunge_dstruct_CircularBuffer* c, void* out) {
  if (c->size == 0) return 0;
  dm_relocate(&c->type, out, c->data + c->head * c->type.size);
  c->head = (c->head + 1) % c->capacity;
  --c->size;
  return 1;
}

/* ------------------------------------------------------------------ BitArray */

struct datamunge_dstruct_BitArray {
  size_t bits;
  unsigned char* bytes;
};

datamunge_status datamunge_dstruct_BitArray_create(size_t bits, datamunge_dstruct_BitArray** out) {
  *out = NULL;
  datamunge_dstruct_BitArray* b = (datamunge_dstruct_BitArray*)datamunge_calloc(1, sizeof *b);
  if (!b) return dm_no_memory();
  b->bits = bits;
  const size_t bytes = bits / 8 + (bits % 8 != 0);
  if (bytes) {
    b->bytes = (unsigned char*)datamunge_calloc(bytes, 1);
    if (!b->bytes) {
      datamunge_free(b);
      return dm_no_memory();
    }
  }
  *out = b;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_dstruct_BitArray_copy(const datamunge_dstruct_BitArray* b, datamunge_dstruct_BitArray** out) {
  DATAMUNGE_TRY(datamunge_dstruct_BitArray_create(b->bits, out));
  if (b->bytes) memcpy((*out)->bytes, b->bytes, b->bits / 8 + (b->bits % 8 != 0));
  return DATAMUNGE_OK;
}

void datamunge_dstruct_BitArray_free(datamunge_dstruct_BitArray* b) {
  if (!b) return;
  datamunge_free(b->bytes);
  datamunge_free(b);
}

size_t datamunge_dstruct_BitArray_size(const datamunge_dstruct_BitArray* b) { return b->bits; }

static datamunge_status bit_check(const datamunge_dstruct_BitArray* b, size_t index) {
  return index < b->bits ? DATAMUNGE_OK : datamunge_error(DATAMUNGE_OUT_OF_RANGE, "BitArray index out of range");
}

datamunge_status datamunge_dstruct_BitArray_get(const datamunge_dstruct_BitArray* b, size_t index, int* value) {
  DATAMUNGE_TRY(bit_check(b, index));
  *value = (b->bytes[index / 8] >> (index % 8)) & 1U;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_dstruct_BitArray_set(datamunge_dstruct_BitArray* b, size_t index, int value) {
  DATAMUNGE_TRY(bit_check(b, index));
  const unsigned char mask = (unsigned char)(1U << (index % 8));
  if (value)
    b->bytes[index / 8] |= mask;
  else
    b->bytes[index / 8] &= (unsigned char)~mask;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_dstruct_BitArray_flip(datamunge_dstruct_BitArray* b, size_t index) {
  DATAMUNGE_TRY(bit_check(b, index));
  b->bytes[index / 8] ^= (unsigned char)(1U << (index % 8));
  return DATAMUNGE_OK;
}

static datamunge_status field_check(const datamunge_dstruct_BitArray* b, size_t offset, size_t width) {
  if (width > 64 || offset + width > b->bits)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "BitField range out of range");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_dstruct_BitArray_set_field(datamunge_dstruct_BitArray* b, size_t offset, size_t width,
                                                      uint64_t value) {
  DATAMUNGE_TRY(field_check(b, offset, width));
  for (size_t i = 0; i < width; ++i) DATAMUNGE_TRY(datamunge_dstruct_BitArray_set(b, offset + i, (int)((value >> i) & 1U)));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_dstruct_BitArray_get_field(const datamunge_dstruct_BitArray* b, size_t offset, size_t width,
                                                      uint64_t* value) {
  DATAMUNGE_TRY(field_check(b, offset, width));
  uint64_t result = 0;
  for (size_t i = 0; i < width; ++i) {
    int bit = 0;
    DATAMUNGE_TRY(datamunge_dstruct_BitArray_get(b, offset + i, &bit));
    if (bit) result |= (uint64_t)1 << i;
  }
  *value = result;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ hash tables */

typedef struct dm_hash_node {
  struct dm_hash_node* next;
  void* raw;
} dm_hash_node;

typedef struct dm_hash_table {
  datamunge_dstruct_ElementType key, value;
  size_t key_offset, value_offset, align;
  dm_hash_node** buckets;
  size_t bucket_count, size;
  datamunge_dstruct_Hash hash;
  datamunge_dstruct_Equal equal;
  void* context;
} dm_hash_table;

struct datamunge_dstruct_AssociativeArray {
  dm_hash_table table;
};
struct datamunge_dstruct_Multimap {
  dm_hash_table table;
};

#define HT_KEY(t, n) ((void*)((unsigned char*)(n) + (t)->key_offset))
#define HT_VALUE(t, n) ((void*)((unsigned char*)(n) + (t)->value_offset))

static datamunge_status ht_init(dm_hash_table* t, const datamunge_dstruct_ElementType* key,
                                const datamunge_dstruct_ElementType* value, size_t bucket_count,
                                datamunge_dstruct_Hash hash, datamunge_dstruct_Equal equal, void* context) {
  if (bucket_count == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bucket_count must be positive");
  DATAMUNGE_TRY(dm_check_type(key));
  DATAMUNGE_TRY(dm_check_type(value));
  t->key = *key;
  t->value = *value;
  const size_t ka = dm_align_of(key), va = dm_align_of(value);
  t->align = ka > va ? ka : va;
  t->key_offset = dm_round_up(sizeof(dm_hash_node), ka);
  t->value_offset = dm_round_up(t->key_offset + key->size, va);
  t->bucket_count = bucket_count;
  t->hash = hash;
  t->equal = equal;
  t->context = context;
  t->buckets = (dm_hash_node**)datamunge_calloc(bucket_count, sizeof *t->buckets);
  return t->buckets ? DATAMUNGE_OK : dm_no_memory();
}

static void ht_free_node(dm_hash_table* t, dm_hash_node* n) {
  dm_destroy(&t->key, HT_KEY(t, n));
  dm_destroy(&t->value, HT_VALUE(t, n));
  datamunge_free(n->raw);
}

static void ht_release(dm_hash_table* t) {
  if (!t->buckets) return;
  for (size_t b = 0; b < t->bucket_count; ++b)
    for (dm_hash_node* n = t->buckets[b]; n;) {
      dm_hash_node* next = n->next;
      ht_free_node(t, n);
      n = next;
    }
  datamunge_free(t->buckets);
}

static datamunge_status ht_bucket(const dm_hash_table* t, const void* key, size_t* bucket) {
  size_t h = 0;
  DATAMUNGE_TRY(t->hash(key, &h, t->context));
  *bucket = h % t->bucket_count;
  return DATAMUNGE_OK;
}

/* Finds the link pointing at the first node equal to key in bucket b (or the terminating NULL). */
static datamunge_status ht_find_link(const dm_hash_table* t, size_t b, const void* key, dm_hash_node*** link) {
  dm_hash_node** l = &t->buckets[b];
  while (*l) {
    int eq = 0;
    DATAMUNGE_TRY(t->equal(HT_KEY(t, *l), key, &eq, t->context));
    if (eq) break;
    l = &(*l)->next;
  }
  *link = l;
  return DATAMUNGE_OK;
}

static datamunge_status ht_prepend(dm_hash_table* t, size_t b, void* key, void* value) {
  void* raw = NULL;
  dm_hash_node* n = (dm_hash_node*)dm_alloc_node(sizeof(dm_hash_node), t->value_offset, t->value.size, t->align, &raw);
  if (!n) return dm_no_memory();
  n->raw = raw;
  dm_relocate(&t->key, HT_KEY(t, n), key);
  dm_relocate(&t->value, HT_VALUE(t, n), value);
  n->next = t->buckets[b];
  t->buckets[b] = n;
  ++t->size;
  return DATAMUNGE_OK;
}

static int ht_next(const dm_hash_table* t, datamunge_dstruct_HashCursor* c, const void** key, void** value) {
  dm_hash_node* n = (dm_hash_node*)c->node;
  size_t b = c->bucket;
  n = n ? n->next : (b < t->bucket_count ? t->buckets[b] : NULL);
  while (!n && ++b < t->bucket_count) n = t->buckets[b];
  if (!n) {
    c->bucket = t->bucket_count;
    c->node = NULL;
    return 0;
  }
  c->bucket = b;
  c->node = n;
  *key = HT_KEY(t, n);
  *value = HT_VALUE(t, n);
  return 1;
}

datamunge_status datamunge_dstruct_AssociativeArray_create(const datamunge_dstruct_ElementType* key,
                                                           const datamunge_dstruct_ElementType* value,
                                                           size_t bucket_count, datamunge_dstruct_Hash hash,
                                                           datamunge_dstruct_Equal equal, void* context,
                                                           datamunge_dstruct_AssociativeArray** out) {
  *out = NULL;
  datamunge_dstruct_AssociativeArray* m = (datamunge_dstruct_AssociativeArray*)datamunge_calloc(1, sizeof *m);
  if (!m) return dm_no_memory();
  const datamunge_status status = ht_init(&m->table, key, value, bucket_count, hash, equal, context);
  if (status != DATAMUNGE_OK) {
    datamunge_free(m);
    return status;
  }
  *out = m;
  return DATAMUNGE_OK;
}

void datamunge_dstruct_AssociativeArray_free(datamunge_dstruct_AssociativeArray* m) {
  if (!m) return;
  ht_release(&m->table);
  datamunge_free(m);
}

size_t datamunge_dstruct_AssociativeArray_size(const datamunge_dstruct_AssociativeArray* m) { return m->table.size; }
size_t datamunge_dstruct_AssociativeArray_bucket_count(const datamunge_dstruct_AssociativeArray* m) {
  return m->table.bucket_count;
}

datamunge_status datamunge_dstruct_AssociativeArray_find(const datamunge_dstruct_AssociativeArray* m, const void* key,
                                                         void** value) {
  *value = NULL;
  size_t b = 0;
  dm_hash_node** link = NULL;
  DATAMUNGE_TRY(ht_bucket(&m->table, key, &b));
  DATAMUNGE_TRY(ht_find_link(&m->table, b, key, &link));
  if (*link) *value = HT_VALUE(&m->table, *link);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_dstruct_AssociativeArray_insert_or_assign(datamunge_dstruct_AssociativeArray* m, void* key,
                                                                     void* value) {
  dm_hash_table* t = &m->table;
  size_t b = 0;
  dm_hash_node** link = NULL;
  DATAMUNGE_TRY(ht_bucket(t, key, &b));
  DATAMUNGE_TRY(ht_find_link(t, b, key, &link));
  if (*link) {
    dm_destroy(&t->value, HT_VALUE(t, *link));
    dm_relocate(&t->value, HT_VALUE(t, *link), value);
    dm_destroy(&t->key, key);
    return DATAMUNGE_OK;
  }
  return ht_prepend(t, b, key, value);
}

datamunge_status datamunge_dstruct_AssociativeArray_erase(datamunge_dstruct_AssociativeArray* m, const void* key,
                                                          int* erased) {
  dm_hash_table* t = &m->table;
  *erased = 0;
  size_t b = 0;
  dm_hash_node** link = NULL;
  DATAMUNGE_TRY(ht_bucket(t, key, &b));
  DATAMUNGE_TRY(ht_find_link(t, b, key, &link));
  if (*link) {
    dm_hash_node* n = *link;
    *link = n->next;
    ht_free_node(t, n);
    --t->size;
    *erased = 1;
  }
  return DATAMUNGE_OK;
}

int datamunge_dstruct_AssociativeArray_next(const datamunge_dstruct_AssociativeArray* m,
                                            datamunge_dstruct_HashCursor* cursor, const void** key, void** value) {
  return ht_next(&m->table, cursor, key, value);
}

datamunge_status datamunge_dstruct_Multimap_create(const datamunge_dstruct_ElementType* key,
                                                   const datamunge_dstruct_ElementType* value, size_t bucket_count,
                                                   datamunge_dstruct_Hash hash, datamunge_dstruct_Equal equal,
                                                   void* context, datamunge_dstruct_Multimap** out) {
  *out = NULL;
  datamunge_dstruct_Multimap* m = (datamunge_dstruct_Multimap*)datamunge_calloc(1, sizeof *m);
  if (!m) return dm_no_memory();
  const datamunge_status status = ht_init(&m->table, key, value, bucket_count, hash, equal, context);
  if (status != DATAMUNGE_OK) {
    datamunge_free(m);
    return status;
  }
  *out = m;
  return DATAMUNGE_OK;
}

void datamunge_dstruct_Multimap_free(datamunge_dstruct_Multimap* m) {
  if (!m) return;
  ht_release(&m->table);
  datamunge_free(m);
}

size_t datamunge_dstruct_Multimap_size(const datamunge_dstruct_Multimap* m) { return m->table.size; }
size_t datamunge_dstruct_Multimap_bucket_count(const datamunge_dstruct_Multimap* m) { return m->table.bucket_count; }

datamunge_status datamunge_dstruct_Multimap_insert(datamunge_dstruct_Multimap* m, void* key, void* value) {
  size_t b = 0;
  DATAMUNGE_TRY(ht_bucket(&m->table, key, &b));
  return ht_prepend(&m->table, b, key, value);
}

datamunge_status datamunge_dstruct_Multimap_count(const datamunge_dstruct_Multimap* m, const void* key, size_t* count) {
  const dm_hash_table* t = &m->table;
  *count = 0;
  size_t b = 0;
  DATAMUNGE_TRY(ht_bucket(t, key, &b));
  for (dm_hash_node* n = t->buckets[b]; n; n = n->next) {
    int eq = 0;
    DATAMUNGE_TRY(t->equal(HT_KEY(t, n), key, &eq, t->context));
    *count += eq != 0;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_dstruct_Multimap_erase(datamunge_dstruct_Multimap* m, const void* key, size_t* removed) {
  dm_hash_table* t = &m->table;
  *removed = 0;
  size_t b = 0;
  DATAMUNGE_TRY(ht_bucket(t, key, &b));
  dm_hash_node** link = &t->buckets[b];
  while (*link) {
    int eq = 0;
    DATAMUNGE_TRY(t->equal(HT_KEY(t, *link), key, &eq, t->context));
    if (eq) {
      dm_hash_node* n = *link;
      *link = n->next;
      ht_free_node(t, n);
      --t->size;
      ++*removed;
    } else {
      link = &(*link)->next;
    }
  }
  return DATAMUNGE_OK;
}

int datamunge_dstruct_Multimap_next(const datamunge_dstruct_Multimap* m, datamunge_dstruct_HashCursor* cursor,
                                    const void** key, void** value) {
  return ht_next(&m->table, cursor, key, value);
}

/* ------------------------------------------------------------------ DisjointSet */

struct datamunge_dstruct_DisjointSet {
  size_t size;
  size_t* parent;
  size_t* rank;
};

datamunge_status datamunge_dstruct_DisjointSet_create(size_t size, datamunge_dstruct_DisjointSet** out) {
  *out = NULL;
  datamunge_dstruct_DisjointSet* d = (datamunge_dstruct_DisjointSet*)datamunge_calloc(1, sizeof *d);
  if (!d) return dm_no_memory();
  d->size = size;
  d->parent = (size_t*)datamunge_calloc(size + 1, sizeof(size_t));
  d->rank = (size_t*)datamunge_calloc(size + 1, sizeof(size_t));
  if (!d->parent || !d->rank || size == SIZE_MAX) {
    datamunge_dstruct_DisjointSet_free(d);
    return dm_no_memory();
  }
  for (size_t i = 0; i < size; ++i) d->parent[i] = i;
  *out = d;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_dstruct_DisjointSet_copy(const datamunge_dstruct_DisjointSet* d,
                                                    datamunge_dstruct_DisjointSet** out) {
  DATAMUNGE_TRY(datamunge_dstruct_DisjointSet_create(d->size, out));
  memcpy((*out)->parent, d->parent, d->size * sizeof(size_t));
  memcpy((*out)->rank, d->rank, d->size * sizeof(size_t));
  return DATAMUNGE_OK;
}

void datamunge_dstruct_DisjointSet_free(datamunge_dstruct_DisjointSet* d) {
  if (!d) return;
  datamunge_free(d->parent);
  datamunge_free(d->rank);
  datamunge_free(d);
}

size_t datamunge_dstruct_DisjointSet_size(const datamunge_dstruct_DisjointSet* d) { return d->size; }

datamunge_status datamunge_dstruct_DisjointSet_find(datamunge_dstruct_DisjointSet* d, size_t item, size_t* root) {
  if (item >= d->size) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "DisjointSet item out of range");
  size_t r = item;
  while (d->parent[r] != r) r = d->parent[r];
  while (d->parent[item] != r) {
    const size_t next = d->parent[item];
    d->parent[item] = r;
    item = next;
  }
  *root = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_dstruct_DisjointSet_unite(datamunge_dstruct_DisjointSet* d, size_t first, size_t second,
                                                     int* merged) {
  size_t a = 0, b = 0;
  *merged = 0;
  DATAMUNGE_TRY(datamunge_dstruct_DisjointSet_find(d, first, &a));
  DATAMUNGE_TRY(datamunge_dstruct_DisjointSet_find(d, second, &b));
  if (a == b) return DATAMUNGE_OK;
  if (d->rank[a] < d->rank[b]) {
    const size_t t = a;
    a = b;
    b = t;
  }
  d->parent[b] = a;
  if (d->rank[a] == d->rank[b]) ++d->rank[a];
  *merged = 1;
  return DATAMUNGE_OK;
}

size_t datamunge_dstruct_DisjointSet_set_count(const datamunge_dstruct_DisjointSet* d) {
  size_t roots = 0;
  for (size_t i = 0; i < d->size; ++i) roots += d->parent[i] == i;
  return roots;
}

/* ------------------------------------------------------------------ BinarySearchTree */

typedef struct dm_bst_node {
  struct dm_bst_node* left;
  struct dm_bst_node* right;
  void* raw;
} dm_bst_node;

struct datamunge_dstruct_BinarySearchTree {
  datamunge_dstruct_ElementType type;
  size_t offset;
  dm_bst_node* root;
  size_t size;
  datamunge_dstruct_Less less;
  void* context;
};

#define BST_VALUE(t, n) ((void*)((unsigned char*)(n) + (t)->offset))

datamunge_status datamunge_dstruct_BinarySearchTree_create(const datamunge_dstruct_ElementType* type,
                                                           datamunge_dstruct_Less less, void* context,
                                                           datamunge_dstruct_BinarySearchTree** out) {
  *out = NULL;
  DATAMUNGE_TRY(dm_check_type(type));
  datamunge_dstruct_BinarySearchTree* t = (datamunge_dstruct_BinarySearchTree*)datamunge_calloc(1, sizeof *t);
  if (!t) return dm_no_memory();
  t->type = *type;
  t->offset = dm_round_up(sizeof(dm_bst_node), dm_align_of(type));
  t->less = less;
  t->context = context;
  *out = t;
  return DATAMUNGE_OK;
}

static void bst_free_subtree(datamunge_dstruct_BinarySearchTree* t, dm_bst_node* n) {
  while (n) {
    bst_free_subtree(t, n->left);
    dm_bst_node* right = n->right;
    dm_destroy(&t->type, BST_VALUE(t, n));
    datamunge_free(n->raw);
    n = right;
  }
}

void datamunge_dstruct_BinarySearchTree_free(datamunge_dstruct_BinarySearchTree* t) {
  if (!t) return;
  bst_free_subtree(t, t->root);
  datamunge_free(t);
}

size_t datamunge_dstruct_BinarySearchTree_size(const datamunge_dstruct_BinarySearchTree* t) { return t->size; }

/* Three-way comparison through less: *order = -1 (a < b), 1 (b < a) or 0 (equivalent). */
static datamunge_status bst_order(const datamunge_dstruct_BinarySearchTree* t, const void* a, const void* b,
                                  int* order) {
  int lt = 0;
  DATAMUNGE_TRY(t->less(a, b, &lt, t->context));
  if (lt) {
    *order = -1;
    return DATAMUNGE_OK;
  }
  DATAMUNGE_TRY(t->less(b, a, &lt, t->context));
  *order = lt ? 1 : 0;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_dstruct_BinarySearchTree_insert(datamunge_dstruct_BinarySearchTree* t, void* value,
                                                           int* inserted) {
  *inserted = 0;
  dm_bst_node** link = &t->root;
  while (*link) {
    /* equal(value, node) first, then compare(value, node) as in C++ */
    int a_lt_b = 0, b_lt_a = 0;
    DATAMUNGE_TRY(t->less(value, BST_VALUE(t, *link), &a_lt_b, t->context));
    if (!a_lt_b) {
      DATAMUNGE_TRY(t->less(BST_VALUE(t, *link), value, &b_lt_a, t->context));
      if (!b_lt_a) return DATAMUNGE_OK;
    }
    /* C++ recomputes compare_(value, node) for the direction; it equals a_lt_b. */
    link = a_lt_b ? &(*link)->left : &(*link)->right;
  }
  void* raw = NULL;
  dm_bst_node* n = (dm_bst_node*)dm_alloc_node(sizeof(dm_bst_node), t->offset, t->type.size, dm_align_of(&t->type), &raw);
  if (!n) return dm_no_memory();
  n->raw = raw;
  dm_relocate(&t->type, BST_VALUE(t, n), value);
  *link = n;
  ++t->size;
  *inserted = 1;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_dstruct_BinarySearchTree_contains(const datamunge_dstruct_BinarySearchTree* t,
                                                             const void* value, int* found) {
  *found = 0;
  const dm_bst_node* n = t->root;
  while (n) {
    int order = 0;
    DATAMUNGE_TRY(bst_order(t, value, BST_VALUE(t, n), &order));
    if (order == 0) {
      *found = 1;
      return DATAMUNGE_OK;
    }
    n = order < 0 ? n->left : n->right;
  }
  return DATAMUNGE_OK;
}

static datamunge_status bst_erase(datamunge_dstruct_BinarySearchTree* t, dm_bst_node** link, const void* value,
                                  int* erased) {
  while (*link) {
    dm_bst_node* n = *link;
    int lt = 0;
    DATAMUNGE_TRY(t->less(value, BST_VALUE(t, n), &lt, t->context));
    if (lt) {
      link = &n->left;
      continue;
    }
    DATAMUNGE_TRY(t->less(BST_VALUE(t, n), value, &lt, t->context));
    if (lt) {
      link = &n->right;
      continue;
    }
    if (!n->left || !n->right) {
      *link = n->left ? n->left : n->right;
      dm_destroy(&t->type, BST_VALUE(t, n));
      datamunge_free(n->raw);
      --t->size;
      *erased = 1;
      return DATAMUNGE_OK;
    }
    dm_bst_node* successor = n->right;
    while (successor->left) successor = successor->left;
    /* node->value = successor->value (copy), then erase the successor's value from the right subtree. */
    void* raw = NULL;
    unsigned char* tmp = dm_alloc_elements(&t->type, 1, &raw);
    if (!tmp) return dm_no_memory();
    datamunge_status status = dm_copy(&t->type, tmp, BST_VALUE(t, successor));
    if (status == DATAMUNGE_OK) {
      dm_destroy(&t->type, BST_VALUE(t, n));
      dm_relocate(&t->type, BST_VALUE(t, n), tmp);
      status = bst_erase(t, &n->right, BST_VALUE(t, n), erased);
    }
    datamunge_free(raw);
    return status;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_dstruct_BinarySearchTree_erase(datamunge_dstruct_BinarySearchTree* t, const void* value,
                                                          int* erased) {
  *erased = 0;
  return bst_erase(t, &t->root, value, erased);
}

const void* datamunge_dstruct_BinarySearchTree_minimum(const datamunge_dstruct_BinarySearchTree* t) {
  const dm_bst_node* n = t->root;
  if (!n) return NULL;
  while (n->left) n = n->left;
  return BST_VALUE(t, n);
}

/* ------------------------------------------------------------------ Trie */

typedef struct dm_trie_node {
  int terminal;
  struct dm_trie_node* children[256];
} dm_trie_node;

struct datamunge_dstruct_Trie {
  dm_trie_node root;
  size_t size;
};

datamunge_status datamunge_dstruct_Trie_create(datamunge_dstruct_Trie** out) {
  *out = (datamunge_dstruct_Trie*)datamunge_calloc(1, sizeof **out);
  return *out ? DATAMUNGE_OK : dm_no_memory();
}

static void trie_free_children(dm_trie_node* n) {
  for (int c = 0; c < 256; ++c)
    if (n->children[c]) {
      trie_free_children(n->children[c]);
      datamunge_free(n->children[c]);
    }
}

void datamunge_dstruct_Trie_free(datamunge_dstruct_Trie* t) {
  if (!t) return;
  trie_free_children(&t->root);
  datamunge_free(t);
}

size_t datamunge_dstruct_Trie_size(const datamunge_dstruct_Trie* t) { return t->size; }

datamunge_status datamunge_dstruct_Trie_insert(datamunge_dstruct_Trie* t, const char* word, size_t n) {
  dm_trie_node* node = &t->root;
  for (size_t i = 0; i < n; ++i) {
    const unsigned char letter = (unsigned char)word[i];
    if (!node->children[letter]) {
      node->children[letter] = (dm_trie_node*)datamunge_calloc(1, sizeof(dm_trie_node));
      if (!node->children[letter]) return dm_no_memory();
    }
    node = node->children[letter];
  }
  if (!node->terminal) {
    node->terminal = 1;
    ++t->size;
  }
  return DATAMUNGE_OK;
}

static const dm_trie_node* trie_descend(const datamunge_dstruct_Trie* t, const char* word, size_t n) {
  const dm_trie_node* node = &t->root;
  for (size_t i = 0; i < n && node; ++i) node = node->children[(unsigned char)word[i]];
  return node;
}

int datamunge_dstruct_Trie_contains(const datamunge_dstruct_Trie* t, const char* word, size_t n) {
  const dm_trie_node* node = trie_descend(t, word, n);
  return node && node->terminal;
}

int datamunge_dstruct_Trie_starts_with(const datamunge_dstruct_Trie* t, const char* prefix, size_t n) {
  return trie_descend(t, prefix, n) != NULL;
}

/* ------------------------------------------------------------------ SegmentTree */

struct datamunge_dstruct_SegmentTree {
  datamunge_dstruct_ElementType type;
  size_t size;
  void* identity_raw;
  unsigned char* identity;
  datamunge_dstruct_DynamicArray* values;
  datamunge_dstruct_Combine combine;
  void* context;
};

datamunge_status datamunge_dstruct_SegmentTree_create(const datamunge_dstruct_ElementType* type, size_t size,
                                                      const void* identity, datamunge_dstruct_Combine combine,
                                                      void* context, datamunge_dstruct_SegmentTree** out) {
  *out = NULL;
  DATAMUNGE_TRY(dm_check_type(type));
  if (size > SIZE_MAX / 4) return dm_no_memory();
  datamunge_dstruct_SegmentTree* t = (datamunge_dstruct_SegmentTree*)datamunge_calloc(1, sizeof *t);
  if (!t) return dm_no_memory();
  t->type = *type;
  t->size = size;
  t->combine = combine;
  t->context = context;
  datamunge_status status = DATAMUNGE_OK;
  t->identity = dm_alloc_elements(type, 1, &t->identity_raw);
  if (!t->identity) {
    datamunge_free(t);
    return dm_no_memory();
  }
  status = dm_copy(type, t->identity, identity);
  if (status != DATAMUNGE_OK) {
    datamunge_free(t->identity_raw);
    datamunge_free(t);
    return status;
  }
  const size_t storage = size ? size * 4 : 1;
  status = datamunge_dstruct_DynamicArray_create(type, &t->values);
  if (status == DATAMUNGE_OK) status = datamunge_dstruct_DynamicArray_reserve(t->values, storage);
  while (status == DATAMUNGE_OK && t->values->size < storage) {
    status = dm_copy(type, DA_AT(t->values, t->values->size), t->identity);
    if (status == DATAMUNGE_OK) ++t->values->size;
  }
  if (status != DATAMUNGE_OK) {
    datamunge_dstruct_SegmentTree_free(t);
    return status;
  }
  *out = t;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_dstruct_SegmentTree_copy(const datamunge_dstruct_SegmentTree* t,
                                                    datamunge_dstruct_SegmentTree** out) {
  *out = NULL;
  datamunge_dstruct_SegmentTree* c = (datamunge_dstruct_SegmentTree*)datamunge_calloc(1, sizeof *c);
  if (!c) return dm_no_memory();
  *c = *t;
  c->values = NULL;
  c->identity = dm_alloc_elements(&t->type, 1, &c->identity_raw);
  if (!c->identity) {
    datamunge_free(c);
    return dm_no_memory();
  }
  datamunge_status status = dm_copy(&t->type, c->identity, t->identity);
  if (status != DATAMUNGE_OK) {
    datamunge_free(c->identity_raw);
    datamunge_free(c);
    return status;
  }
  status = datamunge_dstruct_DynamicArray_create(&t->type, &c->values);
  if (status == DATAMUNGE_OK) status = datamunge_dstruct_DynamicArray_reserve(c->values, t->values->capacity);
  for (size_t i = 0; status == DATAMUNGE_OK && i < t->values->size; ++i) {
    status = dm_copy(&t->type, DA_AT(c->values, i), DA_AT(t->values, i));
    if (status == DATAMUNGE_OK) ++c->values->size;
  }
  if (status != DATAMUNGE_OK) {
    datamunge_dstruct_SegmentTree_free(c);
    return status;
  }
  *out = c;
  return DATAMUNGE_OK;
}

void datamunge_dstruct_SegmentTree_free(datamunge_dstruct_SegmentTree* t) {
  if (!t) return;
  datamunge_dstruct_DynamicArray_free(t->values);
  dm_destroy(&t->type, t->identity);
  datamunge_free(t->identity_raw);
  datamunge_free(t);
}

size_t datamunge_dstruct_SegmentTree_size(const datamunge_dstruct_SegmentTree* t) { return t->size; }
const void* datamunge_dstruct_SegmentTree_identity(const datamunge_dstruct_SegmentTree* t) { return t->identity; }

static datamunge_status seg_set(datamunge_dstruct_SegmentTree* t, size_t node, size_t left, size_t right,
                                size_t index, void* value, unsigned char* tmp) {
  if (right - left == 1) {
    dm_destroy(&t->type, DA_AT(t->values, node));
    dm_relocate(&t->type, DA_AT(t->values, node), value);
    return DATAMUNGE_OK;
  }
  const size_t middle = (left + right) / 2;
  if (index < middle)
    DATAMUNGE_TRY(seg_set(t, node * 2, left, middle, index, value, tmp));
  else
    DATAMUNGE_TRY(seg_set(t, node * 2 + 1, middle, right, index, value, tmp));
  DATAMUNGE_TRY(t->combine(tmp, DA_AT(t->values, node * 2), DA_AT(t->values, node * 2 + 1), t->context));
  dm_destroy(&t->type, DA_AT(t->values, node));
  dm_relocate(&t->type, DA_AT(t->values, node), tmp);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_dstruct_SegmentTree_set(datamunge_dstruct_SegmentTree* t, size_t index, void* value) {
  if (index >= t->size) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "SegmentTree index out of range");
  void* raw = NULL;
  unsigned char* tmp = dm_alloc_elements(&t->type, 1, &raw);
  if (!tmp) return dm_no_memory();
  const datamunge_status status = seg_set(t, 1, 0, t->size, index, value, tmp);
  datamunge_free(raw);
  return status;
}

static datamunge_status seg_query(const datamunge_dstruct_SegmentTree* t, size_t node, size_t left, size_t right,
                                  size_t begin, size_t end, void* out) {
  if (end <= left || right <= begin) return dm_copy(&t->type, out, t->identity);
  if (begin <= left && right <= end) return dm_copy(&t->type, out, DA_AT(t->values, node));
  const size_t middle = (left + right) / 2;
  void* raw = NULL;
  unsigned char* parts = dm_alloc_elements(&t->type, 2, &raw);
  if (!parts) return dm_no_memory();
  unsigned char* a = parts;
  unsigned char* b = parts + t->type.size;
  datamunge_status status = seg_query(t, node * 2, left, middle, begin, end, a);
  if (status == DATAMUNGE_OK) {
    status = seg_query(t, node * 2 + 1, middle, right, begin, end, b);
    if (status == DATAMUNGE_OK) {
      status = t->combine(out, a, b, t->context);
      dm_destroy(&t->type, b);
    }
    dm_destroy(&t->type, a);
  }
  datamunge_free(raw);
  return status;
}

datamunge_status datamunge_dstruct_SegmentTree_query(const datamunge_dstruct_SegmentTree* t, size_t begin, size_t end,
                                                     void* out) {
  if (begin > end || end > t->size) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "SegmentTree range out of range");
  return seg_query(t, 1, 0, t->size, begin, end, out);
}

/* ------------------------------------------------------------------ FenwickTree */

#define DM_FENWICK(T, S)                                                                                         \
  struct datamunge_dstruct_FenwickTree_##S {                                                                     \
    size_t count; /* size + 1 */                                                                                 \
    T* values;                                                                                                   \
  };                                                                                                             \
  datamunge_status datamunge_dstruct_FenwickTree_##S##_create(size_t size, datamunge_dstruct_FenwickTree_##S** out) { \
    *out = NULL;                                                                                                 \
    if (size == SIZE_MAX) return dm_no_memory();                                                                 \
    datamunge_dstruct_FenwickTree_##S* t = (datamunge_dstruct_FenwickTree_##S*)datamunge_calloc(1, sizeof *t);   \
    if (!t) return dm_no_memory();                                                                               \
    t->count = size + 1;                                                                                         \
    t->values = (T*)datamunge_calloc(t->count, sizeof(T));                                                       \
    if (!t->values) {                                                                                            \
      datamunge_free(t);                                                                                         \
      return dm_no_memory();                                                                                     \
    }                                                                                                            \
    *out = t;                                                                                                    \
    return DATAMUNGE_OK;                                                                                         \
  }                                                                                                              \
  datamunge_status datamunge_dstruct_FenwickTree_##S##_copy(const datamunge_dstruct_FenwickTree_##S* t,          \
                                                            datamunge_dstruct_FenwickTree_##S** out) {           \
    DATAMUNGE_TRY(datamunge_dstruct_FenwickTree_##S##_create(t->count - 1, out));                                \
    memcpy((*out)->values, t->values, t->count * sizeof(T));                                                     \
    return DATAMUNGE_OK;                                                                                         \
  }                                                                                                              \
  void datamunge_dstruct_FenwickTree_##S##_free(datamunge_dstruct_FenwickTree_##S* t) {                          \
    if (!t) return;                                                                                              \
    datamunge_free(t->values);                                                                                   \
    datamunge_free(t);                                                                                           \
  }                                                                                                              \
  size_t datamunge_dstruct_FenwickTree_##S##_size(const datamunge_dstruct_FenwickTree_##S* t) {                  \
    return t->count - 1;                                                                                         \
  }                                                                                                              \
  datamunge_status datamunge_dstruct_FenwickTree_##S##_add(datamunge_dstruct_FenwickTree_##S* t, size_t index,   \
                                                           T delta) {                                            \
    if (index >= t->count - 1) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "FenwickTree index out of range"); \
    for (++index; index < t->count; index += index & (0 - index)) t->values[index] += delta;                     \
    return DATAMUNGE_OK;                                                                                         \
  }                                                                                                              \
  datamunge_status datamunge_dstruct_FenwickTree_##S##_prefix_sum(const datamunge_dstruct_FenwickTree_##S* t,    \
                                                                  size_t end, T* sum) {                          \
    if (end > t->count - 1) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "FenwickTree end out of range");      \
    T total = 0;                                                                                                 \
    for (; end; end -= end & (0 - end)) total += t->values[end];                                                 \
    *sum = total;                                                                                                \
    return DATAMUNGE_OK;                                                                                         \
  }                                                                                                              \
  datamunge_status datamunge_dstruct_FenwickTree_##S##_range_sum(const datamunge_dstruct_FenwickTree_##S* t,     \
                                                                 size_t begin, size_t end, T* sum) {             \
    if (begin > end) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid range");                        \
    T high = 0, low = 0;                                                                                         \
    DATAMUNGE_TRY(datamunge_dstruct_FenwickTree_##S##_prefix_sum(t, end, &high));                                \
    DATAMUNGE_TRY(datamunge_dstruct_FenwickTree_##S##_prefix_sum(t, begin, &low));                               \
    *sum = (T)(high - low);                                                                                      \
    return DATAMUNGE_OK;                                                                                         \
  }

DM_FENWICK(double, f64)
DM_FENWICK(float, f32)
DM_FENWICK(int64_t, i64)
DM_FENWICK(int32_t, i32)

/* ------------------------------------------------------------------ BloomFilter / CountMinSketch */

struct datamunge_dstruct_BloomFilter {
  datamunge_dstruct_BitArray* bits;
  size_t hash_count;
};

datamunge_status datamunge_dstruct_BloomFilter_create(size_t bits, size_t hash_count, datamunge_dstruct_BloomFilter** out) {
  *out = NULL;
  if (bits == 0 || hash_count == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "BloomFilter requires positive dimensions");
  datamunge_dstruct_BloomFilter* f = (datamunge_dstruct_BloomFilter*)datamunge_calloc(1, sizeof *f);
  if (!f) return dm_no_memory();
  const datamunge_status status = datamunge_dstruct_BitArray_create(bits, &f->bits);
  if (status != DATAMUNGE_OK) {
    datamunge_free(f);
    return status;
  }
  f->hash_count = hash_count;
  *out = f;
  return DATAMUNGE_OK;
}

void datamunge_dstruct_BloomFilter_free(datamunge_dstruct_BloomFilter* f) {
  if (!f) return;
  datamunge_dstruct_BitArray_free(f->bits);
  datamunge_free(f);
}

size_t datamunge_dstruct_BloomFilter_bit_count(const datamunge_dstruct_BloomFilter* f) { return f->bits->bits; }
size_t datamunge_dstruct_BloomFilter_hash_count(const datamunge_dstruct_BloomFilter* f) { return f->hash_count; }

/* base ^ (salt + 0x9e3779b97f4a7c15 + (base << 6) + (base >> 2)), shifts in size_t, sum in 64 bits. */
static size_t bloom_index(size_t base, size_t salt, size_t bits) {
  const size_t shifted_left = base << 6U, shifted_right = base >> 2U;
  const unsigned long long mixed =
      base ^ ((unsigned long long)salt + 0x9e3779b97f4a7c15ULL + shifted_left + shifted_right);
  return (size_t)(mixed % bits);
}

void datamunge_dstruct_BloomFilter_insert(datamunge_dstruct_BloomFilter* f, size_t hash) {
  for (size_t i = 0; i < f->hash_count; ++i) {
    const size_t index = bloom_index(hash, i, f->bits->bits);
    f->bits->bytes[index / 8] |= (unsigned char)(1U << (index % 8));
  }
}

int datamunge_dstruct_BloomFilter_may_contain(const datamunge_dstruct_BloomFilter* f, size_t hash) {
  for (size_t i = 0; i < f->hash_count; ++i) {
    const size_t index = bloom_index(hash, i, f->bits->bits);
    if (!((f->bits->bytes[index / 8] >> (index % 8)) & 1U)) return 0;
  }
  return 1;
}

struct datamunge_dstruct_CountMinSketch {
  size_t width, depth;
  size_t* counters;
};

datamunge_status datamunge_dstruct_CountMinSketch_create(size_t width, size_t depth,
                                                         datamunge_dstruct_CountMinSketch** out) {
  *out = NULL;
  if (width == 0 || depth == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CountMinSketch requires positive dimensions");
  if (width > SIZE_MAX / depth) return dm_no_memory();
  datamunge_dstruct_CountMinSketch* s = (datamunge_dstruct_CountMinSketch*)datamunge_calloc(1, sizeof *s);
  if (!s) return dm_no_memory();
  s->counters = (size_t*)datamunge_calloc(width * depth, sizeof(size_t));
  if (!s->counters) {
    datamunge_free(s);
    return dm_no_memory();
  }
  s->width = width;
  s->depth = depth;
  *out = s;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_dstruct_CountMinSketch_copy(const datamunge_dstruct_CountMinSketch* s,
                                                       datamunge_dstruct_CountMinSketch** out) {
  DATAMUNGE_TRY(datamunge_dstruct_CountMinSketch_create(s->width, s->depth, out));
  memcpy((*out)->counters, s->counters, s->width * s->depth * sizeof(size_t));
  return DATAMUNGE_OK;
}

void datamunge_dstruct_CountMinSketch_free(datamunge_dstruct_CountMinSketch* s) {
  if (!s) return;
  datamunge_free(s->counters);
  datamunge_free(s);
}

size_t datamunge_dstruct_CountMinSketch_width(const datamunge_dstruct_CountMinSketch* s) { return s->width; }
size_t datamunge_dstruct_CountMinSketch_depth(const datamunge_dstruct_CountMinSketch* s) { return s->depth; }

static size_t cms_index(const datamunge_dstruct_CountMinSketch* s, size_t base, size_t salt) {
  return (base ^ (salt * (size_t)0x9e3779b9U)) % s->width;
}

void datamunge_dstruct_CountMinSketch_add(datamunge_dstruct_CountMinSketch* s, size_t hash, size_t count) {
  for (size_t row = 0; row < s->depth; ++row) s->counters[row * s->width + cms_index(s, hash, row)] += count;
}

size_t datamunge_dstruct_CountMinSketch_estimate(const datamunge_dstruct_CountMinSketch* s, size_t hash) {
  size_t result = s->counters[cms_index(s, hash, 0)];
  for (size_t row = 1; row < s->depth; ++row) {
    const size_t candidate = s->counters[row * s->width + cms_index(s, hash, row)];
    if (candidate < result) result = candidate;
  }
  return result;
}
