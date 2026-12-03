/** @file containers.h
 *  @brief Type-erased containers: dynamic array, doubly linked list, ring buffer, bit arrays,
 *         chained hash tables, binary search tree, trie, Fenwick and segment trees, Bloom filter
 *         and count-min sketch, plus heap and sorted-array kernels over a dynamic array.
 *
 *  Elements are described by a datamunge_dstruct_ElementType: their size and alignment and
 *  optional init (default construction), copy, relocate (move then destroy the source) and
 *  destroy callbacks. NULL callbacks mean plain bytes (zero fill, memcpy, nothing). Plain C types
 *  only need `{sizeof(T), _Alignof(T)}`.
 *
 *  Insertion functions take `void* value` and **relocate** it into the container on success:
 *  afterwards the caller's storage is raw bytes and must not be destroyed. On failure the value
 *  is left untouched. Removal functions relocate the element into caller-provided raw storage
 *  `out` (of at least `type.size` bytes, suitably aligned).
 *
 *  Ordering, equality and hashing come from callbacks that report failure through a status (a
 *  C++ comparator may throw); a failing callback stops the operation and its status is returned.
 *  Element pointers returned by accessors stay valid until the container is next modified.
 *
 *  C++: datamunge/dstruct/foundational.hpp (DynamicArray, LinkedList, DoublyLinkedList,
 *  CircularBuffer, BitArray), associative.hpp, dary_heap.hpp, array_variants.hpp,
 *  tree_indexes.hpp, bloom_filter.hpp, count_min_sketch.hpp and the containers built on them.
 */
#ifndef DATAMUNGE_DSTRUCT_CONTAINERS_H
#define DATAMUNGE_DSTRUCT_CONTAINERS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/* ------------------------------------------------------------------------------------------ */
/* Element types and callbacks                                                                */

/** @brief Size, alignment and lifecycle of a container element. */
typedef struct datamunge_dstruct_ElementType {
  size_t size;  /**< Bytes per element (> 0). */
  size_t align; /**< Alignment, a power of two; 0 means that of max_align_t. */
  /** Default-constructs *dst (NULL: zero bytes). */
  datamunge_status (*init)(void* dst, void* context);
  /** Copy-constructs *dst from *src (NULL: memcpy). */
  datamunge_status (*copy)(void* dst, const void* src, void* context);
  /** Moves *src into raw *dst and ends *src's lifetime; must not fail (NULL: memcpy). */
  void (*relocate)(void* dst, void* src, void* context);
  /** Ends *object's lifetime (NULL: nothing). */
  void (*destroy)(void* object, void* context);
  void* context; /**< Passed to the callbacks. */
} datamunge_dstruct_ElementType;

/** @brief Strict weak order: *result = (a < b). */
typedef datamunge_status (*datamunge_dstruct_Less)(const void* a, const void* b, int* result, void* context);
/** @brief Equivalence: *result = (a == b). */
typedef datamunge_status (*datamunge_dstruct_Equal)(const void* a, const void* b, int* result, void* context);
/** @brief Hash: *result = hash(value). */
typedef datamunge_status (*datamunge_dstruct_Hash)(const void* value, size_t* result, void* context);
/** @brief Combine for a segment tree: constructs raw *out from a and b. */
typedef datamunge_status (*datamunge_dstruct_Combine)(void* out, const void* a, const void* b, void* context);

/* ------------------------------------------------------------------------------------------ */
/* DynamicArray: contiguous, growing 0 -> 4 -> 8 -> ...                                       */

/** @brief Contiguous growable array (opaque). */
typedef struct datamunge_dstruct_DynamicArray datamunge_dstruct_DynamicArray;

/** @brief Creates an empty array.
 *  @param type Element type (copied).  @param out Receives the array.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for a bad type, or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_DynamicArray_create(const datamunge_dstruct_ElementType* type,
                                                                       datamunge_dstruct_DynamicArray** out);
/** @brief Copies an array element by element (capacity follows the growth sequence).
 *  @param a The source.  @param out Receives the copy.
 *  @return DATAMUNGE_OK or the failing copy callback's / allocation status. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_DynamicArray_copy(const datamunge_dstruct_DynamicArray* a,
                                                                     datamunge_dstruct_DynamicArray** out);
/** @brief Destroys the elements and frees the array (NULL is ignored).
 *  @param a The array. */
DATAMUNGE_C_API void datamunge_dstruct_DynamicArray_free(datamunge_dstruct_DynamicArray* a);
/** @brief Element count.  @param a The array.  @return The size. */
DATAMUNGE_C_API size_t datamunge_dstruct_DynamicArray_size(const datamunge_dstruct_DynamicArray* a);
/** @brief Allocated element slots.  @param a The array.  @return The capacity. */
DATAMUNGE_C_API size_t datamunge_dstruct_DynamicArray_capacity(const datamunge_dstruct_DynamicArray* a);
/** @brief First element (NULL while nothing is allocated); elements are contiguous.
 *  @param a The array.  @return The storage. */
DATAMUNGE_C_API void* datamunge_dstruct_DynamicArray_data(datamunge_dstruct_DynamicArray* a);
/** @brief Checked element access.
 *  @param a The array.  @param index Position.  @param out Receives the element's address.
 *  @return DATAMUNGE_OK or DATAMUNGE_OUT_OF_RANGE ("DynamicArray index out of range"). */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_DynamicArray_at(datamunge_dstruct_DynamicArray* a, size_t index,
                                                                   void** out);
/** @brief Grows the capacity to exactly @p capacity if it is larger (no change otherwise).
 *  @param a The array.  @param capacity Requested slots.  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_DynamicArray_reserve(datamunge_dstruct_DynamicArray* a,
                                                                        size_t capacity);
/** @brief Sets the size: new elements are default-constructed (capacity grows to exactly @p size),
 *         surplus ones destroyed.
 *  @param a The array.  @param size New size.  @return DATAMUNGE_OK or a failing status. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_DynamicArray_resize(datamunge_dstruct_DynamicArray* a,
                                                                       size_t size);
/** @brief Appends by relocating @p value (grows 0 -> 4 -> 2x when full).
 *  @param a The array.  @param value The element.  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_DynamicArray_push_back(datamunge_dstruct_DynamicArray* a,
                                                                          void* value);
/** @brief Removes the last element into raw @p out.
 *  @param a The array.  @param out Raw storage.  @return 1 if an element was removed, 0 if empty. */
DATAMUNGE_C_API int datamunge_dstruct_DynamicArray_pop_back(datamunge_dstruct_DynamicArray* a, void* out);
/** @brief Destroys all elements (capacity is kept).  @param a The array. */
DATAMUNGE_C_API void datamunge_dstruct_DynamicArray_clear(datamunge_dstruct_DynamicArray* a);
/** @brief Swaps elements @p i and @p j (both < size).
 *  @param a The array.  @param i A position.  @param j A position.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_DynamicArray_swap(datamunge_dstruct_DynamicArray* a, size_t i,
                                                                     size_t j);

/** @brief d-ary max-heap push (the top is the element no other is greater than).
 *  @param a Heap storage.  @param arity Children per node (>= 2).  @param less Order.
 *  @param context For less.  @param value Relocated in.  @return DATAMUNGE_OK or a failing status. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_heap_push(datamunge_dstruct_DynamicArray* a, size_t arity,
                                                             datamunge_dstruct_Less less, void* context, void* value);
/** @brief d-ary max-heap pop of the top into raw @p out.
 *  @param a Heap storage.  @param arity Children per node.  @param less Order.  @param context For less.
 *  @param out Raw storage.  @param popped Receives 1, or 0 when empty.
 *  @return DATAMUNGE_OK or a failing status. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_heap_pop(datamunge_dstruct_DynamicArray* a, size_t arity,
                                                            datamunge_dstruct_Less less, void* context, void* out,
                                                            int* popped);
/** @brief Inserts into a sorted array unless an equivalent element exists (linear scan).
 *  @param a Sorted storage.  @param less Order.  @param context For less.
 *  @param value Relocated in when inserted, untouched otherwise.  @param inserted Receives 1 or 0.
 *  @return DATAMUNGE_OK or a failing status. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_sorted_insert(datamunge_dstruct_DynamicArray* a,
                                                                 datamunge_dstruct_Less less, void* context,
                                                                 void* value, int* inserted);
/** @brief Binary search of a sorted array for an element equivalent to @p value.
 *  @param a Sorted storage.  @param less Order.  @param context For less.  @param value The probe.
 *  @param found Receives 1 or 0.  @return DATAMUNGE_OK or a failing status. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_sorted_contains(const datamunge_dstruct_DynamicArray* a,
                                                                   datamunge_dstruct_Less less, void* context,
                                                                   const void* value, int* found);

/* ------------------------------------------------------------------------------------------ */
/* DoublyLinkedList (also backs LinkedList, Stack, Queue, deques and free lists)              */

/** @brief Doubly linked list (opaque). */
typedef struct datamunge_dstruct_DoublyLinkedList datamunge_dstruct_DoublyLinkedList;

/** @brief Creates an empty list.  @param type Element type.  @param out Receives the list.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_DoublyLinkedList_create(
    const datamunge_dstruct_ElementType* type, datamunge_dstruct_DoublyLinkedList** out);
/** @brief Destroys the elements and frees the list (NULL is ignored).  @param l The list. */
DATAMUNGE_C_API void datamunge_dstruct_DoublyLinkedList_free(datamunge_dstruct_DoublyLinkedList* l);
/** @brief Element count.  @param l The list.  @return The size. */
DATAMUNGE_C_API size_t datamunge_dstruct_DoublyLinkedList_size(const datamunge_dstruct_DoublyLinkedList* l);
/** @brief Prepends by relocating @p value.  @param l The list.  @param value The element.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_DoublyLinkedList_push_front(datamunge_dstruct_DoublyLinkedList* l,
                                                                               void* value);
/** @brief Appends by relocating @p value.  @param l The list.  @param value The element.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_DoublyLinkedList_push_back(datamunge_dstruct_DoublyLinkedList* l,
                                                                              void* value);
/** @brief Removes the first element into raw @p out.  @param l The list.  @param out Raw storage.
 *  @return 1 if removed, 0 if empty. */
DATAMUNGE_C_API int datamunge_dstruct_DoublyLinkedList_pop_front(datamunge_dstruct_DoublyLinkedList* l, void* out);
/** @brief Removes the last element into raw @p out.  @param l The list.  @param out Raw storage.
 *  @return 1 if removed, 0 if empty. */
DATAMUNGE_C_API int datamunge_dstruct_DoublyLinkedList_pop_back(datamunge_dstruct_DoublyLinkedList* l, void* out);
/** @brief First element, or NULL when empty.  @param l The list.  @return The element. */
DATAMUNGE_C_API void* datamunge_dstruct_DoublyLinkedList_front(const datamunge_dstruct_DoublyLinkedList* l);
/** @brief Last element, or NULL when empty.  @param l The list.  @return The element. */
DATAMUNGE_C_API void* datamunge_dstruct_DoublyLinkedList_back(const datamunge_dstruct_DoublyLinkedList* l);
/** @brief Element after @p element (an element of @p l), or NULL at the end.
 *  @param l The list.  @param element The current element.  @return The next one. */
DATAMUNGE_C_API void* datamunge_dstruct_DoublyLinkedList_next(const datamunge_dstruct_DoublyLinkedList* l,
                                                              const void* element);
/** @brief Element before @p element, or NULL at the start.
 *  @param l The list.  @param element The current element.  @return The previous one. */
DATAMUNGE_C_API void* datamunge_dstruct_DoublyLinkedList_prev(const datamunge_dstruct_DoublyLinkedList* l,
                                                              const void* element);
/** @brief Move-to-front search: finds the first element equal to @p value, moves it to the front
 *         and copies it into raw @p out.
 *  @param l The list.  @param value The probe.  @param equal Equality (element, probe).
 *  @param context For equal.  @param out Raw storage for the copy.  @param found Receives 1 or 0.
 *  @return DATAMUNGE_OK or a failing callback status. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_DoublyLinkedList_find_to_front(
    datamunge_dstruct_DoublyLinkedList* l, const void* value, datamunge_dstruct_Equal equal, void* context, void* out,
    int* found);

/* ------------------------------------------------------------------------------------------ */
/* CircularBuffer: fixed-capacity FIFO                                                       */

/** @brief Fixed-capacity ring buffer (opaque). */
typedef struct datamunge_dstruct_CircularBuffer datamunge_dstruct_CircularBuffer;

/** @brief Creates an empty buffer.  @param type Element type.  @param capacity Slots (0 allowed).
 *  @param out Receives the buffer.  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_CircularBuffer_create(const datamunge_dstruct_ElementType* type,
                                                                         size_t capacity,
                                                                         datamunge_dstruct_CircularBuffer** out);
/** @brief Destroys the elements and frees the buffer (NULL is ignored).  @param c The buffer. */
DATAMUNGE_C_API void datamunge_dstruct_CircularBuffer_free(datamunge_dstruct_CircularBuffer* c);
/** @brief Element count.  @param c The buffer.  @return The size. */
DATAMUNGE_C_API size_t datamunge_dstruct_CircularBuffer_size(const datamunge_dstruct_CircularBuffer* c);
/** @brief Slot count.  @param c The buffer.  @return The capacity. */
DATAMUNGE_C_API size_t datamunge_dstruct_CircularBuffer_capacity(const datamunge_dstruct_CircularBuffer* c);
/** @brief Appends by relocating @p value unless the buffer is full (then @p value is untouched).
 *  @param c The buffer.  @param value The element.  @return 1 if stored, 0 if full. */
DATAMUNGE_C_API int datamunge_dstruct_CircularBuffer_push(datamunge_dstruct_CircularBuffer* c, void* value);
/** @brief Removes the oldest element into raw @p out.  @param c The buffer.  @param out Raw storage.
 *  @return 1 if removed, 0 if empty. */
DATAMUNGE_C_API int datamunge_dstruct_CircularBuffer_pop(datamunge_dstruct_CircularBuffer* c, void* out);

/* ------------------------------------------------------------------------------------------ */
/* Bits                                                                                       */

/** @brief Fixed-size packed bit array (opaque); bit i is bit i % 8 of byte i / 8. */
typedef struct datamunge_dstruct_BitArray datamunge_dstruct_BitArray;

/** @brief Creates @p bits cleared bits.  @param bits Bit count.  @param out Receives the array.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_BitArray_create(size_t bits, datamunge_dstruct_BitArray** out);
/** @brief Copies a bit array.  @param b The source.  @param out Receives the copy.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_BitArray_copy(const datamunge_dstruct_BitArray* b,
                                                                 datamunge_dstruct_BitArray** out);
/** @brief Frees the array (NULL is ignored).  @param b The array. */
DATAMUNGE_C_API void datamunge_dstruct_BitArray_free(datamunge_dstruct_BitArray* b);
/** @brief Bit count.  @param b The array.  @return The size. */
DATAMUNGE_C_API size_t datamunge_dstruct_BitArray_size(const datamunge_dstruct_BitArray* b);
/** @brief Reads a bit.  @param b The array.  @param index Bit.  @param value Receives 0 or 1.
 *  @return DATAMUNGE_OK or DATAMUNGE_OUT_OF_RANGE ("BitArray index out of range"). */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_BitArray_get(const datamunge_dstruct_BitArray* b, size_t index,
                                                                int* value);
/** @brief Sets a bit to @p value.  @param b The array.  @param index Bit.  @param value Zero clears.
 *  @return DATAMUNGE_OK or DATAMUNGE_OUT_OF_RANGE. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_BitArray_set(datamunge_dstruct_BitArray* b, size_t index,
                                                                int value);
/** @brief Toggles a bit.  @param b The array.  @param index Bit.
 *  @return DATAMUNGE_OK or DATAMUNGE_OUT_OF_RANGE. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_BitArray_flip(datamunge_dstruct_BitArray* b, size_t index);
/** @brief Writes the low @p width bits of @p value at bit @p offset (bit i of value -> bit offset+i).
 *  @param b The array.  @param offset First bit.  @param width Bits (<= 64).  @param value The bits.
 *  @return DATAMUNGE_OK or DATAMUNGE_OUT_OF_RANGE ("BitField range out of range"). */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_BitArray_set_field(datamunge_dstruct_BitArray* b, size_t offset,
                                                                      size_t width, uint64_t value);
/** @brief Reads @p width bits at @p offset.  @param b The array.  @param offset First bit.
 *  @param width Bits (<= 64).  @param value Receives the bits.
 *  @return DATAMUNGE_OK or DATAMUNGE_OUT_OF_RANGE ("BitField range out of range"). */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_BitArray_get_field(const datamunge_dstruct_BitArray* b,
                                                                      size_t offset, size_t width, uint64_t* value);

/* ------------------------------------------------------------------------------------------ */
/* Hash tables: AssociativeArray (unique keys) and Multimap (repeated keys)                    */

/** @brief Separate-chaining hash map with a fixed bucket count (opaque). New keys are prepended
 *         to their bucket; iteration visits buckets in order, each chain front to back. */
typedef struct datamunge_dstruct_AssociativeArray datamunge_dstruct_AssociativeArray;
/** @brief Like AssociativeArray, but every insert adds an entry (opaque). */
typedef struct datamunge_dstruct_Multimap datamunge_dstruct_Multimap;

/** @brief Iteration position (start from {0, NULL}). */
typedef struct datamunge_dstruct_HashCursor {
  size_t bucket; /**< Current bucket. */
  void* node;    /**< Current entry, NULL before the first. */
} datamunge_dstruct_HashCursor;

/** @brief Creates an empty map.
 *  @param key Key type.  @param value Value type.  @param bucket_count Buckets (> 0).
 *  @param hash Key hash.  @param equal Key equality (stored key, probe).  @param context For both.
 *  @param out Receives the map.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("bucket_count must be positive") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_AssociativeArray_create(
    const datamunge_dstruct_ElementType* key, const datamunge_dstruct_ElementType* value, size_t bucket_count,
    datamunge_dstruct_Hash hash, datamunge_dstruct_Equal equal, void* context,
    datamunge_dstruct_AssociativeArray** out);
/** @brief Destroys the entries and frees the map (NULL is ignored).  @param m The map. */
DATAMUNGE_C_API void datamunge_dstruct_AssociativeArray_free(datamunge_dstruct_AssociativeArray* m);
/** @brief Entry count.  @param m The map.  @return The size. */
DATAMUNGE_C_API size_t datamunge_dstruct_AssociativeArray_size(const datamunge_dstruct_AssociativeArray* m);
/** @brief Bucket count.  @param m The map.  @return The buckets. */
DATAMUNGE_C_API size_t datamunge_dstruct_AssociativeArray_bucket_count(const datamunge_dstruct_AssociativeArray* m);
/** @brief Looks up a key.  @param m The map.  @param key The probe.
 *  @param value Receives the value's address, or NULL when absent.
 *  @return DATAMUNGE_OK or a failing callback status. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_AssociativeArray_find(const datamunge_dstruct_AssociativeArray* m,
                                                                         const void* key, void** value);
/** @brief Inserts or replaces. Consumes both arguments on success (an existing key keeps its stored
 *         key; @p key is destroyed and the old value replaced).
 *  @param m The map.  @param key Relocated or destroyed.  @param value Relocated in.
 *  @return DATAMUNGE_OK or a failing status (arguments untouched). */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_AssociativeArray_insert_or_assign(
    datamunge_dstruct_AssociativeArray* m, void* key, void* value);
/** @brief Removes the entry for @p key.  @param m The map.  @param key The probe.
 *  @param erased Receives 1 or 0.  @return DATAMUNGE_OK or a failing callback status. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_AssociativeArray_erase(datamunge_dstruct_AssociativeArray* m,
                                                                          const void* key, int* erased);
/** @brief Advances @p cursor; returns 0 past the last entry.
 *  @param m The map.  @param cursor The position.  @param key Receives the key.  @param value Receives the value.
 *  @return 1 while an entry is produced. */
DATAMUNGE_C_API int datamunge_dstruct_AssociativeArray_next(const datamunge_dstruct_AssociativeArray* m,
                                                            datamunge_dstruct_HashCursor* cursor, const void** key,
                                                            void** value);

/** @brief Creates an empty multimap (see AssociativeArray_create).
 *  @param key Key type.  @param value Value type.  @param bucket_count Buckets (> 0).
 *  @param hash Key hash.  @param equal Key equality.  @param context For both.  @param out Receives the map.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_Multimap_create(const datamunge_dstruct_ElementType* key,
                                                                   const datamunge_dstruct_ElementType* value,
                                                                   size_t bucket_count, datamunge_dstruct_Hash hash,
                                                                   datamunge_dstruct_Equal equal, void* context,
                                                                   datamunge_dstruct_Multimap** out);
/** @brief Destroys the entries and frees the map (NULL is ignored).  @param m The map. */
DATAMUNGE_C_API void datamunge_dstruct_Multimap_free(datamunge_dstruct_Multimap* m);
/** @brief Entry count.  @param m The map.  @return The size. */
DATAMUNGE_C_API size_t datamunge_dstruct_Multimap_size(const datamunge_dstruct_Multimap* m);
/** @brief Bucket count.  @param m The map.  @return The buckets. */
DATAMUNGE_C_API size_t datamunge_dstruct_Multimap_bucket_count(const datamunge_dstruct_Multimap* m);
/** @brief Adds an entry (relocates both arguments on success).  @param m The map.
 *  @param key The key.  @param value The value.  @return DATAMUNGE_OK or a failing status. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_Multimap_insert(datamunge_dstruct_Multimap* m, void* key,
                                                                   void* value);
/** @brief Counts entries with key @p key.  @param m The map.  @param key The probe.
 *  @param count Receives the count.  @return DATAMUNGE_OK or a failing callback status. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_Multimap_count(const datamunge_dstruct_Multimap* m,
                                                                  const void* key, size_t* count);
/** @brief Removes all entries with key @p key.  @param m The map.  @param key The probe.
 *  @param removed Receives the count.  @return DATAMUNGE_OK or a failing callback status. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_Multimap_erase(datamunge_dstruct_Multimap* m, const void* key,
                                                                  size_t* removed);
/** @brief Advances @p cursor (see AssociativeArray_next).  @param m The map.  @param cursor The position.
 *  @param key Receives the key.  @param value Receives the value.  @return 1 while an entry is produced. */
DATAMUNGE_C_API int datamunge_dstruct_Multimap_next(const datamunge_dstruct_Multimap* m,
                                                    datamunge_dstruct_HashCursor* cursor, const void** key,
                                                    void** value);

/* ------------------------------------------------------------------------------------------ */
/* DisjointSet: union by rank with path compression over items 0 .. size-1                    */

/** @brief Union-find structure (opaque). */
typedef struct datamunge_dstruct_DisjointSet datamunge_dstruct_DisjointSet;

/** @brief Creates @p size singleton sets.  @param size Items.  @param out Receives the structure.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_DisjointSet_create(size_t size, datamunge_dstruct_DisjointSet** out);
/** @brief Frees the structure (NULL is ignored).  @param d The structure. */
DATAMUNGE_C_API void datamunge_dstruct_DisjointSet_free(datamunge_dstruct_DisjointSet* d);
/** @brief Copies the structure.  @param d The source.  @param out Receives the copy.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_DisjointSet_copy(const datamunge_dstruct_DisjointSet* d,
                                                                    datamunge_dstruct_DisjointSet** out);
/** @brief Item count.  @param d The structure.  @return The size. */
DATAMUNGE_C_API size_t datamunge_dstruct_DisjointSet_size(const datamunge_dstruct_DisjointSet* d);
/** @brief Representative of @p item's set (compresses the path).  @param d The structure.
 *  @param item The item.  @param root Receives the representative.
 *  @return DATAMUNGE_OK or DATAMUNGE_OUT_OF_RANGE ("DisjointSet item out of range"). */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_DisjointSet_find(datamunge_dstruct_DisjointSet* d, size_t item,
                                                                    size_t* root);
/** @brief Merges two sets (union by rank).  @param d The structure.  @param first An item.
 *  @param second An item.  @param merged Receives 1, or 0 if already in one set.
 *  @return DATAMUNGE_OK or DATAMUNGE_OUT_OF_RANGE. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_DisjointSet_unite(datamunge_dstruct_DisjointSet* d, size_t first,
                                                                     size_t second, int* merged);
/** @brief Number of sets (no path compression).  @param d The structure.  @return The count. */
DATAMUNGE_C_API size_t datamunge_dstruct_DisjointSet_set_count(const datamunge_dstruct_DisjointSet* d);

/* ------------------------------------------------------------------------------------------ */
/* Trees                                                                                      */

/** @brief Unbalanced binary search tree of unique elements (opaque). */
typedef struct datamunge_dstruct_BinarySearchTree datamunge_dstruct_BinarySearchTree;

/** @brief Creates an empty tree.  @param type Element type (needs copy for erase of a two-child node).
 *  @param less Order.  @param context For less.  @param out Receives the tree.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_BinarySearchTree_create(const datamunge_dstruct_ElementType* type,
                                                                           datamunge_dstruct_Less less, void* context,
                                                                           datamunge_dstruct_BinarySearchTree** out);
/** @brief Destroys the elements and frees the tree (NULL is ignored).  @param t The tree. */
DATAMUNGE_C_API void datamunge_dstruct_BinarySearchTree_free(datamunge_dstruct_BinarySearchTree* t);
/** @brief Element count.  @param t The tree.  @return The size. */
DATAMUNGE_C_API size_t datamunge_dstruct_BinarySearchTree_size(const datamunge_dstruct_BinarySearchTree* t);
/** @brief Inserts unless an equivalent element exists.  @param t The tree.
 *  @param value Relocated in when inserted, untouched otherwise.  @param inserted Receives 1 or 0.
 *  @return DATAMUNGE_OK or a failing status. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_BinarySearchTree_insert(datamunge_dstruct_BinarySearchTree* t,
                                                                           void* value, int* inserted);
/** @brief Membership test.  @param t The tree.  @param value The probe.  @param found Receives 1 or 0.
 *  @return DATAMUNGE_OK or a failing callback status. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_BinarySearchTree_contains(
    const datamunge_dstruct_BinarySearchTree* t, const void* value, int* found);
/** @brief Removes the element equivalent to @p value (two-child nodes take their in-order
 *         successor's value).  @param t The tree.  @param value The probe.  @param erased Receives 1 or 0.
 *  @return DATAMUNGE_OK or a failing status. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_BinarySearchTree_erase(datamunge_dstruct_BinarySearchTree* t,
                                                                          const void* value, int* erased);
/** @brief Smallest element, or NULL when empty.  @param t The tree.  @return The element. */
DATAMUNGE_C_API const void* datamunge_dstruct_BinarySearchTree_minimum(const datamunge_dstruct_BinarySearchTree* t);

/** @brief Byte-wise trie of strings (opaque). */
typedef struct datamunge_dstruct_Trie datamunge_dstruct_Trie;

/** @brief Creates an empty trie.  @param out Receives the trie.  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_Trie_create(datamunge_dstruct_Trie** out);
/** @brief Frees the trie (NULL is ignored).  @param t The trie. */
DATAMUNGE_C_API void datamunge_dstruct_Trie_free(datamunge_dstruct_Trie* t);
/** @brief Distinct words stored.  @param t The trie.  @return The size. */
DATAMUNGE_C_API size_t datamunge_dstruct_Trie_size(const datamunge_dstruct_Trie* t);
/** @brief Adds a word.  @param t The trie.  @param word Bytes.  @param n Their count.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_Trie_insert(datamunge_dstruct_Trie* t, const char* word, size_t n);
/** @brief Whether @p word was inserted.  @param t The trie.  @param word Bytes.  @param n Their count.
 *  @return Nonzero if present. */
DATAMUNGE_C_API int datamunge_dstruct_Trie_contains(const datamunge_dstruct_Trie* t, const char* word, size_t n);
/** @brief Whether some inserted word starts with @p prefix (the empty prefix always matches).
 *  @param t The trie.  @param prefix Bytes.  @param n Their count.  @return Nonzero if so. */
DATAMUNGE_C_API int datamunge_dstruct_Trie_starts_with(const datamunge_dstruct_Trie* t, const char* prefix, size_t n);

/** @brief Segment tree over a monoid given by an identity element and a combine callback (opaque). */
typedef struct datamunge_dstruct_SegmentTree datamunge_dstruct_SegmentTree;

/** @brief Creates a tree of @p size identity elements.  @param type Element type (needs copy).
 *  @param size Leaves.  @param identity Copied.  @param combine Monoid operation.  @param context For combine.
 *  @param out Receives the tree.  @return DATAMUNGE_OK or a failing status. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_SegmentTree_create(const datamunge_dstruct_ElementType* type,
                                                                      size_t size, const void* identity,
                                                                      datamunge_dstruct_Combine combine, void* context,
                                                                      datamunge_dstruct_SegmentTree** out);
/** @brief Destroys the elements and frees the tree (NULL is ignored).  @param t The tree. */
DATAMUNGE_C_API void datamunge_dstruct_SegmentTree_free(datamunge_dstruct_SegmentTree* t);
/** @brief Copies the tree element by element.  @param t The source.  @param out Receives the copy.
 *  @return DATAMUNGE_OK or a failing copy status. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_SegmentTree_copy(const datamunge_dstruct_SegmentTree* t,
                                                                    datamunge_dstruct_SegmentTree** out);
/** @brief Leaf count.  @param t The tree.  @return The size. */
DATAMUNGE_C_API size_t datamunge_dstruct_SegmentTree_size(const datamunge_dstruct_SegmentTree* t);
/** @brief The identity element.  @param t The tree.  @return Its address. */
DATAMUNGE_C_API const void* datamunge_dstruct_SegmentTree_identity(const datamunge_dstruct_SegmentTree* t);
/** @brief Replaces leaf @p index (relocating @p value in) and updates its ancestors.
 *  @param t The tree.  @param index Leaf.  @param value The element.
 *  @return DATAMUNGE_OK, DATAMUNGE_OUT_OF_RANGE ("SegmentTree index out of range") or a failing status. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_SegmentTree_set(datamunge_dstruct_SegmentTree* t, size_t index,
                                                                   void* value);
/** @brief Combines the leaves in [begin, end) into raw @p out.  @param t The tree.  @param begin First leaf.
 *  @param end One past the last.  @param out Raw storage.
 *  @return DATAMUNGE_OK, DATAMUNGE_OUT_OF_RANGE ("SegmentTree range out of range") or a failing status. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_SegmentTree_query(const datamunge_dstruct_SegmentTree* t,
                                                                     size_t begin, size_t end, void* out);

/* clang-format off */
/** @brief Declares a Fenwick (binary indexed) tree over numeric T with suffix S:
 *  `FenwickTree_S_create(size, &out)`, `_copy(t, &out)`, `_free`, `_size`, `_add(t, index, delta)` (OUT_OF_RANGE
 *  "FenwickTree index out of range"), `_prefix_sum(t, end, &sum)` (OUT_OF_RANGE "FenwickTree end
 *  out of range") and `_range_sum(t, begin, end, &sum)` (INVALID_ARGUMENT "invalid range"). */
#define DATAMUNGE_DSTRUCT_DECLARE_FENWICK(T, S)                                                                   \
  typedef struct datamunge_dstruct_FenwickTree_##S datamunge_dstruct_FenwickTree_##S;                             \
  DATAMUNGE_C_API datamunge_status datamunge_dstruct_FenwickTree_##S##_create(                                    \
      size_t size, datamunge_dstruct_FenwickTree_##S** out);                                                      \
  DATAMUNGE_C_API datamunge_status datamunge_dstruct_FenwickTree_##S##_copy(                                      \
      const datamunge_dstruct_FenwickTree_##S* t, datamunge_dstruct_FenwickTree_##S** out);                       \
  DATAMUNGE_C_API void datamunge_dstruct_FenwickTree_##S##_free(datamunge_dstruct_FenwickTree_##S* t);            \
  DATAMUNGE_C_API size_t datamunge_dstruct_FenwickTree_##S##_size(const datamunge_dstruct_FenwickTree_##S* t);    \
  DATAMUNGE_C_API datamunge_status datamunge_dstruct_FenwickTree_##S##_add(datamunge_dstruct_FenwickTree_##S* t,  \
                                                                           size_t index, T delta);                \
  DATAMUNGE_C_API datamunge_status datamunge_dstruct_FenwickTree_##S##_prefix_sum(                                \
      const datamunge_dstruct_FenwickTree_##S* t, size_t end, T* sum);                                            \
  DATAMUNGE_C_API datamunge_status datamunge_dstruct_FenwickTree_##S##_range_sum(                                 \
      const datamunge_dstruct_FenwickTree_##S* t, size_t begin, size_t end, T* sum);
/* clang-format on */

DATAMUNGE_DSTRUCT_DECLARE_FENWICK(double, f64)
DATAMUNGE_DSTRUCT_DECLARE_FENWICK(float, f32)
DATAMUNGE_DSTRUCT_DECLARE_FENWICK(int64_t, i64)
DATAMUNGE_DSTRUCT_DECLARE_FENWICK(int32_t, i32)

/* ------------------------------------------------------------------------------------------ */
/* Probabilistic sketches (fed with precomputed hashes)                                       */

/** @brief Bloom filter over a bit array (opaque). */
typedef struct datamunge_dstruct_BloomFilter datamunge_dstruct_BloomFilter;

/** @brief Creates a filter.  @param bits Bit count (> 0).  @param hash_count Probes per item (> 0).
 *  @param out Receives the filter.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("BloomFilter requires positive dimensions") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_BloomFilter_create(size_t bits, size_t hash_count,
                                                                      datamunge_dstruct_BloomFilter** out);
/** @brief Frees the filter (NULL is ignored).  @param f The filter. */
DATAMUNGE_C_API void datamunge_dstruct_BloomFilter_free(datamunge_dstruct_BloomFilter* f);
/** @brief Bit count.  @param f The filter.  @return The bits. */
DATAMUNGE_C_API size_t datamunge_dstruct_BloomFilter_bit_count(const datamunge_dstruct_BloomFilter* f);
/** @brief Probes per item.  @param f The filter.  @return The hash count. */
DATAMUNGE_C_API size_t datamunge_dstruct_BloomFilter_hash_count(const datamunge_dstruct_BloomFilter* f);
/** @brief Adds an item by its hash.  @param f The filter.  @param hash The item's hash. */
DATAMUNGE_C_API void datamunge_dstruct_BloomFilter_insert(datamunge_dstruct_BloomFilter* f, size_t hash);
/** @brief Membership test (no false negatives).  @param f The filter.  @param hash The item's hash.
 *  @return Nonzero if the item may have been added. */
DATAMUNGE_C_API int datamunge_dstruct_BloomFilter_may_contain(const datamunge_dstruct_BloomFilter* f, size_t hash);

/** @brief Count-min sketch of depth x width size_t counters (opaque). */
typedef struct datamunge_dstruct_CountMinSketch datamunge_dstruct_CountMinSketch;

/** @brief Creates a zeroed sketch.  @param width Counters per row (> 0).  @param depth Rows (> 0).
 *  @param out Receives the sketch.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("CountMinSketch requires positive dimensions") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_CountMinSketch_create(size_t width, size_t depth,
                                                                         datamunge_dstruct_CountMinSketch** out);
/** @brief Frees the sketch (NULL is ignored).  @param s The sketch. */
DATAMUNGE_C_API void datamunge_dstruct_CountMinSketch_free(datamunge_dstruct_CountMinSketch* s);
/** @brief Copies the sketch.  @param s The source.  @param out Receives the copy.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_CountMinSketch_copy(const datamunge_dstruct_CountMinSketch* s,
                                                                       datamunge_dstruct_CountMinSketch** out);
/** @brief Counters per row.  @param s The sketch.  @return The width. */
DATAMUNGE_C_API size_t datamunge_dstruct_CountMinSketch_width(const datamunge_dstruct_CountMinSketch* s);
/** @brief Rows.  @param s The sketch.  @return The depth. */
DATAMUNGE_C_API size_t datamunge_dstruct_CountMinSketch_depth(const datamunge_dstruct_CountMinSketch* s);
/** @brief Adds @p count occurrences of an item.  @param s The sketch.  @param hash The item's hash.
 *  @param count Occurrences. */
DATAMUNGE_C_API void datamunge_dstruct_CountMinSketch_add(datamunge_dstruct_CountMinSketch* s, size_t hash,
                                                          size_t count);
/** @brief Upper estimate of an item's count.  @param s The sketch.  @param hash The item's hash.
 *  @return The minimum of its counters. */
DATAMUNGE_C_API size_t datamunge_dstruct_CountMinSketch_estimate(const datamunge_dstruct_CountMinSketch* s,
                                                                 size_t hash);

DATAMUNGE_C_END

#endif /* DATAMUNGE_DSTRUCT_CONTAINERS_H */
