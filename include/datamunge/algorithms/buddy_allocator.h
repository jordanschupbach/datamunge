/** @file buddy_allocator.h
 *  @brief Logical binary buddy allocator over offsets of a power-of-two arena (no payload memory),
 *         with traces of splits and buddy merges and complete state snapshots.
 *
 *  C++: datamunge/algorithms/buddy_allocator.hpp wraps this API (datamunge::algorithms::BuddyAllocator).
 *
 *  Allocation takes the lowest free offset of the smallest nonempty order >= the desired order and
 *  splits it, keeping the left half. Freeing merges with same-order free buddies.
 *
 *  Reference: K. C. Knowlton (1965), A fast storage allocator, doi:10.1145/365628.365655.
 */
#ifndef DATAMUNGE_ALGORITHMS_BUDDY_ALLOCATOR_H
#define DATAMUNGE_ALGORITHMS_BUDDY_ALLOCATOR_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Opaque allocator state. Release with datamunge_algorithms_BuddyAllocator_free(). */
typedef struct datamunge_algorithms_BuddyAllocator datamunge_algorithms_BuddyAllocator;

/** @brief One free or live block. */
typedef struct datamunge_algorithms_BuddyBlock {
  int offset;     /**< Start offset. */
  int order;      /**< Size class. */
  int size;       /**< Bytes. */
  int requested;  /**< Live requested bytes, 0 for a free block. */
  bool allocated; /**< Whether the block is live. */
} datamunge_algorithms_BuddyBlock;

/** @brief Complete state. Release with datamunge_algorithms_BuddySnapshot_free(). */
typedef struct datamunge_algorithms_BuddySnapshot {
  int total_bytes;            /**< Arena size. */
  int min_block;              /**< Smallest block. */
  int allocated_bytes;        /**< Sum of live block sizes. */
  int requested_bytes;        /**< Sum of live requests. */
  int internal_fragmentation; /**< allocated - requested. */
  int free_bytes;             /**< total - allocated. */
  int largest_free_block;     /**< Largest free block, 0 if none. */
  datamunge_algorithms_BuddyBlock* blocks; /**< All blocks sorted by offset. */
  size_t block_count;         /**< Number of blocks. */
  int* free_offsets;          /**< Free offsets, ascending within each order, orders concatenated. */
  size_t* free_offset_starts; /**< Order k's offsets are free_offsets[starts[k] .. starts[k+1]). */
  size_t order_count;         /**< max_order + 1 (free_offset_starts has order_count + 1 entries). */
} datamunge_algorithms_BuddySnapshot;

/** @brief One split during allocation. */
typedef struct datamunge_algorithms_BuddySplit {
  int offset;       /**< Parent (and kept left child) offset. */
  int parent_order; /**< Parent order. */
  int half_size;    /**< Child size. */
} datamunge_algorithms_BuddySplit;

/** @brief Record of one allocation. Release with datamunge_algorithms_BuddyAllocationTrace_free(). */
typedef struct datamunge_algorithms_BuddyAllocationTrace {
  int requested;          /**< Requested bytes. */
  int desired_order;      /**< Smallest fitting order. */
  int source_order;       /**< Order the block was taken from, or -1. */
  int offset;             /**< Allocated offset, or -1. */
  size_t orders_examined; /**< Free-list emptiness checks. */
  datamunge_algorithms_BuddySplit* splits; /**< Splits in order. */
  size_t split_count;     /**< Number of splits. */
} datamunge_algorithms_BuddyAllocationTrace;

/** @brief One buddy test while freeing. */
typedef struct datamunge_algorithms_BuddyProbe {
  int offset;       /**< Current block offset. */
  int order;        /**< Current order. */
  int buddy_offset; /**< Buddy offset. */
  bool buddy_free;  /**< Whether the buddy was free. */
} datamunge_algorithms_BuddyProbe;

/** @brief Record of one free. Release with datamunge_algorithms_BuddyFreeTrace_free(). */
typedef struct datamunge_algorithms_BuddyFreeTrace {
  int requested_offset; /**< Offset passed in. */
  bool released;        /**< Whether a live allocation was released. */
  int final_offset;     /**< Resulting free block, or -1. */
  int final_order;      /**< Its order, or -1. */
  size_t merges;        /**< Successful merges. */
  datamunge_algorithms_BuddyProbe* probes; /**< Probes in order. */
  size_t probe_count;   /**< Number of probes. */
} datamunge_algorithms_BuddyFreeTrace;

/** @brief Creates an allocator whose whole arena is one free block.
 *  @param total_size Arena size, a positive power of two.
 *  @param min_block Minimum block, a positive power of two <= total_size.
 *  @param out Receives the allocator.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("buddy dimensions must be positive powers of two
 *          with minimum<=total"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_BuddyAllocator_create(int total_size, int min_block,
                                                                            datamunge_algorithms_BuddyAllocator** out);
/** @brief Copies an allocator.
 *  @param allocator The source.
 *  @param out Receives the copy.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_BuddyAllocator_clone(const datamunge_algorithms_BuddyAllocator* allocator,
                                                                           datamunge_algorithms_BuddyAllocator** out);
/** @brief Releases an allocator (NULL is ignored).
 *  @param allocator The allocator. */
DATAMUNGE_C_API void datamunge_algorithms_BuddyAllocator_free(datamunge_algorithms_BuddyAllocator* allocator);

/** @brief Smallest order whose block holds @p size bytes (may exceed max_order).
 *  @param allocator The allocator.
 *  @param size Positive byte count.
 *  @param out Receives the order.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("buddy request must be positive"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_BuddyAllocator_order_for_size(
    const datamunge_algorithms_BuddyAllocator* allocator, int size, int* out);

/** @brief Allocates @p size bytes.
 *  @param allocator The allocator.
 *  @param size Positive byte count.
 *  @param offset Receives the offset, or -1 when no block fits.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_NO_MEMORY (state unchanged). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_BuddyAllocator_allocate(datamunge_algorithms_BuddyAllocator* allocator,
                                                                              int size, int* offset);

/** @brief Allocates and records the search and splits.
 *  @param allocator The allocator.
 *  @param size Positive byte count.
 *  @param out Receives the trace (offset -1 when no block fits).
 *  @return As datamunge_algorithms_BuddyAllocator_allocate(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_BuddyAllocator_allocate_trace(
    datamunge_algorithms_BuddyAllocator* allocator, int size, datamunge_algorithms_BuddyAllocationTrace* out);

/** @brief Frees the live allocation at @p offset (anything else is a no-op).
 *  @param allocator The allocator.
 *  @param offset Offset returned by an allocation.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY (state unchanged). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_BuddyAllocator_release(datamunge_algorithms_BuddyAllocator* allocator,
                                                                             int offset);

/** @brief Frees and records the buddy probes.
 *  @param allocator The allocator.
 *  @param offset Offset to free.
 *  @param out Receives the trace.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_BuddyAllocator_release_trace(
    datamunge_algorithms_BuddyAllocator* allocator, int offset, datamunge_algorithms_BuddyFreeTrace* out);

/** @brief Sum of live block sizes.
 *  @param allocator The allocator.
 *  @return Bytes. */
DATAMUNGE_C_API int datamunge_algorithms_BuddyAllocator_allocated_bytes(const datamunge_algorithms_BuddyAllocator* allocator);
/** @brief Sum of live requested sizes.
 *  @param allocator The allocator.
 *  @return Bytes. */
DATAMUNGE_C_API int datamunge_algorithms_BuddyAllocator_requested_bytes(const datamunge_algorithms_BuddyAllocator* allocator);
/** @brief Highest order, log2(total / min_block).
 *  @param allocator The allocator.
 *  @return The order. */
DATAMUNGE_C_API int datamunge_algorithms_BuddyAllocator_max_order(const datamunge_algorithms_BuddyAllocator* allocator);
/** @brief Free-block count per order.
 *  @param allocator The allocator.
 *  @param counts Receives max_order + 1 counts. */
DATAMUNGE_C_API void datamunge_algorithms_BuddyAllocator_free_blocks_per_order(
    const datamunge_algorithms_BuddyAllocator* allocator, int* counts);
/** @brief Block size of @p order.
 *  @param allocator The allocator.
 *  @param order Order in [0, max_order].
 *  @param out Receives min_block << order.
 *  @return DATAMUNGE_OK or DATAMUNGE_OUT_OF_RANGE ("buddy block order outside arena"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_BuddyAllocator_block_size(
    const datamunge_algorithms_BuddyAllocator* allocator, int order, int* out);
/** @brief Snapshot of the complete state.
 *  @param allocator The allocator.
 *  @param out Receives the snapshot (zeroed on failure).
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_BuddyAllocator_snapshot(
    const datamunge_algorithms_BuddyAllocator* allocator, datamunge_algorithms_BuddySnapshot* out);

/** @brief Releases the members of a snapshot and zeroes it (NULL is ignored).
 *  @param snapshot The snapshot. */
DATAMUNGE_C_API void datamunge_algorithms_BuddySnapshot_free(datamunge_algorithms_BuddySnapshot* snapshot);
/** @brief Releases the splits of a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_BuddyAllocationTrace_free(datamunge_algorithms_BuddyAllocationTrace* trace);
/** @brief Releases the probes of a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_BuddyFreeTrace_free(datamunge_algorithms_BuddyFreeTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_BUDDY_ALLOCATOR_H */
