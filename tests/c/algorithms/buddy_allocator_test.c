/* C tests for datamunge/algorithms/buddy_allocator.h. */
#include "../check.h"

#include <datamunge/algorithms/buddy_allocator.h>

int main(void) {
  datamunge_algorithms_BuddyAllocator* a = NULL;
  CHECK_STATUS(datamunge_algorithms_BuddyAllocator_create(1000, 8, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "buddy dimensions must be positive powers of two with minimum<=total");
  CHECK_STATUS(datamunge_algorithms_BuddyAllocator_create(64, 128, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_algorithms_BuddyAllocator_create(1024, 32, &a));
  CHECK(datamunge_algorithms_BuddyAllocator_max_order(a) == 5);
  int order = -1;
  CHECK_OK(datamunge_algorithms_BuddyAllocator_order_for_size(a, 100, &order));
  CHECK(order == 2);
  CHECK_OK(datamunge_algorithms_BuddyAllocator_order_for_size(a, 1025, &order));
  CHECK(order == 6);
  CHECK_STATUS(datamunge_algorithms_BuddyAllocator_order_for_size(a, 0, &order), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "buddy request must be positive");

  int off = -2;
  CHECK_OK(datamunge_algorithms_BuddyAllocator_allocate(a, 30, &off));
  CHECK(off == 0);
  CHECK(datamunge_algorithms_BuddyAllocator_allocated_bytes(a) == 32 && datamunge_algorithms_BuddyAllocator_requested_bytes(a) == 30);
  int counts[6];
  datamunge_algorithms_BuddyAllocator_free_blocks_per_order(a, counts);
  CHECK(counts[0] == 1 && counts[1] == 1 && counts[4] == 1 && counts[5] == 0);

  datamunge_algorithms_BuddyAllocationTrace at;
  CHECK_OK(datamunge_algorithms_BuddyAllocator_allocate_trace(a, 2000, &at));
  CHECK(at.offset == -1 && at.source_order == -1 && at.desired_order == 6 && at.orders_examined == 0);
  datamunge_algorithms_BuddyAllocationTrace_free(&at);
  CHECK_OK(datamunge_algorithms_BuddyAllocator_allocate_trace(a, 100, &at));
  CHECK(at.offset == 128 && at.source_order == 2 && at.desired_order == 2 && at.split_count == 0);
  CHECK(at.orders_examined == 1);
  datamunge_algorithms_BuddyAllocationTrace_free(&at);
  /* 8 bytes from a fresh 64/8 arena: three splits keep the left halves. */
  datamunge_algorithms_BuddyAllocator* small = NULL;
  CHECK_OK(datamunge_algorithms_BuddyAllocator_create(64, 8, &small));
  CHECK_OK(datamunge_algorithms_BuddyAllocator_allocate_trace(small, 5, &at));
  CHECK(at.offset == 0 && at.source_order == 3 && at.split_count == 3 && at.orders_examined == 4);
  CHECK(at.splits[0].parent_order == 3 && at.splits[0].half_size == 32 && at.splits[2].half_size == 8);
  datamunge_algorithms_BuddyAllocationTrace_free(&at);
  datamunge_algorithms_BuddyAllocator_free(small);

  datamunge_algorithms_BuddySnapshot s;
  CHECK_OK(datamunge_algorithms_BuddyAllocator_snapshot(a, &s));
  CHECK(s.total_bytes == 1024 && s.allocated_bytes == 160 && s.free_bytes == 864 && s.largest_free_block == 512);
  CHECK(s.block_count == 6 && s.blocks[0].offset == 0 && s.blocks[0].allocated && s.blocks[1].offset == 32);
  int sorted = 1;
  for (size_t i = 1; i < s.block_count; ++i) sorted &= s.blocks[i - 1].offset < s.blocks[i].offset;
  CHECK(sorted);
  CHECK(s.order_count == 6 && s.free_offset_starts[6] == 4);
  datamunge_algorithms_BuddySnapshot_free(&s);

  datamunge_algorithms_BuddyAllocator* copy = NULL;
  CHECK_OK(datamunge_algorithms_BuddyAllocator_clone(a, &copy));

  datamunge_algorithms_BuddyFreeTrace ft;
  CHECK_OK(datamunge_algorithms_BuddyAllocator_release_trace(a, 7, &ft));
  CHECK(!ft.released && ft.final_offset == -1 && ft.probe_count == 0);
  datamunge_algorithms_BuddyFreeTrace_free(&ft);
  CHECK_OK(datamunge_algorithms_BuddyAllocator_release(a, 128));
  CHECK_OK(datamunge_algorithms_BuddyAllocator_release_trace(a, 0, &ft));
  CHECK(ft.released && ft.final_offset == 0 && ft.final_order == 5 && ft.merges == 5 && ft.probe_count == 5);
  datamunge_algorithms_BuddyFreeTrace_free(&ft);
  datamunge_algorithms_BuddyAllocator_free_blocks_per_order(a, counts);
  CHECK(counts[5] == 1 && counts[0] == 0 && datamunge_algorithms_BuddyAllocator_allocated_bytes(a) == 0);

  CHECK(datamunge_algorithms_BuddyAllocator_allocated_bytes(copy) == 160);
  int size = 0;
  CHECK_OK(datamunge_algorithms_BuddyAllocator_block_size(copy, 5, &size));
  CHECK(size == 1024);
  CHECK_STATUS(datamunge_algorithms_BuddyAllocator_block_size(copy, 6, &size), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "buddy block order outside arena");
  datamunge_algorithms_BuddyAllocator_free(copy);
  datamunge_algorithms_BuddyAllocator_free(a);
  datamunge_algorithms_BuddyAllocator_free(NULL);
  return check_finish();
}
