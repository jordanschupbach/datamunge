/** @file flashsort.h
 *  @brief Arithmetic Flashsort (Neubert 1998) with class/carry evidence and insertion-work counters.
 *
 *  Values are classified by a monotone map of [min, max] onto m = max(2, int(0.43 n)) classes,
 *  permuted into class order by cycle carries, and finished by insertion sort. The classifier uses
 *  (m-1)/double(max-min) when that is finite and positive, and a scaled long double map otherwise.
 *  Floating inputs must be finite; lengths are limited to INT_MAX.
 *
 *  Each element type has its own functions and types, suffixed _i8, _u8, _i16, _u16, _i32, _u32,
 *  _i64, _u64, _f32 and _f64.
 *
 *  C++: datamunge/algorithms/flashsort.hpp wraps this API.
 *
 *  Reference: Neubert (1998), The Flashsort1 Algorithm, Dr. Dobb's Journal 23(2).
 */
#ifndef DATAMUNGE_ALGORITHMS_FLASHSORT_H
#define DATAMUNGE_ALGORITHMS_FLASHSORT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Work and class occupancy of one Flashsort. */
typedef struct datamunge_algorithms_FlashsortWork {
  size_t n;                       /**< Input length. */
  bool shortcut;                  /**< Empty, singleton or constant input (no classes, no insertion). */
  bool scaled_classification;     /**< Whether the scaled long double classifier was used. */
  size_t class_count;             /**< Classes, zero on shortcut. */
  size_t nonempty_classes;        /**< Nonzero initial class counts. */
  size_t max_occupancy;           /**< Largest initial class count. */
  uint64_t occupancy_square_sum;  /**< Sum of squared initial class counts. */
  uint64_t minmax_comparisons;    /**< Min/max scan comparisons. */
  uint64_t classifications;       /**< Classifier calls. */
  uint64_t permutation_writes;    /**< Carried-value exchanges. */
  uint64_t insertion_comparisons; /**< Predecessor > key evaluations. */
  uint64_t insertion_shifts;      /**< Predecessor stores. */
  uint64_t insertion_placements;  /**< Final key stores. */
} datamunge_algorithms_FlashsortWork;

/** @brief Consecutive class-index range and its total occupancy. */
typedef struct datamunge_algorithms_FlashsortClassGroup {
  size_t begin;   /**< First class index. */
  size_t end;     /**< One past the last class index. */
  uint64_t count; /**< Sum of the occupancies in [begin, end). */
} datamunge_algorithms_FlashsortClassGroup;

/** @brief Nominal class count for n values: 0 for n <= 1, else max(2, int(0.43 n)).
 *  @return DATAMUNGE_LENGTH_ERROR if n > INT_MAX. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_flashsort_class_count(size_t n, size_t* out);

/** @brief Aggregates class counts into @p groups near-equal consecutive ranges (*out has groups entries).
 *  @return DATAMUNGE_INVALID_ARGUMENT if groups == 0; DATAMUNGE_OVERFLOW if the total exceeds uint64;
 *          DATAMUNGE_LENGTH_ERROR above max_groups (0 disables); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_flashsort_class_groups(
    const size_t* class_counts, size_t count, size_t groups, size_t max_groups,
    datamunge_algorithms_FlashsortClassGroup** out);

/** @brief @p count integers uniform on [lower, upper] from mt19937_64(seed) (library sampler; *out has count values).
 *  @return DATAMUNGE_INVALID_ARGUMENT if upper < lower; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_flashsort_uniform_sample(size_t count, uint64_t seed, int lower,
                                                                               int upper, int** out);

/* ---------------------------------------------------------------- int8_t (i8) */

/** @brief One carried-value exchange (int8_t). */
typedef struct datamunge_algorithms_FlashsortMove_i8 {
  size_t cycle_start; /**< Cycle leader position. */
  size_t class_index; /**< Class of the carried value. */
  size_t destination; /**< Decremented class boundary receiving it. */
  int8_t carried;        /**< Value written to destination. */
  int8_t displaced;      /**< Previous destination value (the next carried value). */
} datamunge_algorithms_FlashsortMove_i8;

/** @brief States and class/carry evidence of one Flashsort (int8_t).
 *  Release with datamunge_algorithms_FlashsortTrace_i8_free(). */
typedef struct datamunge_algorithms_FlashsortTrace_i8 {
  int8_t* input;                 /**< Original values (size entries). */
  int8_t* classified;            /**< State after the carries (classified_size entries; 0 on shortcut). */
  int8_t* output;                /**< Sorted values (size entries). */
  size_t size;                /**< Input length. */
  size_t classified_size;     /**< size, or 0 on shortcut. */
  size_t* class_of_input;     /**< Class of each original value (classified_size entries). */
  size_t* class_counts;       /**< Initial class counts (class_size entries). */
  size_t* class_ends;         /**< Exclusive cumulative class ends (class_size entries). */
  size_t class_size;          /**< Classes, or 0 on shortcut. */
  datamunge_algorithms_FlashsortMove_i8* moves; /**< Carry exchanges. */
  size_t move_count;          /**< Number of moves. */
  int8_t minimum;                /**< Minimum (zero when empty). */
  int8_t maximum;                /**< Maximum (zero when empty). */
  datamunge_algorithms_FlashsortWork work; /**< Work counters. */
} datamunge_algorithms_FlashsortTrace_i8;

/** @brief Releases the arrays of @p trace and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_FlashsortTrace_i8_free(datamunge_algorithms_FlashsortTrace_i8* trace);

/** @brief Class of @p value in [minimum, maximum] among @p classes classes.
 *  @return DATAMUNGE_INVALID_ARGUMENT on nonfinite input, value outside the range or classes == 0;
 *          DATAMUNGE_LENGTH_ERROR if classes > INT_MAX. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_flashsort_class_index_i8(int8_t value, int8_t minimum, int8_t maximum,
                                                                          size_t classes, size_t* out);

/** @brief Sorts @p n values ascending in place; @p work (may be NULL) receives the counters.
 *  @return DATAMUNGE_INVALID_ARGUMENT on nonfinite values; DATAMUNGE_LENGTH_ERROR if n > INT_MAX;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_flashsort_i8(int8_t* data, size_t n,
                                                              datamunge_algorithms_FlashsortWork* work);

/** @brief Sorts a copy and records every state (max_entries 0 disables the 2n or 5n + 2m entry quota).
 *  @return As datamunge_algorithms_flashsort_i8(), or DATAMUNGE_LENGTH_ERROR over the quota. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_flashsort_trace_i8(const int8_t* data, size_t n, size_t max_entries,
                                                                    datamunge_algorithms_FlashsortTrace_i8* out);

/* ---------------------------------------------------------------- uint8_t (u8) */

/** @brief One carried-value exchange (uint8_t). */
typedef struct datamunge_algorithms_FlashsortMove_u8 {
  size_t cycle_start; /**< Cycle leader position. */
  size_t class_index; /**< Class of the carried value. */
  size_t destination; /**< Decremented class boundary receiving it. */
  uint8_t carried;        /**< Value written to destination. */
  uint8_t displaced;      /**< Previous destination value (the next carried value). */
} datamunge_algorithms_FlashsortMove_u8;

/** @brief States and class/carry evidence of one Flashsort (uint8_t).
 *  Release with datamunge_algorithms_FlashsortTrace_u8_free(). */
typedef struct datamunge_algorithms_FlashsortTrace_u8 {
  uint8_t* input;                 /**< Original values (size entries). */
  uint8_t* classified;            /**< State after the carries (classified_size entries; 0 on shortcut). */
  uint8_t* output;                /**< Sorted values (size entries). */
  size_t size;                /**< Input length. */
  size_t classified_size;     /**< size, or 0 on shortcut. */
  size_t* class_of_input;     /**< Class of each original value (classified_size entries). */
  size_t* class_counts;       /**< Initial class counts (class_size entries). */
  size_t* class_ends;         /**< Exclusive cumulative class ends (class_size entries). */
  size_t class_size;          /**< Classes, or 0 on shortcut. */
  datamunge_algorithms_FlashsortMove_u8* moves; /**< Carry exchanges. */
  size_t move_count;          /**< Number of moves. */
  uint8_t minimum;                /**< Minimum (zero when empty). */
  uint8_t maximum;                /**< Maximum (zero when empty). */
  datamunge_algorithms_FlashsortWork work; /**< Work counters. */
} datamunge_algorithms_FlashsortTrace_u8;

/** @brief Releases the arrays of @p trace and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_FlashsortTrace_u8_free(datamunge_algorithms_FlashsortTrace_u8* trace);

/** @brief Class of @p value in [minimum, maximum] among @p classes classes.
 *  @return DATAMUNGE_INVALID_ARGUMENT on nonfinite input, value outside the range or classes == 0;
 *          DATAMUNGE_LENGTH_ERROR if classes > INT_MAX. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_flashsort_class_index_u8(uint8_t value, uint8_t minimum, uint8_t maximum,
                                                                          size_t classes, size_t* out);

/** @brief Sorts @p n values ascending in place; @p work (may be NULL) receives the counters.
 *  @return DATAMUNGE_INVALID_ARGUMENT on nonfinite values; DATAMUNGE_LENGTH_ERROR if n > INT_MAX;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_flashsort_u8(uint8_t* data, size_t n,
                                                              datamunge_algorithms_FlashsortWork* work);

/** @brief Sorts a copy and records every state (max_entries 0 disables the 2n or 5n + 2m entry quota).
 *  @return As datamunge_algorithms_flashsort_u8(), or DATAMUNGE_LENGTH_ERROR over the quota. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_flashsort_trace_u8(const uint8_t* data, size_t n, size_t max_entries,
                                                                    datamunge_algorithms_FlashsortTrace_u8* out);

/* ---------------------------------------------------------------- int16_t (i16) */

/** @brief One carried-value exchange (int16_t). */
typedef struct datamunge_algorithms_FlashsortMove_i16 {
  size_t cycle_start; /**< Cycle leader position. */
  size_t class_index; /**< Class of the carried value. */
  size_t destination; /**< Decremented class boundary receiving it. */
  int16_t carried;        /**< Value written to destination. */
  int16_t displaced;      /**< Previous destination value (the next carried value). */
} datamunge_algorithms_FlashsortMove_i16;

/** @brief States and class/carry evidence of one Flashsort (int16_t).
 *  Release with datamunge_algorithms_FlashsortTrace_i16_free(). */
typedef struct datamunge_algorithms_FlashsortTrace_i16 {
  int16_t* input;                 /**< Original values (size entries). */
  int16_t* classified;            /**< State after the carries (classified_size entries; 0 on shortcut). */
  int16_t* output;                /**< Sorted values (size entries). */
  size_t size;                /**< Input length. */
  size_t classified_size;     /**< size, or 0 on shortcut. */
  size_t* class_of_input;     /**< Class of each original value (classified_size entries). */
  size_t* class_counts;       /**< Initial class counts (class_size entries). */
  size_t* class_ends;         /**< Exclusive cumulative class ends (class_size entries). */
  size_t class_size;          /**< Classes, or 0 on shortcut. */
  datamunge_algorithms_FlashsortMove_i16* moves; /**< Carry exchanges. */
  size_t move_count;          /**< Number of moves. */
  int16_t minimum;                /**< Minimum (zero when empty). */
  int16_t maximum;                /**< Maximum (zero when empty). */
  datamunge_algorithms_FlashsortWork work; /**< Work counters. */
} datamunge_algorithms_FlashsortTrace_i16;

/** @brief Releases the arrays of @p trace and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_FlashsortTrace_i16_free(datamunge_algorithms_FlashsortTrace_i16* trace);

/** @brief Class of @p value in [minimum, maximum] among @p classes classes.
 *  @return DATAMUNGE_INVALID_ARGUMENT on nonfinite input, value outside the range or classes == 0;
 *          DATAMUNGE_LENGTH_ERROR if classes > INT_MAX. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_flashsort_class_index_i16(int16_t value, int16_t minimum, int16_t maximum,
                                                                          size_t classes, size_t* out);

/** @brief Sorts @p n values ascending in place; @p work (may be NULL) receives the counters.
 *  @return DATAMUNGE_INVALID_ARGUMENT on nonfinite values; DATAMUNGE_LENGTH_ERROR if n > INT_MAX;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_flashsort_i16(int16_t* data, size_t n,
                                                              datamunge_algorithms_FlashsortWork* work);

/** @brief Sorts a copy and records every state (max_entries 0 disables the 2n or 5n + 2m entry quota).
 *  @return As datamunge_algorithms_flashsort_i16(), or DATAMUNGE_LENGTH_ERROR over the quota. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_flashsort_trace_i16(const int16_t* data, size_t n, size_t max_entries,
                                                                    datamunge_algorithms_FlashsortTrace_i16* out);

/* ---------------------------------------------------------------- uint16_t (u16) */

/** @brief One carried-value exchange (uint16_t). */
typedef struct datamunge_algorithms_FlashsortMove_u16 {
  size_t cycle_start; /**< Cycle leader position. */
  size_t class_index; /**< Class of the carried value. */
  size_t destination; /**< Decremented class boundary receiving it. */
  uint16_t carried;        /**< Value written to destination. */
  uint16_t displaced;      /**< Previous destination value (the next carried value). */
} datamunge_algorithms_FlashsortMove_u16;

/** @brief States and class/carry evidence of one Flashsort (uint16_t).
 *  Release with datamunge_algorithms_FlashsortTrace_u16_free(). */
typedef struct datamunge_algorithms_FlashsortTrace_u16 {
  uint16_t* input;                 /**< Original values (size entries). */
  uint16_t* classified;            /**< State after the carries (classified_size entries; 0 on shortcut). */
  uint16_t* output;                /**< Sorted values (size entries). */
  size_t size;                /**< Input length. */
  size_t classified_size;     /**< size, or 0 on shortcut. */
  size_t* class_of_input;     /**< Class of each original value (classified_size entries). */
  size_t* class_counts;       /**< Initial class counts (class_size entries). */
  size_t* class_ends;         /**< Exclusive cumulative class ends (class_size entries). */
  size_t class_size;          /**< Classes, or 0 on shortcut. */
  datamunge_algorithms_FlashsortMove_u16* moves; /**< Carry exchanges. */
  size_t move_count;          /**< Number of moves. */
  uint16_t minimum;                /**< Minimum (zero when empty). */
  uint16_t maximum;                /**< Maximum (zero when empty). */
  datamunge_algorithms_FlashsortWork work; /**< Work counters. */
} datamunge_algorithms_FlashsortTrace_u16;

/** @brief Releases the arrays of @p trace and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_FlashsortTrace_u16_free(datamunge_algorithms_FlashsortTrace_u16* trace);

/** @brief Class of @p value in [minimum, maximum] among @p classes classes.
 *  @return DATAMUNGE_INVALID_ARGUMENT on nonfinite input, value outside the range or classes == 0;
 *          DATAMUNGE_LENGTH_ERROR if classes > INT_MAX. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_flashsort_class_index_u16(uint16_t value, uint16_t minimum, uint16_t maximum,
                                                                          size_t classes, size_t* out);

/** @brief Sorts @p n values ascending in place; @p work (may be NULL) receives the counters.
 *  @return DATAMUNGE_INVALID_ARGUMENT on nonfinite values; DATAMUNGE_LENGTH_ERROR if n > INT_MAX;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_flashsort_u16(uint16_t* data, size_t n,
                                                              datamunge_algorithms_FlashsortWork* work);

/** @brief Sorts a copy and records every state (max_entries 0 disables the 2n or 5n + 2m entry quota).
 *  @return As datamunge_algorithms_flashsort_u16(), or DATAMUNGE_LENGTH_ERROR over the quota. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_flashsort_trace_u16(const uint16_t* data, size_t n, size_t max_entries,
                                                                    datamunge_algorithms_FlashsortTrace_u16* out);

/* ---------------------------------------------------------------- int32_t (i32) */

/** @brief One carried-value exchange (int32_t). */
typedef struct datamunge_algorithms_FlashsortMove_i32 {
  size_t cycle_start; /**< Cycle leader position. */
  size_t class_index; /**< Class of the carried value. */
  size_t destination; /**< Decremented class boundary receiving it. */
  int32_t carried;        /**< Value written to destination. */
  int32_t displaced;      /**< Previous destination value (the next carried value). */
} datamunge_algorithms_FlashsortMove_i32;

/** @brief States and class/carry evidence of one Flashsort (int32_t).
 *  Release with datamunge_algorithms_FlashsortTrace_i32_free(). */
typedef struct datamunge_algorithms_FlashsortTrace_i32 {
  int32_t* input;                 /**< Original values (size entries). */
  int32_t* classified;            /**< State after the carries (classified_size entries; 0 on shortcut). */
  int32_t* output;                /**< Sorted values (size entries). */
  size_t size;                /**< Input length. */
  size_t classified_size;     /**< size, or 0 on shortcut. */
  size_t* class_of_input;     /**< Class of each original value (classified_size entries). */
  size_t* class_counts;       /**< Initial class counts (class_size entries). */
  size_t* class_ends;         /**< Exclusive cumulative class ends (class_size entries). */
  size_t class_size;          /**< Classes, or 0 on shortcut. */
  datamunge_algorithms_FlashsortMove_i32* moves; /**< Carry exchanges. */
  size_t move_count;          /**< Number of moves. */
  int32_t minimum;                /**< Minimum (zero when empty). */
  int32_t maximum;                /**< Maximum (zero when empty). */
  datamunge_algorithms_FlashsortWork work; /**< Work counters. */
} datamunge_algorithms_FlashsortTrace_i32;

/** @brief Releases the arrays of @p trace and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_FlashsortTrace_i32_free(datamunge_algorithms_FlashsortTrace_i32* trace);

/** @brief Class of @p value in [minimum, maximum] among @p classes classes.
 *  @return DATAMUNGE_INVALID_ARGUMENT on nonfinite input, value outside the range or classes == 0;
 *          DATAMUNGE_LENGTH_ERROR if classes > INT_MAX. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_flashsort_class_index_i32(int32_t value, int32_t minimum, int32_t maximum,
                                                                          size_t classes, size_t* out);

/** @brief Sorts @p n values ascending in place; @p work (may be NULL) receives the counters.
 *  @return DATAMUNGE_INVALID_ARGUMENT on nonfinite values; DATAMUNGE_LENGTH_ERROR if n > INT_MAX;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_flashsort_i32(int32_t* data, size_t n,
                                                              datamunge_algorithms_FlashsortWork* work);

/** @brief Sorts a copy and records every state (max_entries 0 disables the 2n or 5n + 2m entry quota).
 *  @return As datamunge_algorithms_flashsort_i32(), or DATAMUNGE_LENGTH_ERROR over the quota. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_flashsort_trace_i32(const int32_t* data, size_t n, size_t max_entries,
                                                                    datamunge_algorithms_FlashsortTrace_i32* out);

/* ---------------------------------------------------------------- uint32_t (u32) */

/** @brief One carried-value exchange (uint32_t). */
typedef struct datamunge_algorithms_FlashsortMove_u32 {
  size_t cycle_start; /**< Cycle leader position. */
  size_t class_index; /**< Class of the carried value. */
  size_t destination; /**< Decremented class boundary receiving it. */
  uint32_t carried;        /**< Value written to destination. */
  uint32_t displaced;      /**< Previous destination value (the next carried value). */
} datamunge_algorithms_FlashsortMove_u32;

/** @brief States and class/carry evidence of one Flashsort (uint32_t).
 *  Release with datamunge_algorithms_FlashsortTrace_u32_free(). */
typedef struct datamunge_algorithms_FlashsortTrace_u32 {
  uint32_t* input;                 /**< Original values (size entries). */
  uint32_t* classified;            /**< State after the carries (classified_size entries; 0 on shortcut). */
  uint32_t* output;                /**< Sorted values (size entries). */
  size_t size;                /**< Input length. */
  size_t classified_size;     /**< size, or 0 on shortcut. */
  size_t* class_of_input;     /**< Class of each original value (classified_size entries). */
  size_t* class_counts;       /**< Initial class counts (class_size entries). */
  size_t* class_ends;         /**< Exclusive cumulative class ends (class_size entries). */
  size_t class_size;          /**< Classes, or 0 on shortcut. */
  datamunge_algorithms_FlashsortMove_u32* moves; /**< Carry exchanges. */
  size_t move_count;          /**< Number of moves. */
  uint32_t minimum;                /**< Minimum (zero when empty). */
  uint32_t maximum;                /**< Maximum (zero when empty). */
  datamunge_algorithms_FlashsortWork work; /**< Work counters. */
} datamunge_algorithms_FlashsortTrace_u32;

/** @brief Releases the arrays of @p trace and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_FlashsortTrace_u32_free(datamunge_algorithms_FlashsortTrace_u32* trace);

/** @brief Class of @p value in [minimum, maximum] among @p classes classes.
 *  @return DATAMUNGE_INVALID_ARGUMENT on nonfinite input, value outside the range or classes == 0;
 *          DATAMUNGE_LENGTH_ERROR if classes > INT_MAX. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_flashsort_class_index_u32(uint32_t value, uint32_t minimum, uint32_t maximum,
                                                                          size_t classes, size_t* out);

/** @brief Sorts @p n values ascending in place; @p work (may be NULL) receives the counters.
 *  @return DATAMUNGE_INVALID_ARGUMENT on nonfinite values; DATAMUNGE_LENGTH_ERROR if n > INT_MAX;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_flashsort_u32(uint32_t* data, size_t n,
                                                              datamunge_algorithms_FlashsortWork* work);

/** @brief Sorts a copy and records every state (max_entries 0 disables the 2n or 5n + 2m entry quota).
 *  @return As datamunge_algorithms_flashsort_u32(), or DATAMUNGE_LENGTH_ERROR over the quota. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_flashsort_trace_u32(const uint32_t* data, size_t n, size_t max_entries,
                                                                    datamunge_algorithms_FlashsortTrace_u32* out);

/* ---------------------------------------------------------------- int64_t (i64) */

/** @brief One carried-value exchange (int64_t). */
typedef struct datamunge_algorithms_FlashsortMove_i64 {
  size_t cycle_start; /**< Cycle leader position. */
  size_t class_index; /**< Class of the carried value. */
  size_t destination; /**< Decremented class boundary receiving it. */
  int64_t carried;        /**< Value written to destination. */
  int64_t displaced;      /**< Previous destination value (the next carried value). */
} datamunge_algorithms_FlashsortMove_i64;

/** @brief States and class/carry evidence of one Flashsort (int64_t).
 *  Release with datamunge_algorithms_FlashsortTrace_i64_free(). */
typedef struct datamunge_algorithms_FlashsortTrace_i64 {
  int64_t* input;                 /**< Original values (size entries). */
  int64_t* classified;            /**< State after the carries (classified_size entries; 0 on shortcut). */
  int64_t* output;                /**< Sorted values (size entries). */
  size_t size;                /**< Input length. */
  size_t classified_size;     /**< size, or 0 on shortcut. */
  size_t* class_of_input;     /**< Class of each original value (classified_size entries). */
  size_t* class_counts;       /**< Initial class counts (class_size entries). */
  size_t* class_ends;         /**< Exclusive cumulative class ends (class_size entries). */
  size_t class_size;          /**< Classes, or 0 on shortcut. */
  datamunge_algorithms_FlashsortMove_i64* moves; /**< Carry exchanges. */
  size_t move_count;          /**< Number of moves. */
  int64_t minimum;                /**< Minimum (zero when empty). */
  int64_t maximum;                /**< Maximum (zero when empty). */
  datamunge_algorithms_FlashsortWork work; /**< Work counters. */
} datamunge_algorithms_FlashsortTrace_i64;

/** @brief Releases the arrays of @p trace and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_FlashsortTrace_i64_free(datamunge_algorithms_FlashsortTrace_i64* trace);

/** @brief Class of @p value in [minimum, maximum] among @p classes classes.
 *  @return DATAMUNGE_INVALID_ARGUMENT on nonfinite input, value outside the range or classes == 0;
 *          DATAMUNGE_LENGTH_ERROR if classes > INT_MAX. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_flashsort_class_index_i64(int64_t value, int64_t minimum, int64_t maximum,
                                                                          size_t classes, size_t* out);

/** @brief Sorts @p n values ascending in place; @p work (may be NULL) receives the counters.
 *  @return DATAMUNGE_INVALID_ARGUMENT on nonfinite values; DATAMUNGE_LENGTH_ERROR if n > INT_MAX;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_flashsort_i64(int64_t* data, size_t n,
                                                              datamunge_algorithms_FlashsortWork* work);

/** @brief Sorts a copy and records every state (max_entries 0 disables the 2n or 5n + 2m entry quota).
 *  @return As datamunge_algorithms_flashsort_i64(), or DATAMUNGE_LENGTH_ERROR over the quota. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_flashsort_trace_i64(const int64_t* data, size_t n, size_t max_entries,
                                                                    datamunge_algorithms_FlashsortTrace_i64* out);

/* ---------------------------------------------------------------- uint64_t (u64) */

/** @brief One carried-value exchange (uint64_t). */
typedef struct datamunge_algorithms_FlashsortMove_u64 {
  size_t cycle_start; /**< Cycle leader position. */
  size_t class_index; /**< Class of the carried value. */
  size_t destination; /**< Decremented class boundary receiving it. */
  uint64_t carried;        /**< Value written to destination. */
  uint64_t displaced;      /**< Previous destination value (the next carried value). */
} datamunge_algorithms_FlashsortMove_u64;

/** @brief States and class/carry evidence of one Flashsort (uint64_t).
 *  Release with datamunge_algorithms_FlashsortTrace_u64_free(). */
typedef struct datamunge_algorithms_FlashsortTrace_u64 {
  uint64_t* input;                 /**< Original values (size entries). */
  uint64_t* classified;            /**< State after the carries (classified_size entries; 0 on shortcut). */
  uint64_t* output;                /**< Sorted values (size entries). */
  size_t size;                /**< Input length. */
  size_t classified_size;     /**< size, or 0 on shortcut. */
  size_t* class_of_input;     /**< Class of each original value (classified_size entries). */
  size_t* class_counts;       /**< Initial class counts (class_size entries). */
  size_t* class_ends;         /**< Exclusive cumulative class ends (class_size entries). */
  size_t class_size;          /**< Classes, or 0 on shortcut. */
  datamunge_algorithms_FlashsortMove_u64* moves; /**< Carry exchanges. */
  size_t move_count;          /**< Number of moves. */
  uint64_t minimum;                /**< Minimum (zero when empty). */
  uint64_t maximum;                /**< Maximum (zero when empty). */
  datamunge_algorithms_FlashsortWork work; /**< Work counters. */
} datamunge_algorithms_FlashsortTrace_u64;

/** @brief Releases the arrays of @p trace and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_FlashsortTrace_u64_free(datamunge_algorithms_FlashsortTrace_u64* trace);

/** @brief Class of @p value in [minimum, maximum] among @p classes classes.
 *  @return DATAMUNGE_INVALID_ARGUMENT on nonfinite input, value outside the range or classes == 0;
 *          DATAMUNGE_LENGTH_ERROR if classes > INT_MAX. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_flashsort_class_index_u64(uint64_t value, uint64_t minimum, uint64_t maximum,
                                                                          size_t classes, size_t* out);

/** @brief Sorts @p n values ascending in place; @p work (may be NULL) receives the counters.
 *  @return DATAMUNGE_INVALID_ARGUMENT on nonfinite values; DATAMUNGE_LENGTH_ERROR if n > INT_MAX;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_flashsort_u64(uint64_t* data, size_t n,
                                                              datamunge_algorithms_FlashsortWork* work);

/** @brief Sorts a copy and records every state (max_entries 0 disables the 2n or 5n + 2m entry quota).
 *  @return As datamunge_algorithms_flashsort_u64(), or DATAMUNGE_LENGTH_ERROR over the quota. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_flashsort_trace_u64(const uint64_t* data, size_t n, size_t max_entries,
                                                                    datamunge_algorithms_FlashsortTrace_u64* out);

/* ---------------------------------------------------------------- float (f32) */

/** @brief One carried-value exchange (float). */
typedef struct datamunge_algorithms_FlashsortMove_f32 {
  size_t cycle_start; /**< Cycle leader position. */
  size_t class_index; /**< Class of the carried value. */
  size_t destination; /**< Decremented class boundary receiving it. */
  float carried;        /**< Value written to destination. */
  float displaced;      /**< Previous destination value (the next carried value). */
} datamunge_algorithms_FlashsortMove_f32;

/** @brief States and class/carry evidence of one Flashsort (float).
 *  Release with datamunge_algorithms_FlashsortTrace_f32_free(). */
typedef struct datamunge_algorithms_FlashsortTrace_f32 {
  float* input;                 /**< Original values (size entries). */
  float* classified;            /**< State after the carries (classified_size entries; 0 on shortcut). */
  float* output;                /**< Sorted values (size entries). */
  size_t size;                /**< Input length. */
  size_t classified_size;     /**< size, or 0 on shortcut. */
  size_t* class_of_input;     /**< Class of each original value (classified_size entries). */
  size_t* class_counts;       /**< Initial class counts (class_size entries). */
  size_t* class_ends;         /**< Exclusive cumulative class ends (class_size entries). */
  size_t class_size;          /**< Classes, or 0 on shortcut. */
  datamunge_algorithms_FlashsortMove_f32* moves; /**< Carry exchanges. */
  size_t move_count;          /**< Number of moves. */
  float minimum;                /**< Minimum (zero when empty). */
  float maximum;                /**< Maximum (zero when empty). */
  datamunge_algorithms_FlashsortWork work; /**< Work counters. */
} datamunge_algorithms_FlashsortTrace_f32;

/** @brief Releases the arrays of @p trace and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_FlashsortTrace_f32_free(datamunge_algorithms_FlashsortTrace_f32* trace);

/** @brief Class of @p value in [minimum, maximum] among @p classes classes.
 *  @return DATAMUNGE_INVALID_ARGUMENT on nonfinite input, value outside the range or classes == 0;
 *          DATAMUNGE_LENGTH_ERROR if classes > INT_MAX. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_flashsort_class_index_f32(float value, float minimum, float maximum,
                                                                          size_t classes, size_t* out);

/** @brief Sorts @p n values ascending in place; @p work (may be NULL) receives the counters.
 *  @return DATAMUNGE_INVALID_ARGUMENT on nonfinite values; DATAMUNGE_LENGTH_ERROR if n > INT_MAX;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_flashsort_f32(float* data, size_t n,
                                                              datamunge_algorithms_FlashsortWork* work);

/** @brief Sorts a copy and records every state (max_entries 0 disables the 2n or 5n + 2m entry quota).
 *  @return As datamunge_algorithms_flashsort_f32(), or DATAMUNGE_LENGTH_ERROR over the quota. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_flashsort_trace_f32(const float* data, size_t n, size_t max_entries,
                                                                    datamunge_algorithms_FlashsortTrace_f32* out);

/* ---------------------------------------------------------------- double (f64) */

/** @brief One carried-value exchange (double). */
typedef struct datamunge_algorithms_FlashsortMove_f64 {
  size_t cycle_start; /**< Cycle leader position. */
  size_t class_index; /**< Class of the carried value. */
  size_t destination; /**< Decremented class boundary receiving it. */
  double carried;        /**< Value written to destination. */
  double displaced;      /**< Previous destination value (the next carried value). */
} datamunge_algorithms_FlashsortMove_f64;

/** @brief States and class/carry evidence of one Flashsort (double).
 *  Release with datamunge_algorithms_FlashsortTrace_f64_free(). */
typedef struct datamunge_algorithms_FlashsortTrace_f64 {
  double* input;                 /**< Original values (size entries). */
  double* classified;            /**< State after the carries (classified_size entries; 0 on shortcut). */
  double* output;                /**< Sorted values (size entries). */
  size_t size;                /**< Input length. */
  size_t classified_size;     /**< size, or 0 on shortcut. */
  size_t* class_of_input;     /**< Class of each original value (classified_size entries). */
  size_t* class_counts;       /**< Initial class counts (class_size entries). */
  size_t* class_ends;         /**< Exclusive cumulative class ends (class_size entries). */
  size_t class_size;          /**< Classes, or 0 on shortcut. */
  datamunge_algorithms_FlashsortMove_f64* moves; /**< Carry exchanges. */
  size_t move_count;          /**< Number of moves. */
  double minimum;                /**< Minimum (zero when empty). */
  double maximum;                /**< Maximum (zero when empty). */
  datamunge_algorithms_FlashsortWork work; /**< Work counters. */
} datamunge_algorithms_FlashsortTrace_f64;

/** @brief Releases the arrays of @p trace and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_FlashsortTrace_f64_free(datamunge_algorithms_FlashsortTrace_f64* trace);

/** @brief Class of @p value in [minimum, maximum] among @p classes classes.
 *  @return DATAMUNGE_INVALID_ARGUMENT on nonfinite input, value outside the range or classes == 0;
 *          DATAMUNGE_LENGTH_ERROR if classes > INT_MAX. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_flashsort_class_index_f64(double value, double minimum, double maximum,
                                                                          size_t classes, size_t* out);

/** @brief Sorts @p n values ascending in place; @p work (may be NULL) receives the counters.
 *  @return DATAMUNGE_INVALID_ARGUMENT on nonfinite values; DATAMUNGE_LENGTH_ERROR if n > INT_MAX;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_flashsort_f64(double* data, size_t n,
                                                              datamunge_algorithms_FlashsortWork* work);

/** @brief Sorts a copy and records every state (max_entries 0 disables the 2n or 5n + 2m entry quota).
 *  @return As datamunge_algorithms_flashsort_f64(), or DATAMUNGE_LENGTH_ERROR over the quota. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_flashsort_trace_f64(const double* data, size_t n, size_t max_entries,
                                                                    datamunge_algorithms_FlashsortTrace_f64* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_FLASHSORT_H */
