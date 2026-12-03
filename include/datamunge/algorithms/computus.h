/** @file computus.h
 *  @brief Gregorian Easter date by the anonymous (Meeus/Jones/Butcher) computus, with every
 *         intermediate quantity and a date-distribution summary over a range of years.
 *
 *  C++: datamunge/algorithms/computus.hpp wraps this API (datamunge::algorithms::computus_gregorian,
 *  computus_gregorian_trace, computus_gregorian_summary).
 *
 *  Reference: J. Meeus (1991), Astronomical Algorithms, Willmann-Bell, chapter 8.
 */
#ifndef DATAMUNGE_ALGORITHMS_COMPUTUS_H
#define DATAMUNGE_ALGORITHMS_COMPUTUS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Month (3 or 4) and day of Easter Sunday. */
typedef struct datamunge_algorithms_EasterDate {
  int month; /**< Month. */
  int day;   /**< Day of month. */
} datamunge_algorithms_EasterDate;

/** @brief Intermediate quantities of the computus (names follow Meeus). */
typedef struct datamunge_algorithms_ComputusGregorianTrace {
  int year;                  /**< Year. */
  int a;                     /**< year mod 19. */
  int b;                     /**< year / 100. */
  int c;                     /**< year mod 100. */
  int d;                     /**< b / 4. */
  int e;                     /**< b mod 4. */
  int f;                     /**< (b + 8) / 25. */
  int g;                     /**< (b - f + 1) / 3. */
  int h;                     /**< (19a + b - d - g + 15) mod 30. */
  int i;                     /**< c / 4. */
  int k;                     /**< c mod 4. */
  int l;                     /**< (32 + 2e + 2i - h - k) mod 7. */
  int m;                     /**< (a + 11h + 22l) / 451. */
  int encoding;              /**< h + l - 7m + 114. */
  int uncorrected_march_day; /**< 22 + h + l. */
  int march_day;             /**< Easter as a March day number (April 1 = 32). */
  datamunge_algorithms_EasterDate date; /**< Easter date. */
} datamunge_algorithms_ComputusGregorianTrace;

/** @brief Distribution of Easter dates over a range of years. */
typedef struct datamunge_algorithms_EasterRangeSummary {
  int first_year;            /**< First year. */
  int last_year;             /**< Last year (inclusive). */
  uint64_t year_count;       /**< Number of years. */
  uint64_t date_counts[35];  /**< Years per March day number minus 22 (March 22 .. April 25). */
  uint64_t corrected_years;  /**< Years with m = 1. */
  int earliest_year;         /**< First year with the earliest date. */
  int latest_year;           /**< First year with the latest date. */
  datamunge_algorithms_EasterDate earliest; /**< Earliest date. */
  datamunge_algorithms_EasterDate latest;   /**< Latest date. */
  int spread_days;           /**< Latest minus earliest, in days. */
} datamunge_algorithms_EasterRangeSummary;

/** @brief Gregorian Easter date of @p year.
 *  @param year Positive year.
 *  @param out Receives the date.
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT ("Gregorian computus requires a positive year"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_computus_gregorian(int year, datamunge_algorithms_EasterDate* out);

/** @brief Gregorian Easter with all intermediate quantities.
 *  @param year Positive year.
 *  @param out Receives the trace.
 *  @return As datamunge_algorithms_computus_gregorian(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_computus_gregorian_trace(int year,
                                                                               datamunge_algorithms_ComputusGregorianTrace* out);

/** @brief Easter date distribution over [first_year, last_year].
 *  @param first_year Positive first year.
 *  @param last_year Positive last year, at least first_year.
 *  @param max_years Positive limit on the number of years.
 *  @param out Receives the summary.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (a nonpositive year, or "Gregorian computus requires
 *          ordered years and a positive cap"); DATAMUNGE_LENGTH_ERROR ("Gregorian computus complete year limit"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_computus_gregorian_summary(int first_year, int last_year,
                                                                                 size_t max_years,
                                                                                 datamunge_algorithms_EasterRangeSummary* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_COMPUTUS_H */
