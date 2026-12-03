/** @file doomsday.h
 *  @brief Conway's Doomsday rule on the proleptic Gregorian calendar: year terms, checked date
 *         traces, weekday names and monthly anchors.
 *
 *  Years use astronomical numbering (year 0 is 1 BCE) with floor division for centuries.
 *  Weekday codes are Sunday = 0 through Saturday = 6.
 *
 *  C++: datamunge/algorithms/doomsday.hpp wraps this API.
 *
 *  Reference: S. W. Graham (1995), The Doomsday Rule (notes on Conway's method),
 *  https://people.se.cmich.edu/graha1sw/pub/doomsday/Doomsday.pdf
 */
#ifndef DATAMUNGE_ALGORITHMS_DOOMSDAY_H
#define DATAMUNGE_ALGORITHMS_DOOMSDAY_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>

DATAMUNGE_C_BEGIN

/** @brief Year terms of the Doomsday rule (C++ DoomsdayYear). */
typedef struct datamunge_algorithms_DoomsdayYear {
  int  year;            /**< Astronomical year. */
  int  century;         /**< floor(year/100). */
  int  century_mod4;    /**< Century residue in [0,3]. */
  int  century_anchor;  /**< (5*century_mod4+2) modulo seven. */
  int  year_in_century; /**< year-100*century in [0,99]. */
  int  leap_quarters;   /**< year_in_century/4. */
  int  dozens;          /**< year_in_century/12. */
  int  dozen_remainder; /**< year_in_century modulo twelve. */
  int  dozen_quarters;  /**< dozen_remainder/4. */
  int  doomsday;        /**< Weekday of the last day of February, in [0,6]. */
  bool leap;            /**< Gregorian leap status. */
} datamunge_algorithms_DoomsdayYear;

/** @brief Year terms and monthly offset of a validated date (C++ DoomsdayTrace). */
typedef struct datamunge_algorithms_DoomsdayTrace {
  datamunge_algorithms_DoomsdayYear year; /**< Year terms. */
  int month;                              /**< Month in [1,12]. */
  int day;                                /**< Day of month. */
  int reference_day;                      /**< The month's anchor date. */
  int offset;                             /**< day-reference_day. */
  int weekday;                            /**< Weekday code in [0,6]. */
} datamunge_algorithms_DoomsdayTrace;

/** @brief One monthly anchor (C++ DoomsdayAnchor). */
typedef struct datamunge_algorithms_DoomsdayAnchor {
  int month;       /**< Month in [1,12]. */
  int day;         /**< Anchor day in the month. */
  int day_of_year; /**< One-based ordinal day. */
  int weekday;     /**< Weekday code in [0,6]. */
} datamunge_algorithms_DoomsdayAnchor;

/** @brief Gregorian leap-year test for any int year. */
DATAMUNGE_C_API bool datamunge_algorithms_doomsday_is_leap(int year);

/** @brief Doomsday year terms of @p year (cannot fail). */
DATAMUNGE_C_API datamunge_algorithms_DoomsdayYear datamunge_algorithms_doomsday_year_trace(int year);

/** @brief Weekday of the year's doomsday, in [0,6]. */
DATAMUNGE_C_API int datamunge_algorithms_doomsday_of_year(int year);

/** @brief Trace of the weekday computation of a date.
 *  @param out Receives the trace.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("gregorian_month_days: month outside [1,12]" or
 *          "doomsday_weekday: invalid day of month"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_doomsday_date_trace(int year, int month, int day,
                                                                         datamunge_algorithms_DoomsdayTrace* out);

/** @brief Weekday code of a valid date (Sunday = 0).
 *  @return The errors of datamunge_algorithms_doomsday_date_trace(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_doomsday_weekday(int year, int month, int day, int* out);

/** @brief English weekday name of a Sunday-first code, normalised modulo seven.
 *  @return A static NUL-terminated name ("Sunday" for 0, "Saturday" for -1). */
DATAMUNGE_C_API const char* datamunge_algorithms_doomsday_day_name(int w);

/** @brief The twelve monthly anchors of @p year (cannot fail). */
DATAMUNGE_C_API void datamunge_algorithms_doomsday_month_anchors(int year, datamunge_algorithms_DoomsdayAnchor out[12]);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_DOOMSDAY_H */
