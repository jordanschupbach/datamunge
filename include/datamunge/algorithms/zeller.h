/** @file zeller.h
 *  @brief Proleptic Gregorian month lengths, Zeller's congruence, monthly calendar features and
 *         400-year cycle counts.
 *
 *  Years use astronomical numbering (year 0 is 1 BCE) and the Gregorian rule applies to every
 *  year. Weekday codes follow Zeller: 0 = Saturday, 1 = Sunday, ..., 6 = Friday.
 *
 *  C++: datamunge/algorithms/zeller.hpp wraps this API (DataFrame assembly stays C++).
 *
 *  Reference: Ch. Zeller (1883), Problema duplex calendarii fundamentale, BSMF 11, 59-61,
 *  https://doi.org/10.24033/bsmf.254
 */
#ifndef DATAMUNGE_ALGORITHMS_ZELLER_H
#define DATAMUNGE_ALGORITHMS_ZELLER_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Number of rows of datamunge_algorithms_zeller_terms(). */
#define DATAMUNGE_ALGORITHMS_ZELLER_TERM_COUNT 8

/** @brief Number of days in a proleptic Gregorian month.
 *  @param year Any int year.
 *  @param month Month in [1,12].
 *  @param out Receives 28, 29, 30 or 31.
 *  @return DATAMUNGE_INVALID_ARGUMENT if month is outside [1,12]. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_gregorian_month_days(int year, int month, int* out);

/** @brief Weekday code of a valid proleptic Gregorian date by Zeller's congruence.
 *  @param year Any int year.
 *  @param month Month in [1,12].
 *  @param day Valid day of that month.
 *  @param out Receives the code in [0,6] (Saturday = 0).
 *  @return DATAMUNGE_INVALID_ARGUMENT for an invalid month or day. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_zeller_gregorian(int year, int month, int day, int* out);

/** @brief English weekday name of a Zeller code, normalised modulo seven.
 *  @param h Any int.
 *  @return A static NUL-terminated name ("Saturday" for 0, "Friday" for -1). */
DATAMUNGE_C_API const char* datamunge_algorithms_zeller_day_name(int h);

/** @brief Name of row @p index of datamunge_algorithms_zeller_terms() ("day", "month term", ...).
 *  @param index Row in [0, 8).
 *  @return A static name, or NULL when @p index is out of range. */
DATAMUNGE_C_API const char* datamunge_algorithms_zeller_term_name(size_t index);

/** @brief Signed terms of the full-year congruence: day, month term, shifted year, leap
 *         quarters, century correction, four centuries, their sum and the weekday code.
 *  @param year Any int year.
 *  @param month Month in [1,12].
 *  @param day Valid day of that month.
 *  @param out Receives DATAMUNGE_ALGORITHMS_ZELLER_TERM_COUNT exact values.
 *  @return DATAMUNGE_INVALID_ARGUMENT for an invalid date. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_zeller_terms(int year, int month, int day, int64_t out[8]);

/** @brief Calendar features of monthly records.
 *
 *  Row by row, checks that year and month are finite integers in int range (null slots fail
 *  like DataFrame access) and computes the month length, weekday and weekend counts and the
 *  weekday code of the first day. Weekends are Saturday and Sunday.
 *  @param years Year values (@p n).
 *  @param year_valid Validity flags of @p years (nonzero = present), or NULL for no nulls.
 *  @param months Month values (@p n).
 *  @param month_valid Validity flags of @p months, or NULL.
 *  @param n Number of rows.
 *  @param calendar_days Receives month lengths (@p n), caller-allocated.
 *  @param weekdays Receives Monday-Friday counts (@p n).
 *  @param weekend_days Receives Saturday/Sunday counts (@p n).
 *  @param start_weekday_code Receives the first day's Zeller code (@p n).
 *  @return DATAMUNGE_INVALID_ARGUMENT for a null, non-integer, out-of-range year or month. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_gregorian_month_features(
    const double* years, const uint8_t* year_valid, const double* months, const uint8_t* month_valid, size_t n,
    double* calendar_days, double* weekdays, double* weekend_days, double* start_weekday_code);

/** @brief Weekday counts of a month-day over the 400-year cycle starting at @p start_year.
 *  @param day Day of month in [1,31].
 *  @param start_year First year; start_year + 399 must fit int.
 *  @param counts Receives seven counts in Zeller order.
 *  @param proportions Receives the seven counts divided by their total.
 *  @return DATAMUNGE_INVALID_ARGUMENT for an invalid day or overflowing year range. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_zeller_cycle_counts(int day, int start_year, double counts[7],
                                                                          double proportions[7]);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_ZELLER_H */
