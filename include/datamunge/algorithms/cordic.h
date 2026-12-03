/** @file cordic.h
 *  @brief Floating circular CORDIC sine/cosine: range reduction, stage constants, analysis,
 *         per-stage traces and bounded error sweeps against libm.
 *
 *  C++: datamunge/algorithms/cordic.hpp wraps this API (cordic_reduce, cordic_stage_constants,
 *  cordic_sincos_analyze, cordic_sincos_trace, cordic_error_sweep), and also cordic_sincos(),
 *  declared in datamunge/algorithms/pi_and_cordic.hpp.
 *
 *  Reference: J. E. Volder (1959), The CORDIC Trigonometric Computing Technique,
 *  doi:10.1109/TEC.1959.5222693.
 */
#ifndef DATAMUNGE_ALGORITHMS_CORDIC_H
#define DATAMUNGE_ALGORITHMS_CORDIC_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Number of nonzero binary64 stage scales (2^0 .. 2^-1074). */
#define DATAMUNGE_ALGORITHMS_CORDIC_ROTATION_LIMIT 1075

/** @brief Sine/cosine pair (C++ datamunge::algorithms::SinCos). */
typedef struct datamunge_algorithms_SinCos {
  double sin; /**< Sine component. */
  double cos; /**< Cosine component. */
} datamunge_algorithms_SinCos;

/** @brief Rounded-period range reduction of one angle. */
typedef struct datamunge_algorithms_CordicReduction {
  double theta;     /**< Original finite angle. */
  double period;    /**< 2 pi (rounded double). */
  double principal; /**< remainder(theta, period). */
  double reduced;   /**< Folded target in [-pi/2, pi/2]. */
  bool flipped;     /**< Negate both outputs when true. */
} datamunge_algorithms_CordicReduction;

/** @brief One stage constant. */
typedef struct datamunge_algorithms_CordicConstant {
  int index;                /**< Zero-based stage. */
  double shift;             /**< 2^-index. */
  double angle;             /**< atan(shift). */
  double inverse_gain_step; /**< 1 / sqrt(1 + shift^2). */
} datamunge_algorithms_CordicConstant;

/** @brief Per-call work counts. */
typedef struct datamunge_algorithms_CordicWork {
  size_t range_reductions;      /**< Reductions (1). */
  size_t rotations;             /**< Stages executed. */
  size_t constant_lookups;      /**< Constant lookups. */
  size_t inverse_gain_products; /**< Compensation products. */
  size_t final_products;        /**< Final x/y products (2). */
  size_t normalizations;        /**< Recorded-step normalizations. */
} datamunge_algorithms_CordicWork;

/** @brief Result, final state and work of one run. */
typedef struct datamunge_algorithms_CordicAnalysis {
  datamunge_algorithms_SinCos result;             /**< Compensated, sign-restored output. */
  datamunge_algorithms_CordicReduction reduction; /**< Producing reduction. */
  int iterations;                                 /**< Completed stages. */
  double raw_x;                                   /**< Unscaled x after the last stage. */
  double raw_y;                                   /**< Unscaled y after the last stage. */
  double residual;                                /**< Remaining target angle. */
  double inverse_gain;                            /**< Accumulated compensation. */
  datamunge_algorithms_CordicWork work;           /**< Work counts. */
} datamunge_algorithms_CordicAnalysis;

/** @brief One recorded stage. */
typedef struct datamunge_algorithms_CordicStep {
  datamunge_algorithms_CordicConstant constant; /**< Stage constant. */
  int direction;                                /**< -1 or +1. */
  double x_before;                              /**< x before. */
  double y_before;                              /**< y before. */
  double z_before;                              /**< Residual before. */
  double gain_before;                           /**< Compensation before. */
  double x;                                     /**< x after. */
  double y;                                     /**< y after. */
  double z;                                     /**< Residual after. */
  double inverse_gain;                          /**< Compensation after. */
  double unit_x;                                /**< x / hypot(x, y). */
  double unit_y;                                /**< y / hypot(x, y). */
} datamunge_algorithms_CordicStep;

/** @brief Analysis plus every stage. Release with datamunge_algorithms_CordicTrace_free(). */
typedef struct datamunge_algorithms_CordicTrace {
  datamunge_algorithms_CordicAnalysis analysis; /**< Result and final state. */
  datamunge_algorithms_CordicStep* steps;       /**< Stages in order (library-allocated). */
  size_t step_count;                            /**< Their number. */
} datamunge_algorithms_CordicTrace;

/** @brief Error summary of one stage count over a set of angles. */
typedef struct datamunge_algorithms_CordicErrorRow {
  int iterations;             /**< Stage count. */
  size_t samples;             /**< Angles measured. */
  bool has_samples;           /**< Whether extrema are present. */
  double max_sin_error;       /**< Max |sin error| against libm. */
  double max_cos_error;       /**< Max |cos error| against libm. */
  double max_component_error; /**< Max of the two. */
  double max_norm_error;      /**< Max |hypot(sin, cos) - 1|. */
  double worst_angle;         /**< First angle attaining max_component_error. */
} datamunge_algorithms_CordicErrorRow;

/** @brief Releases the steps of @p trace and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_CordicTrace_free(datamunge_algorithms_CordicTrace* trace);

/** @brief Range reduction of a finite angle.
 *  @param theta Angle.  @param out Receives the reduction.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("CORDIC: angle must be finite"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cordic_reduce(double theta,
                                                                    datamunge_algorithms_CordicReduction* out);

/** @brief The first @p iterations stage constants.
 *  @param iterations Count in [0, 1075].  @param out Receives them (capacity iterations).
 *  @return DATAMUNGE_INVALID_ARGUMENT for a count outside [0, 1075]. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cordic_stage_constants(int iterations,
                                                                             datamunge_algorithms_CordicConstant* out);

/** @brief Sine and cosine by @p iterations CORDIC stages.
 *  @param theta Finite angle.  @param iterations Count in [0, 1075] (C++ default 40).
 *  @param out Receives the pair.
 *  @return DATAMUNGE_INVALID_ARGUMENT for a nonfinite angle or bad count. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cordic_sincos(double theta, int iterations,
                                                                    datamunge_algorithms_SinCos* out);

/** @brief Result, final raw state and work of one run.
 *  @param theta Finite angle.  @param iterations Count in [0, 1075].  @param out Receives the analysis.
 *  @return DATAMUNGE_INVALID_ARGUMENT for a nonfinite angle or bad count. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cordic_sincos_analyze(double theta, int iterations,
                                                                            datamunge_algorithms_CordicAnalysis* out);

/** @brief Run with every stage recorded.
 *  @param theta Finite angle.  @param iterations Count in [0, 1075].
 *  @param max_steps Record cap; zero disables it (C++ default 1075).
 *  @param out Receives the trace (release with datamunge_algorithms_CordicTrace_free()).
 *  @return DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_LENGTH_ERROR when iterations exceed the cap;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cordic_sincos_trace(double theta, int iterations,
                                                                          size_t max_steps,
                                                                          datamunge_algorithms_CordicTrace* out);

/** @brief Error rows of every stage count over every angle, against libm sin/cos.
 *  @param angles Finite angles.  @param angle_count Their number.
 *  @param counts Stage counts in [0, 1075].  @param count_count Their number.
 *  @param max_evaluations Cap on angle_count * count_count; zero disables it (C++ default 100000).
 *  @param out Receives one row per count (capacity count_count).
 *  @return DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_LENGTH_ERROR for overflow or the cap. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cordic_error_sweep(const double* angles, size_t angle_count,
                                                                         const int* counts, size_t count_count,
                                                                         size_t max_evaluations,
                                                                         datamunge_algorithms_CordicErrorRow* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_CORDIC_H */
