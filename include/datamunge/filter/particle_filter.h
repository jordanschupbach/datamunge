/** @file particle_filter.h
 *  @brief Bootstrap (sequential importance resampling) particle filter for
 *         x_k = f(x_{k-1}) + w (cov Q), z_k = h(x_k) + v (cov R), Gaussian likelihood weights and
 *         multinomial resampling after every update.
 *
 *  Matrices are contiguous row-major doubles. Draws come from a 32-bit Mersenne Twister through
 *  datamunge_random_normal() (fresh normal cache per call) and a cumulative-weight roulette on
 *  datamunge_random_uniform01() (one source per resampling), replacing std::normal_distribution and
 *  std::discrete_distribution: seeded draws differ from the former C++ stream.
 *
 *  C++: datamunge/filter/particle_filter.hpp wraps this API (datamunge::filter::ParticleFilter).
 */
#ifndef DATAMUNGE_FILTER_PARTICLE_FILTER_H
#define DATAMUNGE_FILTER_PARTICLE_FILTER_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/filter/vector_function.h>
#include <datamunge/random/random.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Filter state (library-allocated; release with datamunge_filter_ParticleFilter_free()).
 *         The functions are borrowed. */
typedef struct datamunge_filter_ParticleFilter {
  datamunge_filter_VectorFunction f; /**< Transition function. */
  datamunge_filter_VectorFunction h; /**< Observation function. */
  double* Q;                 /**< n x n process covariance. */
  double* R;                 /**< r_rows x r_cols measurement covariance (checked at update). */
  size_t n;                  /**< Dimension of Q (the initial state size). */
  size_t r_rows;             /**< Rows of R. */
  size_t r_cols;             /**< Columns of R. */
  size_t count;              /**< Number of particles (at least 2). */
  double** particles;        /**< Current (resampled) particles. */
  size_t* particle_sizes;    /**< Their lengths. */
  double* weights;           /**< Current weights (count values). */
  double** weighted_particles;     /**< Particles of the last update before resampling (NULL before one). */
  size_t* weighted_particle_sizes; /**< Their lengths. */
  double* weighted_weights;  /**< Their normalized weights (NULL before an update). */
  datamunge_random_MersenneTwister32 rng; /**< Random stream. */
} datamunge_filter_ParticleFilter;

/** @brief Initializes @p out: particles x0 + L0 z (L0 = cholesky(P0).L, n standard normal draws
 *         per particle) with equal weights.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("ParticleFilter: num_particles must be at least
 *          2", "ParticleFilter: Q must be n x n where n = x0.size()", "ParticleFilter: P0 must be
 *          n x n"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_filter_ParticleFilter_init(
    datamunge_filter_VectorFunction f, datamunge_filter_VectorFunction h, const double* Q, size_t q_rows,
    size_t q_cols, const double* R, size_t r_rows, size_t r_cols, const double* x0, size_t n, const double* P0,
    size_t p_rows, size_t p_cols, int num_particles, uint32_t seed, datamunge_filter_ParticleFilter* out);

/** @brief Deep copy of @p src (including the random state) into @p out.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_filter_ParticleFilter_clone(const datamunge_filter_ParticleFilter* src,
                                                                       datamunge_filter_ParticleFilter* out);

/** @brief Releases the arrays of @p filter and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_filter_ParticleFilter_free(datamunge_filter_ParticleFilter* filter);

/** @brief Propagates each particle in turn to f(particle) + L z (L = cholesky(Q).L).
 *
 *  As in the C++ class, particles are replaced one at a time: on an error the earlier particles
 *  (and the failing particle's f value) are kept.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (DenseMatrix messages when f changes the state
 *          size); the callback's status; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_filter_ParticleFilter_predict(datamunge_filter_ParticleFilter* filter);

/** @brief Reweights by exp(-(z - h(p))^T R^-1 (z - h(p)) / 2) (log-sum stabilized), records the
 *         weighted particles, then resamples count particles with equal weights (no change on error).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("ParticleFilter::update: z size must match h(x)'s
 *          output size", "lu: matrix must be square", DenseMatrix messages); DATAMUNGE_RUNTIME_ERROR
 *          for a singular R; the callback's status; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_filter_ParticleFilter_update(datamunge_filter_ParticleFilter* filter,
                                                                        const double* z, size_t z_size);

/** @brief 1 / sum of squared weighted weights, or count before the first update. */
DATAMUNGE_C_API double datamunge_filter_ParticleFilter_effective_sample_size(
    const datamunge_filter_ParticleFilter* filter);

/** @brief Weighted mean into @p out (particle_sizes[0] values).
 *  @return DATAMUNGE_OK or "ParticleFilter: members differ in size" (DATAMUNGE_INVALID_ARGUMENT). */
DATAMUNGE_C_API datamunge_status datamunge_filter_ParticleFilter_state(const datamunge_filter_ParticleFilter* filter,
                                                                       double* out);

/** @brief Weighted covariance (no bias correction) into @p out (particle_sizes[0] squared values).
 *  @return DATAMUNGE_OK, the ragged error of datamunge_filter_ParticleFilter_state(), or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_filter_ParticleFilter_covariance(
    const datamunge_filter_ParticleFilter* filter, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_FILTER_PARTICLE_FILTER_H */
