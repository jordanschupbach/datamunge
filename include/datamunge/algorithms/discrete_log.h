/** @file discrete_log.h
 *  @brief Exact uint64 discrete logarithms in prime-field subgroups: restarted Pollard rho,
 *         Pohlig-Hellman, first-collision walks and a fixed collision study, with work counts
 *         and optional step/digit/CRT records.
 *
 *  C++: datamunge/algorithms/discrete_log.hpp wraps this API.
 *
 *  References: J. M. Pollard (1978), Monte Carlo methods for index computation (mod p);
 *  S. Pohlig and M. Hellman (1978), An improved algorithm for computing logarithms over GF(p).
 */
#ifndef DATAMUNGE_ALGORITHMS_DISCRETE_LOG_H
#define DATAMUNGE_ALGORITHMS_DISCRETE_LOG_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Number of rows of datamunge_algorithms_pollard_rho_log_collision_study(). */
#define DATAMUNGE_ALGORITHMS_RHO_LOG_STUDY_ROWS 6

/** @brief Work and record policies (see datamunge_algorithms_DiscreteLogOptions_default()). */
typedef struct datamunge_algorithms_DiscreteLogOptions {
  size_t max_operations;    /**< Selected primitive calls and trial checks; zero disables (default 1000000). */
  size_t max_trace_records; /**< Retained records; zero disables (default 1000000). */
  size_t max_attempts;      /**< Rho restarts (default 40). */
} datamunge_algorithms_DiscreteLogOptions;

/** @brief Selected operation counts. */
typedef struct datamunge_algorithms_DiscreteLogWork {
  size_t operations;       /**< Sum of admitted calls and checks. */
  size_t primality_calls;  /**< Primality-test calls. */
  size_t power_calls;      /**< mod_pow calls. */
  size_t inverse_calls;    /**< modular_inverse calls. */
  size_t modular_products; /**< mul_mod calls. */
  size_t factor_trials;    /**< Trial divisors checked. */
  size_t small_log_tests;  /**< Digit-search comparisons. */
  size_t attempts;         /**< Rho starts. */
  size_t walk_updates;     /**< Cursor updates. */
  size_t collisions;       /**< Value collisions. */
  size_t candidate_tests;  /**< Verified full candidates. */
} datamunge_algorithms_DiscreteLogWork;

/** @brief Result of one solve. */
typedef struct datamunge_algorithms_DiscreteLogRun {
  long long exponent;                        /**< Solution in [0, order), or -1. */
  bool found;                                /**< Whether a solution was verified. */
  datamunge_algorithms_DiscreteLogWork work; /**< Work counts. */
} datamunge_algorithms_DiscreteLogRun;

/** @brief Rho cursor: value = g^a h^b. */
typedef struct datamunge_algorithms_RhoLogState {
  uint64_t value; /**< Group element. */
  uint64_t a;     /**< Exponent of g modulo the order. */
  uint64_t b;     /**< Exponent of h modulo the order. */
} datamunge_algorithms_RhoLogState;

/** @brief One cursor update. */
typedef struct datamunge_algorithms_RhoLogStep {
  size_t attempt;                          /**< Restart id. */
  size_t iteration;                        /**< One-based Floyd iteration. */
  bool hare;                               /**< Whether the fast cursor moved. */
  unsigned branch;                         /**< Old value mod 3. */
  datamunge_algorithms_RhoLogState before; /**< State before. */
  datamunge_algorithms_RhoLogState after;  /**< State after. */
} datamunge_algorithms_RhoLogStep;

/** @brief One collision and its congruence decision. */
typedef struct datamunge_algorithms_RhoLogCollision {
  size_t attempt;                            /**< Restart id. */
  size_t iteration;                          /**< One-based Floyd iteration. */
  datamunge_algorithms_RhoLogState tortoise; /**< Slow cursor. */
  datamunge_algorithms_RhoLogState hare;     /**< Fast cursor. */
  uint64_t numerator;                        /**< (a - A) mod order. */
  uint64_t denominator;                      /**< (B - b) mod order. */
  uint64_t gcd;                              /**< gcd(denominator, order), 0 when denominator is 0. */
  uint64_t reduced_modulus;                  /**< order / gcd when compatible. */
  bool compatible;                           /**< Whether gcd divides the numerator. */
  bool resolved;                             /**< Whether a candidate was verified. */
} datamunge_algorithms_RhoLogCollision;

/** @brief Rho run with records. Release with datamunge_algorithms_RhoLogTrace_free(). */
typedef struct datamunge_algorithms_RhoLogTrace {
  datamunge_algorithms_DiscreteLogRun run;          /**< Result and work. */
  datamunge_algorithms_RhoLogStep* steps;           /**< Cursor updates (library-allocated). */
  size_t step_count;                                /**< Their number. */
  datamunge_algorithms_RhoLogCollision* collisions; /**< Collisions (library-allocated). */
  size_t collision_count;                           /**< Their number. */
} datamunge_algorithms_RhoLogTrace;

/** @brief One prime-power factor of the order. */
typedef struct datamunge_algorithms_PohligFactor {
  uint64_t prime;    /**< Prime q. */
  unsigned exponent; /**< Multiplicity e. */
  uint64_t power;    /**< q^e. */
} datamunge_algorithms_PohligFactor;

/** @brief One base-q digit search. */
typedef struct datamunge_algorithms_PohligDigit {
  uint64_t prime;         /**< Subgroup prime q. */
  unsigned index;         /**< Digit index. */
  uint64_t prefix_power;  /**< q^index. */
  uint64_t before;        /**< Residue before this digit. */
  uint64_t target;        /**< Reduced target. */
  long long digit;        /**< Digit, or -1 on failure. */
  size_t candidate_tests; /**< Comparisons for this digit. */
  uint64_t after;         /**< Residue after. */
} datamunge_algorithms_PohligDigit;

/** @brief One incremental CRT merge. */
typedef struct datamunge_algorithms_PohligMerge {
  uint64_t modulus;          /**< q^e. */
  uint64_t residue;          /**< Residue modulo q^e. */
  uint64_t previous_value;   /**< CRT value before. */
  uint64_t previous_modulus; /**< CRT modulus before. */
  uint64_t after;            /**< Merged value. */
  uint64_t combined_modulus; /**< Merged modulus. */
} datamunge_algorithms_PohligMerge;

/** @brief Pohlig-Hellman run with records. Release with datamunge_algorithms_PohligHellmanTrace_free(). */
typedef struct datamunge_algorithms_PohligHellmanTrace {
  datamunge_algorithms_DiscreteLogRun run;   /**< Result and work. */
  datamunge_algorithms_PohligFactor* factors; /**< Order factors (library-allocated). */
  size_t factor_count;                        /**< Their number. */
  datamunge_algorithms_PohligDigit* digits;   /**< Digit searches (library-allocated). */
  size_t digit_count;                         /**< Their number. */
  datamunge_algorithms_PohligMerge* merges;   /**< CRT merges (library-allocated). */
  size_t merge_count;                         /**< Their number. */
} datamunge_algorithms_PohligHellmanTrace;

/** @brief Standalone Floyd walk to the first collision. Release with
 *  datamunge_algorithms_RhoLogCollisionWalk_free(). */
typedef struct datamunge_algorithms_RhoLogCollisionWalk {
  bool collided;                             /**< Whether values met within the cap. */
  size_t iterations;                         /**< Completed Floyd iterations. */
  datamunge_algorithms_RhoLogState tortoise; /**< Final slow cursor. */
  datamunge_algorithms_RhoLogState hare;     /**< Final fast cursor. */
  datamunge_algorithms_DiscreteLogWork work; /**< Work counts. */
  datamunge_algorithms_RhoLogStep* steps;    /**< Cursor updates (library-allocated). */
  size_t step_count;                         /**< Their number. */
} datamunge_algorithms_RhoLogCollisionWalk;

/** @brief One row of the fixed collision study. */
typedef struct datamunge_algorithms_RhoLogCollisionStudy {
  uint64_t prime;           /**< Field modulus. */
  uint64_t base;            /**< Base. */
  uint64_t declared_order;  /**< p - 1. */
  size_t trials;            /**< Starts (40). */
  size_t collided;          /**< Starts that collided within 100000 iterations. */
  double mean_iterations;   /**< Mean completed iterations. */
  double mean_legacy_index; /**< Mean zero-based legacy loop index. */
} datamunge_algorithms_RhoLogCollisionStudy;

/** @brief The default options {1000000, 1000000, 40}.  @return The options. */
DATAMUNGE_C_API datamunge_algorithms_DiscreteLogOptions datamunge_algorithms_DiscreteLogOptions_default(void);

/** @brief Releases the records of @p trace and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_RhoLogTrace_free(datamunge_algorithms_RhoLogTrace* trace);
/** @brief Releases the records of @p trace and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_PohligHellmanTrace_free(datamunge_algorithms_PohligHellmanTrace* trace);
/** @brief Releases the steps of @p walk and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_RhoLogCollisionWalk_free(datamunge_algorithms_RhoLogCollisionWalk* walk);

/** @brief Pollard rho logarithm of h to base g modulo prime p with default options.
 *  @param g Base.  @param h Target.  @param p Prime.  @param order Order with order | p - 1.
 *  @param out Receives the exponent or -1.
 *  @return DATAMUNGE_INVALID_ARGUMENT for bad field/order/membership; DATAMUNGE_LENGTH_ERROR for a
 *          policy; DATAMUNGE_RUNTIME_ERROR. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_pollard_rho_log(uint64_t g, uint64_t h, uint64_t p,
                                                                      uint64_t order, long long* out);

/** @brief Pollard rho with options and work counts.
 *  @param g Base.  @param h Target.  @param p Prime.  @param order Order.  @param options Policies.
 *  @param out Receives the run.
 *  @return As datamunge_algorithms_pollard_rho_log(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_pollard_rho_log_run(
    uint64_t g, uint64_t h, uint64_t p, uint64_t order, datamunge_algorithms_DiscreteLogOptions options,
    datamunge_algorithms_DiscreteLogRun* out);

/** @brief Pollard rho with every update and collision recorded.
 *  @param g Base.  @param h Target.  @param p Prime.  @param order Order.  @param options Policies.
 *  @param out Receives the trace (release with datamunge_algorithms_RhoLogTrace_free()).
 *  @return As datamunge_algorithms_pollard_rho_log(), or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_pollard_rho_log_trace(
    uint64_t g, uint64_t h, uint64_t p, uint64_t order, datamunge_algorithms_DiscreteLogOptions options,
    datamunge_algorithms_RhoLogTrace* out);

/** @brief Pohlig-Hellman logarithm (order must be the exact order of g) with default options.
 *  @param g Base.  @param h Target.  @param p Prime.  @param order Exact order of g.
 *  @param out Receives the exponent or -1.
 *  @return DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_OVERFLOW (CRT invariant). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_pohlig_hellman_log(uint64_t g, uint64_t h, uint64_t p,
                                                                         uint64_t order, long long* out);

/** @brief Pohlig-Hellman with options and work counts.
 *  @param g Base.  @param h Target.  @param p Prime.  @param order Exact order.  @param options Policies.
 *  @param out Receives the run.
 *  @return As datamunge_algorithms_pohlig_hellman_log(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_pohlig_hellman_run(
    uint64_t g, uint64_t h, uint64_t p, uint64_t order, datamunge_algorithms_DiscreteLogOptions options,
    datamunge_algorithms_DiscreteLogRun* out);

/** @brief Pohlig-Hellman with factor, digit and CRT records.
 *  @param g Base.  @param h Target.  @param p Prime.  @param order Exact order.  @param options Policies.
 *  @param out Receives the trace (release with datamunge_algorithms_PohligHellmanTrace_free()).
 *  @return As datamunge_algorithms_pohlig_hellman_log(), or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_pohlig_hellman_trace(
    uint64_t g, uint64_t h, uint64_t p, uint64_t order, datamunge_algorithms_DiscreteLogOptions options,
    datamunge_algorithms_PohligHellmanTrace* out);

/** @brief One Floyd walk from g^a h^b to its first value collision, with every update recorded.
 *  @param g Base.  @param h Target.  @param p Prime.  @param order Order.
 *  @param a Initial exponent of g.  @param b Initial exponent of h.
 *  @param max_iterations Iteration cap (C++ default 100000).  @param options Policies.
 *  @param out Receives the walk (release with datamunge_algorithms_RhoLogCollisionWalk_free()).
 *  @return As datamunge_algorithms_pollard_rho_log(), or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_pollard_rho_log_first_collision(
    uint64_t g, uint64_t h, uint64_t p, uint64_t order, uint64_t a, uint64_t b, size_t max_iterations,
    datamunge_algorithms_DiscreteLogOptions options, datamunge_algorithms_RhoLogCollisionWalk* out);

/** @brief The fixed six-setting, forty-start collision study.
 *  @param out Receives DATAMUNGE_ALGORITHMS_RHO_LOG_STUDY_ROWS rows.
 *  @return DATAMUNGE_OK, or a status from the walks. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_pollard_rho_log_collision_study(
    datamunge_algorithms_RhoLogCollisionStudy* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_DISCRETE_LOG_H */
