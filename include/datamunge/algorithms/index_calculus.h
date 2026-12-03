/** @file index_calculus.h
 *  @brief Index-calculus discrete logarithms in (Z/pZ)*: bounded smooth-relation collection,
 *         prime-field elimination with Hensel lifting and CRT assembly of factor-base
 *         logarithms, then randomized shifted-target smooth search.
 *
 *  Randomness is the original xorshift64 (13/7/17) stream; a zero seed is replaced by
 *  0x9E3779B97F4A7C15. Every logarithm is verified by exponentiation.
 *
 *  C++: datamunge/algorithms/index_calculus.hpp wraps this API (index_calculus_prepare,
 *  index_calculus_prepare_trace, index_calculus_query, index_calculus).
 *
 *  Reference: A. M. Odlyzko (1985), Discrete logarithms in finite fields and their cryptographic
 *  significance, EUROCRYPT 84, LNCS 209, 224-314.
 */
#ifndef DATAMUNGE_ALGORITHMS_INDEX_CALCULUS_H
#define DATAMUNGE_ALGORITHMS_INDEX_CALCULUS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Default seed of the C++ API. */
#define DATAMUNGE_ALGORITHMS_INDEX_CALCULUS_SEED 0x1D2C3B4A59687766ULL

/** @brief Verified discrete logarithm (C++ DiscreteLogResult). */
typedef struct datamunge_algorithms_DiscreteLogResult {
  uint64_t x; /**< Exponent in [0, p - 2] on success, else 0. */
  bool found; /**< Whether exponentiation verified x. */
} datamunge_algorithms_DiscreteLogResult;

/** @brief Preparation outcome (values match C++ IndexCalculusStatus). */
typedef enum datamunge_algorithms_IndexCalculusStatus {
  DATAMUNGE_ALGORITHMS_INDEX_CALCULUS_READY = 0,              /**< Every logarithm verified. */
  DATAMUNGE_ALGORITHMS_INDEX_CALCULUS_RELATION_LIMIT = 1,     /**< Too few relations. */
  DATAMUNGE_ALGORITHMS_INDEX_CALCULUS_RANK_DEFICIENT = 2,     /**< A field system lacked full rank. */
  DATAMUNGE_ALGORITHMS_INDEX_CALCULUS_VERIFICATION_FAILED = 3 /**< Reconstruction or verification failed. */
} datamunge_algorithms_IndexCalculusStatus;

/** @brief Bounds and budgets (zero disables each cap). */
typedef struct datamunge_algorithms_IndexCalculusOptions {
  uint64_t factor_base_bound; /**< Prime bound B; 0 for the adaptive bound in [30, 4000] (default 0). */
  size_t relation_attempts;   /**< Relation trials (default 4000000; 0 collects nothing). */
  size_t relation_surplus;    /**< Rows beyond K (default 20). */
  size_t max_sieve_entries;   /**< Sieve positions B + 1 (default 1000000). */
  size_t max_matrix_cells;    /**< (K + surplus) K cells (default 1000000). */
  size_t max_history_entries; /**< Trace entries (default 1000000). */
} datamunge_algorithms_IndexCalculusOptions;

/** @brief The C++ defaults. @return Default options. */
DATAMUNGE_C_API datamunge_algorithms_IndexCalculusOptions datamunge_algorithms_IndexCalculusOptions_default(void);

/** @brief Preparation work counters. */
typedef struct datamunge_algorithms_IndexCalculusWork {
  size_t relation_attempts;  /**< Relation trials. */
  size_t accepted_relations; /**< Smooth rows kept. */
  size_t divisibility_tests; /**< Trial-division remainder tests. */
  size_t field_pivots;       /**< Prime-field pivots. */
  size_t row_eliminations;   /**< Row reductions. */
} datamunge_algorithms_IndexCalculusWork;

/** @brief Prepared table. Release with datamunge_algorithms_IndexCalculusTable_free(). */
typedef struct datamunge_algorithms_IndexCalculusTable {
  uint64_t p;                 /**< Prime modulus. */
  uint64_t g;                 /**< Normalized primitive generator. */
  uint64_t bound;             /**< Prime bound B < p. */
  uint64_t* order_factors;    /**< Sorted prime factors of p - 1 with multiplicity. */
  size_t order_factor_count;  /**< Their number. */
  uint64_t* factor_base;      /**< Sorted primes <= B. */
  size_t factor_base_count;   /**< Their number (K). */
  uint64_t* logarithms;       /**< Verified logs (ready tables only). */
  size_t logarithm_count;     /**< Their number. */
  uint64_t query_state;       /**< xorshift state after collection. */
  int status;                 /**< A datamunge_algorithms_IndexCalculusStatus value. */
  datamunge_algorithms_IndexCalculusWork work; /**< Work counters. */
} datamunge_algorithms_IndexCalculusTable;

/** @brief One accepted relation. */
typedef struct datamunge_algorithms_IndexCalculusRelation {
  size_t attempt;    /**< One-based trial position. */
  uint64_t exponent; /**< Sampled exponent. */
  uint64_t residue;  /**< g^exponent mod p. */
  uint64_t* powers;  /**< K factor-base exponents. */
} datamunge_algorithms_IndexCalculusRelation;

/** @brief One prime-field solve or lift stage. */
typedef struct datamunge_algorithms_IndexCalculusStage {
  uint64_t prime;        /**< Prime q. */
  uint64_t modulus;      /**< q^j of this stage. */
  size_t rank;           /**< Column rank. */
  uint64_t* solution;    /**< Solution modulo modulus (NULL when not unique). */
  size_t solution_count; /**< K or 0. */
} datamunge_algorithms_IndexCalculusStage;

/** @brief Table with its relations and stages. Release with
 *  datamunge_algorithms_IndexCalculusPreparationTrace_free(). */
typedef struct datamunge_algorithms_IndexCalculusPreparationTrace {
  datamunge_algorithms_IndexCalculusTable table;         /**< Final table. */
  datamunge_algorithms_IndexCalculusRelation* relations; /**< Accepted rows in order. */
  size_t relation_count;                                 /**< Their number. */
  datamunge_algorithms_IndexCalculusStage* stages;       /**< Solve and lift stages. */
  size_t stage_count;                                    /**< Their number. */
} datamunge_algorithms_IndexCalculusPreparationTrace;

/** @brief One target query. Release with datamunge_algorithms_IndexCalculusQuery_free(). */
typedef struct datamunge_algorithms_IndexCalculusQuery {
  datamunge_algorithms_DiscreteLogResult result; /**< Verified exponent. */
  size_t attempts;                               /**< Shifted-target trials. */
  size_t divisibility_tests;                     /**< Remainder tests. */
  uint64_t shift;                                /**< Successful shift (else 0). */
  uint64_t residue;                              /**< Successful h g^shift mod p (else 0). */
  uint64_t* powers;                              /**< Its factor-base exponents (else NULL). */
  size_t power_count;                            /**< Their number. */
} datamunge_algorithms_IndexCalculusQuery;

/** @brief Releases a table and zeroes it (NULL is ignored). @param t The table. */
DATAMUNGE_C_API void datamunge_algorithms_IndexCalculusTable_free(datamunge_algorithms_IndexCalculusTable* t);
/** @brief Releases a trace and zeroes it (NULL is ignored). @param t The trace. */
DATAMUNGE_C_API void datamunge_algorithms_IndexCalculusPreparationTrace_free(
    datamunge_algorithms_IndexCalculusPreparationTrace* t);
/** @brief Releases a query and zeroes it (NULL is ignored). @param q The query. */
DATAMUNGE_C_API void datamunge_algorithms_IndexCalculusQuery_free(datamunge_algorithms_IndexCalculusQuery* q);

/** @brief Validates the group and prepares a table (a failed status is not an error).
 *  @param g Generator.  @param p Prime.  @param seed RNG seed.  @param options Options (NULL for defaults).
 *  @param out Receives the table (zeroed on failure).
 *  @return DATAMUNGE_INVALID_ARGUMENT ("index calculus prime modulus required", "index calculus
 *          nonzero generator required", "index calculus requires a primitive generator", "index
 *          calculus factor base bound below two"); DATAMUNGE_LENGTH_ERROR ("index calculus complete
 *          sieve cap", "index calculus row count", "index calculus complete matrix cap", "index
 *          calculus count"); statuses of datamunge_algorithms_factorize_trace(); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_index_calculus_prepare(
    uint64_t g, uint64_t p, uint64_t seed, const datamunge_algorithms_IndexCalculusOptions* options,
    datamunge_algorithms_IndexCalculusTable* out);

/** @brief The same preparation, keeping relations and stages.
 *  @param g Generator.  @param p Prime.  @param seed RNG seed.  @param options Options (NULL for defaults).
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_index_calculus_prepare(), plus DATAMUNGE_LENGTH_ERROR ("index
 *          calculus history dimension", "index calculus complete history cap"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_index_calculus_prepare_trace(
    uint64_t g, uint64_t p, uint64_t seed, const datamunge_algorithms_IndexCalculusOptions* options,
    datamunge_algorithms_IndexCalculusPreparationTrace* out);

/** @brief Validates @p table and searches log_g(h).
 *  @param table Table.  @param h Target.  @param max_attempts Trial budget (C++ default 4000000).
 *  @param out Receives the query (zeroed on failure).
 *  @return DATAMUNGE_INVALID_ARGUMENT ("index calculus malformed table group", "... malformed order
 *          factors", "... incomplete order factors", "index calculus requires a primitive
 *          generator", "... malformed factor base", "... table log dimensions", "... unverified
 *          table logarithm", "... failed table has logs", "... invalid table status", "index
 *          calculus nonzero target required"); DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_index_calculus_query(
    const datamunge_algorithms_IndexCalculusTable* table, uint64_t h, size_t max_attempts,
    datamunge_algorithms_IndexCalculusQuery* out);

/** @brief One-shot log_g(h) mod p with default options and a 4000000-trial query.
 *  @param g Generator.  @param h Target.  @param p Prime.  @param seed RNG seed.  @param out Receives the result.
 *  @return As datamunge_algorithms_index_calculus_prepare(), plus "index calculus nonzero target required". */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_index_calculus(uint64_t g, uint64_t h, uint64_t p,
                                                                     uint64_t seed,
                                                                     datamunge_algorithms_DiscreteLogResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_INDEX_CALCULUS_H */
