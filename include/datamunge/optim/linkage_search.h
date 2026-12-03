/** @file linkage_search.h
 *  @brief Binary linkage-tree mixing (LTGA / gene-pool optimal mixing) over a C objective.
 *
 *  C++: datamunge/optim/linkage_search.hpp (linkage_search()) wraps this API. The objective
 *  callback and result types are those of datamunge/optim/discrete_distribution_search.h.
 */
#ifndef DATAMUNGE_OPTIM_LINKAGE_SEARCH_H
#define DATAMUNGE_OPTIM_LINKAGE_SEARCH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/discrete_distribution_search.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Linkage-model donor selection (the C++ LinkageMixingMethod). */
typedef enum datamunge_optim_LinkageMixingMethod {
  DATAMUNGE_OPTIM_LINKAGE_PARENT_PAIR = 0, /**< One paired donor across all linkage subsets. */
  DATAMUNGE_OPTIM_LINKAGE_GENE_POOL = 1    /**< A fresh donor per subset, forced elite mixing on stagnation. */
} datamunge_optim_LinkageMixingMethod;

/** @brief Budget, seed, population and mixing mode (the C++ LinkageSearchOptions). */
typedef struct datamunge_optim_LinkageSearchOptions {
  size_t evaluations; /**< Positive objective-call budget (C++ default 1000). */
  uint64_t seed;      /**< MT19937-64 seed (default 42). */
  size_t population;  /**< Population size, at least two (default 24). */
  int method;         /**< A datamunge_optim_LinkageMixingMethod (default gene pool). */
} datamunge_optim_LinkageSearchOptions;

/** @brief The C++ default controls. */
DATAMUNGE_C_API datamunge_optim_LinkageSearchOptions datamunge_optim_LinkageSearchOptions_default(void);

/** @brief Optimizes bit vectors (labels 0/1) with a linkage tree learned each generation.
 *
 *  Subsets come from average-linkage clustering on empirical mutual information. Each
 *  receiver tries donor bits subset by subset (in a reshuffled tree order) and keeps
 *  non-worsening changes; identical transfers are not scored. If a generation scores
 *  nothing, the worst member is replaced by a fresh uniform point. Fair bits come from
 *  datamunge_random_bernoulli, donors from datamunge_random_uniform_u64 and the tree shuffle
 *  is Fisher-Yates over the same MT19937-64 stream (the C++ <random> draws differ).
 *  @param objective Loss callback (NULL is invalid).  @param user Passed to @p objective.
 *  @param dimension Positive number of bits.  @param options Controls.
 *  @param out Receives the earliest best point and the exact evaluation count; release with
 *         datamunge_optim_DiscreteDistributionResult_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Invalid linkage search objective or
 *          controls"); DATAMUNGE_LENGTH_ERROR ("Linkage matrix exceeds size limits");
 *          DATAMUNGE_DOMAIN_ERROR ("Linkage search objective must be finite");
 *          DATAMUNGE_NO_MEMORY; or the objective's failure. */
DATAMUNGE_C_API datamunge_status datamunge_optim_linkage_search(datamunge_optim_CategoricalObjective objective,
                                                                void* user, size_t dimension,
                                                                const datamunge_optim_LinkageSearchOptions* options,
                                                                datamunge_optim_DiscreteDistributionResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_LINKAGE_SEARCH_H */
