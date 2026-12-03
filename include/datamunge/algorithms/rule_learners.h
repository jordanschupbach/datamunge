/** @file rule_learners.h
 *  @brief ZeroR, the majority-class baseline classifier on integer-coded labels.
 *
 *  C++: datamunge/algorithms/rule_learners.hpp wraps this API (OneR lives in one_r.hpp).
 *
 *  Reference: Weka ZeroR (nominal-class variant),
 *  https://weka.sourceforge.io/doc.stable/weka/classifiers/rules/ZeroR.html
 */
#ifndef DATAMUNGE_ALGORITHMS_RULE_LEARNERS_H
#define DATAMUNGE_ALGORITHMS_RULE_LEARNERS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Constant majority-class model (C++ ZeroRModel). */
typedef struct datamunge_algorithms_ZeroRModel {
  int prediction;        /**< The majority class (0 for an empty model). */
  size_t majority_count; /**< Training rows with that class. */
  size_t total;          /**< Training rows. */
} datamunge_algorithms_ZeroRModel;

/** @brief majority_count / total, or 0 for an empty model (training accuracy). */
DATAMUNGE_C_API double datamunge_algorithms_ZeroRModel_accuracy(const datamunge_algorithms_ZeroRModel* model);

/** @brief Trains ZeroR on @p labels (@p n values); the smallest label wins a count tie and empty
 *         input gives the empty model.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_zero_r_train(const int* labels, size_t n,
                                                                   datamunge_algorithms_ZeroRModel* out);

/** @brief The constant prediction of @p model. */
DATAMUNGE_C_API int datamunge_algorithms_zero_r_predict(const datamunge_algorithms_ZeroRModel* model);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_RULE_LEARNERS_H */
