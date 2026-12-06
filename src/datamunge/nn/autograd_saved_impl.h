/** @file autograd_saved_impl.h
 *  @brief Version validation shared by native and C++ saved values. */
#ifndef DATAMUNGE_NN_AUTOGRAD_SAVED_IMPL_H
#define DATAMUNGE_NN_AUTOGRAD_SAVED_IMPL_H
#include <stdbool.h>
#include <stdint.h>

/** @brief Check whether storage still has its captured version. */
static inline bool datamunge_nn_saved_version_matches(uint64_t saved, uint64_t current) {
  return saved == current;
}
#endif
