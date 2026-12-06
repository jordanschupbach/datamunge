/** @file attention_variants_impl.h
 *  @brief Private validation shared by the mask kernel and its Tensor adapter. */
#ifndef DATAMUNGE_NN_ATTENTION_VARIANTS_IMPL_H
#define DATAMUNGE_NN_ATTENTION_VARIANTS_IMPL_H

#include <datamunge/nn/attention_variants.h>

DATAMUNGE_C_BEGIN
/** @brief Validate mask dimensions and convert the window to its Tensor scalar representation. */
datamunge_status
datamunge_nn_local_mask_parameters(int64_t queries, int64_t keys, int64_t window, int64_t* width);
DATAMUNGE_C_END

#endif
