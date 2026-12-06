/** @file farmhash_fingerprint.h
 *  @brief Stable 64-bit fingerprint for categorical feature preprocessing. */
#ifndef DATAMUNGE_NN_DETAIL_FARMHASH_FINGERPRINT_H
#define DATAMUNGE_NN_DETAIL_FARMHASH_FINGERPRINT_H

#include <datamunge/base/export.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Compute the portable Google FarmHash Fingerprint64.
 *  @param bytes Pointer to the exact byte sequence, including embedded zeros.
 *               May be NULL when length is zero.
 *  @param length Number of bytes in the sequence.
 *  @return The stable fingerprint, independent of machine byte order. */
DATAMUNGE_C_API uint64_t datamunge_nn_farmhash_fingerprint64(const char* bytes, size_t length);

DATAMUNGE_C_END
#endif
