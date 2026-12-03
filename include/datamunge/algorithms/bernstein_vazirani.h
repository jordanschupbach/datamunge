/** @file bernstein_vazirani.h
 *  @brief Bernstein-Vazirani: recover a parity secret with one phase-oracle query on a simulated
 *         state vector.
 *
 *  C++: datamunge/algorithms/bernstein_vazirani.hpp wraps this API (bernstein_vazirani).
 *
 *  Reference: E. Bernstein and U. Vazirani (1997), Quantum complexity theory, SIAM J. Comput. 26(5).
 */
#ifndef DATAMUNGE_ALGORITHMS_BERNSTEIN_VAZIRANI_H
#define DATAMUNGE_ALGORITHMS_BERNSTEIN_VAZIRANI_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Runs H^n, the phase oracle (-1)^(x.secret), H^n and returns the most probable index.
 *  @param n Qubits (state of 2^n amplitudes).  @param secret Secret bit string.
 *  @param out Receives the recovered secret (secret masked to n bits).
 *  @return DATAMUNGE_LENGTH_ERROR when 2^n amplitudes are not representable (n outside [0, 58]);
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bernstein_vazirani(int n, size_t secret, size_t* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_BERNSTEIN_VAZIRANI_H */
