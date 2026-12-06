// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
/// @file zstd_decode.cpp
/// @brief C++ string ownership adapter for Zstandard decoding.
#include "detail/zstd_decode.hpp"

#include "detail/zstd_decode.h"
#include <datamunge/base/bridge.hpp>

namespace datamunge::cad::detail::zstd {

/// @brief Caller-owned string and the outcome of its last growth callback.
struct StringOutput {
    std::string &value; ///< Destination of decoded bytes.
    bool failed = false; ///< True when string growth raised an exception.
};

bool LooksLikeZstd(const unsigned char *data, size_t len) {
    return datamunge_cad_zstd_matches(data, len) != 0;
}

/// @brief Supplies writable string storage without letting C++ exceptions leave the callback.
/// @param context The destination string state.
/// @param capacity Requested size of the writable byte range.
/// @param data Receives the new storage pointer on success.
/// @return Success or the status carrying a C++ exception.
static datamunge_status grow_string(void *context, size_t capacity, unsigned char **data) noexcept {
    auto &output = *static_cast<StringOutput *>(context);
    const auto status = base::guard([&] {
        output.value.resize(capacity);
        *data = reinterpret_cast<unsigned char *>(output.value.data());
    });
    output.failed = status != DATAMUNGE_OK;
    return status;
}

bool Decompress(const unsigned char *data, size_t len, std::string &out, std::string *error, size_t max_output) {
    datamunge_cad_ZstdBuffer buffer{reinterpret_cast<unsigned char *>(out.data()), out.size(), out.size()};
    StringOutput output{out};
    const auto status = datamunge_cad_zstd_decompress_into(data, len, max_output, &buffer, grow_string, &output);
    out.resize(buffer.size);
    if (status == DATAMUNGE_OK) return true;
    if (status == DATAMUNGE_NO_MEMORY || output.failed) base::check(status);
    if (error) *error = datamunge_last_error();
    return false;
}

uint64_t Xxh64(const unsigned char *data, size_t len, uint64_t seed) {
    return datamunge_cad_zstd_xxh64(data, len, seed);
}

} // namespace datamunge::cad::detail::zstd
