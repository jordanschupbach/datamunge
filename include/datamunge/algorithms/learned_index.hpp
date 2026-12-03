#pragma once

/// @file learned_index.hpp
/// @brief Piecewise linear rank prediction with certified integer search bounds.

#include <cstdint>
#include <datamunge/algorithms/learned_index.h>
#include <datamunge/base/bridge.hpp>
#include <stdexcept>
#include <utility>
#include <vector>

namespace datamunge::algorithms {

/// @brief An owning lower-bound index for sorted signed 32-bit integer keys.
/// @par Example
/// @code
/// const dm::algorithms::LearnedIndex index({1, 1, 4, 8}, 4);
/// std::print("{}\n", index.lower_bound(4)); // 2
/// @endcode
class LearnedIndex {
public:
    /// @brief Fits one least-squares rank predictor per fixed-width integer interval.
    /// @param keys Nonempty sorted keys, including any duplicates.
    /// @param width Positive interval size in key units. Intervals start at the first key.
    /// @throws std::invalid_argument Invalid keys or width.
    /// @throws std::length_error The key count exceeds the signed 32-bit rank range
    /// or more than one million intervals would be needed.
    /// @par Example
    /// See the class example.
    LearnedIndex(std::vector<std::int32_t> keys, std::int64_t width)
        : keys_(std::move(keys)), width_(width) {
        Segment* segments = nullptr;
        std::size_t count = 0;
        base::check(datamunge_algorithms_learned_index_fit(keys_.data(), keys_.size(), width_, &segments, &count));
        base::CBuffer<Segment> owned(segments);
        segments_.assign(segments, segments + count);
    }

    /// @brief Returns the inclusive interval that contains the exact insertion rank.
    /// @param key Query key.
    /// @return Two bounds in [0, size]. The upper bound can be returned by a half-open search.
    /// @par Example
    /// @code
    /// const auto bounds = dm::algorithms::LearnedIndex({1, 3}, 4).rank_bounds(2);
    /// @endcode
    /// @see lower_bound()
    [[nodiscard]] std::pair<std::size_t, std::size_t> rank_bounds(std::int32_t key) const {
        const auto index = view();
        std::size_t lo = 0, hi = 0;
        datamunge_algorithms_learned_index_rank_bounds(&index, key, &lo, &hi);
        return {lo, hi};
    }

    /// @brief Finds the first key greater than or equal to the query by bounded binary search.
    /// @param key Query key.
    /// @return Zero-based insertion rank, or key count if all keys are smaller.
    /// @par Example
    /// See the class example.
    /// @see rank_bounds()
    [[nodiscard]] std::size_t lower_bound(std::int32_t key) const {
        const auto index = view();
        return datamunge_algorithms_learned_index_lower_bound(&index, key);
    }

private:
    /// @brief Fitted rank coefficients and extremal signed residuals.
    /// The C model (intercept, slope, min_error, max_error), shared without conversion.
    using Segment = datamunge_algorithms_LearnedIndexSegment;
    /// @brief Evaluates the integer rank predictor at a nonnegative interval offset.
    [[nodiscard]] std::int64_t estimate(const Segment& model, std::int64_t offset) const {
        const auto index = view();
        return datamunge_algorithms_learned_index_estimate(&index, &model, offset);
    }
    /// @brief Borrowed C view of this index.
    [[nodiscard]] datamunge_algorithms_LearnedIndex view() const noexcept {
        return {keys_.data(), keys_.size(), width_, segments_.data(), segments_.size()};
    }

    std::vector<std::int32_t> keys_; ///< Sorted owned keys.
    std::int64_t width_; ///< Interval width.
    std::vector<Segment> segments_; ///< Interval models in ascending key order.
};

} // namespace datamunge::algorithms
