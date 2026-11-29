#pragma once

#include <datamunge/optim/function_types.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace datamunge::optim {

struct ParallelTemperingOptions {
    std::size_t num_replicas{10};
    /// @brief T_max, the hottest replica's fixed temperature.
    double initial_temperature{10.0};
    /// @brief T_min, the coldest replica's fixed temperature.
    double final_temperature{0.1};
    /// @brief Base standard deviation of each replica's Gaussian proposal; scaled per-replica by
    ///        sqrt(T_i / T_min) so hotter replicas take proportionally larger exploratory steps.
    double step_std_dev{1.0};
    /// @brief Attempt a replica-exchange swap sweep every this many single-replica update sweeps.
    std::size_t swap_interval{10};
    std::size_t max_sweeps{2000};
    std::uint64_t seed{42};
};

/// @brief One attempted exchange between adjacent ladder slots in a ParallelTempering run.
/// @par Example
/// @code
/// dm::optim::SwapAttempt s{.sweep = 9, .slot = 0, .probability = 0.5, .accepted = true};
/// std::print("{}\n", s.slot); // 0
/// @endcode
struct SwapAttempt {
    std::size_t sweep;   ///< Zero-based sweep after which the exchange was attempted.
    std::size_t slot;    ///< Lower slot of the pair (slots slot and slot + 1; slot 0 is the hottest).
    double probability;  ///< Metropolis acceptance probability of the exchange.
    bool accepted;       ///< Whether the states were exchanged.
};

/// @brief Sweep-by-sweep record of a ParallelTempering run (see the recording optimize()).
/// @par Example
/// @code
/// dm::optim::TemperingHistory h;
/// std::print("{}\n", h.swaps.size()); // 0
/// @endcode
struct TemperingHistory {
    std::vector<double> temperatures;                ///< Ladder, slot 0 hottest.
    std::vector<std::vector<char>> accepted;         ///< accepted[sweep][slot]: 1 when that slot's proposal was accepted.
    std::vector<std::vector<double>> value;          ///< value[sweep][slot]: objective of the slot's state after the sweep (and any exchange).
    std::vector<std::vector<std::size_t>> replica;   ///< replica[sweep][slot]: identity of the walker in the slot (walkers start in slot = identity).
    std::vector<SwapAttempt> swaps;                  ///< Every attempted exchange, in order.
    std::vector<double> best_value;                  ///< Best objective seen after each sweep.
};

/// @brief Parallel tempering (replica exchange Monte Carlo): the population-based generalization
///        of SimulatedAnnealing. Runs num_replicas Metropolis chains simultaneously, each held at
///        its own fixed temperature on a geometric ladder, and periodically proposes swapping
///        adjacent-temperature replicas' states so hot chains help cold chains escape local
///        minima. Derivative-free, unconstrained, suitable for non-differentiable/black-box
///        objectives -- like SimulatedAnnealing, requires nothing beyond evaluate().
class ParallelTempering {
public:
    explicit ParallelTempering(ParallelTemperingOptions options = {});

    double optimize(ArbitraryFunction& function, std::vector<double>& coordinates) const;
    /// @brief optimize() that also records every sweep and exchange. The run is identical to
    ///        optimize() with the same options.
    /// @param function Objective.
    /// @param coordinates Start for every replica; overwritten with the best visited point.
    /// @param history Cleared, then filled.
    /// @return The best objective.
    /// @throws std::invalid_argument As optimize().
    /// @par Example
    /// @code
    /// dm::optim::QuadraticObjective f({1},{0});
    /// dm::optim::ParallelTemperingOptions o; o.num_replicas = 3; o.max_sweeps = 20; o.swap_interval = 5;
    /// std::vector<double> x{1}; dm::optim::TemperingHistory h;
    /// (void)dm::optim::ParallelTempering(o).optimize(f, x, h);
    /// std::print("{} {}\n", h.accepted.size(), h.swaps.size()); // 20 8
    /// @endcode
    /// @see TemperingHistory, plot_tempering()
    double optimize(ArbitraryFunction& function, std::vector<double>& coordinates, TemperingHistory& history) const;

    /// @brief The options this ParallelTempering was configured with.
    /// @return The stored options.
    [[nodiscard]] const ParallelTemperingOptions& options() const noexcept { return options_; }

private:
    double run(ArbitraryFunction& function, std::vector<double>& coordinates, TemperingHistory* history) const;
    ParallelTemperingOptions options_;
};

} // namespace datamunge::optim
