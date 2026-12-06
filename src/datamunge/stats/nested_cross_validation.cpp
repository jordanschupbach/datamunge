/// @file nested_cross_validation.cpp
/// @brief C++ values and callbacks for native nested cross-validation.
#include <datamunge/stats/nested_cross_validation.hpp>
#include <datamunge/stats/nested_cross_validation.h>

#include <datamunge/base/bridge.hpp>

#include <algorithm>
#include <random>
#include <utility>

namespace datamunge::stats {
/// @brief Conversions for the existing C++ candidates and fold results.
namespace {

/// @brief Owns a native result until the C++ vectors have been constructed.
struct NativeResult {
    datamunge_stats_NestedCVResult value{}; ///< Native predictions and folds.

    /// @brief Releases the native result.
    ~NativeResult() { datamunge_stats_NestedCVResult_clear(&value); }
};

/// @brief C++ callback arguments shared by candidates in a partition.
struct FitInput {
    linalg::DenseMatrix<double> training; ///< Packed training design.
    std::vector<double> response;         ///< Aligned training outcomes.
    linalg::DenseMatrix<double> query;    ///< Packed query design.
};

/// @brief Supplies the original predictor with shared per-partition inputs.
struct CandidateBridge {
    const NestedCandidate* candidate; ///< Borrowed original candidate and label.
    FitInput* input;                   ///< Reused callback inputs for the current partition.
};

/// @brief Copies a packed native design into a C++ matrix.
/// @param matrix Borrowed row-major design.
/// @return Owned matrix with the same shape and row order.
linalg::DenseMatrix<double> copy_matrix(datamunge_cmat_f64 matrix) {
    return {matrix.rows, matrix.cols, {matrix.data, matrix.data + matrix.rows * matrix.cols}};
}

/// @brief Calls the original predictor, converting the input views once per partition.
/// @param training Borrowed packed fitting predictors.
/// @param response Borrowed packed fitting outcomes.
/// @param query Borrowed packed design to score.
/// @param first Nonzero for the first invocation on this partition.
/// @param out Writable predictions, one per query row.
/// @param userdata Borrowed CandidateBridge.
/// @return DATAMUNGE_OK, an invalid result-size status, or the status of a captured exception.
datamunge_status predict(datamunge_cmat_f64 training, datamunge_cvec_f64 response, datamunge_cmat_f64 query,
                        int first, datamunge_vec_f64 out, void* userdata) noexcept {
    return base::guard([&] {
        const auto& bridge = *static_cast<const CandidateBridge*>(userdata);
        auto& input = *bridge.input;
        if (first) {
            input.training = copy_matrix(training);
            input.response.assign(response.data, response.data + response.size);
            input.query = copy_matrix(query);
        }
        const auto result = bridge.candidate->predict(input.training, input.response, input.query);
        if (result.size() != out.size)
            return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                                   "nested cross-validation: prediction count must match the queried rows");
        std::copy(result.begin(), result.end(), out.data);
        return DATAMUNGE_OK;
    });
}

/// @brief Borrows the original candidate name at the end of a fold.
/// @param userdata Borrowed CandidateBridge.
/// @return Current name of the selected candidate.
datamunge_text selected_label(void* userdata) noexcept {
    return base::text(static_cast<const CandidateBridge*>(userdata)->candidate->name);
}

/// @brief Calls a borrowed C++ loss function and captures any exception.
/// @param observed,prediction Row outcome and held-out prediction.
/// @param out Receives the evaluated loss.
/// @param context Borrowed NestedLoss.
/// @return DATAMUNGE_OK or the status of a captured exception.
datamunge_status evaluate_loss(double observed, double prediction, double* out, void* context) noexcept {
    return base::guard([&] { *out = (*static_cast<const NestedLoss*>(context))(observed, prediction); });
}

/// @brief Recreates the C++ standard library's seeded shuffle for a partition.
/// @param rows,size Contiguous mutable indices and length.
/// @param seed Partition seed.
/// @param context Unused callback state.
/// @return DATAMUNGE_OK or the status of a captured exception.
datamunge_status permute(size_t* rows, size_t size, uint64_t seed, void* context) noexcept {
    (void)context;
    return base::guard([&] {
        std::mt19937_64 engine(seed);
        std::shuffle(rows, rows + size, engine);
    });
}

} // namespace

NestedCVResult nested_cross_validate(const linalg::DenseMatrix<double>& predictors,
    const std::vector<double>& response, const std::vector<NestedCandidate>& candidates,
    const NestedCVOptions& options, const NestedLoss& loss) {
    FitInput input;
    std::vector<CandidateBridge> bridges;
    std::vector<datamunge_stats_NestedCandidate> native_candidates;
    bridges.reserve(candidates.size());
    native_candidates.reserve(candidates.size());
    for (const auto& candidate : candidates) {
        bridges.push_back({&candidate, &input});
        native_candidates.push_back({candidate.predict ? predict : nullptr, &bridges.back(), selected_label});
    }
    const datamunge_stats_NestedCVOptions controls{
        options.outer_folds, options.inner_folds, options.seed, options.shuffle, permute, nullptr};
    NativeResult native;
    base::check(datamunge_stats_nested_cross_validate(
        datamunge_cmat_f64_of(predictors.data().data(), predictors.rows(), predictors.cols()),
        datamunge_cvec_f64_of(response.data(), response.size()), native_candidates.data(), native_candidates.size(),
        &controls, loss ? evaluate_loss : nullptr, const_cast<NestedLoss*>(&loss), &native.value));

    const auto& fit = native.value;
    NestedCVResult result;
    result.predictions.assign(fit.predictions, fit.predictions + fit.size);
    result.folds.reserve(fit.fold_count);
    for (std::size_t i = 0; i < fit.fold_count; ++i) {
        const auto& fold = fit.folds[i];
        result.folds.push_back({{fold.test_rows, fold.test_rows + fold.size},
            {fold.inner_loss, fold.inner_loss + candidates.size()}, fold.selected_index,
            {fold.selected_name ? fold.selected_name : "", fold.name_size}, fold.test_loss});
    }
    result.mean_loss = fit.mean_loss;
    return result;
}

} // namespace datamunge::stats
