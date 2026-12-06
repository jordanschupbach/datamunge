// Originally ported from tflow_examples src/common/ml/validation.h.
// Deterministic k-fold/stratified splits and sample-weighted cross-validation.
// Every row is held out exactly once. Stratification requires at least k rows
// per class and distributes each class round-robin after seeded shuffling.
// A callback receives training and validation row indices; it must fit both
// preprocessing and model exclusively on training rows, then return a mean
// validation loss. Refit the selected setting on all development rows before
// evaluating a separate test set. Cross-validation scores select a model;
// they are not an unbiased final performance estimate after that selection.
#pragma once

/// @file validation.hpp
/// @brief Balanced folds and sample-weighted cross-validation.

#include <datamunge/base/bridge.hpp>
#include <datamunge/nn/validation.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace datamunge::nn::ml {
/// @brief One complementary training/validation partition with zero-based row positions.
///
/// @par Example
/// @code
/// namespace n=dm::nn; namespace m=n::ml;
/// const auto folds=m::KFold(7,3,17,false);
/// const auto held_out=folds[0].validation; // {0,1,2}
/// @endcode
/// @see CompleteFolds()
struct Fold {
  std::vector<size_t> training;   ///< Complementary fitting rows, zero-based.
  std::vector<size_t> validation; ///< Held-out rows for this fold, zero-based.
};

/// @brief Adapters between native partition views and the C++ value types.
namespace validation_detail {
/// @brief Owns native folds until the C++ result has been constructed.
struct NativeFolds {
  datamunge_nn_Folds value{}; ///< Native partition storage.

  /// @brief Releases the native partition storage.
  ~NativeFolds() { datamunge_nn_Folds_clear(&value); }
};

/// @brief Copies each borrowed partition into its C++ result vectors.
/// @param native Native row indices.
/// @return Independent C++ partitions.
inline std::vector<Fold> copy_folds(const datamunge_nn_Folds& native) {
  std::vector<Fold> result;
  result.reserve(native.size);
  for (size_t i = 0; i < native.size; ++i) {
    const auto& [training, validation] = native.data[i];
    result.push_back({{training.data, training.data + training.size},
                      {validation.data, validation.data + validation.size}});
  }
  return result;
}

/// @brief Preserves the seeded permutation of the calling C++ standard library.
/// @param rows Contiguous mutable row indices.
/// @param count Number of indices.
/// @param context Borrowed std::mt19937_64 engine.
/// @return DATAMUNGE_OK or the status of a captured exception.
inline datamunge_status shuffle(size_t* rows, size_t count, void* context) noexcept {
  return base::guard([&] { std::shuffle(rows, rows + count, *static_cast<std::mt19937_64*>(context)); });
}
} // namespace validation_detail

/// @brief Validate exact hold-out coverage and construct training complements.
/// @param rows Number of source rows.
/// @param validation Nonempty validation lists; each source index must occur once overall.
/// @return Owned folds in supplied order, training positions sorted ascending.
/// @throws std::invalid_argument On duplicate/out-of-range positions, empty partitions or
/// incomplete coverage.
///
/// @par Example
/// @code
/// namespace n=dm::nn; namespace m=n::ml;
/// const auto folds=m::CompleteFolds(4,{{0,1},{2,3}});
/// @endcode
/// @see KFold()
inline std::vector<Fold> CompleteFolds(size_t rows, std::vector<std::vector<size_t>> validation) {
  std::vector<datamunge_cvec_sz> views;
  views.reserve(validation.size());
  for (const auto& ids : validation)
    views.push_back(datamunge_cvec_sz_of(ids.data(), ids.size()));
  validation_detail::NativeFolds native;
  base::check(datamunge_nn_complete_folds(rows, views.data(), views.size(), &native.value));
  std::vector<Fold> result;
  result.reserve(validation.size());
  for (size_t i = 0; i < validation.size(); ++i) {
    const auto training = native.value.data[i].training;
    result.push_back({{training.data, training.data + training.size}, std::move(validation[i])});
  }
  return result;
}

/// @brief Create balanced disjoint validation folds, optionally shuffled.
///
/// Reproducibility of std::shuffle is within a fixed standard-library implementation.
/// Random splitting does not account for temporal or grouped dependence.
/// @param rows Number of source rows.
/// @param k Fold count in [2,rows].
/// @param seed mt19937_64 shuffle seed.
/// @param shuffle Whether to shuffle first; true by default.
/// @return Owned folds, first rows%k having one extra validation observation.
/// @throws std::invalid_argument On invalid k.
///
/// @par Example
/// @code
/// namespace n=dm::nn; namespace m=n::ml;
/// const auto folds=m::KFold(7,3,17,false);
/// @endcode
///
/// @par References
/// - Hastie, Tibshirani and Friedman, The Elements of Statistical Learning, chapter 7,
/// https://hastie.su.domains/ElemStatLearn/
/// @see StratifiedKFold()
inline std::vector<Fold> KFold(size_t rows, int k, uint64_t seed, bool shuffle = true) {
  std::mt19937_64 engine(seed);
  validation_detail::NativeFolds native;
  base::check(datamunge_nn_kfold(rows, k, seed, shuffle, validation_detail::shuffle, &engine, &native.value));
  return validation_detail::copy_folds(native.value);
}

/// @brief Shuffle each class and distribute its rows round-robin across folds.
/// @param labels Class IDs in source order; integer values need not be contiguous.
/// @param k At least two folds, with at least k observations per class.
/// @param seed mt19937_64 seed, consumed across sorted class IDs.
/// @return Balanced folds with per-class counts differing by at most one.
/// @throws std::invalid_argument On invalid class counts or k.
///
/// @par Example
/// @code
/// namespace n=dm::nn; namespace m=n::ml;
/// const auto folds=m::StratifiedKFold({0,0,0,1,1,1},3,17);
/// @endcode
/// @see KFold()
inline std::vector<Fold> StratifiedKFold(const std::vector<int>& labels, int k, uint64_t seed) {
  std::mt19937_64 engine(seed);
  validation_detail::NativeFolds native;
  base::check(datamunge_nn_stratified_kfold(labels.data(), labels.size(), k, seed,
      validation_detail::shuffle, &engine, &native.value));
  return validation_detail::copy_folds(native.value);
}

/// @brief Sample-weighted validation mean and individual fold means.
///
/// @par Example
/// @code
/// namespace n=dm::nn; namespace m=n::ml;
/// const auto score=m::CrossValidate(m::KFold(6,3,17),[](const auto&,const auto&){return 2.;}); // mean is 2
/// @endcode
/// @see CrossValidate()
struct CrossValidationScore {
  double              mean = 0;    ///< Mean loss weighted by validation observation counts.
  std::vector<double> fold_losses; ///< Callback mean per fold, in fold order.
};
/// @brief Evaluate folds and weight each mean loss by validation sample count.
///
/// The callback must fit model and preprocessing exclusively on its training
/// indices. This aggregation helper does not validate index coverage or prevent leakage.
/// Use KFold/StratifiedKFold or CompleteFolds to establish partition invariants.
/// @tparam Evaluate Callable type returning a per-observation mean loss.
/// @param folds Nonempty folds with nonempty training and validation partitions.
/// @param evaluate Callable(training_indices,validation_indices) returning finite mean loss.
/// @return Weighted overall mean and fold means in input order.
/// @throws std::invalid_argument On empty folds/partitions; std::runtime_error on nonfinite
/// callback loss.
///
/// @par Example
/// @code
/// namespace n=dm::nn; namespace m=n::ml;
/// const auto score=m::CrossValidate(m::KFold(6,3,17),[](const auto&,const auto&){return 2.;});
/// @endcode
/// @see KFold()
template<class Evaluate>
CrossValidationScore CrossValidate(const std::vector<Fold>& folds, Evaluate evaluate) {
  struct Context {
    const std::vector<Fold>& partitions;
    Evaluate& callback;
  } context{folds, evaluate};
  const auto call = +[](size_t fold, datamunge_nn_Fold, double* loss, void* state) noexcept {
    return base::guard([&] {
      auto& callback_state = *static_cast<Context*>(state);
      const auto& [training, validation] = callback_state.partitions[fold];
      *loss = callback_state.callback(training, validation);
    });
  };
  std::vector<datamunge_nn_Fold> views;
  views.reserve(folds.size());
  for (const auto& [training, validation] : folds)
    views.push_back({datamunge_cvec_sz_of(training.data(), training.size()),
                     datamunge_cvec_sz_of(validation.data(), validation.size())});
  CrossValidationScore result{.fold_losses = std::vector<double>(folds.size())};
  base::check(datamunge_nn_cross_validate(views.data(), views.size(), call, &context,
      datamunge_vec_f64_of(result.fold_losses.data(), result.fold_losses.size()), &result.mean));
  return result;
}
} // namespace datamunge::nn::ml
