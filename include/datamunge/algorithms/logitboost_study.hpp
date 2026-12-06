#pragma once
/// @file logitboost_study.hpp
/// @brief Reproducible original LogitBoost fixture and a separate held-out Iris study.
#include <datamunge/algorithms/logitboost.hpp>
#include <datamunge/datasets/datasets.hpp>
#include <random>
namespace datamunge::algorithms {
/// @brief Owned binary classification observations.
struct LogitBoostData {
 std::vector<std::vector<double>> features; ///< Ordered two-dimensional feature rows.
 std::vector<int> labels; ///< Binary labels in the same order.
};
/// @brief Generate the original300 candidate diagonal problem, discarding abs(x+y)<0.3.
/// @param seed Seed for mt19937_64; default3 retains the original fixture.
/// @return Owned retained observations, in generator order.
/// @note Uniform-real distribution bit patterns depend on the standard library implementation.
/// @code
/// auto data=dm::algorithms::logitboost_diagonal_data();
/// std::print("{}\n",data.labels.size()); // 271
/// @endcode
LogitBoostData logitboost_diagonal_data(std::uint64_t seed=3);
/// @brief Owned deterministic binary Iris train/test partition and fitted test predictions.
struct LogitBoostIrisStudy {
 LogitBoostData training; ///< Versicolor/virginica petal rows except every fifth row per species.
 LogitBoostData testing; ///< Every fifth row per species, unseen during fitting.
 LogitBoostModel model; ///< Ensemble fitted only on training rows, with fixed settings.
 std::vector<int> predictions; ///< Actual held-out predicted labels.
 std::vector<double> probabilities; ///< Actual held-out model probabilities, without calibration claims.
};
/// @brief Fit a fixed40-round two-petal binary Iris model and predict a separate deterministic holdout.
/// @return Owned80 training and20 test rows, fitted ensemble and actual test predictions.
/// @note Labels0/1 mean versicolor/virginica. Every fifth original row within each species is held out.
/// This fixed illustrative split is not cross-validation; no hyperparameters are tuned on its test set.
/// @code
/// auto study=dm::algorithms::logitboost_iris_study();
/// std::print("{} {}\n",study.training.labels.size(),study.testing.labels.size()); // 80 20
/// @endcode
LogitBoostIrisStudy logitboost_iris_study();
}
