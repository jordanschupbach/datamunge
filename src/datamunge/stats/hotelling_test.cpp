/// @file hotelling_test.cpp
/// @brief Hotelling T-squared tests (wrapper over the C API in hotelling_test.h).

#include <datamunge/stats/hotelling_test.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/hotelling_test.h>

namespace datamunge::stats {
namespace {

/// @brief Read-only C view of a dense matrix.
datamunge_cmat_f64 cview(const linalg::DenseMatrix<double>& m) {
    return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}

/// @brief Runs one C test and converts its result.
template <class Call>
HotellingTestResult run(std::size_t cols, const Call& call) {
    HotellingTestResult result{0, 0, 0, 0, 0, std::vector<double>(cols)};
    datamunge_stats_HotellingTestResult c{};
    base::check(call(&c, result.mean_difference.data()));
    result.t_squared = c.t_squared;
    result.f_statistic = c.f_statistic;
    result.df_numerator = c.df_numerator;
    result.df_denominator = c.df_denominator;
    result.p_value = c.p_value;
    return result;
}

} // namespace

HotellingTestResult hotelling_t2_one_sample(const linalg::DenseMatrix<double>& observations,
    const std::vector<double>& null_mean) {
    return run(observations.cols(), [&](datamunge_stats_HotellingTestResult* c, double* mean) {
        return datamunge_stats_hotelling_t2_one_sample(cview(observations), null_mean.data(), null_mean.size(), c, mean);
    });
}

HotellingTestResult hotelling_t2_paired(const linalg::DenseMatrix<double>& first,
    const linalg::DenseMatrix<double>& second, const std::vector<double>& null_difference) {
    return run(first.cols(), [&](datamunge_stats_HotellingTestResult* c, double* mean) {
        return datamunge_stats_hotelling_t2_paired(cview(first), cview(second), null_difference.data(),
                                                  null_difference.size(), c, mean);
    });
}

HotellingTestResult hotelling_t2_two_sample(const linalg::DenseMatrix<double>& first,
    const linalg::DenseMatrix<double>& second, const std::vector<double>& null_difference) {
    return run(first.cols(), [&](datamunge_stats_HotellingTestResult* c, double* mean) {
        return datamunge_stats_hotelling_t2_two_sample(cview(first), cview(second), null_difference.data(),
                                                      null_difference.size(), c, mean);
    });
}

} // namespace datamunge::stats
