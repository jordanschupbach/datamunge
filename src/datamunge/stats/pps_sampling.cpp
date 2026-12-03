/// @file pps_sampling.cpp
/// @brief PPS sampling designs (wrappers over the C API in pps_sampling.h).

#include <datamunge/stats/pps_sampling.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/pps_sampling.h>

namespace datamunge::stats {

std::vector<double> inclusion_probabilities(const std::vector<double>& sizes, std::size_t n) {
    std::vector<double> pi(sizes.size());
    base::check(datamunge_stats_inclusion_probabilities(sizes.data(), sizes.size(), n, pi.data()));
    return pi;
}

std::vector<std::size_t> pps_sample(const std::vector<double>& inclusion, PpsMethod method, random::RandomGenerator& rng) {
    std::vector<std::size_t> s(inclusion.size());
    std::size_t count = 0;
    {
        random::RandomSource source(rng);
        base::check(datamunge_stats_pps_sample(inclusion.data(), inclusion.size(),
                                               static_cast<datamunge_stats_PpsMethod>(method), source.get(), s.data(),
                                               &count));
    }
    s.resize(count);
    return s;
}

linalg::DenseMatrix<double> systematic_joint_inclusion(const std::vector<double>& inclusion) {
    const std::size_t n = inclusion.size();
    std::vector<double> joint(n * n);
    base::check(datamunge_stats_systematic_joint_inclusion(inclusion.data(), n, joint.data()));
    return linalg::DenseMatrix<double>(n, n, std::move(joint));
}

linalg::DenseMatrix<double> sampford_joint_inclusion(const std::vector<double>& inclusion) {
    const std::size_t n = inclusion.size();
    std::vector<double> joint(n * n);
    base::check(datamunge_stats_sampford_joint_inclusion(inclusion.data(), n, joint.data()));
    return linalg::DenseMatrix<double>(n, n, std::move(joint));
}

} // namespace datamunge::stats
