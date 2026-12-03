/// @file normal_models.cpp
/// @brief Exact posteriors of Normal mean and hierarchical Normal models
///        (wrappers over datamunge/bayes/normal_models.h).

#include <datamunge/bayes/normal_models.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/bayes/normal_models.h>

namespace datamunge::bayes {

NormalPosterior normal_mean_posterior(const std::vector<double>& y, const std::vector<double>& sigma,
                                      const double mu0, const double tau0) {
    datamunge_bayes_NormalPosterior out{};
    base::check(datamunge_bayes_normal_mean_posterior(y.data(), y.size(), sigma.data(), sigma.size(), mu0, tau0, &out));
    return {out.mean, out.sd};
}

double hierarchical_normal_log_marginal(const std::vector<double>& y, const std::vector<double>& sigma,
                                        const double mu0, const double mu_sd, const double tau) {
    double out = 0.0;
    base::check(datamunge_bayes_hierarchical_normal_log_marginal(y.data(), y.size(), sigma.data(), sigma.size(), mu0,
                                                                 mu_sd, tau, &out));
    return out;
}

HierarchicalNormalPosterior hierarchical_normal_posterior(const std::vector<double>& y,
                                                          const std::vector<double>& sigma, const double mu0,
                                                          const double mu_sd, const double tau_scale,
                                                          const std::size_t grid_points) {
    datamunge_bayes_HierarchicalNormalPosterior c{};
    base::check(datamunge_bayes_hierarchical_normal_posterior(y.data(), y.size(), sigma.data(), sigma.size(), mu0,
                                                              mu_sd, tau_scale, grid_points, &c));
    const struct Release {
        datamunge_bayes_HierarchicalNormalPosterior* p; ///< Result to release.
        ~Release() { datamunge_bayes_HierarchicalNormalPosterior_free(p); }
    } release{&c};
    HierarchicalNormalPosterior out;
    out.tau.assign(c.tau, c.tau + c.grid_points);
    out.tau_density.assign(c.tau_density, c.tau_density + c.grid_points);
    out.mu_mean = c.mu_mean;
    out.mu_sd = c.mu_sd;
    out.tau_mean = c.tau_mean;
    out.tau_sd = c.tau_sd;
    out.tau_q05 = c.tau_q05;
    out.tau_q50 = c.tau_q50;
    out.tau_q95 = c.tau_q95;
    out.theta_mean.assign(c.theta_mean, c.theta_mean + c.groups);
    out.theta_sd.assign(c.theta_sd, c.theta_sd + c.groups);
    out.shrinkage.assign(c.shrinkage, c.shrinkage + c.groups);
    out.log_evidence = c.log_evidence;
    return out;
}

} // namespace datamunge::bayes
