#pragma once
/// @file copula_plots.hpp
/// @brief Figures for fitted copulas: pseudo-observations with fitted density contours, and
/// tail-dependence (chi) plots comparing the data with fitted copulas.

#include <datamunge/linalg/dense_matrix.hpp>
#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/copula.hpp>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Draws one pair of pseudo-observations, on the copula scale and on the normal-score
/// scale with the fitted copula's density contours.
///
/// The left panel shows \f$(u_{ii},u_{ij})\f$ in the unit square. The right panel shows the normal
/// scores \f$(\Phi^{-1}(u_{ii}),\Phi^{-1}(u_{ij}))\f$, where a Gaussian copula with standard normal
/// margins is a bivariate normal distribution. Its contours are the joint density
/// \f$c(\Phi(z_1),\Phi(z_2))\,\varphi(z_1)\varphi(z_2)\f$ of the fitted pair copula (the fit's 2 × 2
/// correlation block and degrees of freedom): ellipses for a Gaussian copula, and contours
/// stretched along the diagonals for a t copula, whose joint extremes are more frequent.
/// @param u Pseudo-observations (n × d), entries in (0, 1).
/// @param fit Fitted copula for all d columns.
/// @param first First column i.
/// @param second Second column j.
/// @param names Names of the two variables.
/// @return A 1 × 2 layout.
/// @throws std::invalid_argument If a column is out of range, i = j, an entry of u is not in
///         (0, 1), or the fit's dimension differs from d.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> r(2, 2, {1, 0.5, 0.5, 1});
/// const auto u = dm::stats::simulate_copula(r, dm::stats::CopulaFamily::gaussian, 0, 200, 1);
/// const auto fit = dm::stats::fit_copula(u);
/// std::println("{}", dm::stats::plot_copula_fit(u, fit).panel_count()); // 2
/// @endcode
/// @par References
/// - C. Genest and A.-C. Favre (2007). "Everything you always wanted to know about copula
///   modeling but were afraid to ask". *Journal of Hydrologic Engineering* 12(4), 347-368.
///   doi:10.1061/(ASCE)1084-0699(2007)12:4(347)
/// @see pseudo_observations(), fit_copula(), copula_log_density()
[[nodiscard]] graphics::RLayout plot_copula_fit(const linalg::DenseMatrix<double>& u, const CopulaFit& fit,
                                                std::size_t first = 0, std::size_t second = 1,
                                                const std::array<std::string, 2>& names = {"U1", "U2"});

/// @brief Draws the lower- and upper-tail dependence functions chi of one pair, empirical and
/// for each fitted copula.
///
/// For the upper tail, \f$\chi(v)=2-\log C(v,v)/\log v\f$, which tends to the upper
/// tail-dependence coefficient as \f$v\to1\f$; it is plotted against the tail probability
/// \f$q=1-v\f$. For the lower tail the same function of the survival copula,
/// \f$\chi_L(q)=2-\log(1-2q+C(q,q))/\log(1-q)\f$, tends to the lower coefficient as \f$q\to0\f$.
/// The empirical version uses the empirical copula of the pair, with a pointwise 95% band from
/// the delta method. Because pseudo-observations have fixed uniform margins, the only random
/// part of \f$\hat C\f$ is the proportion of rows in the joint tail, so its binomial standard
/// error is used. Gaussian and t copulas are
/// radially symmetric, so a fitted copula has the same curve in both tails, through
/// \f$C(1-q,1-q)=1-2q+C(q,q)\f$. For a Gaussian fit \f$C(q,q)\f$ is a bivariate normal
/// probability; for a t fit it is estimated from both tails of a large simulation of its pair
/// copula (fixed seed). A
/// horizontal line marks each t fit's tail-dependence coefficient, the common limit of both tails.
/// @param u Pseudo-observations (n × d), entries in (0, 1).
/// @param fits Fitted copulas to compare (one curve each), all of dimension d.
/// @param first First column.
/// @param second Second column.
/// @param simulations Draws used for each fitted t curve.
/// @param seed Simulation seed.
/// @return A 1 × 2 layout: lower tail, upper tail.
/// @throws std::invalid_argument If a column is out of range, i = j, an entry of u is not in
///         (0, 1), fits is empty, a fit's dimension differs from d, or n < 20.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> r(2, 2, {1, 0.5, 0.5, 1});
/// const auto u = dm::stats::simulate_copula(r, dm::stats::CopulaFamily::gaussian, 0, 200, 1);
/// const auto fit = dm::stats::fit_copula(u);
/// std::println("{}", dm::stats::plot_tail_dependence(u, {fit}, 0, 1, 20000).panel_count()); // 2
/// @endcode
/// @par References
/// - S. Coles, J. Heffernan and J. Tawn (1999). "Dependence measures for extreme value
///   analyses". *Extremes* 2(4), 339-365. doi:10.1023/A:1009963131610
/// @see t_copula_tail_dependence(), simulate_copula()
[[nodiscard]] graphics::RLayout plot_tail_dependence(const linalg::DenseMatrix<double>& u,
                                                     const std::vector<CopulaFit>& fits, std::size_t first = 0,
                                                     std::size_t second = 1, std::size_t simulations = 200000,
                                                     std::uint64_t seed = 1);

} // namespace datamunge::stats
