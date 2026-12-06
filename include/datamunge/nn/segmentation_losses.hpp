#pragma once
/// @file segmentation_losses.hpp
/// @brief Tensor soft Dice/Tversky, Lovasz sorted subgradients and detached boundary distances.
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "datamunge/nn/autograd.hpp"
#include "datamunge/nn/ops.hpp"
namespace datamunge::nn::models {
namespace nn = datamunge::nn;
/// @brief Internal shape checks and column views for tensor segmentation losses.
namespace segmentation_loss_detail {
/// @brief Validate floating probabilities and aligned integer label geometry.
/// @param p Positive-size floating [...,C] probabilities.
/// @param y Integer shape equal to the leading axes of p.
/// @param classes Positive expected trailing class count.
/// @throws std::invalid_argument For incompatible shapes/dtypes or invalid probabilities.
void Validate(const nn::Tensor& p, const nn::Tensor& y, int classes);
/// @brief View one class as a flat differentiable column.
/// @param p Floating [...,classes] tensor.
/// @param classes Trailing dimension.
/// @param c In-range class index.
/// @return Flat same-dtype class view.
nn::Tensor Column(const nn::Tensor& p, int classes, int c);
} // namespace segmentation_loss_detail
/// @brief Average soft Tversky overlap loss across selected classes.
///
/// All images/pixels pool before each class overlap. Void pixels have zero
/// value/gradient. Absent classes remain in this average. Empty-valid batches
/// produce graph-connected zero. No fitting, mutation or random draws.
///
/// @param probabilities Floating [...,classes] finite probabilities in[0,1]; class sums need not equal1.
/// @param labels Aligned Int32/64 leading-shape labels; values outside[0,classes) are void.
/// @param classes At least two classes, including background0.
/// @param alpha Finite nonnegative false-positive weight, default.3.
/// @param beta Finite nonnegative false-negative weight, default.7; alpha+beta>0.
/// @param first_class First included class, default1 omits background.
/// @param epsilon Finite positive smoothing in numerator and denominator, default1e-6.
/// @return Scalar mean(1-(TP+epsilon)/(TP+alpha*FP+beta*FN+epsilon)).
/// @throws std::invalid_argument For invalid shapes/dtypes, nonfinite or out-of-range probabilities, or invalid loss settings.
/// @par Example
/// @code
/// namespace n = dm::nn;
/// const auto p = n::tensor({.2, .8, .7, .3, .6, .4, .9, .1}, {1, 1, 4, 2});
/// const auto y = n::from_vector(std::vector<std::int64_t>{1, 0, 1, 0}, {1, 1, 4});
/// const auto loss = n::models::SoftTverskyLoss(p, y, 2);
/// @endcode
/// @par References
/// - Salehi et al.(2017), Tversky loss function for image segmentation using3D fully convolutional deep networks, https://arxiv.org/abs/1706.05721; Berman et al.(2018), The Lovasz-Softmax loss, https://arxiv.org/abs/1705.08790; Kervadec et al.(2019), Boundary loss for highly unbalanced segmentation, https://arxiv.org/abs/1812.07032.
/// @see SoftDiceLoss(), LovaszSoftmaxLoss()
nn::Tensor SoftTverskyLoss(
    const nn::Tensor& probabilities,
    const nn::Tensor& labels,
    int               classes,
    double            alpha       = .3,
    double            beta        = .7,
    int               first_class = 1,
    double            epsilon     = 1e-6);
/// @brief Average soft Dice overlap loss using equal Tversky FP/FN weights.
///
/// Pools all pixels across the batch. No fitting, mutation or random draws.
///
/// @param probabilities Floating [...,classes] finite probabilities in[0,1].
/// @param labels Aligned Int32/64 labels; outside class range ignored.
/// @param classes At least two, background0.
/// @param first_class First included class, default1.
/// @param epsilon Finite positive numerator/denominator smoothing, default1e-6.
/// @return Scalar Tversky loss with alpha=beta=.5.
/// @throws std::invalid_argument For invalid shapes/dtypes, nonfinite or out-of-range probabilities, or invalid loss settings.
/// @par Example
/// @code
/// namespace n = dm::nn;
/// const auto p = n::tensor({.2, .8, .7, .3, .6, .4, .9, .1}, {1, 1, 4, 2});
/// const auto y = n::from_vector(std::vector<std::int64_t>{1, 0, 1, 0}, {1, 1, 4});
/// const auto loss = n::models::SoftDiceLoss(p, y, 2);
/// @endcode
/// @par References
/// - Salehi et al.(2017), Tversky loss function for image segmentation using3D fully convolutional deep networks, https://arxiv.org/abs/1706.05721; Berman et al.(2018), The Lovasz-Softmax loss, https://arxiv.org/abs/1705.08790; Kervadec et al.(2019), Boundary loss for highly unbalanced segmentation, https://arxiv.org/abs/1812.07032.
/// @see SoftTverskyLoss()
nn::Tensor SoftDiceLoss(
    const nn::Tensor& probabilities,
    const nn::Tensor& labels,
    int               classes,
    int               first_class = 1,
    double            epsilon     = 1e-6);
/// @brief Average Lovasz-Softmax sorted Jaccard surrogates over present selected classes.
///
/// Present-class filtering skips absent classes. Detached errors cast Float32
/// before stable descending sorting, preserving the source lower-index tie rule
/// even for Float64 inputs; values/derivatives use original dtype. Cumsums and
/// Jaccard differences use tensors. All-void/absent gives graph-connected zero.
/// No hidden fitting, model mutation or random draws.
///
/// @param probabilities Floating [...,classes] finite probabilities in[0,1].
/// @param labels Aligned Int32/64 labels; outside class range ignored.
/// @param classes At least two, background0.
/// @param first_class First included class, default0 includes background.
/// @return Scalar mean of sorted absolute class errors times detached Jaccard increments.
/// @throws std::invalid_argument For invalid shapes/dtypes, nonfinite or out-of-range probabilities, or invalid loss settings.
/// @par Example
/// @code
/// namespace n = dm::nn;
/// const auto p = n::tensor({.2, .8, .7, .3, .6, .4, .9, .1}, {1, 1, 4, 2});
/// const auto y = n::from_vector(std::vector<std::int64_t>{1, 0, 1, 0}, {1, 1, 4});
/// const auto loss = n::models::LovaszSoftmaxLoss(p, y, 2, 1);
/// @endcode
/// @par References
/// - Salehi et al.(2017), Tversky loss function for image segmentation using3D fully convolutional deep networks, https://arxiv.org/abs/1706.05721; Berman et al.(2018), The Lovasz-Softmax loss, https://arxiv.org/abs/1705.08790; Kervadec et al.(2019), Boundary loss for highly unbalanced segmentation, https://arxiv.org/abs/1812.07032.
/// @see SoftDiceLoss()
nn::Tensor LovaszSoftmaxLoss(
    const nn::Tensor& probabilities,
    const nn::Tensor& labels,
    int               classes,
    int               first_class = 0);
/// @brief Average foreground probability times a detached signed boundary distance map.
///
/// Use alongside a region loss; this term alone does not enforce region overlap.
/// Gradient with respect to probabilities is distance/numel; no distance gradient.
/// No fitting or input mutation.
///
/// @param foreground_probabilities Nonempty Float32/64 probabilities.
/// @param signed_distances Same-shape/same-dtype finite signed map; detached internally.
/// @return Scalar mean(probability*distance), which may be negative.
/// @throws std::invalid_argument For invalid shapes/dtypes, nonfinite or out-of-range probabilities, or invalid loss settings.
/// @par Example
/// @code
/// namespace n = dm::nn;
/// const auto p = n::tensor({.2, .8, .7, .3, .6, .4, .9, .1}, {1, 1, 4, 2});
/// const auto y = n::from_vector(std::vector<std::int64_t>{1, 0, 1, 0}, {1, 1, 4});
/// const auto loss = n::models::BoundaryLoss(n::slice_axis(p, 3, 1, 2), n::zeros({1, 1, 4, 1}));
/// @endcode
/// @par References
/// - Salehi et al.(2017), Tversky loss function for image segmentation using3D fully convolutional deep networks, https://arxiv.org/abs/1706.05721; Berman et al.(2018), The Lovasz-Softmax loss, https://arxiv.org/abs/1705.08790; Kervadec et al.(2019), Boundary loss for highly unbalanced segmentation, https://arxiv.org/abs/1812.07032.
/// @see SignedBoundaryDistances()
nn::Tensor BoundaryLoss(
    const nn::Tensor& foreground_probabilities,
    const nn::Tensor& signed_distances);
/// @brief Compute an exact detached one-dimensional squared-distance envelope.
///
/// The native scan keeps the original Float64 evaluation order and uses O(L²) work
/// with O(L) memory. Empty L returns an empty vector. The output is detached.
///
/// @param cost Floating[L] finite costs or positive infinity; NaN/negative infinity rejected.
/// @return Float64[L] min_j(cost[j]+(i-j)²), infinity when every site is infinite.
/// @throws std::invalid_argument For invalid shapes/dtypes, nonfinite or out-of-range probabilities, or invalid loss settings.
/// @par Example
/// @code
/// namespace n = dm::nn;
/// const auto d = n::models::SquaredDistance1D(n::tensor({0., INFINITY, INFINITY}));
/// @endcode
/// @par References
/// - Salehi et al.(2017), Tversky loss function for image segmentation using3D fully convolutional deep networks, https://arxiv.org/abs/1706.05721; Berman et al.(2018), The Lovasz-Softmax loss, https://arxiv.org/abs/1705.08790; Kervadec et al.(2019), Boundary loss for highly unbalanced segmentation, https://arxiv.org/abs/1812.07032.
/// @see SquaredDistance2D()
nn::Tensor SquaredDistance1D(const nn::Tensor& cost);
/// @brief Compute exact detached squared Euclidean nearest-seed distances on a rectangular grid.
///
/// The native separable distance transform uses O(H*W) work and temporary memory
/// for grids whose coordinates are exact in Float32.
/// No input mutation, fitting or gradients.
///
/// @param seeds Nonempty Bool[H,W] true at seed sites.
/// @return Float64[H,W] nearest squared distance, infinity if no seed exists.
/// @throws std::invalid_argument For invalid shapes/dtypes, nonfinite or out-of-range probabilities, or invalid loss settings.
/// @par Example
/// @code
/// namespace n = dm::nn;
/// const auto seeds = n::equal(n::arange(0, 12).reshape({3, 4}), 5.);
/// const auto d = n::models::SquaredDistance2D(seeds);
/// @endcode
/// @par References
/// - Salehi et al.(2017), Tversky loss function for image segmentation using3D fully convolutional deep networks, https://arxiv.org/abs/1706.05721; Berman et al.(2018), The Lovasz-Softmax loss, https://arxiv.org/abs/1705.08790; Kervadec et al.(2019), Boundary loss for highly unbalanced segmentation, https://arxiv.org/abs/1812.07032.
/// @see SignedBoundaryDistances()
nn::Tensor SquaredDistance2D(const nn::Tensor& seeds);
/// @brief Build detached signed boundary maps for each foreground class.
///
/// Outside uses distance to foreground; inside uses -(distance to background-1),
/// so boundary foreground pixels are zero. Absent/full foreground classes have
/// zero maps because no internal boundary exists. Void pixels are background
/// for distance topology but their final map entries are zero. Uses the native
/// separable distance transform.
/// No gradients, random draws, fitted state or mutation.
///
/// @param labels Nonempty Int32/64[N,H,W] masks; out-of-range labels are void.
/// @param classes At least two classes, background0.
/// @return Float32[N,H,W,classes-1] maps with zero void pixels.
/// @throws std::invalid_argument For invalid shapes/dtypes, nonfinite or out-of-range probabilities, or invalid loss settings.
/// @par Example
/// @code
/// namespace n = dm::nn;
/// const auto y = n::zeros({1, 5, 7}, n::DType::Int64);
/// const auto d = n::models::SignedBoundaryDistances(y, 2);
/// @endcode
/// @par References
/// - Salehi et al.(2017), Tversky loss function for image segmentation using3D fully convolutional deep networks, https://arxiv.org/abs/1706.05721; Berman et al.(2018), The Lovasz-Softmax loss, https://arxiv.org/abs/1705.08790; Kervadec et al.(2019), Boundary loss for highly unbalanced segmentation, https://arxiv.org/abs/1812.07032.
/// @see BoundaryLoss(), SquaredDistance2D()
nn::Tensor SignedBoundaryDistances(const nn::Tensor& labels, int classes);
} // namespace datamunge::nn::models
