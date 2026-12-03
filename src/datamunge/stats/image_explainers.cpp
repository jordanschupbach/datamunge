/// @file image_explainers.cpp
/// @brief C++ wrappers over the C superpixel LIME and SHAP explainers (datamunge/stats/image_explainers.h).
#include <datamunge/stats/image_explainers.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/image_explainers.h>

#include <algorithm>

namespace datamunge::stats {

namespace {

/// @brief Trampoline state: the borrowed predictor and a reused image buffer.
struct PredictContext {
    const ImagePredict*         predict; ///< The C++ predictor.
    linalg::DenseMatrix<double> image;   ///< Masked image handed to it.
};

/// @brief C callback running the C++ predictor under base::guard.
datamunge_status predict_trampoline(void* ctx, datamunge_cmat_f64 image, double* out) {
    return base::guard([&] {
        auto& c = *static_cast<PredictContext*>(ctx);
        c.image = linalg::DenseMatrix<double>(image.rows, image.cols, 0.0);
        std::copy(image.data, image.data + image.rows * image.cols, c.image.data().begin());
        *out = (*c.predict)(c.image);
    });
}

/// @brief C view of the explanation options.
datamunge_stats_ImageExplanationOptions c_options(const ImageExplanationOptions& o) {
    return {o.patch_rows, o.patch_cols, o.baseline, o.n_samples, o.lime_kernel_width, o.lime_l2, o.seed};
}

/// @brief C view of a row-major image.
datamunge_cmat_f64 c_image(const linalg::DenseMatrix<double>& image) {
    return {image.data().data(), image.rows(), image.cols(), static_cast<std::ptrdiff_t>(image.cols()), 1};
}

/// @brief Pixel map of patch values.
linalg::DenseMatrix<double> expand_to_pixels(const linalg::DenseMatrix<double>& patch, std::size_t H, std::size_t W) {
    linalg::DenseMatrix<double> out(H, W, 0.0);
    datamunge_stats_image_expand_to_pixels(patch.data().data(), patch.rows(), patch.cols(), H, W, out.data().data());
    return out;
}

} // namespace

LimeImageExplainer::LimeImageExplainer(const linalg::DenseMatrix<double>& image, const ImagePredict& predict,
                                       ImageExplanationOptions options)
    : options_(options), height_(image.rows()), width_(image.cols()) {
    const auto o = c_options(options_);
    const std::size_t P = options_.patch_rows * options_.patch_cols;
    PredictContext ctx{&predict, {}};
    std::vector<double> weights(P == 0 ? 0 : P);
    double intercept = 0.0, r2 = 0.0;
    base::check(datamunge_stats_lime_image_explain(c_image(image), &predict_trampoline, &ctx, &o, weights.data(),
                                                   &intercept, &r2));
    intercept_ = intercept;
    patch_weights_ = linalg::DenseMatrix<double>(options_.patch_rows, options_.patch_cols, 0.0);
    std::copy(weights.begin(), weights.end(), patch_weights_.data().begin());
    local_r2_ = r2;
}

linalg::DenseMatrix<double> LimeImageExplainer::pixel_relevance() const {
    return expand_to_pixels(patch_weights_, height_, width_);
}

ShapImageExplainer::ShapImageExplainer(const linalg::DenseMatrix<double>& image, const ImagePredict& predict,
                                       ImageExplanationOptions options)
    : options_(options), height_(image.rows()), width_(image.cols()) {
    const auto o = c_options(options_);
    const std::size_t P = options_.patch_rows * options_.patch_cols;
    PredictContext ctx{&predict, {}};
    std::vector<double> phi(P <= 20 ? P : 0);
    double base = 0.0, full = 0.0;
    base::check(
        datamunge_stats_shap_image_explain(c_image(image), &predict_trampoline, &ctx, &o, phi.data(), &base, &full));
    base_value_ = base;
    full_value_ = full;
    patch_shapley_ = linalg::DenseMatrix<double>(options_.patch_rows, options_.patch_cols, 0.0);
    std::copy(phi.begin(), phi.end(), patch_shapley_.data().begin());
}

linalg::DenseMatrix<double> ShapImageExplainer::pixel_relevance() const {
    return expand_to_pixels(patch_shapley_, height_, width_);
}

} // namespace datamunge::stats
