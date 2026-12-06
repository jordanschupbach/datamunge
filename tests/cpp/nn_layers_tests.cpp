// Tests for datamunge::nn parameters, initializers, layers, losses and optimizers.

#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <datamunge/nn/nn.hpp>
#include <vector>

namespace nn = datamunge::nn;
using nn::DType;
using nn::Tensor;

namespace {

using Inputs = std::vector<Tensor>;

std::vector<double> vals(const Tensor& t) { return t.to_vector<double>(); }

double mean_of(const Tensor& t) { return nn::mean(nn::cast(t.detach(), DType::Float64)).item(); }
double std_of(const Tensor& t) { return nn::std_dev(nn::cast(t.detach(), DType::Float64)).item(); }

void expect_close(const Tensor& a, const std::vector<double>& b, double tol) {
  const auto v = vals(a);
  ASSERT_EQ(v.size(), b.size());
  for (std::size_t i = 0; i < v.size(); ++i) EXPECT_NEAR(v[i], b[i], tol) << "at " << i;
}

}  // namespace

// ---- initializers and the parameter store ---------------------------------------------

TEST(NnLayers, DropoutIsOnePassScaledMaskReproducibleAndDifferentiable) {
  nn::Generator g(7), g2(7), g3(7);
  Tensor        x = nn::normal({64, 4, 4, 128}, 0.0, 1.0, g);
  x.requires_grad_(true);
  const double keep = 0.6;
  const Tensor y    = nn::dropout(x, 1.0 - keep, true, g2);
  const auto   xv = x.to_vector<double>(), yv = y.to_vector<double>();
  std::int64_t kept = 0;
  for (std::size_t i = 0; i < xv.size(); ++i) {
    if (yv[i] == 0.0) continue;
    ++kept;
    EXPECT_NEAR(yv[i], xv[i] / keep, 1e-5);
  }
  const double frac = static_cast<double>(kept) / static_cast<double>(xv.size());
  EXPECT_NEAR(frac, keep, 0.01);
  // The same generator state gives the same mask, at any thread count.
  const int threads = nn::get_num_threads();
  nn::set_num_threads(3);
  const Tensor y2 = nn::dropout(x, 1.0 - keep, true, g3);
  nn::set_num_threads(threads);
  EXPECT_EQ(y2.to_vector<double>(), yv);
  // dy/dx is the scaled mask.
  const Tensor seed = nn::normal(y.shape(), 0.0, 1.0, g);
  const auto   gx = nn::grad({y}, {x}, {seed})[0].to_vector<double>(), sv = seed.to_vector<double>();
  for (std::size_t i = 0; i < gx.size(); ++i) EXPECT_NEAR(gx[i], yv[i] == 0.0 ? 0.0 : sv[i] / keep, 1e-5);
  EXPECT_EQ(nn::dropout(x, 0.0, true, g).to_vector<double>(), xv);
  EXPECT_EQ(nn::dropout(x, 0.5, false, g).to_vector<double>(), xv);
  EXPECT_THROW((void)nn::dropout(x, 1.0, true, g), std::invalid_argument);
}

TEST(NnParams, Fans) {
  EXPECT_EQ(nn::init::fans({3, 5}), std::make_pair(3.0, 5.0));
  EXPECT_EQ(nn::init::fans({3, 3, 4, 8}), std::make_pair(36.0, 72.0));
  EXPECT_EQ(nn::init::fans({7}), std::make_pair(7.0, 7.0));
}

TEST(NnParams, InitializerScales) {
  nn::Generator gen(3);
  const Tensor  g = nn::init::glorot_uniform()({200, 300}, DType::Float32, gen);
  const double  limit = std::sqrt(6.0 / 500);
  EXPECT_LE(nn::max(g).item(), limit);
  EXPECT_GE(nn::min(g).item(), -limit);
  EXPECT_NEAR(std_of(g), limit / std::sqrt(3.0), 0.01 * limit);
  EXPECT_NEAR(std_of(nn::init::he_normal()({400, 300}, DType::Float64, gen)), std::sqrt(2.0 / 400), 2e-3);
  EXPECT_NEAR(std_of(nn::init::glorot_normal()({400, 300}, DType::Float64, gen)), std::sqrt(2.0 / 700), 2e-3);
  EXPECT_NEAR(std_of(nn::init::lecun_normal()({400, 300}, DType::Float64, gen)), std::sqrt(1.0 / 400), 2e-3);
  const Tensor tn = nn::init::truncated_normal(0.5)({1000}, DType::Float64, gen);
  EXPECT_LE(nn::max(nn::abs(tn)).item(), 1.0);
  EXPECT_EQ(vals(nn::init::constant(0.25)({2}, DType::Float32, gen)), (std::vector<double>{0.25, 0.25}));
}

TEST(NnParams, OrthogonalInitializer) {
  nn::Generator gen(5);
  const Tensor  tall = nn::init::orthogonal()({6, 3}, DType::Float64, gen);
  expect_close(nn::matmul(tall, tall, true, false), vals(nn::eye(3, DType::Float64)), 1e-12);
  const Tensor wide = nn::init::orthogonal(2.0)({3, 6}, DType::Float64, gen);
  expect_close(nn::matmul(wide, wide, false, true), vals(nn::eye(3, DType::Float64) * 4.0), 1e-12);
  const Tensor conv = nn::init::orthogonal()({2, 2, 3, 4}, DType::Float32, gen);
  EXPECT_EQ(conv.shape(), (nn::Shape{2, 2, 3, 4}));
}

TEST(NnParams, StoreCreatesOnceAndReuses) {
  nn::ParameterStore store(7);
  Tensor             a = store.get("layer/W", {2, 3}, nn::init::glorot_uniform());
  Tensor             b = store.get("layer/W", {2, 3}, nn::init::zeros());
  EXPECT_TRUE(a.is_same(b));
  EXPECT_TRUE(a.requires_grad());
  EXPECT_TRUE(a.is_leaf());
  EXPECT_THROW(store.get("layer/W", {3, 2}, nn::init::zeros()), std::invalid_argument);
  store.get("layer/b", {3}, nn::init::constant(0.5));
  EXPECT_EQ(store.size(), 2u);
  EXPECT_EQ(store.count(), 9);
  EXPECT_EQ(store.names(), (std::vector<std::string>{"layer/W", "layer/b"}));
  EXPECT_THROW((void)store.at("missing"), std::out_of_range);
  // Same seed, same values.
  nn::ParameterStore again(7);
  EXPECT_EQ(vals(again.get("layer/W", {2, 3}, nn::init::glorot_uniform())), vals(a));
}

TEST(NnParams, ReentrantInitializerKeepsOneEntryPerName) {
  nn::ParameterStore store(7);
  const Tensor created = store.get(
      "shared", {2}, [&](const nn::Shape& shape, DType dtype, nn::Generator&) {
        store.get("nested", shape, nn::init::ones());
        store.get("shared", shape, nn::init::constant(3));
        return nn::zeros(shape, dtype);
      });
  EXPECT_EQ(store.names(), (std::vector<std::string>{"nested", "shared"}));
  EXPECT_EQ(vals(created), (std::vector<double>{3, 3}));
  EXPECT_TRUE(created.is_same(store.at("shared")));
  EXPECT_EQ(store.count(), 4);
}

TEST(NnParams, FlattenCopyCloneSet) {
  nn::ParameterStore store(1);
  store.get("a", {2, 2}, nn::init::normal(1.0));
  store.get("b", {3}, nn::init::normal(1.0));
  const auto flat = store.flatten();
  ASSERT_EQ(flat.size(), 7u);
  std::vector<double> doubled;
  for (double v : flat) doubled.push_back(2 * v);
  store.unflatten(doubled);
  for (std::size_t i = 0; i < 7; ++i) EXPECT_NEAR(store.flatten()[i], doubled[i], 1e-6);
  EXPECT_THROW(store.unflatten({1.0}), std::invalid_argument);

  nn::ParameterStore copy = store.clone();
  EXPECT_FALSE(copy.at("a").is_same(store.at("a")));
  EXPECT_EQ(copy.flatten(), store.flatten());

  nn::ParameterStore target(2);
  target.get("a", {2, 2}, nn::init::zeros());
  target.get("b", {3}, nn::init::zeros());
  target.copy_from(store, 0.25);
  for (std::size_t i = 0; i < 7; ++i) EXPECT_NEAR(target.flatten()[i], 0.25 * store.flatten()[i], 1e-6);
  target.copy_from(store);
  EXPECT_EQ(target.flatten(), store.flatten());

  store.set("b", nn::tensor({1, 2, 3}));
  EXPECT_EQ(vals(store.at("b")), (std::vector<double>{1, 2, 3}));
  store.set("c", nn::tensor({9}));
  EXPECT_TRUE(store.contains("c"));
  EXPECT_THROW(store.set("b", nn::tensor({1})), std::invalid_argument);
}

// ---- layers ---------------------------------------------------------------------------

TEST(NnLayers, DenseValuesShapesAndReuse) {
  nn::ParameterStore store(0);
  const Tensor       x = nn::tensor({{1, 2}, {3, 4}});
  store.set("fc/W", nn::tensor({{1, 0, -1}, {2, 1, 0}}));
  store.set("fc/b", nn::tensor({0.5, 0, 0}));
  const Tensor y = nn::dense(store, "fc", x, 3);
  EXPECT_EQ(vals(y), (std::vector<double>{5.5, 2, -1, 11.5, 4, -3}));
  EXPECT_EQ(vals(nn::dense(store, "fc", x, 3, nn::Activation::Relu)), (std::vector<double>{5.5, 2, 0, 11.5, 4, 0}));
  EXPECT_EQ(store.size(), 2u);  // reused, not recreated
  // Leading axes are kept.
  const Tensor seq = nn::dense(store, "fc", nn::ones({4, 5, 2}), 3);
  EXPECT_EQ(seq.shape(), (nn::Shape{4, 5, 3}));
  // No bias.
  nn::DenseOptions no_bias;
  no_bias.bias = false;
  nn::dense(store, "nb", x, 2, no_bias);
  EXPECT_FALSE(store.contains("nb/b"));
  EXPECT_EQ(nn::mlp(store, "mlp", x, {4, 3}).shape(), (nn::Shape{2, 3}));
  EXPECT_TRUE(store.contains("mlp/dense1/W"));
}

TEST(NnLayers, ActivationNamesAndValues) {
  const Tensor x = nn::tensor({-1.0, 0.5});
  EXPECT_EQ(nn::activation_name(nn::Activation::GeluTanh), "gelu_tanh");
  EXPECT_EQ(vals(nn::activate(x, nn::Activation::LeakyRelu, 0.1)), (std::vector<double>{-0.1f, 0.5}));
  EXPECT_EQ(vals(nn::activate(x, nn::Activation::None)), vals(x));
  for (auto a : {nn::Activation::Relu, nn::Activation::Relu6, nn::Activation::Elu, nn::Activation::Selu,
                 nn::Activation::Gelu, nn::Activation::Silu, nn::Activation::Mish, nn::Activation::Softplus,
                 nn::Activation::Softsign, nn::Activation::Sigmoid, nn::Activation::Tanh})
    EXPECT_EQ(nn::activate(x, a).shape(), x.shape()) << nn::activation_name(a);
}

TEST(NnLayers, DenseGradcheck) {
  nn::ParameterStore store(4, DType::Float64);
  const Tensor       x = nn::normal({3, 4}, 0, 1, store.generator(), DType::Float64);
  nn::dense(store, "fc", x, 2, nn::Activation::Tanh);
  const auto r = nn::gradcheck(
      [&](const Inputs& in) {
        store.set("fc/W", in[0]);
        return nn::tanh(nn::bias_add(nn::matmul(x, in[0]), in[1]));
      },
      {store.at("fc/W").detach().clone().requires_grad_(), store.at("fc/b").detach().clone().requires_grad_()});
  EXPECT_TRUE(r.ok) << r.message;
  // The layer's own parameters receive gradients.
  const auto g = nn::grad(nn::sum(nn::dense(store, "fc", x, 2, nn::Activation::Tanh)), store.parameters());
  EXPECT_EQ(g[0].shape(), (nn::Shape{4, 2}));
}

TEST(NnLayers, Dropout) {
  nn::Generator gen(9);
  const Tensor  x = nn::ones({100, 100});
  EXPECT_TRUE(nn::dropout(x, 0.3, false, gen).is_same(x));
  const Tensor y     = nn::dropout(x, 0.3, true, gen);
  const double kept  = nn::mean(nn::cast(nn::greater(y, 0.0), DType::Float64)).item();
  EXPECT_NEAR(kept, 0.7, 0.02);
  EXPECT_NEAR(mean_of(y), 1.0, 0.03);
  EXPECT_NEAR(nn::max(y).item(), 1.0 / 0.7, 1e-6);
  EXPECT_THROW(nn::dropout(x, 1.0, true, gen), std::invalid_argument);
}

TEST(NnLayers, EmbeddingAndMaskedMean) {
  nn::ParameterStore store(2);
  const Tensor       ids = nn::from_vector(std::vector<std::int32_t>{1, 1, 3, 0}, {2, 2});
  const Tensor       e   = nn::embedding(store, "emb", ids, 5, 4);
  EXPECT_EQ(e.shape(), (nn::Shape{2, 2, 4}));
  EXPECT_LE(nn::max(nn::abs(store.at("emb/table"))).item(), 0.05);
  // Repeated ids accumulate gradient.
  const Tensor g = nn::grad(nn::sum(e), {store.at("emb/table")})[0];
  EXPECT_EQ(vals(nn::sum(g, {1})), (std::vector<double>{4, 8, 0, 4, 0}));

  const Tensor x    = nn::tensor({1, 2, 3, 10, 20, 30, 5, 6, 7, 0, 0, 0}, {2, 2, 3});
  const Tensor mask = nn::tensor({1, 0, 1, 1}, {2, 2});
  EXPECT_EQ(vals(nn::masked_mean(x, mask)), (std::vector<double>{1, 2, 3, 2.5, 3, 3.5}));
}

TEST(NnLayers, Normalization) {
  nn::ParameterStore store(3, DType::Float64);
  const Tensor       x = nn::normal({4, 6}, 2, 3, store.generator(), DType::Float64);
  const Tensor       y = nn::layer_norm(store, "ln", x);
  for (double m : vals(nn::mean(y, {1}))) EXPECT_NEAR(m, 0, 1e-12);
  for (double v : vals(nn::variance(y, {1}))) EXPECT_NEAR(v, 1, 1e-4);
  const Tensor r = nn::rms_norm(store, "rms", x);
  for (double v : vals(nn::mean(nn::square(r), {1}))) EXPECT_NEAR(v, 1, 1e-4);

  const auto check = nn::gradcheck(
      [&](const Inputs& in) {
        nn::ParameterStore local(0, DType::Float64);
        return nn::layer_norm(local, "ln", in[0]) * nn::arange(0, 6, 1, DType::Float64);
      },
      {x.detach().requires_grad_()});
  EXPECT_TRUE(check.ok) << check.message;
  const auto check_rms = nn::gradcheck(
      [&](const Inputs& in) {
        nn::ParameterStore local(0, DType::Float64);
        return nn::rms_norm(local, "rms", in[0]) * nn::arange(0, 6, 1, DType::Float64);
      },
      {x.detach().requires_grad_()});
  EXPECT_TRUE(check_rms.ok) << check_rms.message;
}

TEST(NnLayers, RecurrentCells) {
  nn::ParameterStore store(6, DType::Float64);
  const Tensor       x = nn::normal({2, 3}, 0, 1, store.generator(), DType::Float64);
  const auto         s = nn::lstm_step(store, "lstm", x, nn::lstm_zero_state(2, 4, DType::Float64));
  EXPECT_EQ(s.h.shape(), (nn::Shape{2, 4}));
  EXPECT_EQ(vals(nn::slice_axis(store.at("lstm/b"), 0, 4, 8)), std::vector<double>(4, 1.0));  // forget bias
  EXPECT_EQ(nn::gru_step(store, "gru", x, nn::zeros({2, 5}, DType::Float64)).shape(), (nn::Shape{2, 5}));
  EXPECT_EQ(nn::rnn_step(store, "rnn", x, nn::zeros({2, 5}, DType::Float64)).shape(), (nn::Shape{2, 5}));
  const Tensor seq = nn::normal({2, 4, 3}, 0, 1, store.generator(), DType::Float64);
  for (auto kind : {nn::RnnKind::Simple, nn::RnnKind::Lstm, nn::RnnKind::Gru})
    EXPECT_EQ(nn::recurrent(store, "seq" + std::to_string(static_cast<int>(kind)), seq, 3, kind).shape(),
              (nn::Shape{2, 4, 3}));

  // Backpropagation through time matches finite differences.
  const auto r = nn::gradcheck(
      [&](const Inputs& in) {
        nn::ParameterStore local(11, DType::Float64);
        return nn::recurrent(local, "lstm", in[0], 3, nn::RnnKind::Lstm);
      },
      {seq.detach().requires_grad_()});
  EXPECT_TRUE(r.ok) << r.message;
  const auto r2 = nn::gradcheck(
      [&](const Inputs& in) {
        nn::ParameterStore local(12, DType::Float64);
        return nn::recurrent(local, "gru", in[0], 3, nn::RnnKind::Gru);
      },
      {seq.detach().requires_grad_()});
  EXPECT_TRUE(r2.ok) << r2.message;
}

// ---- losses -----------------------------------------------------------------------------

TEST(NnLosses, SoftmaxCrossEntropy) {
  const Tensor logits = nn::tensor({{2, 1, 0}, {0, 0, 3}}, DType::Float64);
  const Tensor labels = nn::from_vector(std::vector<std::int64_t>{0, 2});
  const auto   ls     = vals(nn::log_softmax(logits, 1));
  const double expected = -(ls[0] + ls[5]) / 2;
  EXPECT_NEAR(nn::sparse_softmax_cross_entropy(logits, labels).item(), expected, 1e-12);
  EXPECT_NEAR(nn::softmax_cross_entropy(logits, nn::one_hot(labels, 3, 1, 0, DType::Float64)).item(), expected, 1e-12);
  expect_close(nn::sparse_softmax_cross_entropy(logits, labels, nn::Reduction::None), {-ls[0], -ls[5]}, 1e-12);
  EXPECT_NEAR(nn::sparse_softmax_cross_entropy(logits, labels, nn::Reduction::Sum).item(), 2 * expected, 1e-12);
  // Label smoothing 0.3 over 3 classes: targets 0.8 / 0.1 / 0.1.
  const double smooth = -(0.8 * ls[0] + 0.1 * ls[1] + 0.1 * ls[2] + 0.1 * ls[3] + 0.1 * ls[4] + 0.8 * ls[5]) / 2;
  EXPECT_NEAR(nn::sparse_softmax_cross_entropy(logits, labels, nn::Reduction::Mean, 0.3).item(), smooth, 1e-12);
  // Gradient is (softmax - onehot) / N.
  Tensor     z = logits.detach().requires_grad_();
  const auto g = nn::grad(nn::sparse_softmax_cross_entropy(z, labels), {z})[0];
  expect_close(g, vals((nn::softmax(logits, 1) - nn::one_hot(labels, 3, 1, 0, DType::Float64)) / 2.0), 1e-12);
  // Stable at large logits.
  EXPECT_NEAR(nn::sparse_softmax_cross_entropy(nn::tensor({{1000, 0}}), nn::from_vector(std::vector<std::int64_t>{1})).item(),
              1000, 1e-3);
  EXPECT_THROW(nn::sparse_softmax_cross_entropy(logits, logits), std::invalid_argument);
}

TEST(NnLosses, SigmoidCrossEntropyIsStable) {
  Tensor       z = nn::tensor({-1000, -1000, 1000, 1000, 0, 0}).requires_grad_();
  const Tensor y = nn::tensor({0, 1, 0, 1, 0, 1});
  const Tensor l = nn::sigmoid_cross_entropy(z, y, nn::Reduction::None);
  expect_close(l, {0, 1000, 1000, 0, std::log(2.0), std::log(2.0)}, 1e-6);
  expect_close(nn::grad(nn::sum(l), {z})[0], {0, -1, 1, 0, 0.5, -0.5}, 1e-6);
}

TEST(NnLosses, RegressionLosses) {
  const Tensor p = nn::tensor({1, 2, 5}), t = nn::tensor({1, 0, 1});
  EXPECT_NEAR(nn::mse(p, t).item(), 20.0 / 3, 1e-6);
  EXPECT_NEAR(nn::mae(p, t).item(), 2.0, 1e-6);
  expect_close(nn::huber(nn::tensor({-3, -0.5, 0, 0.5, 3})), {2.5, 0.125, 0, 0.125, 2.5}, 1e-7);
  expect_close(nn::huber(nn::tensor({3}), 2.0), {4}, 1e-7);
  EXPECT_NEAR(nn::huber_loss(p, t, 1.0, nn::Reduction::Sum).item(), 0 + 1.5 + 3.5, 1e-6);
  Tensor e = nn::tensor({-3, 0.5, 3}).requires_grad_();
  expect_close(nn::grad(nn::sum(nn::huber(e)), {e})[0], {-1, 0.5, 1}, 1e-7);
  EXPECT_THROW(nn::huber(e, 0.0), std::invalid_argument);
  EXPECT_NEAR(nn::hinge(nn::tensor({0.5, 2, -1}), nn::tensor({1, 1, -1}), nn::Reduction::Sum).item(), 0.5, 1e-7);
}

TEST(NnLosses, KlDivergence) {
  const Tensor mu = nn::tensor({0.5, -1}, {2}, DType::Float64), lv = nn::tensor({0.2, -0.4}, {2}, DType::Float64);
  const auto   kl = vals(nn::kl_standard_normal(mu, lv));
  for (int i = 0; i < 2; ++i) {
    const double m = vals(mu)[i], v = vals(lv)[i];
    EXPECT_NEAR(kl[i], 0.5 * (std::exp(v) + m * m - 1 - v), 1e-12);
  }
  expect_close(nn::kl_gaussian(mu, lv, nn::zeros({2}, DType::Float64), nn::zeros({2}, DType::Float64)), kl, 1e-12);
  expect_close(nn::kl_gaussian(mu, lv, mu, lv), {0, 0}, 1e-12);
  const auto r = nn::gradcheck([](const Inputs& in) { return nn::kl_gaussian(in[0], in[1], in[2], in[3]); },
                               {mu.detach().requires_grad_(), lv.detach().requires_grad_(),
                                nn::tensor({0.1, 0.3}, {2}, DType::Float64).requires_grad_(),
                                nn::tensor({-0.2, 0.5}, {2}, DType::Float64).requires_grad_()});
  EXPECT_TRUE(r.ok) << r.message;
}

// ---- optimizers ---------------------------------------------------------------------------

namespace {

/// One step of `kind` from w = [1, -2] with gradient [0.5, -1] (lr 0.1).
std::vector<double> first_step(nn::OptimizerKind kind, nn::OptimizerConfig config = {}) {
  config.kind = kind;
  Tensor        w = nn::tensor({1, -2}, {2}, DType::Float64).requires_grad_();
  nn::Optimizer opt({w}, 0.1, config);
  opt.step({nn::tensor({0.5, -1}, {2}, DType::Float64)});
  return vals(w);
}

}  // namespace

TEST(NnOptim, FirstStepFormulas) {
  const double eps = 1e-8;
  auto         near = [](const std::vector<double>& a, const std::vector<double>& b) {
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i) EXPECT_NEAR(a[i], b[i], 1e-9) << i;
  };
  near(first_step(nn::OptimizerKind::Sgd), {0.95, -1.9});
  near(first_step(nn::OptimizerKind::Momentum), {0.95, -1.9});              // v = g
  near(first_step(nn::OptimizerKind::Nesterov), {1 - 0.1 * 0.95, -2 + 0.1 * 1.9});  // g + 0.9 g
  // Adagrad: a = 0.1 + g^2.
  near(first_step(nn::OptimizerKind::Adagrad),
       {1 - 0.1 * 0.5 / (std::sqrt(0.35) + eps), -2 + 0.1 * 1 / (std::sqrt(1.1) + eps)});
  // RMSProp: v = 0.1 g^2.
  near(first_step(nn::OptimizerKind::RMSProp),
       {1 - 0.1 * 0.5 / std::sqrt(0.025 + eps), -2 + 0.1 * 1 / std::sqrt(0.1 + eps)});
  // Adam family: m_hat = g, v_hat = g^2, so the first step is lr * g / (|g| + eps).
  for (auto kind : {nn::OptimizerKind::Adam, nn::OptimizerKind::AMSGrad, nn::OptimizerKind::Adamax})
    near(first_step(kind), {1 - 0.1 * 0.5 / (0.5 + eps), -2 + 0.1 * 1 / (1 + eps)});
  nn::OptimizerConfig wd;
  wd.weight_decay = 0.01;
  near(first_step(nn::OptimizerKind::AdamW, wd), {1 - 0.1 * (0.5 / (0.5 + eps) + 0.01), -2 + 0.1 * (1 / (1 + eps) + 0.02)});
  near(first_step(nn::OptimizerKind::Lion), {1 - 0.1, -2 + 0.1});
  // Nadam with the TF momentum schedule.
  const double mu = 0.9 * (1 - 0.5 * std::pow(0.96, 1)), mu2 = 0.9 * (1 - 0.5 * std::pow(0.96, 2));
  auto         nadam = [&](double g) {
    const double m = 0.1 * g, v = 0.001 * g * g;
    return (mu2 * m / (1 - mu * mu2) + (1 - mu) * g / (1 - mu)) / (std::sqrt(v / 0.001) + eps);
  };
  near(first_step(nn::OptimizerKind::Nadam), {1 - 0.1 * nadam(0.5), -2 - 0.1 * nadam(-1)});
  // LARS: trust ratio ||w|| / ||g|| scaled by the trust coefficient.
  const double wn = std::sqrt(5.0), gn = std::sqrt(1.25), local = 0.001 * wn / gn;
  near(first_step(nn::OptimizerKind::Lars), {1 - 0.1 * local * 0.5, -2 + 0.1 * local});
  // LAMB: the Adam direction rescaled to the norm of w.
  const double dn = std::sqrt(2.0) * (1 / (1 + eps));
  near(first_step(nn::OptimizerKind::Lamb), {1 - 0.1 * (wn / dn) * 0.5 / (0.5 + eps), -2 + 0.1 * (wn / dn) / (1 + eps)});
}

TEST(NnOptim, EveryKindDecreasesAQuadratic) {
  for (auto kind : {nn::OptimizerKind::Sgd, nn::OptimizerKind::Momentum, nn::OptimizerKind::Nesterov,
                    nn::OptimizerKind::Adagrad, nn::OptimizerKind::RMSProp, nn::OptimizerKind::Adam,
                    nn::OptimizerKind::AdamW, nn::OptimizerKind::Nadam, nn::OptimizerKind::AMSGrad,
                    nn::OptimizerKind::Adamax, nn::OptimizerKind::Lamb, nn::OptimizerKind::Lars,
                    nn::OptimizerKind::Lion, nn::OptimizerKind::Adafactor}) {
    nn::ParameterStore store(1);
    Tensor             W = store.get("W", {3, 2}, nn::init::normal(1.0));
    Tensor             b = store.get("b", {2}, nn::init::constant(1.0));
    auto               loss = [&] { return nn::sum(nn::square(W - 0.5)) + nn::sum(nn::square(b + 0.25)); };
    nn::OptimizerConfig config;
    config.kind      = kind;
    const double lr  = kind == nn::OptimizerKind::Lars      ? 50.0
                      : kind == nn::OptimizerKind::Lion    ? 0.01
                      : kind == nn::OptimizerKind::Adagrad ? 0.5
                                                           : 0.05;
    nn::Optimizer opt(store, lr, config);
    const double  start = loss().item();
    for (int i = 0; i < 200; ++i) opt.minimize(loss());
    EXPECT_LT(loss().item(), 0.1 * start) << nn::optimizer_name(kind);
    EXPECT_EQ(opt.iterations(), 200);
  }
}

TEST(NnOptim, ValidationAndState) {
  Tensor w = nn::tensor({1.0, 2.0}).requires_grad_();
  nn::OptimizerConfig bad;
  bad.weight_decay = 0.1;  // plain Adam has no decoupled decay
  bad.kind         = nn::OptimizerKind::Adam;
  EXPECT_THROW(nn::Optimizer({w}, 0.1, bad), std::invalid_argument);
  EXPECT_THROW(nn::Optimizer({w * 2.0}, 0.1), std::invalid_argument);  // not a leaf
  nn::OptimizerConfig adam;
  adam.kind = nn::OptimizerKind::Adam;
  nn::Optimizer opt({w}, 0.1, adam);
  EXPECT_THROW(opt.step({}), std::invalid_argument);
  EXPECT_THROW(opt.set_learning_rate(-1), std::invalid_argument);

  // Saving and restoring the state continues the same trajectory.
  auto grad_of = [](const Tensor& p) { return nn::grad(nn::sum(nn::pow(p, 4.0)), {p}); };
  for (int i = 0; i < 3; ++i) opt.step(grad_of(w));
  const auto state = opt.state();
  Tensor     w2    = w.detach().clone().requires_grad_();
  nn::Optimizer resumed({w2}, 0.1, adam);
  resumed.load_state(state);
  EXPECT_EQ(resumed.iterations(), 3);
  for (int i = 0; i < 3; ++i) {
    opt.step(grad_of(w));
    resumed.step(grad_of(w2));
  }
  EXPECT_EQ(vals(w), vals(w2));
  // Undefined gradients skip a parameter; grads from .grad() work too.
  const auto before = vals(w);
  opt.step({Tensor()});
  EXPECT_EQ(vals(w), before);
  nn::sum(w).backward();
  opt.step();
  EXPECT_NE(vals(w), before);
  opt.zero_grad();
  EXPECT_FALSE(w.grad().defined());
}

TEST(NnOptim, ClippingAndAccumulation) {
  const std::vector<Tensor> g = {nn::tensor({3, 4}), nn::tensor({0, 12})};
  EXPECT_NEAR(nn::global_norm(g), 13, 1e-9);
  const auto [clipped, norm] = nn::clip_by_global_norm(g, 6.5);
  EXPECT_NEAR(norm, 13, 1e-9);
  expect_close(clipped[0], {1.5, 2}, 1e-6);
  expect_close(clipped[1], {0, 6}, 1e-6);
  EXPECT_TRUE(nn::clip_by_global_norm(g, 20).first[0].is_same(g[0]));
  expect_close(nn::clip_by_norm(g[0], 1), {0.6, 0.8}, 1e-6);
  expect_close(nn::clip_by_value(g, -1, 3.5)[1], {0, 3.5}, 1e-6);

  nn::GradientAccumulator acc;
  EXPECT_THROW((void)acc.mean(), std::logic_error);
  acc.add(g);
  acc.add({nn::tensor({1, 0}), nn::tensor({2, 2})});
  EXPECT_EQ(acc.count(), 2);
  expect_close(acc.sum()[0], {4, 4}, 1e-6);
  expect_close(acc.mean()[1], {1, 7}, 1e-6);
  acc.reset();
  EXPECT_EQ(acc.count(), 0);
}

TEST(NnParams, SaveAndLoadNpz) {
  const std::string path = (std::filesystem::temp_directory_path() / "nn_params_roundtrip.npz").string();
  nn::ParameterStore store(3);
  nn::mlp(store, "mlp", nn::ones({2, 4}), {5, 3});
  store.save(path);
  nn::ParameterStore other(99);
  nn::mlp(other, "mlp", nn::ones({2, 4}), {5, 3});
  EXPECT_NE(other.flatten(), store.flatten());
  other.load(path);
  EXPECT_EQ(other.flatten(), store.flatten());
  nn::ParameterStore empty(0);
  EXPECT_THROW(empty.load(path), std::invalid_argument);  // strict: names must match
  empty.load(path, false);
  EXPECT_EQ(empty.names(), store.names());
  std::filesystem::remove(path);
}

TEST(NnParams, BulkValidationKeepsExistingValuesOnMismatch) {
  const std::string path =
      (std::filesystem::temp_directory_path() / "nn_params_bulk_validation.npz").string();
  nn::ParameterStore target, source;
  target.set("a", nn::from_scalar(1.));
  target.set("b", nn::ones({2}));
  source.set("a", nn::from_scalar(8.));
  source.set("b", nn::ones({3}));
  const auto original = target.flatten();
  EXPECT_THROW(target.copy_from(source, 0.5), std::invalid_argument);
  EXPECT_EQ(target.flatten(), original);
  source.save(path);
  EXPECT_THROW(target.load(path), std::invalid_argument);
  EXPECT_EQ(target.flatten(), original);

  nn::save_npz(path, {{"a", nn::from_scalar(8.)}, {"a", nn::from_scalar(9.)}});
  EXPECT_THROW(target.load(path), std::invalid_argument);
  EXPECT_EQ(target.flatten(), original);
  target.load(path, false);
  EXPECT_EQ(target.at("a").item(), 9.0);
  EXPECT_EQ(vals(target.at("b")), (std::vector<double>{1, 1}));
  std::filesystem::remove(path);
}

TEST(NnParams, UnflattenKeepsScalarAndEmptyStorageAliases) {
  nn::ParameterStore store;
  auto scalar = store.get("value", {}, nn::init::ones());
  auto empty = store.get("empty", {0, 3}, nn::init::zeros());
  const auto scalar_version = scalar.impl()->storage->version;
  const auto empty_version = empty.impl()->storage->version;
  store.unflatten({4.5});
  EXPECT_EQ(scalar.item(), 4.5);
  EXPECT_EQ(empty.shape(), (nn::Shape{0, 3}));
  EXPECT_EQ(scalar.impl()->storage->version, scalar_version + 1);
  EXPECT_EQ(empty.impl()->storage->version, empty_version + 1);
  EXPECT_EQ(store.flatten(), std::vector<double>{4.5});
}

TEST(NnLayers, RecurrentProjectionMatchesSingleStepCells) {
  for (auto dt : {DType::Float32, DType::Float64}) for (int batch : {1, 2}) {
    for (auto kind : {nn::RnnKind::Simple, nn::RnnKind::Lstm, nn::RnnKind::Gru}) {
      nn::ParameterStore fused_store(527, dt), reference_store(527, dt);
      auto x = nn::div(nn::arange(0, batch * 15, 1, dt).reshape({batch, 5, 3}), 30).detach().requires_grad_();
      auto xr = x.clone().detach().requires_grad_();
      auto actual = nn::recurrent(fused_store, "cell", x, 4, kind);
      auto h = nn::zeros({batch, 4}, dt);
      auto state = nn::lstm_zero_state(batch, 4, dt);
      std::vector<Tensor> steps;
      for (const auto& step : nn::time_steps(xr)) {
        if (kind == nn::RnnKind::Simple) h = nn::rnn_step(reference_store, "cell", step, h);
        else if (kind == nn::RnnKind::Gru) h = nn::gru_step(reference_store, "cell", step, h);
        else { state = nn::lstm_step(reference_store, "cell", step, state); h = state.h; }
        steps.push_back(h);
      }
      auto expected = nn::stack_time(steps);
      const double tol = dt == DType::Float64 ? 1e-10 : 2e-4;
      expect_close(actual, vals(expected), tol);
      EXPECT_EQ(fused_store.names(), reference_store.names());
      EXPECT_EQ(fused_store.flatten(), reference_store.flatten());
      auto inputs = fused_store.parameters(), refs = reference_store.parameters();
      inputs.insert(inputs.begin(), x); refs.insert(refs.begin(), xr);
      auto gradients = nn::grad(nn::sum(nn::square(actual)), inputs);
      auto reference_gradients = nn::grad(nn::sum(nn::square(expected)), refs);
      ASSERT_EQ(gradients.size(), reference_gradients.size());
      for (std::size_t i = 0; i < gradients.size(); ++i) expect_close(gradients[i], vals(reference_gradients[i]), tol);
    }
  }
}

TEST(NnParams, LargeUnsortedStorePreservesNamesAliasesMoveAndCopyMatching) {
  nn::ParameterStore store(4, DType::Float64), target(5, DType::Float64);
  std::vector<std::string> names;
  for (int i = 1023; i >= 0; --i) {
    names.push_back(i == 0 ? "" : "block/" + std::to_string(i));
    store.get(names.back(), {1}, nn::init::constant(i));
  }
  for (int i = 0; i < 1024; ++i) {
    const auto& name = names[static_cast<std::size_t>(1023 - i)];
    target.get(name, {1}, nn::init::zeros());
    EXPECT_TRUE(store.contains(name));
    EXPECT_TRUE(store.get(name, {1}, nn::init::zeros()).is_same(store.at(name)));
    EXPECT_EQ(store.at(name).item(), i);
  }
  EXPECT_EQ(store.names(), names);
  EXPECT_FALSE(store.contains("missing"));
  target.copy_from(store);
  auto moved = std::move(store);
  auto cloned = moved.clone();
  for (const auto& name : names) {
    EXPECT_EQ(target.at(name).item(), moved.at(name).item());
    EXPECT_EQ(cloned.at(name).item(), moved.at(name).item());
  }
  moved.set(names.front(), nn::full({1}, -1.0, DType::Float64));
  EXPECT_EQ(cloned.at(names.front()).item(), 1023);
  EXPECT_THROW(moved.get(names.front(), {2}, nn::init::zeros()), std::invalid_argument);
}

TEST(NnParams, InferenceLayerNormMatchesRecordedPrecisionAndLayoutFallback) {
  for (auto dtype : {DType::Float32, DType::Float64})
    for (std::int64_t width : {1, 7, 32, 129, 257}) {
      nn::ParameterStore store(42, dtype);
      auto               x = nn::cast(
          nn::reshape(nn::arange(0, 3 * width, 1, DType::Float64), {3, width}) / 64.0, dtype);
      store.set("ln/gamma", nn::full({width}, 1.25, dtype));
      store.set("ln/beta", nn::full({width}, -0.75, dtype));
      const auto      expected = nn::layer_norm(store, "ln", x, 0.003).to_vector<double>();
      nn::NoGradGuard guard;
      expect_close(
          nn::layer_norm(store, "ln", x, 0.003), expected, dtype == DType::Float32 ? 2e-6 : 1e-12);
      auto strided = nn::transpose(nn::transpose(x).clone());
      expect_close(
          nn::layer_norm(store, "ln", strided, 0.003),
          expected,
          dtype == DType::Float32 ? 2e-6 : 1e-12);
      expect_close(
          nn::layer_norm(store, "ln", nn::slice_axis(x, 0, 1, 3), 0.003),
          std::vector<double>(expected.begin() + width, expected.end()),
          dtype == DType::Float32 ? 2e-6 : 1e-12);
    }
}

TEST(NnReservoir, RecurrentStateAndUnpenalizedIntercept) {
  const auto inputs = nn::tensor({1, 0, 0}, {3, 1}, DType::Float64);
  const auto kernel = nn::ones({1, 1}, DType::Float64);
  const auto stateless = nn::reservoir_features(inputs, kernel);
  const auto recurrent = nn::reservoir_features(inputs, kernel, .5 * kernel);
  EXPECT_EQ(stateless.shape(), (nn::Shape{3, 2}));
  EXPECT_EQ(stateless.at({1, 1}), 0);
  const auto first = std::tanh(1.);
  EXPECT_NEAR(recurrent.at({0, 1}), first, 1e-14);
  EXPECT_NEAR(recurrent.at({1, 1}), std::tanh(.5 * first), 1e-14);
  EXPECT_NEAR(recurrent.at({2, 1}), std::tanh(.5 * recurrent.at({1, 1})), 1e-14);

  const auto design = nn::tensor({1, -1, 1, 0, 1, 1}, {3, 2}, DType::Float64);
  const auto target = nn::tensor({1, 3, 5}, {3, 1}, DType::Float64);
  const auto coefficients = nn::fit_reservoir_readout(design, target, 2);
  EXPECT_NEAR(coefficients.at({0, 0}), 3, 1e-14);
  EXPECT_NEAR(coefficients.at({1, 0}), 1, 1e-14);
  EXPECT_THROW(nn::fit_reservoir_readout(design, target, 0), std::invalid_argument);
  EXPECT_THROW(nn::reservoir_features(inputs, kernel, nn::ones({1, 2})), std::invalid_argument);
}

TEST(NnSpiking, HardThresholdAndDetachedReset) {
  const auto currents = nn::tensor({.5, .75, .5}, {1, 3, 1}, DType::Float64).requires_grad_();
  const auto result = nn::leaky_integrate_and_fire(currents, .5, 1., 4.);
  EXPECT_EQ(result.spikes.to_vector<int>(), (std::vector<int>{0, 1, 0}));
  EXPECT_DOUBLE_EQ(result.final_membrane.item(), .5);
  const auto dx = nn::grad(nn::sum(result.spikes), {currents}).front().to_vector<double>();
  const double s = 1. / (1. + std::exp(2.));
  const double subthreshold_derivative = 4. * s * (1. - s);
  EXPECT_NEAR(dx[0], subthreshold_derivative + .5, 1e-14);
  EXPECT_NEAR(dx[1], 1., 1e-14);
  EXPECT_NEAR(dx[2], subthreshold_derivative, 1e-14);
  EXPECT_THROW(nn::leaky_integrate_and_fire(currents, .5, 1., 0.), std::invalid_argument);
}

TEST(NnTangentKernel, MatchesExplicitParameterGradients) {
  const auto x = nn::tensor({1, 0, 0, 1, 0, 0}, {3, 2}, DType::Float64);
  const auto w = nn::tensor({.5, -1, 2, 1}, {2, 2}, DType::Float64).requires_grad_();
  const auto a = nn::tensor({.25, -.5}, {2}, DType::Float64).requires_grad_();
  const auto gram = nn::relu_neural_tangent_kernel(x, w, a);
  std::vector<nn::Tensor> derivatives;
  for (int i = 0; i < 2; ++i) {
    const auto contribution = nn::relu(nn::matmul(nn::slice_axis(x, 0, i, i + 1), w)) * a;
    const auto gradient = nn::grad(nn::sum(contribution) / std::sqrt(2.), {w, a});
    derivatives.push_back(nn::concat({nn::reshape(gradient[0], {4}), gradient[1]}, 0));
  }
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j)
      EXPECT_NEAR(gram.at({i, j}), nn::sum(derivatives[i] * derivatives[j]).item(), 1e-14);
  const auto limit = nn::relu_neural_tangent_kernel_limit(x);
  EXPECT_DOUBLE_EQ(limit.at({0, 0}), 1.);
  EXPECT_NEAR(limit.at({0, 1}), 1. / (2. * std::numbers::pi), 1e-14);
  EXPECT_DOUBLE_EQ(limit.at({1, 2}), 0.);
  EXPECT_DOUBLE_EQ(limit.at({2, 2}), 0.);
  EXPECT_THROW(nn::relu_neural_tangent_kernel(x, w, nn::ones({1})), std::invalid_argument);
}

TEST(NnPoincare, RadialDistanceGradientAndProjection) {
  const auto point = nn::tensor({.5, 0}, {1, 2}, DType::Float64).requires_grad_();
  const auto origin = nn::zeros({1, 2}, DType::Float64);
  const auto distance = nn::poincare_distance(point, origin);
  EXPECT_NEAR(distance.item(), std::log(3.), 1e-15);
  const auto derivative = nn::grad(distance, {point}).front();
  EXPECT_NEAR(derivative.at({0, 0}), 8. / 3., 1e-14);
  EXPECT_DOUBLE_EQ(derivative.at({0, 1}), 0.);
  const auto same = nn::poincare_distance(point, point);
  EXPECT_DOUBLE_EQ(same.item(), 0.);
  EXPECT_DOUBLE_EQ(nn::sum(nn::abs(nn::grad(same, {point}).front())).item(), 0.);

  const auto gradient = nn::tensor({1., 0.}, {1, 2}, DType::Float64);
  const auto next = nn::poincare_sgd_step(origin, gradient, 10., .9);
  EXPECT_NEAR(next.at({0, 0}), -.9, 1e-15);
  EXPECT_THROW(nn::poincare_distance(origin, gradient), std::invalid_argument);
  const auto infinite = nn::full({1, 1}, std::numeric_limits<float>::infinity());
  EXPECT_THROW(nn::poincare_sgd_step(nn::zeros({1, 1}), infinite, .3, .9), std::invalid_argument);
}

TEST(NnSplineEdges, InterpolationExtrapolationAndGradient) {
  const auto inputs = nn::tensor({-2, .25, 2}, {3, 1}, DType::Float64).requires_grad_();
  const auto weights = nn::tensor({1, 2, 4}, {3, 1}, DType::Float64).requires_grad_();
  const auto result = nn::spline_edge_layer(inputs, weights, 3, 1.);
  EXPECT_EQ(result.output.to_vector<double>(), (std::vector<double>{1, 2.5, 4}));
  EXPECT_EQ(nn::sum(result.basis, {-1}).to_vector<double>(), (std::vector<double>{1, 1, 1}));
  const auto gradients = nn::grad(nn::sum(result.output), {inputs, weights});
  EXPECT_EQ(gradients[0].to_vector<double>(), (std::vector<double>{0, 2, 0}));
  EXPECT_EQ(gradients[1].to_vector<double>(), (std::vector<double>{1, .75, 1.25}));
  EXPECT_THROW(nn::linear_spline_basis(inputs, 1, 1.), std::invalid_argument);
  EXPECT_THROW(nn::spline_edge_layer(inputs, weights, 4, 1.), std::invalid_argument);
}

TEST(NnSoftCircleRaster, CompositesFrontCoverageBeforeBack) {
  const auto xy = nn::zeros({1, 2}, DType::Float64);
  const auto colors = nn::tensor({1, 0, 0, 0, 0, 1}, {2, 3}, DType::Float64);
  const auto centers = nn::zeros({2, 2}, DType::Float64);
  const auto result = nn::soft_circle_raster(xy, centers, {1, 1}, colors, 1.);
  const double coverage = 1. / (1. + std::exp(-1.));
  EXPECT_EQ(result.alpha.shape(), (nn::Shape{1, 2}));
  EXPECT_NEAR(result.rgb.at({0, 0}), coverage, 1e-15);
  EXPECT_NEAR(result.rgb.at({0, 2}), (1. - coverage) * coverage, 1e-15);
  EXPECT_THROW(nn::soft_circle_raster(xy, centers, {1, -1}, colors, 1.), std::invalid_argument);
}

TEST(NnCellularAutomaton, ZeroMasksFreezeAndOneStepIsLocal) {
  const auto seed = nn::reshape(nn::eye(3, DType::Float64), {1, 3, 3, 1});
  const auto perception = nn::ones({3, 3, 1, 1}, DType::Float64);
  const auto update = nn::ones({1, 1, 1, 1}, DType::Float64).requires_grad_();
  const auto frozen = nn::zeros({2, 1, 3, 3, 1}, DType::Float64);
  EXPECT_EQ(nn::cellular_automaton_rollout(seed, perception, update, frozen).to_vector<double>(),
            seed.to_vector<double>());
  const auto full = nn::ones({1, 1, 3, 3, 1}, DType::Float64);
  const auto state = nn::cellular_automaton_rollout(seed, perception, update, full);
  EXPECT_NEAR(state.at({0, 0, 2, 0}), std::tanh(1.), 1e-15);
  EXPECT_NEAR(state.at({0, 1, 1, 0}), 1. + std::tanh(3.), 1e-15);
  const auto gradient = nn::grad(nn::sum(state), {update}).front();
  EXPECT_NEAR(gradient.item(), nn::sum(state - seed).item(), 1e-14);
  EXPECT_THROW(nn::cellular_automaton_rollout(seed, perception, update, seed), std::invalid_argument);
}

TEST(NnC4Kernels, RotateSpatialWeightsAndTieRelativeOrientations) {
  const auto filter = nn::tensor({0, 1, 2, 3, 4, 5, 6, 7, 8}, {3, 3}, DType::Float64);
  const auto lift = nn::c4_lift_kernel(filter);
  EXPECT_EQ(lift.shape(), (nn::Shape{3, 3, 1, 4}));
  EXPECT_EQ(lift.at({0, 0, 0, 1}), 2);
  EXPECT_EQ(lift.at({0, 0, 0, 2}), 8);
  EXPECT_EQ(lift.at({0, 0, 0, 3}), 6);
  const auto relative = nn::tensor({1, 2, 3, 4}, {1, 1, 4}, DType::Float64).requires_grad_();
  const auto group = nn::c4_group_kernel(relative);
  EXPECT_EQ(group.shape(), (nn::Shape{1, 1, 4, 4}));
  EXPECT_EQ(group.at({0, 0, 0, 1}), 4);
  EXPECT_EQ(nn::grad(nn::sum(group), {relative}).front().to_vector<double>(),
            (std::vector<double>{4, 4, 4, 4}));
  EXPECT_THROW(nn::c4_lift_kernel(nn::zeros({2, 2})), std::invalid_argument);
}

TEST(NnEuclideanGraphStep, UsesMaskedMeanForCoordinatesAndScalars) {
  const auto points = nn::tensor({0, 2}, {2, 1}, DType::Float64);
  const auto features = nn::zeros({2, 1}, DType::Float64);
  const auto edges = nn::tensor({0, 1, 1, 0}, {2, 2, 1}, DType::Float64);
  const auto step = nn::euclidean_graph_step(points, features, edges);
  EXPECT_NEAR(step.positions.at({0, 0}), std::tanh(1.), 1e-15);
  EXPECT_NEAR(step.positions.at({1, 0}), 2. - std::tanh(1.), 1e-15);
  EXPECT_NEAR(step.features.at({1, 0}), -.5 * std::tanh(1.), 1e-15);
  EXPECT_THROW(nn::euclidean_graph_step(points, features, features), std::invalid_argument);
}
