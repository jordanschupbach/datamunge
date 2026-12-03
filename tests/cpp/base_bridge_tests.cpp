/// @file base_bridge_tests.cpp
/// @brief The C++ side of the C port: status to exception mapping, callback exceptions crossing
///        C frames, owned handles and C strings (include/datamunge/base/bridge.hpp).
#include <gtest/gtest.h>

#include <datamunge/base/bridge.hpp>

#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace b = datamunge::base;

// A C-style function taking a callback, as C API functions do.
extern "C" datamunge_status call_each(const int* values, size_t n, datamunge_status (*f)(int, void*), void* user) {
  for (size_t i = 0; i < n; ++i) DATAMUNGE_TRY(f(values[i], user));
  return DATAMUNGE_OK;
}

template <class F>
void for_each(const std::vector<int>& v, F&& f) {
  auto trampoline = [](int x, void* user) -> datamunge_status {
    return b::guard([&] { (*static_cast<F*>(user))(x); });
  };
  b::check(call_each(v.data(), v.size(), trampoline, &f));
}

struct CustomError : std::exception {
  const char* what() const noexcept override { return "custom"; }
};

int freed = 0;
struct Thing {
  int value;
};
void free_thing(Thing* t) {
  ++freed;
  delete t;
}
using ThingHandle = b::Handle<Thing, free_thing>;

TEST(BaseBridge, EveryStatusMapsToItsException) {
  datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bad %s", "x");
  try {
    b::check(DATAMUNGE_INVALID_ARGUMENT);
    FAIL();
  } catch (const std::invalid_argument& e) {
    EXPECT_STREQ(e.what(), "bad x");
  }
  EXPECT_THROW(b::check(DATAMUNGE_LENGTH_ERROR), std::length_error);
  EXPECT_THROW(b::check(DATAMUNGE_OUT_OF_RANGE), std::out_of_range);
  EXPECT_THROW(b::check(DATAMUNGE_OVERFLOW), std::overflow_error);
  EXPECT_THROW(b::check(DATAMUNGE_LOGIC_ERROR), std::logic_error);
  EXPECT_THROW(b::check(DATAMUNGE_NO_MEMORY), std::bad_alloc);
  EXPECT_THROW(b::check(DATAMUNGE_RUNTIME_ERROR), std::runtime_error);
  EXPECT_THROW(b::check(DATAMUNGE_IO_ERROR), std::runtime_error);
  EXPECT_THROW(b::check(DATAMUNGE_UNSUPPORTED), std::runtime_error);
  EXPECT_NO_THROW(b::check(DATAMUNGE_OK));
}

TEST(BaseBridge, CallbackExceptionsCrossTheCLayerUnchanged) {
  std::vector<int> seen;
  for_each({1, 2, 3}, [&](int x) { seen.push_back(x); });
  EXPECT_EQ(seen, (std::vector<int>{1, 2, 3}));

  seen.clear();
  EXPECT_THROW(for_each({1, 2, 3}, [&](int x) {
                 seen.push_back(x);
                 if (x == 2) throw CustomError();
               }),
               CustomError);
  EXPECT_EQ(seen, (std::vector<int>{1, 2}));  // the C loop stopped at the failure

  // Nothing is left pending for the next call.
  EXPECT_NO_THROW(b::check(DATAMUNGE_OK));
  EXPECT_THROW(for_each({5}, [](int) { throw std::out_of_range("five"); }), std::out_of_range);
}

TEST(BaseBridge, HandleOwnsAndMoves) {
  freed = 0;
  {
    ThingHandle a(new Thing{1});
    ThingHandle c(std::move(a));
    EXPECT_FALSE(a);
    EXPECT_EQ(c.get()->value, 1);
    c.reset(new Thing{2});
    EXPECT_EQ(freed, 1);
    ThingHandle d;
    d = std::move(c);
    Thing* raw = d.release();
    EXPECT_FALSE(d);
    free_thing(raw);
  }
  EXPECT_EQ(freed, 2);
}

TEST(BaseBridge, CStringsAndViews) {
  char* copy = nullptr;
  b::check(datamunge_text_dup(b::text(std::string_view("abcdef").substr(1, 3)), &copy));
  EXPECT_EQ(b::take_string(copy), "bcd");
  EXPECT_EQ(b::take_string(nullptr), "");
  std::vector<double> x{1, 2, 3};
  const auto v = b::cview(x);
  EXPECT_EQ(v.size, 3u);
  EXPECT_EQ(datamunge_cvec_f64_get(v, 2), 3.0);
}

} // namespace
