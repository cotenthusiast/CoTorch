// Tests for cotorch::Tensor. Plain executable, no framework: exit non-zero on
// failure.
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <iterator>
#include <stdexcept>
#include <vector>

#include "cotorch/tensor.hpp"

// 0. Helpers

// TODO check value is hard coded to shape = {2, 3}
static bool check_value(Tensor t, float value) {
  for (int i = 0; i < 2; i++) {
    for (int j = 0; j < 3; j++) {
      if (t({i, j}) != value) {
        return false;
      }
    }
  }
  return true;
}

static bool check_zeros(Tensor t) { return check_value(t, 0); }

/*
1. Construction (a {2, 3} tensor)

numel() == 6
shape() == {2, 3}
strides() == {3, 1}
offset() == 0
ndim() == 2
every element is 0
*/

static bool test_construction() {
  std::vector<int> expected_shape = {2, 3};
  std::vector<int> expected_stride = {3, 1};
  Tensor t = Tensor({2, 3});
  if (t.numel() != 6) {
    return false;
  }
  if (t.shape() != expected_shape) {
    return false;
  }
  if (t.stride() != expected_stride) {
    return false;
  }
  if (t.offset() != 0) {
    return false;
  }
  if (t.ndim() != 2) {
    return false;
  }
  return check_zeros(t);
}

/*
2. Factories

zeros({2, 3}): every element is 0
ones({2, 3}): every element is 1
full({2, 2}, 2.5f): every element is 2.5
arange(5): shape {5}, values 0, 1, 2, 3, 4
from_data({1, 2, 3, 4, 5, 6}, {2, 3}): t({0, 0}) == 1, t({0, 2}) == 3, t({1, 0})
== 4, t({1, 2}) == 6 from_data with 5 values for shape {2, 3} throws (use
try/catch, and fail if nothing was thrown)
*/
static bool test_factories() {
  std::vector<int> shape = {2, 3};
  std::vector<int> arange_shape = {5};
  Tensor zeros = Tensor::zeros(shape);
  Tensor ones = Tensor::ones(shape);
  Tensor full = Tensor::full(shape, 2.5f);
  Tensor arange = Tensor::arange(5);
  Tensor from_data = Tensor::from_data({1, 2, 3, 4, 5, 6}, shape);
  // TODO add exception handling for mismatch between shpae annnd data supplied,
  // and test for it here

  if (!(check_zeros(zeros))) {
    return false;
  }
  if (!(check_value(ones, 1))) {
    return false;
  }
  if (!(check_value(full, 2.5f))) {
    return false;
  }
  for (int i = 0; i < 5; i++) {
    if (arange({i}) != i) {
      return false;
    }
  }
  if (arange.shape() != arange_shape) {
    return false;
  }
  for (int i = 0; i < 2; i++) {
    for (int j = 0; j < 3; j++) {
      if (from_data({i, j}) != (i * 3 + j + 1)) {
        return false;
      }
    }
  }
  return true;
}

/*
3. Element access

write t({1, 2}) = 5.0f, then read back 5
*/
static bool test_element_access() {
  Tensor t = Tensor({2, 3});
  t({1, 2}) = 5.0f;
  if (t({1, 2}) != 5) {
    return false;
  }
  for (int i = 0; i < 2; i++) {
    for (int j = 0; j < 3; j++) {
      if (!(i == 1 && j == 2) && t({i, j}) != 0) {
        return false;
      }
    }
  }
  return true;
}

/*
4. Transpose

a {2, 3} tensor transposed has shape {3, 2} and strides {1, 3}
transpose() with the defaults gives the same shape and strides as transpose(0,
1) on a 2-D tensor shared memory: write through the transposed tensor at {2, 1},
then check the original at {1, 2} has the same value
*/
static bool test_transposition() {
  std::vector<int> expected_shape = {3, 2};
  std::vector<int> expected_stride = {1, 3};

  Tensor t = Tensor({2, 3});
  Tensor transposed = t.transpose();
  if (transposed.shape() != expected_shape) {
    return false;
  }
  if (transposed.stride() != expected_stride) {
    return false;
  }
  transposed({2, 1}) = 5.0f;
  if (t({1, 2}) != 5.0f) {
    return false;
  }
  if (t.transpose().shape() != t.transpose(0, 1).shape()) {
    return false;
  }
  return true;
}

/*
5. Contiguous

the transposed tensor's is_contiguous() is false
after contiguous(), is_contiguous() is true and the strides are {2, 1}
starting from from_data({1, …, 6}, {2, 3}), transpose then contiguous() reads 1,
4, 2, 5, 3, 6 in logical order it's a copy: writing to the contiguous result
doesn't change the original
*/

static bool test_contiguous() {
  Tensor t = Tensor::from_data({1, 2, 3, 4, 5, 6}, {2, 3});
  std::vector<float> new_order = {1, 4, 2, 5, 3, 6};
  Tensor transposed = t.transpose();
  if (transposed.is_contiguous()) {
    return false;
  }
  Tensor contiguous = transposed.contiguous();
  if (!contiguous.is_contiguous()) {
    return false;
  }
  if (contiguous.stride() != std::vector<int>{2, 1}) {
    return false;
  }

  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 2; j++) {
      if (contiguous({i, j}) != new_order[i * 2 + j]) {
        return false;
      }
    }
  }

  contiguous({2, 1}) = 7.0f;
  if (t({1, 2}) == 7.0f) {
    return false;
  }
  return true;
}

/*
6. fill

t.fill(2.0f) sets every element to 2
fill returns the same tensor (chaining works, e.g. t.fill(1.0f) then reading
through the returned reference)
*/
static bool test_fill() {
  Tensor t = Tensor({2, 3});
  if (!check_zeros(t)) {
    return false;
  }
  Tensor &ref = t.fill(2.0f);
  if (!check_value(t, 2.0f)) {
    return false;
  }
  if (&ref != &t) {
    return false;
  }
  return true;
}

/*
7. Random factories

same seed gives identical values (rand and randn)
different seeds give different values (rand and randn)
rand({.}, 2, 5): every value in [2, 5)
randn on 10,000 elements: mean within 0.1 of 0
*/
static bool same_values(const Tensor &a, const Tensor &b, int rows, int cols) {
  for (int i = 0; i < rows; i++) {
    for (int j = 0; j < cols; j++) {
      if (a({i, j}) != b({i, j})) {
        return false;
      }
    }
  }
  return true;
}

static bool test_random_same_seed() {
  Tensor::manual_seed(0);
  Tensor r1 = Tensor::rand({2, 3});
  Tensor::manual_seed(0);
  Tensor r2 = Tensor::rand({2, 3});
  if (!same_values(r1, r2, 2, 3)) {
    return false;
  }
  Tensor::manual_seed(0);
  Tensor n1 = Tensor::randn({2, 3});
  Tensor::manual_seed(0);
  Tensor n2 = Tensor::randn({2, 3});
  return same_values(n1, n2, 2, 3);
}

static bool test_random_different_seed() {
  Tensor::manual_seed(0);
  Tensor r1 = Tensor::rand({2, 3});
  Tensor::manual_seed(1);
  Tensor r2 = Tensor::rand({2, 3});
  if (same_values(r1, r2, 2, 3)) {
    return false;
  }
  Tensor::manual_seed(0);
  Tensor n1 = Tensor::randn({2, 3});
  Tensor::manual_seed(1);
  Tensor n2 = Tensor::randn({2, 3});
  return !same_values(n1, n2, 2, 3);
}

static bool test_rand_range() {
  Tensor::manual_seed(0);
  Tensor t = Tensor::rand({100, 100}, 2.0f, 5.0f);
  for (int i = 0; i < 100; i++) {
    for (int j = 0; j < 100; j++) {
      float v = t({i, j});
      if (v < 2.0f || v >= 5.0f) {
        return false;
      }
    }
  }
  return true;
}

static bool test_randn_mean() {
  Tensor::manual_seed(0);
  Tensor t = Tensor::randn({100, 100});
  double sum = 0.0;
  for (int i = 0; i < 100; i++) {
    for (int j = 0; j < 100; j++) {
      sum += t({i, j});
    }
  }
  return std::fabs(sum / 10000.0) <= 0.1;
}

// main
int main() {
  // Run the individual tests
  struct Test {
    const char *name;
    bool (*run)();
  };
  const Test tests[] = {
      {"test_construction", test_construction},
      {"test_factories", test_factories},
      {"test_element_access", test_element_access},
      {"test_transposition", test_transposition},
      {"test_contiguous", test_contiguous},
      {"test_fill", test_fill},
      {"test_random_same_seed", test_random_same_seed},
      {"test_random_different_seed", test_random_different_seed},
      {"test_rand_range", test_rand_range},
      {"test_randn_mean", test_randn_mean},
  };
  int failures = 0;
  for (const Test &test : tests) {
    bool passed = false;
    try {
      passed = test.run();
    } catch (const std::exception &e) {
      std::fprintf(stderr, "%s threw unexpectedly: %s\n", test.name, e.what());
    }
    std::printf("%s: %s\n", test.name, passed ? "PASS" : "FAIL");
    if (!passed)
      failures++;
  }

  // Return 1 if any failed
  // Otherwise return 0
  return failures == 0 ? 0 : 1;
}
