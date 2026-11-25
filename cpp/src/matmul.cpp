#include "cotorch/matmul.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

// ======================= Reusable Methods
// ============================================

void validate_matmul_inputs(const Matrix &a, const Matrix &b) {
  // Check for empty matrices or rows
  if (a.empty() || b.empty() || a[0].empty() || b[0].empty()) {
    throw std::invalid_argument("Matrices cannot be empty");
  }
  // Check for irregular matrices
  for (const auto &row : a) {
    if (row.size() != a[0].size())
      throw std::invalid_argument("Matrix A is irregular");
  }
  for (const auto &row : b) {
    if (row.size() != b[0].size())
      throw std::invalid_argument("Matrix B is irregular");
  }
  // Check for matrix dimension mismatch
  if (a[0].size() != b.size()) {
    throw std::invalid_argument(
        "Matrix dimensions aren't suitable for multiplication");
  }
}

Matrix allocate(const Matrix &a, const Matrix &b) {
  Matrix x(a.size(), std::vector<float>(b[0].size(), 0.0f));
  return x;
}

void initialize(Matrix &x) {
  //
}

// ========================= Actual multiplication methods
// =============================

void naive(const Matrix &a, const Matrix &b, Matrix &x,
           const KernelOptions &) { // TODO rename to naive
  for (std::size_t i = 0; i < a.size(); i++) {
    for (std::size_t j = 0; j < b[0].size(); j++) {
      for (std::size_t k = 0; k < a[i].size(); k++) {
        x[i][j] += a[i][k] * b[k][j];
      }
    }
  }
}

void ikj(const Matrix &a, const Matrix &b, Matrix &x, const KernelOptions &) {
  for (std::size_t i = 0; i < a.size(); i++) {
    for (std::size_t k = 0; k < a[i].size(); k++) {
      for (std::size_t j = 0; j < b[0].size(); j++) {
        x[i][j] += a[i][k] * b[k][j];
      }
    }
  }
}

void tiling_kernel(const Matrix &a, const Matrix &b, Matrix &x, std::size_t bs,
                   std::size_t ii, std::size_t kk, std::size_t jj) {
  for (std::size_t i = ii; i < std::min(a.size(), ii + bs); i++) {
    for (std::size_t k = kk; k < std::min(a[0].size(), kk + bs); k++) {
      for (std::size_t j = jj; j < std::min(x[0].size(), jj + bs); j++) {
        x[i][j] += a[i][k] * b[k][j];
      }
    }
  }
}

void cache_blocking(const Matrix &a, const Matrix &b, Matrix &x,
                    const KernelOptions &opts) {
  const std::size_t bs = opts.block_size;
  if (bs == 0) {
    throw std::invalid_argument("Block size must be positive");
  }
  for (std::size_t ii = 0; ii < a.size(); ii += bs) {
    for (std::size_t kk = 0; kk < a[0].size(); kk += bs) {
      for (std::size_t jj = 0; jj < x[0].size(); jj += bs) {
        tiling_kernel(a, b, x, bs, ii, kk, jj);
      }
    }
  }
}

// ========================== Kernel rerouting
//===========================================

namespace internal {
void dispatch(Kernel kernel, const Matrix &a, const Matrix &b, Matrix &x,
              const KernelOptions &opts) {
  // One case per line of kernels.def.
  switch (kernel) {
#define COTORCH_KERNEL(name, function)                                         \
  case Kernel::name:                                                           \
    function(a, b, x, opts);                                                   \
    break;
#include "cotorch/kernels.def"
#undef COTORCH_KERNEL
  default:
    throw std::invalid_argument("Unknown Kernel");
  }
}
} // namespace internal

// ========================== Wrapper functions
// ========================================

Matrix matmul(const Matrix &a, const Matrix &b) {
  validate_matmul_inputs(a, b);

  Matrix x = allocate(a, b);
  initialize(x);
  ikj(a, b, x, KernelOptions{});

  return x;
}

std::tuple<Matrix, std::unordered_map<std::string, double>>
benchmark_matmul(const Matrix &a, const Matrix &b, Kernel kernel) {
  validate_matmul_inputs(a, b);

  std::unordered_map<std::string, double> times;

  auto start = std::chrono::steady_clock::now();
  Matrix x = allocate(a, b);
  auto end = std::chrono::steady_clock::now();
  times["allocation"] =
      std::chrono::duration<double, std::milli>(end - start).count();

  start = std::chrono::steady_clock::now();
  initialize(x);
  end = std::chrono::steady_clock::now();
  times["initialization"] =
      std::chrono::duration<double, std::milli>(end - start).count();

  start = std::chrono::steady_clock::now();
  internal::dispatch(kernel, a, b, x, KernelOptions{});
  end = std::chrono::steady_clock::now();
  times["multiplication"] =
      std::chrono::duration<double, std::milli>(end - start).count();

  return std::tuple(x, times);
}
