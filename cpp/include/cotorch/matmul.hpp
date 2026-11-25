#pragma once

#include <cstddef>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

// Generated from kernels.def: one enumerator per registered kernel.
enum class Kernel {
#define COTORCH_KERNEL(name, function) name,
#include "cotorch/kernels.def"
#undef COTORCH_KERNEL
};

// Tuning knobs shared by every kernel. Kernels ignore fields they don't use.
struct KernelOptions {
  std::size_t block_size = 64;
};

using Matrix = std::vector<std::vector<float>>;

Matrix matmul(const Matrix &a, const Matrix &b);

std::tuple<Matrix, std::unordered_map<std::string, double>>
benchmark_matmul(const Matrix &a, const Matrix &b, Kernel kernel);
