#include "cotorch/matmul.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

PYBIND11_MODULE(_core, m) {
  m.def("matmul", &matmul);
  m.def("benchmark_matmul", &benchmark_matmul);

  // One .value() per line of kernels.def.
  py::enum_<Kernel> kernel(m, "Kernel");
#define COTORCH_KERNEL(name, function) kernel.value(#name, Kernel::name);
#include "cotorch/kernels.def"
#undef COTORCH_KERNEL

  // Lets Python record the block size it ran with, without hard-coding 64.
  m.attr("DEFAULT_BLOCK_SIZE") = KernelOptions{}.block_size;
}
