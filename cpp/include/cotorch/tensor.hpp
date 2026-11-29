#pragma once

#include <memory>
#include <vector>

class Tensor {
public:
  // ---------- construction ----------
  Tensor(std::vector<int> dims);

  // ---------- views ----------
  Tensor transpose(int dim1 = -1, int dim2 = -2) const;

  // ---------- layout ----------
  Tensor contiguous() const;
  bool is_contiguous() const;

  // ---------- size ----------
  int numel() const;
  int numel(std::vector<int> dims) const;

  // ---------- element access ----------
  float operator()(std::vector<int> idx) const; // read
  float &operator()(std::vector<int> idx);      // write

  // ---------- getters ----------
  std::vector<int> shape() const;
  std::vector<int> strides() const;
  int offset() const;
  int ndim() const;

private:
  // ---------- data ----------
  std::shared_ptr<std::vector<float>> memory_;
  std::vector<int> shape_;
  std::vector<int> stride_;
  int ndim_;
  int offset_;

  // ---------- view constructor ----------
  Tensor(std::shared_ptr<std::vector<float>> memory, std::vector<int> shape,
         std::vector<int> stride, int ndim, int offset = 0);

  // ---------- helpers ----------
  std::vector<int> ideal_strides() const;
  std::vector<int> ideal_strides(std::vector<int> dims) const;
  std::vector<int> unravel(int pos) const;
  int flat_index(std::vector<int> idx) const;
};
