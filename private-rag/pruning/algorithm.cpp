#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

constexpr int block_size = 128;
using Candidate = std::pair<double, int>;

std::vector<double> read_matrix(const char* path, std::size_t count) {
    std::ifstream input(path, std::ios::binary);
    std::vector<double> values(count);
    const auto bytes = static_cast<std::streamsize>(count * sizeof(double));
    if (!input.read(reinterpret_cast<char*>(values.data()), bytes) ||
        input.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("Incorrect input matrix length.");
    }
    return values;
}

void select_mask(
    const std::vector<double>& w,
    const std::vector<double>& u,
    int rows,
    int cols,
    int start,
    int width,
    double sparsity,
    bool two_of_four,
    std::vector<unsigned char>& keep
) {
    // Eq. 3 ranks the current weights by (w / Ujj)^2. The absolute
    // quotient has the same ordering and avoids an extra multiplication.
    // Index is the tie-breaker, so the mask is reproducible.
    auto score = [&](int row, int col) {
        return std::abs(w[row * cols + col] / u[col * cols + col]);
    };
    if (two_of_four) {
        // Section 3.3 selects two weights independently in each row's
        // group of four. Re-evaluate the mask after the previous group.
        for (int row = 0; row < rows; ++row) {
            Candidate group[4];
            for (int i = 0; i < 4; ++i) {
                group[i] = {score(row, start + i), i};
            }
            std::sort(std::begin(group), std::end(group));
            keep[row * 4 + group[0].second] = 0;
            keep[row * 4 + group[1].second] = 0;
        }
        return;
    }

    // Algorithm 1 pools candidates across all rows in the current
    // column block, so different rows may get different sparsity.
    const int count = rows * width;
    const int drop = static_cast<int>(sparsity * count);
    std::vector<Candidate> candidates(count);
    for (int row = 0; row < rows; ++row) {
        for (int i = 0; i < width; ++i) {
            const int index = row * width + i;
            candidates[index] = {score(row, start + i), index};
        }
    }
    std::nth_element(candidates.begin(), candidates.begin() + drop, candidates.end());
    for (int i = 0; i < drop; ++i) {
        keep[candidates[i].second] = 0;
    }
}

void prune(std::vector<double>& w, const std::vector<double>& u, int rows, int cols,
           double sparsity, bool two_of_four) {
    const int mask_width = two_of_four ? 4 : block_size;
    for (int start = 0; start < cols; start += block_size) {
        const int end = std::min(start + block_size, cols);
        const int width = end - start;
        std::vector<double> errors(rows * width);
        const int group_width = std::min(mask_width, width);
        std::vector<unsigned char> keep(rows * group_width);

        for (int j = start; j < end; ++j) {
            if ((j - start) % group_width == 0) {
                std::fill(keep.begin(), keep.end(), 1);
                select_mask(w, u, rows, cols, j, group_width, sparsity, two_of_four, keep);
            }
            for (int row = 0; row < rows; ++row) {
                const bool preserve = keep[row * group_width + (j - start) % group_width];
                double* weight = w.data() + row * cols;
                const double error = preserve ? 0.0 : weight[j] / u[j * cols + j];
                errors[row * width + j - start] = error;
                if (!preserve) {
                    // This is the current column update, with its zero
                    // written exactly so it survives the FP16 export.
                    weight[j] = 0.0;
                    for (int k = j + 1; k < end; ++k) {
                        weight[k] -= error * u[j * cols + k];
                    }
                }
            }
        }

        // The paper defers the update beyond the block. Accelerate
        // applies W[:, end:] -= E * U[start:end, end:] in one multiply.
        if (end < cols) {
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, cols - end, width,
                        -1.0, errors.data(), width, u.data() + start * cols + end, cols,
                        1.0, w.data() + end, cols);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        // The Python runner supplies U = chol((XX^T + lambda I)^-1)^T.
        // Keeping file handling there lets this executable focus on the sweep.
        if (argc != 8) {
            throw std::invalid_argument("Expected rows columns sparsity pattern W U output.");
        }
        const int rows = std::stoi(argv[1]);
        const int cols = std::stoi(argv[2]);
        const double sparsity = std::stod(argv[3]);
        const std::string_view pattern = argv[4];
        const bool two_of_four = pattern == "2:4";
        if (rows <= 0 || cols <= 0 || rows > 8192 || cols > 4096 ||
            !(sparsity >= 0.0 && sparsity < 1.0) ||
            (pattern != "unstructured" && !two_of_four) ||
            (two_of_four && (cols % 4 != 0 || sparsity != 0.5))) {
            throw std::invalid_argument("Invalid matrix shape, sparsity, or mask pattern.");
        }
        auto w = read_matrix(argv[5], static_cast<std::size_t>(rows) * cols);
        const auto u = read_matrix(argv[6], static_cast<std::size_t>(cols) * cols);
        prune(w, u, rows, cols, sparsity, two_of_four);
        std::ofstream out(argv[7], std::ios::binary);
        out.write(reinterpret_cast<const char*>(w.data()),
                  static_cast<std::streamsize>(w.size() * sizeof(double)));
        out.close();
        if (!out) {
            throw std::runtime_error("Could not write the reconstructed matrix.");
        }
    } catch (const std::exception& error) {
        std::cerr << "SparseGPT: " << error.what() << '\n';
        return 1;
    }
}
