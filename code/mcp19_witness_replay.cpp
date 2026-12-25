// C++20 replay for the small-toggle check in search_mcp_witness.py.
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <string_view>
#include <vector>

namespace {
using Word = std::uint64_t;
template<int Cells>
using CellSet = std::array<Word, (Cells + 63) / 64>;
using Choice = std::array<int, 7>;

template<int cells>
struct Layer {
    std::vector<CellSet<cells>> pressed;
    std::array<std::vector<Word>, cells> columns;
    int words;

    Layer(int size, const std::array<unsigned, cells>& labels, const std::array<int, cells>& phases)
        : pressed(size), words((size + 63) / 64) {
        for (auto& column : columns) column.resize(words);
        for (int i = 0; i < size; ++i) {
            unsigned quiet;
            if (!(std::cin >> quiet) || quiet >= (1u << 16)) {
                std::cin.setstate(std::ios::failbit);
                return;
            }
            for (int j = 0; j < cells; ++j) {
                if ((std::popcount(quiet & labels[j]) & 1) != phases[j]) continue;
                pressed[i][j / 64] |= Word{1} << (j % 64);
                columns[j][i / 64] |= Word{1} << (i % 64);
            }
        }
    }

    template<std::size_t N>
    bool contains(const std::array<int, N>& indices) const {
        for (int i = 0; i < words; ++i) {
            Word hits = ~Word{0};
            for (int j : indices) hits &= columns[j][i];
            if (hits) return true;
        }
        return false;
    }
};

template<std::size_t N, int cells>
bool contains_subset(const Layer<cells>& layer, const Choice& chosen, int size) {
    std::array<int, N> subset{};
    const auto visit = [&](auto&& self, int first, std::size_t depth) -> bool {
        if (depth == N) return layer.contains(subset);
        for (int i = first; i <= size - static_cast<int>(N - depth); ++i) {
            subset[depth] = chosen[i];
            if (self(self, i + 1, depth + 1)) return true;
        }
        return false;
    };
    return visit(visit, 0, 0);
}

template<int Anchor, int cells>
bool escapes(const Layer<cells>& top, const Layer<cells>& next, const auto& allowed,
             Choice& chosen, const std::vector<Word>& pair) {
    CellSet<cells> possible = allowed[chosen[0]];
    for (std::size_t w = 0; w < possible.size(); ++w) {
        possible[w] &= allowed[chosen[1]][w];
        if constexpr (Anchor == 3) possible[w] &= allowed[chosen[2]][w];
    }
    bool present = false;
    // An extension cell must be absent from every shortest solution pressing the anchor.
    for (int i = 0; i < top.words; ++i) {
        Word hits = pair[i];
        if constexpr (Anchor == 3) hits &= top.columns[chosen[2]][i];
        while (hits) {
            present = true;
            const auto& row = top.pressed[64*i + std::countr_zero(hits)];
            int count = 0;
            for (std::size_t w = 0; w < possible.size(); ++w) {
                possible[w] &= ~row[w];
                count += std::popcount(possible[w]);
            }
            if (count <= Anchor) return false;
            hits &= hits - 1;
        }
    }
    if (!present) return false;
    std::array<int, cells> extensions{};
    int length = 0;
    for (int j = 0; j < cells; ++j) {
        if (possible[j / 64] >> (j % 64) & 1) extensions[length++] = j;
    }
    const auto visit = [&](auto&& self, int start, int size) -> bool {
        if (size == 2*Anchor + 1) {
            if constexpr (Anchor == 3) return !next.words || !contains_subset<6>(next, chosen, size);
            return true;
        }
        for (int i = start; i <= length - (2*Anchor + 1 - size); ++i) {
            chosen[size] = extensions[i];
            if (!contains_subset<Anchor+1>(top, chosen, size + 1)
                && self(self, i + 1, size + 1)) return true;
        }
        return false;
    };
    return visit(visit, 0, Anchor);
}
template<int cells>
int check(int expected_first, int expected_second, int radius) {
    int first, second;
    if (!(std::cin >> first >> second) || first != expected_first || second != expected_second) return 2;
    std::array<unsigned, cells> labels;
    std::array<int, cells> phases;
    for (int j = 0; j < cells; ++j) {
        if (!(std::cin >> labels[j] >> phases[j]) || !labels[j] || labels[j] >= (1u << 16)
            || (phases[j] != 0 && phases[j] != 1)) return 2;
    }
    const Layer<cells> top(first, labels, phases), next(second, labels, phases);
    if (!std::cin) return 2;
    std::array<CellSet<cells>, cells> allowed{};
    for (int i = 0; i < cells; ++i) {
        for (int j = 0; j < i; ++j) {
            if (labels[i] == labels[j] && phases[i] != phases[j]) continue;
            if (!top.contains(std::array{i, j})) {
                std::cerr << "A noncomplementary pair is missing from the shortest solutions.\n";
                return 1;
            }
            allowed[i][j / 64] |= Word{1} << (j % 64);
            allowed[j][i / 64] |= Word{1} << (i % 64);
        }
    }
    std::vector<Word> pair(top.words);
    for (int i = 0; i < cells; ++i) {
        for (int j = i + 1; j < cells; ++j) {
            for (int w = 0; w < top.words; ++w) pair[w] = top.columns[i][w] & top.columns[j][w];
            Choice chosen{i, j};
            if (escapes<2>(top, next, allowed, chosen, pair)) {
                std::cerr << "Five toggles escaped the first layer.\n";
                return 1;
            }
            for (int k = j + 1; k < cells; ++k) {
                chosen[2] = k;
                if (escapes<3>(top, next, allowed, chosen, pair)) {
                    std::cerr << "Seven toggles escaped both layers.\n";
                    return 1;
                }
            }
        }
    }
    std::cout << "Every set of up to eight toggles leaves a solution of at most " << radius << " clicks.\n";
    return 0;
}
}

int main(int argc, char** argv) {
    if (argc == 1) return check<360>(1234, 4937, 165);
    if (argc == 2 && std::string_view(argv[1]) == "23") return check<296>(2562, 0, 261);
    return 2;
}
