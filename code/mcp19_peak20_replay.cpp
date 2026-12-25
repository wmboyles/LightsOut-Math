// Optional C++20 accelerator for the exact block proof in mcp19_peak20_certificate.py.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {
using Word = std::uint64_t;
constexpr unsigned size = 1 << 13;

Word mix(Word x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

struct State { unsigned odd, negative, live; };

struct Half {
    int odd_count;
    std::vector<unsigned> odd, even;
    std::vector<State> states{{0, 0, 0}};
    std::vector<Word> sums;
    std::array<unsigned, size> odd_mask{}, even_mask{};

    Half(std::vector<unsigned> a, std::vector<unsigned> b)
        : odd_count(static_cast<int>(a.size())), odd(a), even(b) {
        for (unsigned j = 0; j < odd.size(); ++j) {
            std::size_t n = states.size();
            for (std::size_t i = 0; i < n; ++i) {
                auto s = states[i];
                s.odd |= 1u << j;
                states.push_back(s);
            }
        }
        for (unsigned j = 0; j < even.size(); ++j) {
            std::size_t n = states.size();
            for (unsigned negative = 0; negative < 2; ++negative) {
                for (std::size_t i = 0; i < n; ++i) {
                    auto s = states[i];
                    s.live |= 1u << j;
                    s.negative |= negative << j;
                    states.push_back(s);
                }
            }
        }
        sums.resize(states.size());
        for (unsigned y = 0; y < size; ++y) {
            for (unsigned j = 0; j < odd.size(); ++j)
                odd_mask[y] |= (std::popcount(y & odd[j]) & 1) << j;
            for (unsigned j = 0; j < even.size(); ++j)
                even_mask[y] |= (std::popcount(y & even[j]) & 1) << j;
        }
    }

    void fingerprints(const std::vector<unsigned>& high, const std::array<Word, size>& weights) {
        const auto coefficient = [&](const auto& masks, unsigned j) {
            Word a = 0;
            for (unsigned y : high) a += masks[y] >> j & 1 ? -weights[y] : weights[y];
            return a;
        };
        std::size_t n = 1;
        sums[0] = 0;
        for (unsigned j = 0; j < odd.size(); ++j, n *= 2) {
            Word a = coefficient(odd_mask, j);
            for (std::size_t i = 0; i < n; ++i) {
                sums[i + n] = sums[i] - a;
                sums[i] += a;
            }
        }
        for (unsigned j = 0; j < even.size(); ++j, n *= 3) {
            Word a = 2 * coefficient(even_mask, j);
            for (std::size_t i = 0; i < n; ++i) {
                sums[i + n] = sums[i] + a;
                sums[i + 2*n] = sums[i] - a;
            }
        }
    }

    int score(const State& s, unsigned y) const {
        return odd_count - 2*std::popcount(odd_mask[y] ^ s.odd) +
            2*std::popcount(s.live) - 4*std::popcount((even_mask[y] ^ s.negative) & s.live);
    }
};
}

int main() {
    unsigned n, m, count;
    if (!(std::cin >> n >> m >> count) || n != 19 || (m != 8 && m != 9)) return 2;
    std::vector<unsigned> odd(n), even(m), profiles(count);
    std::array<unsigned, size> masks;
    std::array<int, size> caps;
    for (auto& a : odd) std::cin >> a;
    for (auto& a : even) std::cin >> a;
    for (auto& a : profiles) std::cin >> a;
    for (auto& a : masks) std::cin >> a;
    for (auto& a : caps) std::cin >> a;
    if (!std::cin) return 2;
    Half left({odd.begin(), odd.begin() + 9}, {even.begin(), even.begin() + 4});
    Half right({odd.begin() + 9, odd.end()}, {even.begin() + 4, even.end()});
    const unsigned slots = std::bit_ceil(static_cast<unsigned>(left.sums.size() * 3));
    std::vector<unsigned> stamp(slots), head(slots), next(left.sums.size());
    std::vector<Word> keys(slots);
    std::array<Word, size> weights;
    for (unsigned y = 0; y < size; ++y) weights[y] = mix((Word(y) << 32) | 0x2a03b3cf);
    unsigned generation = 0;
    std::vector<unsigned> high;
    std::array<std::vector<unsigned>, 37> checks;
    for (unsigned p : profiles) {
        high.clear();
        for (auto& check : checks) check.clear();
        Word goal = 0;
        for (unsigned y = 0; y < size; ++y) {
            int cap = caps[y] + 2*(std::popcount(p ^ masks[y]) + std::popcount(y)) - 39;
            if (cap < 1) return 2;
            if (cap == 1) {
                high.push_back(y);
                goal += weights[y];
            } else if (cap < static_cast<int>(checks.size())) {
                checks[cap].push_back(y);
            }
        }
        left.fingerprints(high, weights);
        right.fingerprints(high, weights);
        ++generation;
        const auto slot_for = [&](Word key) {
            unsigned slot = static_cast<unsigned>(mix(key)) & (slots - 1);
            while (stamp[slot] == generation && keys[slot] != key) slot = (slot + 1) & (slots - 1);
            return slot;
        };
        for (unsigned j = 0; j < left.sums.size(); ++j) {
            unsigned slot = slot_for(left.sums[j]);
            next[j] = stamp[slot] == generation ? head[slot] : 0;
            head[slot] = j + 1;
            stamp[slot] = generation;
            keys[slot] = left.sums[j];
        }
        for (unsigned j = 0; j < right.sums.size(); ++j) {
            unsigned slot = slot_for(goal - right.sums[j]);
            if (stamp[slot] != generation) continue;
            for (unsigned k = head[slot]; k; k = next[k - 1]) {
                const auto f = [&](unsigned y) {
                    return left.score(left.states[k - 1], y) + right.score(right.states[j], y);
                };
                if (std::any_of(high.begin(), high.end(), [&](unsigned y) { return f(y) != 1; })) continue;
                bool passes = true;
                for (int cap = 3; cap < static_cast<int>(checks.size()) && passes; cap += 2)
                    passes = std::none_of(checks[cap].begin(), checks[cap].end(),
                                          [&](unsigned y) { return std::abs(f(y)) > cap; });
                if (passes) {
                    std::cerr << "Block extends projection " << p << '\n';
                    return 1;
                }
            }
        }
    }
    std::cout << "Excluded all " << count << " remaining projected profiles.\n";
}
