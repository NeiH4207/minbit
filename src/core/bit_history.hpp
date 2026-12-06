#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <vector>

#include "simd.hpp"

namespace minbit {

// Mathematically constructed, strictly 0/1-symmetric 256-state adaptive bit-history FSM.
//
// Each state summarizes the recent bit history (n0, n1, recency) observed in a context:
//   - States 0..14   : exact short histories of length 0..3 ("", "0", "1", ..., "111")
//   - States 15..66  : pure runs of 0s and 1s of length 4..29
//   - States 67..142 : small & asymmetric mixed histories WITH recency (last_bit)
//   - States 143..255: medium/large stationary-accurate mixed histories (n0, n1)
//
// Key properties:
//   1. Non-stationary break discount: breaking a pure run discounts the stale count so
//      the predictor adapts rapidly to regime shifts.
//   2. Stationary convergence: mixed streams grow up to total count ~48 before smooth
//      rescaling, allowing accurate modeling of arbitrary stationary probabilities.
//   3. Exact 0/1 symmetry: next[s][1] == dual[next[dual[s]][0]] for all s in 0..255.
class BitHistoryTable {
public:
    static const BitHistoryTable& instance() noexcept {
        static const BitHistoryTable inst;
        return inst;
    }

    inline uint8_t next(uint8_t state, int bit) const noexcept {
        return nex_[bit & 1][state];
    }

    inline const uint8_t* next_table(int bit) const noexcept {
        return nex_[bit & 1].data();
    }

    // Initial 12-bit probability prior P(bit == 1 | state) in [1..4095].
    inline uint16_t init_prob(uint8_t state) const noexcept {
        return init_p_[state];
    }

    // Coarse 3-bit state class (0..7) for meta-contexts.
    inline uint8_t state_class(uint8_t state) const noexcept {
        return state_class_[state];
    }

    // Mirror state under bit inversion (0 <-> 1).
    inline uint8_t dual(uint8_t state) const noexcept {
        return dual_[state];
    }

    // Priority score used for cache-line slot replacement (higher = more valuable history).
    inline uint8_t priority(uint8_t state) const noexcept {
        return priority_[state];
    }

private:
    struct StateDesc {
        int n0 = 0;
        int n1 = 0;
        int len = 0;       // exact length for states 0..14, else 0
        int bits = 0;      // exact bit pattern for states 0..14
        bool has_last = false;
        int last = 0;
    };

    std::array<std::array<uint8_t, 256>, 2> nex_{};
    std::array<uint16_t, 256> init_p_{};
    std::array<uint8_t, 256> state_class_{};
    std::array<uint8_t, 256> dual_{};
    std::array<uint8_t, 256> priority_{};

    BitHistoryTable() noexcept {
        std::vector<StateDesc> st;
        st.reserve(256);

        // 1. Exact histories of length 0..3 (15 states: indices 0..14).
        st.push_back({0, 0, 0, 0, false, 0});  // id 0: ""
        for (int len = 1; len <= 3; ++len) {
            for (int bits = 0; bits < (1 << len); ++bits) {
                int c1 = std::popcount(static_cast<unsigned>(bits));
                int c0 = len - c1;
                st.push_back({c0, c1, len, bits, true, bits & 1});
            }
        }

        // 2. Pure runs of 0s and 1s of length 4..29 (52 states: indices 15..66).
        const int pure0_start = static_cast<int>(st.size());  // 15
        for (int r = 4; r <= 29; ++r) {
            st.push_back({r, 0, 0, 0, true, 0});
        }
        const int pure1_start = static_cast<int>(st.size());  // 41
        for (int r = 4; r <= 29; ++r) {
            st.push_back({0, r, 0, 0, true, 1});
        }

        // 3. Small mixed states WITH recency (last_bit) (44 + 32 = 76 states: 67..142).
        for (int n0 = 1; n0 <= 5; ++n0) {
            for (int n1 = 1; n1 <= 5; ++n1) {
                if (n0 + n1 < 4) continue;
                st.push_back({n0, n1, 0, 0, true, 0});
                st.push_back({n0, n1, 0, 0, true, 1});
            }
        }
        static constexpr int asym_b[] = {6, 7, 8, 9, 10, 12, 15, 20};
        for (int b : asym_b) {
            st.push_back({1, b, 0, 0, true, 0});
            st.push_back({1, b, 0, 0, true, 1});
            st.push_back({b, 1, 0, 0, true, 0});
            st.push_back({b, 1, 0, 0, true, 1});
        }

        // 4. General medium/large mixed states (113 states: 143..255).
        static constexpr int diag_k[] = {6, 7, 8, 10, 12, 15, 19, 24, 30};
        for (int k : diag_k) {
            st.push_back({k, k, 0, 0, false, 0});
        }

        auto add_pair = [&](int a, int b) {
            st.push_back({a, b, 0, 0, false, 0});
            st.push_back({b, a, 0, 0, false, 0});
        };
        for (int b : {26, 34}) add_pair(1, b);
        for (int b : {6, 7, 8, 9, 11, 13, 16, 20, 25, 32}) add_pair(2, b);
        for (int b : {6, 7, 8, 10, 12, 15, 19, 24, 30}) add_pair(3, b);
        for (int b : {6, 7, 8, 10, 12, 15, 19, 24, 30}) add_pair(4, b);
        for (int b : {6, 7, 9, 11, 14, 18, 23, 29}) add_pair(5, b);
        for (int b : {8, 10, 13, 17, 22}) add_pair(6, b);
        for (int b : {9, 12, 16, 21}) add_pair(7, b);
        for (int b : {12, 16, 21}) add_pair(9, b);
        for (int b : {16, 22}) add_pair(12, b);

        // Exactly 256 states constructed.
        // Build exact dual mapping (bit-inversion mirror).
        for (int i = 0; i < 256; ++i) {
            const auto& d = st[i];
            int match = i;
            for (int j = 0; j < 256; ++j) {
                const auto& o = st[j];
                if (d.len > 0 || o.len > 0) {
                    if (d.len == o.len) {
                        int mask = (1 << d.len) - 1;
                        if ((d.bits ^ mask) == o.bits) {
                            match = j;
                            break;
                        }
                    }
                } else {
                    if (d.n0 == o.n1 && d.n1 == o.n0 && d.has_last == o.has_last &&
                        (!d.has_last || d.last == (1 - o.last))) {
                        match = j;
                        break;
                    }
                }
            }
            dual_[i] = static_cast<uint8_t>(match);
        }

        // Helper: find best mixed target state for (tn0, tn1, tlast).
        auto find_best_state = [&](double tn0, double tn1, int tlast) -> uint8_t {
            if (tn1 <= 0.0) {
                int r = std::clamp(static_cast<int>(det_round(tn0)), 4, 29);
                return static_cast<uint8_t>(pure0_start + (r - 4));
            }
            if (tn0 <= 0.0) {
                int r = std::clamp(static_cast<int>(det_round(tn1)), 4, 29);
                return static_cast<uint8_t>(pure1_start + (r - 4));
            }

            const double tsum = tn0 + tn1;
            const double tp = tn1 / tsum;
            const double tlog = det_log(tsum);

            int best_id = 67;
            double best_cost = 1e18;
            for (int j = 67; j < 256; ++j) {
                const auto& cand = st[j];
                const double csum = static_cast<double>(cand.n0 + cand.n1);
                const double cp = static_cast<double>(cand.n1) / csum;
                const double clog = det_log(csum);

                double dp = cp - tp;
                double ds = clog - tlog;
                double cost = 6.0 * dp * dp + 0.45 * ds * ds;

                if (cand.has_last) {
                    if (cand.last != tlast) {
                        cost += 0.30;  // Strong preference for matching recency bit
                    }
                } else if (tsum <= 10.0) {
                    cost += 0.08;  // Prefer recency-aware states at low counts
                }

                if (cost < best_cost) {
                    best_cost = cost;
                    best_id = j;
                }
            }
            return static_cast<uint8_t>(best_id);
        };

        // Compute bit == 0 transitions for every state.
        for (int i = 0; i < 256; ++i) {
            const auto& d = st[i];
            if (i == 0) {
                nex_[0][i] = 1;  // "0"
                continue;
            }
            if (d.len > 0 && d.len < 3) {
                int nlen = d.len + 1;
                int nbits = (d.bits << 1) | 0;
                int base = (nlen == 2) ? 3 : 7;
                nex_[0][i] = static_cast<uint8_t>(base + nbits);
                continue;
            }

            double tn0 = static_cast<double>(d.n0) + 1.0;
            double tn1 = static_cast<double>(d.n1);

            // Adaptive non-stationary discounting when breaking a strong opposing streak:
            if (d.n0 == 0 && d.n1 >= 2) {
                if (d.n1 >= 4) {
                    tn1 = std::floor(0.5 * static_cast<double>(d.n1) + 1.5);
                }
            } else if (d.n0 == 1 && d.n1 >= 6) {
                tn1 = std::floor(0.68 * static_cast<double>(d.n1) + 1.0);
            }

            // Smooth ceiling rescaling for large mixed counts:
            if (tn1 > 0.0 && (tn0 + tn1) > 46.0) {
                double scale = 42.0 / (tn0 + tn1);
                tn0 = std::max(1.0, tn0 * scale);
                tn1 = std::max(1.0, tn1 * scale);
            }

            nex_[0][i] = find_best_state(tn0, tn1, 0);
        }

        // Enforce exact 0/1 symmetry for bit == 1 transitions!
        for (int i = 0; i < 256; ++i) {
            nex_[1][i] = dual_[nex_[0][dual_[i]]];
        }

        // Compute initial probabilities, state classes, and cache replacement priority.
        for (int i = 0; i < 256; ++i) {
            const auto& d = st[i];
            if (i == 0) {
                init_p_[i] = 2048;
                state_class_[i] = 0;
                priority_[i] = 0;
                continue;
            }

            // Jeffreys prior with mild recency bias
            double p = (static_cast<double>(d.n1) + 0.45) /
                       (static_cast<double>(d.n0 + d.n1) + 0.90);
            if (d.has_last && d.n0 > 0 && d.n1 > 0) {
                double boost = 0.04 / (1.0 + 0.15 * static_cast<double>(d.n0 + d.n1));
                p += (d.last ? boost : -boost);
            }
            int p12 = static_cast<int>(det_round(p * 4096.0));
            init_p_[i] = static_cast<uint16_t>(std::clamp(p12, 1, 4095));

            // 8 coarse semantic classes for mixer contexts
            int total = d.n0 + d.n1;
            if (d.n1 == 0) {
                state_class_[i] = (d.n0 >= 5) ? 1 : 2;  // strong vs mild 0-run
            } else if (d.n0 == 0) {
                state_class_[i] = (d.n1 >= 5) ? 3 : 4;  // strong vs mild 1-run
            } else if (d.n0 > d.n1 * 2) {
                state_class_[i] = 5;  // 0-leaning mixed
            } else if (d.n1 > d.n0 * 2) {
                state_class_[i] = 6;  // 1-leaning mixed
            } else {
                state_class_[i] = 7;  // balanced mixed
            }

            priority_[i] = static_cast<uint8_t>(std::min(255, total * 4 + (d.n0 == 0 || d.n1 == 0 ? 8 : 0)));
        }

        // Exact symmetry on init_p_
        for (int i = 0; i < 256; ++i) {
            int j = dual_[i];
            if (i < j) {
                uint16_t avg = static_cast<uint16_t>((init_p_[i] + (4096 - init_p_[j])) / 2);
                avg = std::clamp<uint16_t>(avg, 1, 4095);
                init_p_[i] = avg;
                init_p_[j] = static_cast<uint16_t>(4096 - avg);
            } else if (i == j) {
                init_p_[i] = 2048;
            }
        }
    }
};

}  // namespace minbit
