#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

namespace cfg {
constexpr int kStreamCount = 15;
constexpr int kStreamSize = 300000;
constexpr int kStepPercent = 5;
constexpr int kMainB = 10;
constexpr int kBMin = 8;
constexpr int kBMax = 12;
constexpr uint64_t kSeedScan = 0xAFCDEDAF34324ULL;
constexpr uint64_t kSeedStep = kSeedScan + 1337ULL;
constexpr char kAlphabet[] =
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-";
constexpr int kAlphabetSize = 63;
} 

class RandomStreamGen {
public:
    explicit RandomStreamGen(uint64_t seed)
        : rng_(seed), len_dist_(1, 30), char_dist_(0, cfg::kAlphabetSize - 1) {}

    std::string next_string() {
        int len = len_dist_(rng_);
        std::string s;
        s.reserve(static_cast<size_t>(len));
        for (int i = 0; i < len; ++i) {
            s.push_back(cfg::kAlphabet[char_dist_(rng_)]);
        }
        return s;
    }

    std::vector<std::string> make_stream(int n) {
        std::vector<std::string> out;
        out.reserve(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            out.push_back(next_string());
        }
        return out;
    }

private:
    std::mt19937_64 rng_;
    std::uniform_int_distribution<int> len_dist_;
    std::uniform_int_distribution<int> char_dist_;
};

class HashFuncGen {
public:
    explicit HashFuncGen(uint32_t base = 911382323u) : base_(base | 1u) {}

    uint32_t operator()(const std::string& s) const {
        uint32_t h = 2166136261u;
        uint32_t p_pow = 1u;

        for (unsigned char ch : s) {
            h += static_cast<uint32_t>(ch + 1u) * p_pow;
            h ^= (h << 13);
            h ^= (h >> 17);
            h ^= (h << 5);
            p_pow *= base_;
        }

        h ^= (h >> 16);
        h *= 0x7feb352dU;
        h ^= (h >> 15);
        h *= 0x846ca68bU;
        h ^= (h >> 16);
        return h;
    }

private:
    uint32_t base_;
};

class HyperLogLog {
public:
    explicit HyperLogLog(int b) : b_(b), m_(1 << b), regs_(static_cast<size_t>(m_), 0) {}

    void add_hash(uint32_t x) {
        uint32_t idx = x >> (32 - b_);
        uint32_t mask = (b_ == 32) ? 0u : ((1u << (32 - b_)) - 1u);
        uint32_t rem = x & mask;
        int r = rank_from_tail(rem, b_);
        if (r > regs_[idx]) {
            regs_[idx] = static_cast<uint8_t>(r);
        }
    }

    template <class HashFunc>
    void add_value(const std::string& s, const HashFunc& hf) {
        add_hash(hf(s));
    }

    double estimate() const {
        double inv_sum = 0.0;
        int zeros = 0;

        for (uint8_t r : regs_) {
            inv_sum += std::ldexp(1.0, -static_cast<int>(r));
            if (r == 0) {
                ++zeros;
            }
        }

        double raw = alpha_for_m(m_) * static_cast<double>(m_) * static_cast<double>(m_) / inv_sum;

        if (raw <= 2.5 * static_cast<double>(m_) && zeros > 0) {
            return static_cast<double>(m_) * std::log(static_cast<double>(m_) / static_cast<double>(zeros));
        }

        const double two32 = 4294967296.0;
        if (raw > two32 / 30.0) {
            return -two32 * std::log(1.0 - raw / two32);
        }

        return raw;
    }

private:
    static double alpha_for_m(int m) {
        if (m == 16) return 0.673;
        if (m == 32) return 0.697;
        if (m == 64) return 0.709;
        return 0.7213 / (1.0 + 1.079 / static_cast<double>(m));
    }

    static int rank_from_tail(uint32_t rem, int b) {
        int tail_bits = 32 - b;
        if (rem == 0) {
            return tail_bits + 1;
        }
        return (__builtin_clz(rem) - b) + 1;
    }

private:
    int b_;
    int m_;
    std::vector<uint8_t> regs_;
};

static double mean(const std::vector<double>& v) {
    if (v.empty()) return 0.0;
    double s = std::accumulate(v.begin(), v.end(), 0.0);
    return s / static_cast<double>(v.size());
}

static double sample_std(const std::vector<double>& v) {
    if (v.size() <= 1) return 0.0;
    double mu = mean(v);
    double acc = 0.0;
    for (double x : v) {
        double d = x - mu;
        acc += d * d;
    }
    return std::sqrt(acc / static_cast<double>(v.size() - 1));
}

static std::vector<int> make_checkpoints(int step_percent) {
    std::vector<int> pts;
    for (int t = step_percent; t <= 100; t += step_percent) {
        pts.push_back(t);
    }
    if (pts.empty() || pts.back() != 100) {
        pts.push_back(100);
    }
    return pts;
}

struct BScanRow {
    int bBits;
    int registerCount;
    double avgRelError;
    double relErrorStd;
    double theoryBound104;
    double theoryBound130;
};

static std::vector<BScanRow> scan_b_grid() {
    std::vector<BScanRow> rows;

    for (int b = cfg::kBMin; b <= cfg::kBMax; ++b) {
        RandomStreamGen gen(cfg::kSeedScan);
        HashFuncGen hf;
        std::vector<double> rel_errors;
        rel_errors.reserve(static_cast<size_t>(cfg::kStreamCount));

        for (int s = 0; s < cfg::kStreamCount; ++s) {
            auto stream = gen.make_stream(cfg::kStreamSize);
            HyperLogLog hll(b);
            std::unordered_set<std::string> seen;
            seen.reserve(static_cast<size_t>(cfg::kStreamSize) * 2);

            for (const auto& x : stream) {
                hll.add_value(x, hf);
                seen.insert(x);
            }

            double est = hll.estimate();
            double exact = static_cast<double>(seen.size());
            rel_errors.push_back(std::fabs(est - exact) / exact);
        }

        int m = 1 << b;
        rows.push_back(BScanRow{
            b,
            m,
            mean(rel_errors),
            sample_std(rel_errors),
            1.04 / std::sqrt(static_cast<double>(m)),
            1.30 / std::sqrt(static_cast<double>(m))
        });
    }

    return rows;
}

static void save_b_scan_csv(const std::vector<BScanRow>& rows) {
    std::ofstream out("B_analize.csv");
    out << "bBits,registerCount,avgRelError,relErrorStd,theoryBound104,theoryBound130\n";
    for (const auto& r : rows) {
        out << r.bBits << ',' << r.registerCount << ',' << r.avgRelError << ',' << r.relErrorStd
            << ',' << r.theoryBound104 << ',' << r.theoryBound130 << '\n';
    }
}

struct StepStats {
    int timePercent = 0;
    std::vector<double> exactSeries;
    std::vector<double> hllSeries;
};

static std::vector<StepStats> run_step_experiment() {
    std::vector<int> checkpoints = make_checkpoints(cfg::kStepPercent);

    std::vector<StepStats> agg;
    agg.reserve(checkpoints.size());
    for (int t : checkpoints) {
        StepStats s;
        s.timePercent = t;
        s.exactSeries.reserve(static_cast<size_t>(cfg::kStreamCount));
        s.hllSeries.reserve(static_cast<size_t>(cfg::kStreamCount));
        agg.push_back(std::move(s));
    }

    RandomStreamGen gen(cfg::kSeedStep);
    HashFuncGen hf;

    for (int s = 0; s < cfg::kStreamCount; ++s) {
        auto stream = gen.make_stream(cfg::kStreamSize);
        HyperLogLog hll(cfg::kMainB);
        std::unordered_set<std::string> seen;
        seen.reserve(static_cast<size_t>(cfg::kStreamSize) * 2);

        int step_idx = 0;
        int target_pos = (checkpoints[step_idx] * cfg::kStreamSize) / 100;
        if (target_pos == 0) target_pos = 1;

        for (int i = 0; i < cfg::kStreamSize; ++i) {
            const std::string& x = stream[static_cast<size_t>(i)];
            seen.insert(x);
            hll.add_value(x, hf);

            if (i + 1 == target_pos) {
                agg[step_idx].exactSeries.push_back(static_cast<double>(seen.size()));
                agg[step_idx].hllSeries.push_back(hll.estimate());

                ++step_idx;
                if (step_idx >= static_cast<int>(checkpoints.size())) break;

                target_pos = (checkpoints[step_idx] * cfg::kStreamSize) / 100;
                if (target_pos == 0) target_pos = 1;
            }
        }
    }

    return agg;
}

static void save_step_stats_csv(const std::vector<StepStats>& agg) {
    std::ofstream out("runs.csv");
    out << "timePercent,avgExactCount,avgHllEstimate,hllEstimateStd,hllEstimateRelStd,avgAbsRelErrorHll\n";

    for (const auto& st : agg) {
        double avgExactCount = mean(st.exactSeries);
        double avgHllEstimate = mean(st.hllSeries);
        double hllEstimateStd = sample_std(st.hllSeries);

        std::vector<double> absRelErrors;
        absRelErrors.reserve(st.hllSeries.size());
        for (size_t i = 0; i < st.hllSeries.size(); ++i) {
            absRelErrors.push_back(std::fabs(st.hllSeries[i] - st.exactSeries[i]) / st.exactSeries[i]);
        }

        double avgAbsRelErrorHll = mean(absRelErrors);
        double hllEstimateRelStd = (avgHllEstimate == 0.0 ? 0.0 : hllEstimateStd / avgHllEstimate);

        out << st.timePercent << ',' << avgExactCount << ',' << avgHllEstimate << ','
            << hllEstimateStd << ',' << hllEstimateRelStd << ',' << avgAbsRelErrorHll << '\n';
    }
}

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    auto b_rows = scan_b_grid();
    save_b_scan_csv(b_rows);

    auto step_rows = run_step_experiment();
    save_step_stats_csv(step_rows);

    return 0;
}
