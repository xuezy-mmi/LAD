#ifndef LUT101_HPP
#define LUT101_HPP

#include "lut/lut.hpp"

namespace lut_sim {

// ============================================================================
// LUT101: {-1, 0, +1} 三值映射 LUT (对齐 ISPASS 2026 Ternary LUT)
//   - 权重集合: w_i in {-1, 0, +1} (BitNet b1.58)
//   - Base-3 排列对齐论文 Fig. 4: +1 -> 0, 0 -> 1, -1 -> 2
//       Index 0 .. half-1     : 正半表 (存储 (3^mu - 1) / 2 项)
//       Index half            : 全 0 项 (稀疏硬连线为 0)
//       Index half+1 .. 3^mu-1: 负半表，满足 val[i] = -val[(3^mu - 1) - i]
//   - 离线高密度编码 (Section III-D):
//       MSB 为符号翻转位，低 idx_bits 位驱动 MUX (mu=5 时 8 bit -> 1.6 bit/weight)
//   - 加法器数解析模型完全对齐论文 Eq. (2), (3), (4)
// ============================================================================

class LUT101 : public LUT {
public:
    explicit LUT101(const LUTConfig& config) : LUT(config) {
        num_logical_ = pow3(config_.mu);
        half_entries_ = (num_logical_ - 1u) / 2u; // (3^mu - 1) / 2

        // 编码低位需容纳 [0 .. half_entries_ - 1] 以及全 0 索引 half_entries_
        // 对 mu=3 -> 4+1=5 bits; mu=4 -> 6+1=7 bits; mu=5 -> 7+1=8 bits (1.6 b/w)
        idx_bits_ = ceil_log2_u32(half_entries_ + 1u);
        idx_mask_ = (1u << idx_bits_) - 1u;

        uint32_t stored = config_.enable_symmetry_opt ? half_entries_ : num_logical_;
        table_.assign(stored, 0.0);
    }

    LUTMappingType mapping_type() const noexcept override {
        return LUTMappingType::MAP_101;
    }

    int8_t default_pad_weight() const noexcept override {
        return 0;
    }

    // 离线高密度权重编码 (ISPASS 2026 Section III-D)
    uint32_t encode_weights(const std::vector<int8_t>& weights) const override {
        validate_weights_size(weights);
        uint32_t raw_idx = 0;
        for (uint32_t i = 0; i < config_.mu; ++i) {
            uint32_t digit = 0;
            if (weights[i] == 1)       digit = 0;
            else if (weights[i] == 0)  digit = 1;
            else if (weights[i] == -1) digit = 2;
            else throw std::invalid_argument("LUT101 weights must be in {-1, 0, +1}.");
            raw_idx = raw_idx * 3u + digit;
        }

        if (!config_.enable_symmetry_opt) {
            return raw_idx;
        }

        if (raw_idx < half_entries_) {
            // 正半表: sign_bit = 0
            return raw_idx;
        } else if (raw_idx == half_entries_) {
            // 全 0 权重组合: sign_bit = 0, mux_idx = half_entries_
            return half_entries_;
        } else {
            // 负半表: 映射到对称正半表索引，sign_bit = 1
            uint32_t mirror_idx = (num_logical_ - 1u) - raw_idx;
            return (1u << idx_bits_) | mirror_idx;
        }
    }

    // Phase 1: LUT Build Phase
    void build(const std::vector<double>& activations) override {
        validate_activations(activations);
        const uint32_t mu = config_.mu;
        const uint32_t count = config_.enable_symmetry_opt ? half_entries_ : num_logical_;

        for (uint32_t idx = 0; idx < count; ++idx) {
            uint32_t tmp = idx;
            double sum = 0.0;
            // 从低位向高位解析 base-3 权重
            for (int j = static_cast<int>(mu) - 1; j >= 0; --j) {
                uint32_t digit = tmp % 3u;
                tmp /= 3u;
                if (digit == 0)      sum += activations[j]; // +1
                else if (digit == 2) sum -= activations[j]; // -1
                // digit == 1 -> 0 (Sparsity)
            }
            table_[idx] = sum;
        }
        ++build_count_;
    }

    // Phase 2: Fetch MUX + Inv. MUX (ISPASS 2026 Fig. 3)
    double lookup_by_key(uint32_t key) const override {
        ++lookup_count_;

        if (!config_.enable_symmetry_opt) {
            if (key >= num_logical_) {
                throw std::out_of_range("LUT101 raw key out of range.");
            }
            return table_[key];
        }

        bool sign_inv = ((key >> idx_bits_) & 1u) != 0;
        uint32_t mux_idx = key & idx_mask_;

        if (mux_idx == half_entries_) {
            return 0.0; // 全 0 组合直接输出 0
        }
        if (mux_idx > half_entries_) {
            throw std::out_of_range("LUT101 encoded mux_idx out of range.");
        }

        double val = table_[mux_idx];
        return sign_inv ? -val : val;
    }

    // 性能与硬件代价模拟 (ISPASS 2026 Section III-B & IV)
    LUTPerfMetrics performance_sim(uint32_t num_fetchers_K = 1,
                                   uint64_t num_builds = 0,
                                   uint64_t num_lookups = 0) const override {
        LUTPerfMetrics pm;
        const uint32_t mu = config_.mu;
        const auto& tech = config_.tech;

        pm.mapping = LUTMappingType::MAP_101;
        pm.mu = mu;
        pm.num_entries_logical = num_logical_;
        pm.num_entries_stored = config_.enable_symmetry_opt
                                    ? half_entries_
                                    : (config_.enable_sparsity_opt ? (num_logical_ - 1u) : num_logical_);
        pm.requires_sign_inv = config_.enable_symmetry_opt;

        // 依据 ISPASS 2026 Eq. (2), (3), (4) 计算 Build 阶段加法器数
        pm.num_build_adders = compute_build_adders(mu);

        // Fetch MUX 等效 2-to-1 MUX 数量 (ISPASS Eq. 7: (3^mu - 1) / 2)
        pm.num_mux_2to1_per_k = pm.num_entries_stored;

        if (config_.enable_symmetry_opt) {
            pm.key_bitwidth = idx_bits_ + 1u;
        } else {
            pm.key_bitwidth = ceil_log2_u32(num_logical_);
        }
        pm.bits_per_weight = static_cast<double>(pm.key_bitwidth) / static_cast<double>(mu);

        pm.build_pipeline_stages = (mu <= 1) ? 0u : ceil_log2_u32(mu);
        pm.lookup_latency_cycles = 1;

        // 面积估算 (um^2)
        double inv_cost = pm.requires_sign_inv ? tech.a_inv_um2 : 0.0;
        pm.build_adder_area_um2 = tech.gamma * tech.a_add_um2 * pm.num_build_adders;
        pm.storage_reg_area_um2 = tech.gamma * tech.a_reg_um2 * pm.num_entries_stored;
        pm.readout_mux_area_um2 = tech.gamma * (tech.a_mux_um2 + inv_cost) *
                                  pm.num_mux_2to1_per_k * num_fetchers_K;
        pm.total_lut_area_um2 = pm.build_adder_area_um2 + pm.storage_reg_area_um2 + pm.readout_mux_area_um2;

        pm.relative_lut_power = config_.enable_symmetry_opt ? 0.50 : 1.00;

        bool use_recorded = (num_builds == 0 && num_lookups == 0);
        pm.total_builds = use_recorded ? build_count_ : num_builds;
        pm.total_lookups = use_recorded ? lookup_count_ : num_lookups;
        pm.total_macs_replaced = pm.total_lookups * mu;

        return pm;
    }

private:
    uint32_t num_logical_ = 0;
    uint32_t half_entries_ = 0;
    uint32_t idx_bits_ = 0;
    uint32_t idx_mask_ = 0;
    std::vector<double> table_;

    static uint32_t pow3(uint32_t exp) {
        uint32_t res = 1;
        for (uint32_t i = 0; i < exp; ++i) res *= 3u;
        return res;
    }

    // ISPASS 2026 Eq. (3): S(2) = 1, S(mu) = S(mu - 1) + 3^(mu - 2)
    static int64_t sparsity_term_S(uint32_t mu) {
        if (mu < 2) return 0;
        int64_t s = 1;
        for (uint32_t m = 3; m <= mu; ++m) {
            s += static_cast<int64_t>(pow3(m - 2u));
        }
        return s;
    }

    // ISPASS 2026 Eq. (4): R(mu) = 2 * sum_{k=0}^{mu-3} 2^k * (3^(mu-2-k) - 1)
    static int64_t redundancy_term_R(uint32_t mu) {
        if (mu < 3) return 0;
        int64_t r = 0;
        for (uint32_t k = 0; k <= mu - 3u; ++k) {
            int64_t term = (1LL << k) * static_cast<int64_t>(pow3(mu - 2u - k) - 1u);
            r += term;
        }
        return 2LL * r;
    }

    // ISPASS 2026 Eq. (2):
    //   #adders/LUT = (mu - 1) * (3^mu - 1)/2 - R(mu) - mu * S(mu)
    //   注: mu=2 -> 2, mu=3 -> 10, mu=4 -> 44 (相比朴素减少 81.89%)
    uint32_t compute_build_adders(uint32_t mu) const {
        if (mu <= 1) return 0;

        int64_t half = static_cast<int64_t>(half_entries_);
        int64_t base_adders = static_cast<int64_t>(mu - 1u) * half;

        if (config_.enable_redundancy_opt) {
            base_adders -= redundancy_term_R(mu);
        }
        if (config_.enable_sparsity_opt) {
            base_adders -= static_cast<int64_t>(mu) * sparsity_term_S(mu);
        }

        // 若关闭对称优化，则上下半表均需构建
        if (!config_.enable_symmetry_opt) {
            base_adders *= 2;
        }
        return (base_adders > 0) ? static_cast<uint32_t>(base_adders) : 0u;
    }
};

} // namespace lut_sim

#endif