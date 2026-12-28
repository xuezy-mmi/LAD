#ifndef LUT11_HPP
#define LUT11_HPP

#include "lut/lut.hpp"

namespace lut_sim {

// ============================================================================
// LUT11: {-1, +1} 双极二值映射 LUT (对齐 HPCA 2025 FIGLUT)
//   - 权重集合: w_i in {-1, +1} (编码: -1 -> bit 0, +1 -> bit 1, 对齐 Table II)
//   - 垂直对称优化 (hFFLUT, Fig. 10):
//       仅存储 MSB=0 (即 w_0 = -1) 的上半表 2^(mu-1) 项；
//       查表时若 MSB=1，则对低 (mu-1) 位取反寻址，并对读出结果执行 Sign-Flip
//   - 高效构建器 (Section III-E, Fig. 11):
//       对称 + 共享树构建器仅需 2^mu - 2 个加法器 (mu=4 时为 14 个，降低 42%)
// ============================================================================

class LUT11 : public LUT {
public:
    explicit LUT11(const LUTConfig& config) : LUT(config) {
        num_logical_ = 1u << config_.mu;
        half_entries_ = 1u << (config_.mu - 1u);
        half_mask_ = half_entries_ - 1u;

        uint32_t stored = config_.enable_symmetry_opt ? half_entries_ : num_logical_;
        table_.assign(stored, 0.0);
    }

    LUTMappingType mapping_type() const noexcept override {
        return LUTMappingType::MAP_11;
    }

    int8_t default_pad_weight() const noexcept override {
        return +1; // 配合 0.0 填充激活值，(+1) * 0.0 = 0.0
    }

    // 编码规则对齐 FIGLUT Table II: -1 -> 0, +1 -> 1 (MSB-first)
    uint32_t encode_weights(const std::vector<int8_t>& weights) const override {
        validate_weights_size(weights);
        uint32_t key = 0;
        for (uint32_t i = 0; i < config_.mu; ++i) {
            if (weights[i] != -1 && weights[i] != 1) {
                throw std::invalid_argument("LUT11 weights must be in {-1, +1}.");
            }
            uint32_t bit = (weights[i] == 1) ? 1u : 0u;
            key = (key << 1) | bit;
        }
        return key;
    }

    // Phase 1: 构建 hFFLUT (2^(mu-1) 项) 或完整 FFLUT (2^mu 项)
    void build(const std::vector<double>& activations) override {
        validate_activations(activations);
        const uint32_t mu = config_.mu;

        if (config_.enable_symmetry_opt) {
            // 仅计算上半表 (w_0 = -1, 其余 w_1..w_{mu-1} 由 sub_key 的 (mu-1) 位决定)
            for (uint32_t sub_key = 0; sub_key < half_entries_; ++sub_key) {
                double sum = -activations[0];
                for (uint32_t j = 1; j < mu; ++j) {
                    uint32_t shift = (mu - 1u) - j;
                    bool is_pos = ((sub_key >> shift) & 1u) != 0;
                    sum += is_pos ? activations[j] : -activations[j];
                }
                table_[sub_key] = sum;
            }
        } else {
            // 完整 FFLUT 构建
            for (uint32_t key = 0; key < num_logical_; ++key) {
                double sum = 0.0;
                for (uint32_t j = 0; j < mu; ++j) {
                    uint32_t shift = (mu - 1u) - j;
                    bool is_pos = ((key >> shift) & 1u) != 0;
                    sum += is_pos ? activations[j] : -activations[j];
                }
                table_[key] = sum;
            }
        }
        ++build_count_;
    }

    // Phase 2: FIGLUT hFFLUT 解码与读取 (Fig. 10)
    double lookup_by_key(uint32_t key) const override {
        if (key >= num_logical_) {
            throw std::out_of_range("LUT11 key out of range.");
        }
        ++lookup_count_;

        if (!config_.enable_symmetry_opt) {
            return table_[key];
        }

        // MSB 作为垂直对称选择信号与 Sign-Flip 标志
        bool sign_flip = ((key >> (config_.mu - 1u)) & 1u) != 0;
        uint32_t sub_key = sign_flip ? ((~key) & half_mask_) : (key & half_mask_);
        double val = table_[sub_key];
        return sign_flip ? -val : val;
    }

    // 性能与硬件代价模拟
    LUTPerfMetrics performance_sim(uint32_t num_fetchers_K = 1,
                                   uint64_t num_builds = 0,
                                   uint64_t num_lookups = 0) const override {
        LUTPerfMetrics pm;
        const uint32_t mu = config_.mu;
        const auto& tech = config_.tech;

        pm.mapping = LUTMappingType::MAP_11;
        pm.mu = mu;
        pm.num_entries_logical = num_logical_;
        pm.num_entries_stored = config_.enable_symmetry_opt ? half_entries_ : num_logical_;
        pm.requires_sign_inv = config_.enable_symmetry_opt;

        // 构建加法器数 (FIGLUT Section III-E)
        if (mu <= 1) {
            pm.num_build_adders = 0;
        } else if (config_.enable_symmetry_opt) {
            if (config_.enable_redundancy_opt) {
                // 两级树复用: 2^mu - 2 (mu=2->2, mu=3->6, mu=4->14, 相比 24 减少 41.7%)
                pm.num_build_adders = num_logical_ - 2u;
            } else {
                // 朴素 hFFLUT: (mu - 1) * 2^(mu - 1) (mu=4 -> 24)
                pm.num_build_adders = (mu - 1u) * half_entries_;
            }
        } else {
            if (config_.enable_redundancy_opt) {
                pm.num_build_adders = (num_logical_ - 2u) * 2u;
            } else {
                pm.num_build_adders = (mu - 1u) * num_logical_;
            }
        }

        pm.num_mux_2to1_per_k = pm.num_entries_stored;
        pm.key_bitwidth = mu;
        pm.bits_per_weight = 1.0;
        pm.build_pipeline_stages = (mu <= 1) ? 0u : ceil_log2_u32(mu);
        pm.lookup_latency_cycles = 1;

        // 面积估算 (um^2)
        double inv_cost = pm.requires_sign_inv ? tech.a_inv_um2 : 0.0;
        pm.build_adder_area_um2 = tech.gamma * tech.a_add_um2 * pm.num_build_adders;
        pm.storage_reg_area_um2 = tech.gamma * tech.a_reg_um2 * pm.num_entries_stored;
        pm.readout_mux_area_um2 = tech.gamma * (tech.a_mux_um2 + inv_cost) *
                                  pm.num_mux_2to1_per_k * num_fetchers_K;
        pm.total_lut_area_um2 = pm.build_adder_area_um2 + pm.storage_reg_area_um2 + pm.readout_mux_area_um2;

        // 对齐 FIGLUT Table III: FFLUT=1.003, hFFLUT=0.499 (约减半)
        pm.relative_lut_power = config_.enable_symmetry_opt ? 0.499 : 1.003;

        bool use_recorded = (num_builds == 0 && num_lookups == 0);
        pm.total_builds = use_recorded ? build_count_ : num_builds;
        pm.total_lookups = use_recorded ? lookup_count_ : num_lookups;
        pm.total_macs_replaced = pm.total_lookups * mu;

        return pm;
    }

private:
    uint32_t num_logical_ = 0;
    uint32_t half_entries_ = 0;
    uint32_t half_mask_ = 0;
    std::vector<double> table_;
};

} // namespace lut_sim

#endif