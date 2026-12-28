#ifndef LUT01_HPP
#define LUT01_HPP

#include "lut/lut.hpp"

namespace lut_sim {

// ============================================================================
// LUT01: {0, 1} 二值映射 LUT
//   - 权重集合: w_i in {0, 1}
//   - 映射关系: sum_{i=0}^{mu-1} w_i * x_i
//   - 硬件优化: 无零点对称性；支持零值稀疏剪枝 (index 0 = 0) 与前缀树冗余消除
//               优化后构建加法器数 = 2^mu - 1 - mu
// ============================================================================

class LUT01 : public LUT {
public:
    explicit LUT01(const LUTConfig& config) : LUT(config) {
        num_logical_ = 1u << config_.mu;
        table_.assign(num_logical_, 0.0);
    }

    LUTMappingType mapping_type() const noexcept override {
        return LUTMappingType::MAP_01;
    }

    int8_t default_pad_weight() const noexcept override {
        return 0;
    }

    // MSB-first 编码: weights[0] 位于最高位 (bit mu-1)
    uint32_t encode_weights(const std::vector<int8_t>& weights) const override {
        validate_weights_size(weights);
        uint32_t key = 0;
        for (uint32_t i = 0; i < config_.mu; ++i) {
            if (weights[i] != 0 && weights[i] != 1) {
                throw std::invalid_argument("LUT01 weights must be in {0, 1}.");
            }
            key = (key << 1) | static_cast<uint32_t>(weights[i]);
        }
        return key;
    }

    // Phase 1: 利用动态规划前缀复用构建所有 2^mu 表项
    void build(const std::vector<double>& activations) override {
        validate_activations(activations);
        table_[0] = 0.0;
        const uint32_t mu = config_.mu;

        for (uint32_t mask = 1; mask < num_logical_; ++mask) {
            uint32_t lsb = mask & (~mask + 1u);
            uint32_t bit_pos = 0;
            uint32_t tmp = lsb;
            while (tmp > 1u) {
                tmp >>= 1;
                ++bit_pos;
            }
            // bit_pos = 0 对应 weights[mu - 1]
            uint32_t act_idx = mu - 1u - bit_pos;
            table_[mask] = table_[mask ^ lsb] + activations[act_idx];
        }
        ++build_count_;
    }

    // Phase 2: 直接通过 key 查表 (无符号翻转)
    double lookup_by_key(uint32_t key) const override {
        if (key >= num_logical_) {
            throw std::out_of_range("LUT01 key out of range.");
        }
        ++lookup_count_;
        return table_[key];
    }

    // 性能与硬件代价模拟
    LUTPerfMetrics performance_sim(uint32_t num_fetchers_K = 1,
                                   uint64_t num_builds = 0,
                                   uint64_t num_lookups = 0) const override {
        LUTPerfMetrics pm;
        const uint32_t mu = config_.mu;
        const auto& tech = config_.tech;

        pm.mapping = LUTMappingType::MAP_01;
        pm.mu = mu;
        pm.num_entries_logical = num_logical_;

        // 零值稀疏优化: key=0 硬连线为 0，仅需存储 2^mu - 1 项
        pm.num_entries_stored = config_.enable_sparsity_opt ? (num_logical_ - 1u) : num_logical_;
        pm.requires_sign_inv = false; // {0, 1} 无负对称项

        // 构建加法器数计算
        if (config_.enable_redundancy_opt) {
            // 前缀树复用: 所有 popcount >= 2 的项各需 1 个加法器 -> 2^mu - 1 - mu
            pm.num_build_adders = num_logical_ - 1u - mu;
        } else {
            // 朴素实现: sum_{p=2}^{mu} C(mu, p) * (p - 1) = (mu - 2) * 2^(mu - 1) + 1
            pm.num_build_adders = (mu <= 1) ? 0u : ((mu - 2u) * (1u << (mu - 1u)) + 1u);
        }

        // 等效 2-to-1 MUX 数量 (N 选 1 MUX 近似需要 N-1 或 N 个 2:1 MUX，与 ISPASS Eq. 7 口径统一)
        pm.num_mux_2to1_per_k = pm.num_entries_stored;

        pm.key_bitwidth = mu;
        pm.bits_per_weight = 1.0;
        pm.build_pipeline_stages = (mu <= 1) ? 0u : ceil_log2_u32(mu);
        pm.lookup_latency_cycles = 1;

        // 面积估算 (um^2)
        pm.build_adder_area_um2 = tech.gamma * tech.a_add_um2 * pm.num_build_adders;
        pm.storage_reg_area_um2 = tech.gamma * tech.a_reg_um2 * pm.num_entries_stored;
        pm.readout_mux_area_um2 = tech.gamma * tech.a_mux_um2 * pm.num_mux_2to1_per_k * num_fetchers_K;
        pm.total_lut_area_um2 = pm.build_adder_area_um2 + pm.storage_reg_area_um2 + pm.readout_mux_area_um2;

        pm.relative_lut_power = static_cast<double>(pm.num_entries_stored) /
                                static_cast<double>(num_logical_);

        // 统计计数
        bool use_recorded = (num_builds == 0 && num_lookups == 0);
        pm.total_builds = use_recorded ? build_count_ : num_builds;
        pm.total_lookups = use_recorded ? lookup_count_ : num_lookups;
        pm.total_macs_replaced = pm.total_lookups * mu;

        return pm;
    }

private:
    uint32_t num_logical_ = 0;
    std::vector<double> table_;
};

} // namespace lut_sim

#endif