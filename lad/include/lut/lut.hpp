#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace lut_sim {

// ============================================================================
// 基础枚举与工具函数
// ============================================================================

enum class DataType {
    INT8,
    FP16,
    BF16,
    FP32
};

inline std::string to_string(DataType dt) {
    switch (dt) {
        case DataType::INT8: return "INT8";
        case DataType::FP16: return "FP16";
        case DataType::BF16: return "BF16";
        case DataType::FP32: return "FP32";
    }
    return "UNKNOWN";
}

enum class LUTMappingType {
    MAP_01,   // {0, 1}
    MAP_11,   // {-1, +1}  (FIGLUT / BCQ)
    MAP_101   // {-1, 0, +1} (BitNet b1.58 / Ternary LUT)
};

inline std::string to_string(LUTMappingType mt) {
    switch (mt) {
        case LUTMappingType::MAP_01:  return "{0, 1}";
        case LUTMappingType::MAP_11:  return "{-1, +1}";
        case LUTMappingType::MAP_101: return "{-1, 0, +1}";
    }
    return "UNKNOWN";
}

inline uint32_t ceil_log2_u32(uint32_t v) {
    if (v <= 1) return 1;
    uint32_t bits = 0;
    uint32_t val = v - 1;
    while (val > 0) {
        val >>= 1;
        ++bits;
    }
    return bits;
}

// ============================================================================
// 工艺与单元代价参数 (对齐 ISPASS 2026 Eq. 9 & FIGLUT 28nm 参数)
// ============================================================================

struct TechAreaParams {
    std::string tech_name = "TSMC_16nm";
    double a_add_um2 = 130.0;   // 单个标量加法器面积 (um^2)
    double a_mux_um2 = 2.2;     // 字宽 2-to-1 MUX 面积 (um^2)
    double a_inv_um2 = 0.15;    // 符号翻转逻辑面积 (um^2)
    double a_reg_um2 = 15.0;    // 字宽寄存器面积 (um^2)
    double gamma     = 1.5;     // 全局综合修正系数 (ISPASS 2026 Fig. 6)
    double freq_mhz  = 500.0;   // 目标时钟频率 (MHz)

    // ISPASS 2026 TSMC 16nm FP16 校准参数 (500 MHz, gamma = 1.5)
    static TechAreaParams tsmc16nm_fp16() {
        return {"TSMC_16nm_FP16", 130.0, 2.2, 0.15, 15.0, 1.5, 500.0};
    }

    // ISPASS 2026 TSMC 16nm INT8 校准参数 (500 MHz, gamma = 0.55)
    // 注意：INT8 补码取反开销相对更大，使得 a_inv 占比高于 FP16
    static TechAreaParams tsmc16nm_int8() {
        return {"TSMC_16nm_INT8", 36.0, 1.5, 2.3, 7.5, 0.55, 500.0};
    }

    // FIGLUT 28nm CMOS FP16 近似缩放参数 (100 MHz, 按 28nm/16nm ~ 2.44x 面积缩放)
    static TechAreaParams cmos28nm_figlut_fp16() {
        constexpr double scale_28_vs_16 = 1.0 / 0.41; // Stillmaker & Baas (ISPASS Table V)
        return {
            "CMOS_28nm_FP16",
            130.0 * scale_28_vs_16,
            2.2 * scale_28_vs_16,
            0.15 * scale_28_vs_16,
            15.0 * scale_28_vs_16,
            1.5,
            100.0
        };
    }

    static TechAreaParams default_for(DataType dt) {
        switch (dt) {
            case DataType::INT8: return tsmc16nm_int8();
            case DataType::FP16: return tsmc16nm_fp16();
            case DataType::BF16: return {"TSMC_16nm_BF16", 115.0, 2.2, 0.15, 15.0, 1.5, 500.0};
            case DataType::FP32: return {"TSMC_16nm_FP32", 340.0, 4.4, 0.20, 30.0, 1.5, 500.0};
        }
        return tsmc16nm_fp16();
    }
};

// ============================================================================
// 单个 LUT 配置与性能指标结构体
// ============================================================================

struct LUTConfig {
    uint32_t mu = 3;                      // 组大小 (group size)
    DataType data_type = DataType::FP16;  // 激活数据类型
    bool enable_symmetry_opt   = true;    // 对称化约 (hFFLUT / Ternary Symmetry)
    bool enable_redundancy_opt = true;    // 加法树公共子表达式复用
    bool enable_sparsity_opt   = true;    // 零值稀疏剪枝
    TechAreaParams tech = TechAreaParams::tsmc16nm_fp16();
};

struct LUTPerfMetrics {
    LUTMappingType mapping = LUTMappingType::MAP_101;
    uint32_t mu = 0;

    // 结构规模
    uint32_t num_entries_logical = 0;     // 逻辑总组合数 (2^mu 或 3^mu)
    uint32_t num_entries_stored  = 0;     // 实际存储表项数
    uint32_t num_build_adders    = 0;     // LUT Build 阶段所需加法器数
    uint32_t num_mux_2to1_per_k  = 0;     // 单个读取端 (FAC/RAC) 等效 2-to-1 MUX 数
    bool     requires_sign_inv   = false; // 是否需要符号翻转逻辑

    // 权重编码效率
    uint32_t key_bitwidth    = 0;         // 单个 group 编码后的索引位宽
    double   bits_per_weight = 0.0;       // 平均每权重存储位数

    // 延时与流水线级数
    uint32_t build_pipeline_stages = 0;   // LUT Build 流水线深度
    uint32_t lookup_latency_cycles = 1;   // 单次查表延时 (周期)

    // 单 LUT 面积估算 (um^2, 已包含 gamma)
    double build_adder_area_um2 = 0.0;
    double storage_reg_area_um2 = 0.0;
    double readout_mux_area_um2 = 0.0;    // 对应 K 个并行读取端的总读取逻辑面积
    double total_lut_area_um2   = 0.0;

    // 功耗参考 (归一化)
    double relative_lut_power   = 1.0;    // 对齐 FIGLUT Table III (FFLUT=1.0, hFFLUT~0.494)

    // 运行期行为统计
    uint64_t total_builds  = 0;
    uint64_t total_lookups = 0;
    uint64_t total_macs_replaced = 0;     // 等效替代的 MAC 数 = total_lookups * mu
};

// ============================================================================
// LUT 抽象基类
// ============================================================================

class LUT {
public:
    explicit LUT(const LUTConfig& config) : config_(config) {
        if (config_.mu == 0 || config_.mu > 10) {
            throw std::invalid_argument("LUT group size mu must be in [1, 10].");
        }
    }

    virtual ~LUT() = default;

    // 元信息接口
    virtual LUTMappingType mapping_type() const noexcept = 0;
    virtual int8_t default_pad_weight() const noexcept = 0;

    const LUTConfig& config() const noexcept { return config_; }
    uint32_t mu() const noexcept { return config_.mu; }

    // 离线权重编码接口: 将长度为 mu 的权重向量编码为硬件查表 key
    virtual uint32_t encode_weights(const std::vector<int8_t>& weights) const = 0;

    // Phase 1: LUT Build Phase (输入长度为 mu 的激活向量，更新内部表项)
    virtual void build(const std::vector<double>& activations) = 0;

    // Phase 2: Fetch Phase (使用编码 key 或原始权重查表)
    virtual double lookup_by_key(uint32_t key) const = 0;

    virtual double lookup(const std::vector<int8_t>& weights) const {
        uint32_t key = encode_weights(weights);
        return lookup_by_key(key);
    }

    // ------------------------------------------------------------------------
    // 核心接口 1: 功能模拟 (Functional Simulation)
    // 单组权重查询重载 & 多组并行读取 (K 个 FAC/RAC 共享同一 LUT) 重载
    // ------------------------------------------------------------------------
    virtual double functional_sim(const std::vector<double>& activations,
                                  const std::vector<int8_t>& weights) {
        build(activations);
        return lookup(weights);
    }

    virtual std::vector<double> functional_sim(
        const std::vector<double>& activations,
        const std::vector<std::vector<int8_t>>& weight_groups) {
        build(activations);
        std::vector<double> outputs;
        outputs.reserve(weight_groups.size());
        for (const auto& wg : weight_groups) {
            outputs.push_back(lookup(wg));
        }
        return outputs;
    }

    // ------------------------------------------------------------------------
    // 核心接口 2: 性能模拟 (Performance & Hardware Cost Simulation)
    // 参数:
    //   num_fetchers_K: 共享该 LUT 的读取端数量 (K)
    //   num_builds / num_lookups: 若均为 0，则自动采用功能模拟记录的实际统计值
    // ------------------------------------------------------------------------
    virtual LUTPerfMetrics performance_sim(uint32_t num_fetchers_K = 1,
                                           uint64_t num_builds = 0,
                                           uint64_t num_lookups = 0) const = 0;

    // 统计计数器管理
    void reset_stats() noexcept {
        build_count_ = 0;
        lookup_count_ = 0;
    }
    uint64_t build_count() const noexcept { return build_count_; }
    uint64_t lookup_count() const noexcept { return lookup_count_; }

protected:
    LUTConfig config_;
    mutable uint64_t build_count_ = 0;
    mutable uint64_t lookup_count_ = 0;

    void validate_activations(const std::vector<double>& activations) const {
        if (activations.size() != config_.mu) {
            throw std::invalid_argument("Activation vector size does not match mu.");
        }
    }

    void validate_weights_size(const std::vector<int8_t>& weights) const {
        if (weights.size() != config_.mu) {
            throw std::invalid_argument("Weight vector size does not match mu.");
        }
    }
};

// ============================================================================
// LUTArray 配置与性能指标 (融合 ISPASS 2026 & HPCA 2025 FIGLUT 参数)
// ============================================================================

struct LUTArrayConfig {
    uint32_t L = 11;                      // 并行 LUT 数量
    uint32_t mu = 3;                      // 单个 LUT 组大小
    uint32_t K = 32;                      // 每个 LUT 的并行读取端数量 (FAC/RAC fan-out)
    uint32_t q_bitplanes = 1;             // 权重位平面数 q (1.58-bit Ternary=1; BCQ Q4=4)
    DataType data_type = DataType::FP16;  // 激活数据类型
    bool enable_symmetry_opt   = true;
    bool enable_redundancy_opt = true;
    bool enable_sparsity_opt   = true;
    TechAreaParams tech = TechAreaParams::tsmc16nm_fp16();

    uint32_t tile_n() const noexcept { return L * mu; } // 输入维 tile 长度 n = L * mu
    uint32_t tile_m() const noexcept { return K; }      // 输出维 tile 宽度 m = K
    uint32_t tile_macs() const noexcept { return L * mu * K; }

    // --- 论文经典架构参数预设 ---

    // 1. ISPASS 2026: 32x32 FP16 最优配置 (Fig. 5 & Table IV: L=11, mu=3, K=32)
    static LUTArrayConfig ispass_fp16_32x32() {
        LUTArrayConfig cfg;
        cfg.L = 11; cfg.mu = 3; cfg.K = 32; cfg.q_bitplanes = 1;
        cfg.data_type = DataType::FP16;
        cfg.tech = TechAreaParams::tsmc16nm_fp16();
        return cfg;
    }

    // 2. ISPASS 2026: 32x32 INT8 最优配置 (Fig. 6a: L=16, mu=2, K=32)
    static LUTArrayConfig ispass_int8_32x32() {
        LUTArrayConfig cfg;
        cfg.L = 16; cfg.mu = 2; cfg.K = 32; cfg.q_bitplanes = 1;
        cfg.data_type = DataType::INT8;
        cfg.tech = TechAreaParams::tsmc16nm_int8();
        return cfg;
    }

    // 3. ISPASS 2026 Table V: 针对 TENET 吞吐量优化后的配置 (L=34, mu=2, K=30, INT8)
    static LUTArrayConfig ispass_tenet_opt() {
        LUTArrayConfig cfg;
        cfg.L = 34; cfg.mu = 2; cfg.K = 30; cfg.q_bitplanes = 1;
        cfg.data_type = DataType::INT8;
        cfg.tech = TechAreaParams::tsmc16nm_int8();
        return cfg;
    }

    // 4. ISPASS 2026 Table V: 针对 TeLLMe-v2 吞吐量优化后的配置 (L=26, mu=2, K=23, INT8)
    static LUTArrayConfig ispass_tellme_opt() {
        LUTArrayConfig cfg;
        cfg.L = 26; cfg.mu = 2; cfg.K = 23; cfg.q_bitplanes = 1;
        cfg.data_type = DataType::INT8;
        cfg.tech = TechAreaParams::tsmc16nm_int8();
        return cfg;
    }

    // 5. HPCA 2025 FIGLUT: FP16 Q4 配置 (L=32, mu=4, K=32, q=4, 100 MHz, 28nm)
    //    对应 ISPASS Table II (L=32, mu=4, K=32) 及 FIGLUT Section III-C (mu=4, k=32)
    static LUTArrayConfig figlut_fp16_q4() {
        LUTArrayConfig cfg;
        cfg.L = 32; cfg.mu = 4; cfg.K = 32; cfg.q_bitplanes = 4;
        cfg.data_type = DataType::FP16;
        cfg.tech = TechAreaParams::cmos28nm_figlut_fp16();
        return cfg;
    }
};

struct LUTArrayPerfMetrics {
    LUTMappingType mapping = LUTMappingType::MAP_101;
    DataType data_type = DataType::FP16;

    // 几何参数
    uint32_t L = 0, mu = 0, K = 0, q_bitplanes = 1;
    uint32_t tile_n = 0;   // L * mu
    uint32_t tile_m = 0;   // K
    uint32_t tile_macs_per_cycle = 0; // n * m

    // 硬件资源统计 (ISPASS 2026 Eq. 5-8)
    uint64_t total_build_adders = 0;      // Build+_cost = (#adders/LUT) * L
    uint64_t total_accum_adders = 0;      // Accumulate+_cost = L * K
    uint64_t total_mux_2to1     = 0;      // MUX_cost = L * K * stored_entries
    uint64_t total_lut_regs     = 0;      // L * stored_entries
    uint64_t total_out_regs     = 0;      // OutReg_cost = K

    // 面积分解 (mm^2, ISPASS 2026 Eq. 9)
    double pre_add_area_mm2     = 0.0;    // Build+ 加法器面积
    double post_add_area_mm2    = 0.0;    // Accumulate+ 归约与累加器面积
    double mux_inv_area_mm2     = 0.0;    // Fetch MUX + 符号翻转面积
    double reg_area_mm2         = 0.0;    // LUT 寄存器 + 输出累加寄存器面积
    double total_area_mm2       = 0.0;    // 总面积

    // 性能与效率指标
    double freq_mhz = 500.0;
    double peak_throughput_gops         = 0.0; // 2 * f_clk * n * m / 1e9 (按 1 MAC = 2 OPs)
    double area_efficiency_tops_per_mm2 = 0.0; // TOPS / mm^2 (ISPASS Fig. 7)
    double bits_per_weight              = 0.0; // 考虑 q 个位平面后的有效权重位宽
    double fanout_power_factor          = 1.0; // FIGLUT Fig. 9 扇出功耗相对因子

    // 工作负载仿真统计
    uint64_t workload_macs     = 0;
    uint64_t total_cycles      = 0;
    double   latency_us        = 0.0;
    double   effective_gops    = 0.0;
    double   array_utilization = 0.0;

    std::string summary_string() const {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(4);
        oss << "=== LUTArray Performance Report ===\n"
            << "  Mapping / ActType : " << to_string(mapping) << " / " << to_string(data_type) << "\n"
            << "  Config (L, mu, K) : (" << L << ", " << mu << ", " << K << "), q=" << q_bitplanes
            << ", Tile=" << tile_n << "x" << tile_m << " (" << tile_macs_per_cycle << " MAC/cycle)\n"
            << "  HW Resources      : Build+=" << total_build_adders
            << ", Post+=" << total_accum_adders
            << ", MUX(2:1)=" << total_mux_2to1
            << ", LUT_Regs=" << total_lut_regs
            << ", Out_Regs=" << total_out_regs << "\n"
            << "  Area Breakdown    : Pre+=" << pre_add_area_mm2
            << " mm^2, Post+=" << post_add_area_mm2
            << " mm^2, MUX+Inv=" << mux_inv_area_mm2
            << " mm^2, Reg=" << reg_area_mm2 << " mm^2\n"
            << "  Total Area        : " << total_area_mm2 << " mm^2\n"
            << "  Weight Density    : " << std::setprecision(3) << bits_per_weight << " bits/weight\n"
            << "  Peak Throughput   : " << std::setprecision(2) << peak_throughput_gops
            << " GOPS @ " << freq_mhz << " MHz\n"
            << "  Area Efficiency   : " << std::setprecision(2) << area_efficiency_tops_per_mm2
            << " TOPS/mm^2\n";
        if (total_cycles > 0) {
            oss << "  Workload Eval     : Cycles=" << total_cycles
                << ", Latency=" << std::setprecision(3) << latency_us << " us"
                << ", Eff=" << std::setprecision(2) << effective_gops << " GOPS"
                << ", Util=" << std::setprecision(1) << (array_utilization * 100.0) << "%\n";
        }
        return oss.str();
    }
};

// ============================================================================
// LUTArray 类: 由 L 个并行 LUT + L*K 个 FAC/RAC + K 个输出累加器构成
// ============================================================================

class LUTArray {
public:
    using LUTFactory = std::function<std::unique_ptr<LUT>(const LUTConfig&)>;

    LUTArray(const LUTArrayConfig& cfg, const LUTFactory& factory)
        : config_(cfg) {
        if (cfg.L == 0 || cfg.mu == 0 || cfg.K == 0 || cfg.q_bitplanes == 0) {
            throw std::invalid_argument("LUTArray parameters L, mu, K, q_bitplanes must be > 0.");
        }
        LUTConfig lut_cfg;
        lut_cfg.mu = cfg.mu;
        lut_cfg.data_type = cfg.data_type;
        lut_cfg.enable_symmetry_opt = cfg.enable_symmetry_opt;
        lut_cfg.enable_redundancy_opt = cfg.enable_redundancy_opt;
        lut_cfg.enable_sparsity_opt = cfg.enable_sparsity_opt;
        lut_cfg.tech = cfg.tech;

        luts_.reserve(cfg.L);
        for (uint32_t i = 0; i < cfg.L; ++i) {
            luts_.push_back(factory(lut_cfg));
        }
    }

    // 便捷模板工厂方法: LUTArray::create<LUT101>(cfg)
    template <typename DerivedLUT>
    static LUTArray create(const LUTArrayConfig& cfg) {
        static_assert(std::is_base_of<LUT, DerivedLUT>::value,
                      "DerivedLUT must inherit from lut_sim::LUT");
        return LUTArray(cfg, [](const LUTConfig& lcfg) {
            return std::make_unique<DerivedLUT>(lcfg);
        });
    }

    const LUTArrayConfig& config() const noexcept { return config_; }
    size_t num_luts() const noexcept { return luts_.size(); }
    const LUT& lut(size_t idx) const { return *luts_.at(idx); }

    void reset_stats() noexcept {
        for (auto& l : luts_) l->reset_stats();
        last_M_ = 0;
        last_N_ = 0;
        last_batch_ = 0;
    }

    // ------------------------------------------------------------------------
    // 功能模拟 1: 单 Bit-plane GEMV (y = W * x)
    //   input_vec : 长度为 N
    //   weight_mat: 形状为 M x N (每行对应一个输出通道)
    //   执行方式  : 按 n = L*mu 与 m = K 分块，完整模拟 Build + FAC + 归约累加
    // ------------------------------------------------------------------------
    std::vector<double> functional_sim_gemv(
        const std::vector<double>& input_vec,
        const std::vector<std::vector<int8_t>>& weight_mat) {
        if (weight_mat.empty()) return {};
        const uint32_t M = static_cast<uint32_t>(weight_mat.size());
        const uint32_t N = static_cast<uint32_t>(input_vec.size());
        for (const auto& row : weight_mat) {
            if (row.size() != N) {
                throw std::invalid_argument("Weight matrix column size mismatch with input vector.");
            }
        }

        const uint32_t L = config_.L;
        const uint32_t mu = config_.mu;
        const uint32_t K = config_.K;
        const uint32_t tile_n = L * mu;
        const int8_t pad_w = luts_[0]->default_pad_weight();

        std::vector<double> output(M, 0.0);
        std::vector<double> act_slice(mu, 0.0);
        std::vector<int8_t> w_slice(mu, pad_w);

        // 沿输入维度 N 以步长 n = L*mu 进行分块 (Input-stationary LUT reuse across M)
        for (uint32_t n0 = 0; n0 < N; n0 += tile_n) {
            // 1. LUT Build Phase: L 个并行 LUT 同步构建
            uint32_t active_luts = 0;
            for (uint32_t l = 0; l < L; ++l) {
                uint32_t base_idx = n0 + l * mu;
                if (base_idx >= N) break;
                ++active_luts;
                for (uint32_t g = 0; g < mu; ++g) {
                    act_slice[g] = (base_idx + g < N) ? input_vec[base_idx + g] : 0.0;
                }
                luts_[l]->build(act_slice);
            }

            // 2. Fetch & Accumulate Phase: 每次并行服务 K 个输出通道
            for (uint32_t m0 = 0; m0 < M; m0 += K) {
                uint32_t m_end = std::min(m0 + K, M);
                for (uint32_t m = m0; m < m_end; ++m) {
                    double tile_psum = 0.0;
                    // 空间归约累加 (Reduction Adder Tree over L active LUTs)
                    for (uint32_t l = 0; l < active_luts; ++l) {
                        uint32_t base_idx = n0 + l * mu;
                        for (uint32_t g = 0; g < mu; ++g) {
                            w_slice[g] = (base_idx + g < N) ? weight_mat[m][base_idx + g] : pad_w;
                        }
                        tile_psum += luts_[l]->lookup(w_slice);
                    }
                    // 写入输出累加寄存器 (Output Buffer / OutReg)
                    output[m] += tile_psum;
                }
            }
        }

        last_M_ = M;
        last_N_ = N;
        last_batch_ = 1;
        return output;
    }

    // ------------------------------------------------------------------------
    // 功能模拟 2: 多 Bit-plane BCQ GEMV (对齐 FIGLUT Eq. 2 & Eq. 3)
    //   y = sum_{p=0}^{q-1} (alpha[p] o (B[p] * x)) + z * sum(x)
    //   weight_bitplanes : 形状为 [q][M][N]
    //   alphas           : 形状为 [q][M] (每个 bit-plane 每行的缩放因子)
    //   offsets_z        : 形状为 [M] (可选偏置项 z，空则视为 0)
    // ------------------------------------------------------------------------
    std::vector<double> functional_sim_bcq_gemv(
        const std::vector<double>& input_vec,
        const std::vector<std::vector<std::vector<int8_t>>>& weight_bitplanes,
        const std::vector<std::vector<double>>& alphas,
        const std::vector<double>& offsets_z = {}) {
        const size_t q = weight_bitplanes.size();
        if (q == 0 || alphas.size() != q) {
            throw std::invalid_argument("Invalid bitplane count or alphas size in BCQ GEMV.");
        }
        const size_t M = weight_bitplanes[0].size();
        std::vector<double> y(M, 0.0);

        for (size_t p = 0; p < q; ++p) {
            auto plane_out = functional_sim_gemv(input_vec, weight_bitplanes[p]);
            if (alphas[p].size() != M) {
                throw std::invalid_argument("Alpha vector size mismatch with M.");
            }
            for (size_t m = 0; m < M; ++m) {
                y[m] += alphas[p][m] * plane_out[m];
            }
        }

        if (!offsets_z.empty()) {
            if (offsets_z.size() != M) {
                throw std::invalid_argument("Offset vector z size mismatch with M.");
            }
            double sum_x = std::accumulate(input_vec.begin(), input_vec.end(), 0.0);
            for (size_t m = 0; m < M; ++m) {
                y[m] += offsets_z[m] * sum_x;
            }
        }
        return y;
    }

    // ------------------------------------------------------------------------
    // 功能模拟 3: GEMM (Y = W * X, X 为 batch 个输入激活向量)
    // ------------------------------------------------------------------------
    std::vector<std::vector<double>> functional_sim_gemm(
        const std::vector<std::vector<double>>& input_batch,
        const std::vector<std::vector<int8_t>>& weight_mat) {
        std::vector<std::vector<double>> out_batch;
        out_batch.reserve(input_batch.size());
        for (const auto& x : input_batch) {
            out_batch.push_back(functional_sim_gemv(x, weight_mat));
        }
        last_batch_ = static_cast<uint32_t>(input_batch.size());
        return out_batch;
    }

    // ------------------------------------------------------------------------
    // 性能模拟: 结合单 LUT 代价模型与 ISPASS 2026 Eq. 5-10 / FIGLUT 模型
    //   M, N, batch_size 若为 0，则自动采用最近一次功能模拟的矩阵尺寸
    // ------------------------------------------------------------------------
    LUTArrayPerfMetrics performance_sim(uint32_t M = 0,
                                        uint32_t N = 0,
                                        uint32_t batch_size = 1) const {
        LUTArrayPerfMetrics pm;
        const auto& tech = config_.tech;
        const uint32_t L = config_.L;
        const uint32_t mu = config_.mu;
        const uint32_t K = config_.K;
        const uint32_t q = config_.q_bitplanes;

        // 获取单个 LUT 的硬件模型指标
        LUTPerfMetrics single_lut = luts_[0]->performance_sim(K, 1, K);

        pm.mapping = single_lut.mapping;
        pm.data_type = config_.data_type;
        pm.L = L;
        pm.mu = mu;
        pm.K = K;
        pm.q_bitplanes = q;
        pm.tile_n = L * mu;
        pm.tile_m = K;
        pm.tile_macs_per_cycle = pm.tile_n * pm.tile_m;
        pm.freq_mhz = tech.freq_mhz;
        pm.bits_per_weight = single_lut.bits_per_weight * static_cast<double>(q);

        // 1. 硬件子模块数量 (ISPASS 2026 Eq. 5-8)
        pm.total_build_adders = static_cast<uint64_t>(single_lut.num_build_adders) * L;
        pm.total_accum_adders = static_cast<uint64_t>(L) * K;
        pm.total_mux_2to1     = static_cast<uint64_t>(single_lut.num_mux_2to1_per_k) * L * K;
        pm.total_lut_regs     = static_cast<uint64_t>(single_lut.num_entries_stored) * L;
        pm.total_out_regs     = static_cast<uint64_t>(K);

        // 2. 解析面积计算 (ISPASS 2026 Eq. 9, 单位换算 um^2 -> mm^2 除以 1e6)
        const double inv_cost = single_lut.requires_sign_inv ? tech.a_inv_um2 : 0.0;
        const double pre_um2  = tech.gamma * tech.a_add_um2 * static_cast<double>(pm.total_build_adders);
        const double post_um2 = tech.gamma * tech.a_add_um2 * static_cast<double>(pm.total_accum_adders);
        const double mux_um2  = tech.gamma * (tech.a_mux_um2 + inv_cost) * static_cast<double>(pm.total_mux_2to1);
        const double reg_um2  = tech.gamma * tech.a_reg_um2 *
                                static_cast<double>(pm.total_lut_regs + pm.total_out_regs);

        pm.pre_add_area_mm2  = pre_um2 * 1e-6;
        pm.post_add_area_mm2 = post_um2 * 1e-6;
        pm.mux_inv_area_mm2  = mux_um2 * 1e-6;
        pm.reg_area_mm2      = reg_um2 * 1e-6;
        pm.total_area_mm2    = pm.pre_add_area_mm2 + pm.post_add_area_mm2 +
                               pm.mux_inv_area_mm2 + pm.reg_area_mm2;

        // 3. 峰值吞吐与面积效率 (按 1 MAC = 2 OPs，考虑位平面 q 的 bit-serial 折减)
        //    对单平面 (q=1) 即 2 * f_clk * n * m，对 q 个位平面需要 q 周期完成一次完整权重乘加
        const double ops_per_sec = 2.0 * (tech.freq_mhz * 1e6) *
                                   static_cast<double>(pm.tile_macs_per_cycle) /
                                   static_cast<double>(q);
        pm.peak_throughput_gops = ops_per_sec * 1e-9;
        pm.area_efficiency_tops_per_mm2 =
            (pm.total_area_mm2 > 0.0) ? ((ops_per_sec * 1e-12) / pm.total_area_mm2) : 0.0;

        // 4. 扇出功耗相对因子 (参考 FIGLUT Fig. 9: K <= 32 时摊薄功耗，K > 32 时扇出驱动开销上升)
        if (K <= 32) {
            pm.fanout_power_factor = (single_lut.relative_lut_power / static_cast<double>(K)) + 0.15;
        } else {
            double excess = std::log2(static_cast<double>(K) / 32.0);
            pm.fanout_power_factor = (single_lut.relative_lut_power / 32.0) + 0.15 + 0.08 * excess;
        }

        // 5. 工作负载周期与有效吞吐估算
        uint32_t eval_M = (M > 0) ? M : last_M_;
        uint32_t eval_N = (N > 0) ? N : last_N_;
        uint32_t eval_B = (M > 0 || N > 0) ? batch_size : (last_batch_ > 0 ? last_batch_ : 1);

        if (eval_M > 0 && eval_N > 0) {
            uint64_t n_tiles = (eval_N + pm.tile_n - 1) / pm.tile_n;
            uint64_t m_tiles = (eval_M + pm.tile_m - 1) / pm.tile_m;
            uint64_t steady_cycles = static_cast<uint64_t>(eval_B) * q * n_tiles * m_tiles;
            uint64_t accum_pipe_stages = ceil_log2_u32(L) + 1;
            uint64_t pipe_fill_drain = single_lut.build_pipeline_stages + accum_pipe_stages;

            pm.workload_macs = static_cast<uint64_t>(eval_B) * eval_M * eval_N;
            pm.total_cycles  = steady_cycles + pipe_fill_drain;
            pm.latency_us    = static_cast<double>(pm.total_cycles) / tech.freq_mhz; // cycles / (MHz) = us
            double total_ops = 2.0 * static_cast<double>(pm.workload_macs);
            pm.effective_gops = total_ops / (pm.latency_us * 1e3); // ops / (us * 1e3) = GOPS
            double theoretical_macs = static_cast<double>(pm.total_cycles) *
                                      static_cast<double>(pm.tile_macs_per_cycle) /
                                      static_cast<double>(q);
            pm.array_utilization = static_cast<double>(pm.workload_macs) / theoretical_macs;
        }

        return pm;
    }

private:
    LUTArrayConfig config_;
    std::vector<std::unique_ptr<LUT>> luts_;
    uint32_t last_M_ = 0;
    uint32_t last_N_ = 0;
    uint32_t last_batch_ = 0;
};

} // namespace lut_sim