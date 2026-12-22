#include <cassert>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

#include "lut/lut.hpp"
#include "lut/lut01.hpp"
#include "lut/lut11.hpp"
#include "lut/lut101.hpp"

using namespace lut_sim;

// 朴素参考 GEMV 用于校验功能模拟精度
static std::vector<double> naive_gemv(const std::vector<double>& x,
                                      const std::vector<std::vector<int8_t>>& W) {
    std::vector<double> y(W.size(), 0.0);
    for (size_t m = 0; m < W.size(); ++m) {
        double acc = 0.0;
        for (size_t n = 0; n < x.size(); ++n) {
            acc += static_cast<double>(W[m][n]) * x[n];
        }
        y[m] = acc;
    }
    return y;
}

static double max_abs_error(const std::vector<double>& a, const std::vector<double>& b) {
    assert(a.size() == b.size());
    double err = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        err = std::max(err, std::abs(a[i] - b[i]));
    }
    return err;
}

// ============================================================================
// Test 1: 三种派生 LUT 单体功能与编码校验
// ============================================================================
static void test_single_luts() {
    std::cout << "========================================================\n";
    std::cout << "[Test 1] Single LUT Functional & Performance Verification\n";
    std::cout << "========================================================\n";

    std::vector<double> acts = {1.5, -2.25, 0.75, 3.0};
    LUTConfig cfg;
    cfg.mu = 4;
    cfg.data_type = DataType::FP16;
    cfg.tech = TechAreaParams::tsmc16nm_fp16();

    // 1) LUT01: {0, 1}
    {
        LUT01 lut(cfg);
        std::vector<int8_t> w = {1, 0, 1, 1};
        double got = lut.functional_sim(acts, w);
        double ref = 1.5 + 0.75 + 3.0;
        assert(std::abs(got - ref) < 1e-9);
        auto pm = lut.performance_sim(32);
        std::cout << "  LUT01  (mu=4): PASS | stored=" << pm.num_entries_stored
                  << ", build_adders=" << pm.num_build_adders
                  << ", key_bits=" << pm.key_bitwidth << "\n";
    }

    // 2) LUT11: {-1, +1} (hFFLUT)
    {
        LUT11 lut(cfg);
        std::vector<std::vector<int8_t>> ws = {
            {-1, -1, -1, -1},
            {+1, +1, +1, +1},
            {+1, -1, +1, -1},
            {-1, +1, -1, +1}
        };
        auto outs = lut.functional_sim(acts, ws);
        for (size_t i = 0; i < ws.size(); ++i) {
            double ref = 0.0;
            for (size_t j = 0; j < acts.size(); ++j) ref += ws[i][j] * acts[j];
            assert(std::abs(outs[i] - ref) < 1e-9);
        }
        auto pm = lut.performance_sim(32);
        std::cout << "  LUT11  (mu=4): PASS | stored=" << pm.num_entries_stored
                  << ", build_adders=" << pm.num_build_adders
                  << " (FIGLUT=14), key_bits=" << pm.key_bitwidth << "\n";
    }

    // 3) LUT101: {-1, 0, +1} (Ternary LUT)
    {
        LUT101 lut(cfg);
        std::vector<std::vector<int8_t>> ws = {
            {0, 0, 0, 0},
            {+1, -1, 0, +1},
            {-1, +1, 0, -1},
            {0, 0, -1, +1}
        };
        auto outs = lut.functional_sim(acts, ws);
        for (size_t i = 0; i < ws.size(); ++i) {
            double ref = 0.0;
            for (size_t j = 0; j < acts.size(); ++j) ref += ws[i][j] * acts[j];
            assert(std::abs(outs[i] - ref) < 1e-9);
        }
        auto pm = lut.performance_sim(32);
        std::cout << "  LUT101 (mu=4): PASS | stored=" << pm.num_entries_stored
                  << ", build_adders=" << pm.num_build_adders
                  << " (ISPASS Eq.2=44), key_bits=" << pm.key_bitwidth
                  << " (" << std::fixed << std::setprecision(2)
                  << pm.bits_per_weight << " b/w)\n\n";
    }
}

// ============================================================================
// Test 2: LUTArray 功能模拟 (含非整除边界填充 + FIGLUT BCQ 多位平面 GEMV)
// ============================================================================
static void test_lut_array_functional() {
    std::cout << "========================================================\n";
    std::cout << "[Test 2] LUTArray GEMV & BCQ Functional Verification\n";
    std::cout << "========================================================\n";

    std::mt19937 rng(42);
    std::uniform_real_distribution<double> act_dist(-2.0, 2.0);

    // 故意选择非整除维度以验证分块与尾部填充逻辑
    const uint32_t M = 70;
    const uint32_t N = 135;

    std::vector<double> x(N);
    for (auto& v : x) v = act_dist(rng);

    // 2.1 测试 {0, 1} LUTArray
    {
        std::uniform_int_distribution<int> w_dist(0, 1);
        std::vector<std::vector<int8_t>> W(M, std::vector<int8_t>(N));
        for (auto& row : W) for (auto& v : row) v = static_cast<int8_t>(w_dist(rng));

        auto cfg = LUTArrayConfig::ispass_fp16_32x32();
        auto arr = LUTArray::create<LUT01>(cfg);
        auto y_lut = arr.functional_sim_gemv(x, W);
        auto y_ref = naive_gemv(x, W);
        double err = max_abs_error(y_lut, y_ref);
        assert(err < 1e-9);
        std::cout << "  LUTArray<LUT01>  GEMV (" << M << "x" << N << "): PASS | max_err=" << err << "\n";
    }

    // 2.2 测试 {-1, +1} LUTArray + FIGLUT Q4 BCQ (4 个 bit-plane + scaling + offset z)
    {
        constexpr uint32_t q = 4;
        std::uniform_int_distribution<int> b_dist(0, 1);
        std::uniform_real_distribution<double> alpha_dist(0.05, 0.5);

        std::vector<std::vector<std::vector<int8_t>>> B(
            q, std::vector<std::vector<int8_t>>(M, std::vector<int8_t>(N)));
        std::vector<std::vector<double>> alphas(q, std::vector<double>(M));
        std::vector<double> offsets_z(M);

        for (uint32_t p = 0; p < q; ++p) {
            for (uint32_t m = 0; m < M; ++m) {
                alphas[p][m] = alpha_dist(rng);
                for (uint32_t n = 0; n < N; ++n) {
                    B[p][m][n] = b_dist(rng) ? 1 : -1;
                }
            }
        }
        for (uint32_t m = 0; m < M; ++m) offsets_z[m] = alpha_dist(rng);

        // 参考解: w_mn = sum_p (alpha_pm * B_pmn) + z_m
        std::vector<double> y_ref(M, 0.0);
        for (uint32_t m = 0; m < M; ++m) {
            double acc = 0.0;
            for (uint32_t n = 0; n < N; ++n) {
                double w_eff = offsets_z[m];
                for (uint32_t p = 0; p < q; ++p) {
                    w_eff += alphas[p][m] * static_cast<double>(B[p][m][n]);
                }
                acc += w_eff * x[n];
            }
            y_ref[m] = acc;
        }

        auto cfg = LUTArrayConfig::figlut_fp16_q4();
        auto arr = LUTArray::create<LUT11>(cfg);
        auto y_lut = arr.functional_sim_bcq_gemv(x, B, alphas, offsets_z);
        double err = max_abs_error(y_lut, y_ref);
        assert(err < 1e-8);
        std::cout << "  LUTArray<LUT11>  FIGLUT Q4 BCQ (" << M << "x" << N << "): PASS | max_err=" << err << "\n";
    }

    // 2.3 测试 {-1, 0, +1} LUTArray (ISPASS 2026 Ternary)
    {
        std::uniform_int_distribution<int> t_dist(-1, 1);
        std::vector<std::vector<int8_t>> W(M, std::vector<int8_t>(N));
        for (auto& row : W) for (auto& v : row) v = static_cast<int8_t>(t_dist(rng));

        auto cfg = LUTArrayConfig::ispass_fp16_32x32();
        auto arr = LUTArray::create<LUT101>(cfg);
        auto y_lut = arr.functional_sim_gemv(x, W);
        auto y_ref = naive_gemv(x, W);
        double err = max_abs_error(y_lut, y_ref);
        assert(err < 1e-9);
        std::cout << "  LUTArray<LUT101> Ternary GEMV (" << M << "x" << N << "): PASS | max_err=" << err << "\n\n";
    }
}

// ============================================================================
// Test 3: 复现 ISPASS 2026 DSE 趋势 (mu 扫描 & Tile 尺寸扩展性)
// ============================================================================
static void test_ispass_dse_reproduction() {
    std::cout << "========================================================\n";
    std::cout << "[Test 3] ISPASS 2026 DSE: Group Size (mu) & Tile Scaling\n";
    std::cout << "========================================================\n";

    auto sweep_mu = [](DataType dt, uint32_t tile_dim) {
        std::cout << "\n  --- Ternary LUT101 (" << to_string(dt)
                  << ", Tile ~ " << tile_dim << "x" << tile_dim << ") ---\n";
        std::cout << "  mu |  L |  K | Pre+(mm2) | Post+(mm2) | MUX(mm2) | Total(mm2) | TOPS/mm2\n";
        std::cout << "  ---+----+----+-----------+------------+----------+------------+---------\n";
        for (uint32_t mu = 1; mu <= 5; ++mu) {
            LUTArrayConfig cfg;
            cfg.mu = mu;
            cfg.L = (tile_dim + mu - 1) / mu; // 保持 L*mu >= tile_dim
            cfg.K = tile_dim;
            cfg.data_type = dt;
            cfg.tech = TechAreaParams::default_for(dt);

            auto arr = LUTArray::create<LUT101>(cfg);
            auto pm = arr.performance_sim();
            std::cout << "  " << std::setw(2) << mu
                      << " | " << std::setw(2) << cfg.L
                      << " | " << std::setw(2) << cfg.K
                      << " | " << std::setw(9) << std::fixed << std::setprecision(4) << pm.pre_add_area_mm2
                      << " | " << std::setw(10) << pm.post_add_area_mm2
                      << " | " << std::setw(8) << pm.mux_inv_area_mm2
                      << " | " << std::setw(10) << pm.total_area_mm2
                      << " | " << std::setw(8) << std::setprecision(2) << pm.area_efficiency_tops_per_mm2
                      << "\n";
        }
    };

    // 验证论文核心结论: FP16 最优在 mu=3，INT8 最优在 mu=2
    sweep_mu(DataType::FP16, 32);
    sweep_mu(DataType::INT8, 96);

    // 验证核心规模扩展性 (ISPASS Fig. 7: 8x8 -> 32x32 -> 64x64 -> 96x96)
    std::cout << "\n  --- Tile Size Scaling (FP16, mu=3, ISPASS Fig. 7) ---\n";
    for (uint32_t n : {8u, 32u, 64u, 96u}) {
        LUTArrayConfig cfg;
        cfg.mu = 3;
        cfg.L = (n + cfg.mu - 1) / cfg.mu;
        cfg.K = n;
        cfg.data_type = DataType::FP16;
        cfg.tech = TechAreaParams::tsmc16nm_fp16();
        auto arr = LUTArray::create<LUT101>(cfg);
        auto pm = arr.performance_sim();
        std::cout << "  Tile " << std::setw(2) << n << "x" << std::setw(2) << n
                  << " (L=" << std::setw(2) << cfg.L << ", K=" << std::setw(2) << cfg.K << ")"
                  << " | Area=" << std::fixed << std::setprecision(4) << pm.total_area_mm2 << " mm^2"
                  << " | Eff=" << std::setprecision(2) << pm.area_efficiency_tops_per_mm2 << " TOPS/mm^2\n";
    }
    std::cout << "\n";
}

// ============================================================================
// Test 4: 三类 LUTArray 在典型 LLM Decode GEMV (4096 x 4096) 上的性能对比
// ============================================================================
static void test_llm_workload_comparison() {
    std::cout << "========================================================\n";
    std::cout << "[Test 4] LLM Decode GEMV (4096 x 4096, batch=1) Comparison\n";
    std::cout << "========================================================\n";

    constexpr uint32_t M = 4096;
    constexpr uint32_t N = 4096;

    // 1. {0, 1} LUTArray (1-bit 权重, L=8, mu=4, K=32, FP16)
    {
        LUTArrayConfig cfg;
        cfg.L = 8; cfg.mu = 4; cfg.K = 32; cfg.q_bitplanes = 1;
        cfg.data_type = DataType::FP16;
        cfg.tech = TechAreaParams::tsmc16nm_fp16();
        auto arr = LUTArray::create<LUT01>(cfg);
        std::cout << arr.performance_sim(M, N, 1).summary_string() << "\n";
    }

    // 2. {-1, +1} FIGLUT Preset (4-bit BCQ, L=32, mu=4, K=32, 28nm 100MHz)
    {
        auto cfg = LUTArrayConfig::figlut_fp16_q4();
        auto arr = LUTArray::create<LUT11>(cfg);
        std::cout << arr.performance_sim(M, N, 1).summary_string() << "\n";
    }

    // 3. {-1, 0, +1} ISPASS 2026 Optimal FP16 32x32 Preset (L=11, mu=3, K=32, 16nm 500MHz)
    {
        auto cfg = LUTArrayConfig::ispass_fp16_32x32();
        auto arr = LUTArray::create<LUT101>(cfg);
        std::cout << arr.performance_sim(M, N, 1).summary_string() << "\n";
    }

    // 4. {-1, 0, +1} ISPASS 2026 TENET-Opt INT8 Preset (L=34, mu=2, K=30, 16nm 500MHz)
    {
        auto cfg = LUTArrayConfig::ispass_tenet_opt();
        auto arr = LUTArray::create<LUT101>(cfg);
        std::cout << arr.performance_sim(M, N, 1).summary_string() << "\n";
    }
}

int main() {
    test_single_luts();
    test_lut_array_functional();
    test_ispass_dse_reproduction();
    test_llm_workload_comparison();
    std::cout << "All tests completed successfully.\n";
    return 0;
}