# FIGLUT Python 分析模型与 DSE 指南

本目录评估权重量化 GEMM `Y[T,N] = X[T,K] × W[N,K]ᵀ`。输入一个层的形状、位宽和架构参数，即可得到命令各阶段周期、端到端延时、逐级数据流量和操作次数。大矩阵按相同描述符的形状和重复次数统计，无需生成真实矩阵。小规模权重数值校验有单独入口。

## 运行、查看轨迹、扫参

在 WSL Ubuntu 中执行，使用 Python 3 标准库。

```bash
cd /home/xzy/LUT-DSE/FIGLUT/src/sim
python3 figlut.py
python3 figlut.py run --config baseline.json --json /tmp/figlut-report.json --trace /tmp/figlut-trace.json
python3 figlut.py verify
python3 -m unittest discover -v
```

默认配置运行 FIGLUT-I、BCQ、Q4，`T=32,N=64,K=64`。其 **2302 个命令周期**中有 2048 个 FP32 结果输出握手周期；默认 DMA 假设下，**系统为 3278 周期**，100 MHz 下为 **32.78 µs**。若只比较片上描述符，使用 `--set memory.feed=resident`。若要重跑当前工程的 RTL 基准，在本目录执行 `(cd .. && ./run_tests.sh --benchmark)`。

以下实验固定每条纵向表链路为 128 bit/拍，比较三种映射，让查表与链路代价在输出中可见。第二个实验改变权重位宽和标量输出接口宽度，生成 9 个设计点。

```bash
python3 figlut.py sweep --set arch.table_link_bits_per_cycle=128 \
    --axis workload.mode=binary,bipolar,bcq --csv /tmp/figlut-modes.csv
python3 figlut.py sweep --axis workload.planes=2,4,8 \
    --axis arch.output_words_per_cycle=1,4,16 --csv /tmp/figlut-ports.csv
python3 figlut.py run --set workload.tokens=17 --set workload.channels=75 \
    --set workload.k=141 --set workload.group_size=40 --trace /tmp/figlut-tail.json
```

`--axis` 取笛卡尔积，每行一个设计点。`--set` 在 JSON 配置上逐项覆盖。JSON 可只写改动的字段，例如 `{"workload":{"k":4096,"channels":4096},"memory":{"bytes_per_cycle":32}}`。模型保留生效配置，便于与周期报告一起归档。一个工作负载使用统一的位面数 q；逐层混合精度模型可逐层指定 q，再按真实执行次数累加各层周期。

## 三种映射及一个可手算的点积

论文 §II-B 式 (1)–(3)、图 1 给出双极性权重表示。下表令 `dᵢ∈{0,1}`，`bᵢ=2dᵢ−1`，`t` 为整数码，`s` 为正量化步长，`Z` 为整数零点。q 位两补码的位权为 `cᵢ=2ⁱ`，最高位的位权改为 `−2^(q−1)`；无符号码的所有位权均为正。

| `workload.mode` | 权重、系数与重编码 | 生成器和查表 |
|---|---|---|
| `binary` | `w=s(t−Z)=Σ(s cᵢ)dᵢ−sZ`，有符号码保留原两补码位流 | 完整子集和表，深度 `2^μ`；全零键返回 0。μ=4 时，零与 4 个单元素直接布线，其他 11 项各需一次合并加法。 |
| `bipolar` | 保留上述物理位流，`αᵢ=s cᵢ/2`，`z=−sZ+Σαᵢ`，`w=z+Σαᵢbᵢ` | 采用符号互补，深度 `2^(μ−1)`；μ=4 时图 11 的共享网络执行 6+8 次加法。 |
| `bcq` | 可直接给出已量化的独立 `αᵢ,z` 和各符号位面。均匀有符号整数精确转码时，用有序无符号码 `u=t+2^(q−1)`，翻转最高位，同步平移零点，再把各正位权减半并修正偏移。 | 同一双极性半表。相同 q、形状、链路及接口条件下，`bipolar` 与 `bcq` 的周期和流量一致；能在较低 q 下达到目标精度时，可将对应 q 纳入 DSE。 |

输入为原生模型时，`native_bcq` 保留给定符号与系数。若给定实数目标与一个固定 BCQ 码本，`recode_bcq` 可离线枚举候选码，选择绝对误差最小的一项，同距取最低无符号码。目标权重可能落在码本之外，误差可用 `group.decode()` 与原权重逐项比较。训练系数、量化误差与离线编码时间应单独评估。

**带尾部的 INT3 例子。** 取 `x=[1,−2,3,0.5,4,−1,2]`，两补码整数 `t=[−4,−3,−1,0,1,2,3]`，`s=0.5,Z=1`。有序码为 `[0,1,3,4,5,6,7]`，系数为 `[0.25,0.5,1]`，`z=−0.75`。每 4 个输入建一张表，第二组的第 4 个激活与物理位补 0。第一个激活对应 key 最高位。

| 位面 | 两组 key（按 K 顺序） | 第一组读值 | 第二组读值 | 位面和 |
|---|---|---:|---:|---:|
| 0 | `0110`、`1010` | −0.5 | 7 | 6.5 |
| 1 | `0010`、`0110` | 3.5 | −3 | 0.5 |
| 2 | `0001`、`1110` | −1.5 | 5 | 3.5 |

只保存最高位为 1 的表项。例如第一组 `0110` 的互补键是 `1001`，存值 `1−(−2)−3+0.5=0.5`，读出后取负得到 `−0.5`。激活和为 7.5，最终点积为 `0.25×6.5+0.5×0.5+1×3.5−0.75×7.5=−0.25`。执行 `verify` 可同时查看三种模式的系数、最高位和点积，另有一组独立非均匀系数的示例。

## 分块与命令时序

默认阵列取自论文 §III、§IV-B 的几何规格，`rows=2, cols=16, slices=4, lanes=32, μ=4`，共 128 个 PE、4096 个 RAC。此工程 RTL 让切片同时处理不同 token 并共享键，输出通道映射为 `row×lanes+lane`，归约位置映射为 `col×μ+j`。权重驻留一个位面，在此位面的各 token 组之间复用。每个描述符标记所属输出 tile 的首段与末段，首段清零，末段输出，中间段把贡献累加到片上部分和。

K 段的切分点取 `0,K`、`cols×μ` 的倍数和 `group_size` 的倍数的并集，每一段从局部列 0 重新打包。例如 `K=141, group_size=40, cols×μ=64`，边界为 `0,40,64,80,120,128,141`。每个段内先做各位面缩放，再对每个有效 token × 通道施加一次该段的 `z·Σx`。一个描述符内的命令周期可逐项复算。令 `t,n` 为局部有效 token 和通道，`g=ceil(t/slices)`，`b` 为一张表的链路拍数：

| 阶段 | 周期及含义 |
|---|---|
| `clear` | 首段 `g` 拍，其他段为 0 |
| `load_keys` | 每位面 `ceil(rows×cols/key_pes_per_cycle)`，尾块仍依次装入物理 PE |
| `issue` | 每位面 `1+(g−1)×max(issue_interval,b)`，依次发射 token 组 |
| `drain` | 每位面 `generator_latency+rows×(row_hop_latency+b−1)+cols×rac_latency`，等待最后一个 token 组离开流水线 |
| `offset` | 每个非空段 `g` 拍，平面的缩放已随退休执行 |
| `stream` | 末段 `ceil(t×n/output_words_per_cycle)`，结果以 token 优先顺序输出 |
| `finish, observe_done` | 各 1 拍，口径与本工程 testbench 的“接受至观测完成”一致 |

`arch.table_link_bits_per_cycle=0` 表示每个生成器到首行、各行间的单条链路可整表并行传送，此时 `b=1`。设为正数时，`b=ceil(表深×表项位宽/链路位宽)`；每跳收全表再向下传输，独立链路可以并行。F 路径表项 32 bit；默认 I 路径为 16 bit。以 I、μ=4、128 bit/拍为例，半表 128 bit 一拍传完，全表 256 bit 需两拍。在完整基准 tile 上，Q4 的命令周期从半表 2302 拍变为全表 2338 拍。两种表在默认整表并行设置下均为 2302 拍，实际传输位数和建表加法数仍有差别。修改 `μ` 会同时改变 K 分块、RAC 数所对应的输入跨度和表深。生成器实现的流水级数用 `generator_latency` 显式设置。

### RTL 核对点

满 tile、FIGLUT-I 双极性半表、`out_ready=1`，100 MHz，配置写位于命令之外。本工程已测数据见 [RTL 基准说明](../README.md)。

| 权重位数 | 标量配置写次数 | RTL 命令周期 | 模型命令周期 | 其中标量输出握手 |
|---|---:|---:|---:|---:|
| Q2 | 4288 | 2184 | 2184 | 2048 |
| Q4 | 6464 | 2302 | 2302 | 2048 |
| Q8 | 10816 | 2538 | 2538 | 2048 |

Q4 每位面开销为 `32 装键 + 8 发射 + 19 排空 = 59` 拍。四个位面 236 拍，加清零 8、offset 8、完成和观测 2，得到扣除输出握手的 254 拍（包含输出之后的完成和观测）。满 tile 的 `rac_lookups_useful=32×64×16×4=131072`，`lut_builds=32×16×4=2048`，对应 28672 次生成器加法。当前逐周期实测对齐覆盖上表三组。其他阵列参数、全表及窄链路为在同一调度上的分析预测。

## 片上存储、DMA 与外部流量

每个描述符重新装载本段的 FP16 激活、打包键、FP32 α 和 z。默认装载策略在不同输出 tile 间重读激活，在不同 token tile 间重读权重。描述符内有 `k` 个有效归约位置，`L=ceil(k/μ)`。四种标量配置写次数分别为 `t×k, n×q×L, n×q, n`；四条外读流的有效字节数分别为 `2tk, ceil(μnqL/8), 4nq, 4n`，末段写回 `4tn` 字节。Q4 满 tile 的四条外读流共 7424 B，写回 8192 B，标量配置写共 6464 次。

| `memory.feed` | `system_cycles` 计入的服务 |
|---|---|
| `resident` | 所有操作数已到片上，仅计命令及其输出握手。报告仍列出该工作负载的装载与写回需求，用于比较。 |
| `config` | 每描述符按 `ceil(配置写次数/cfg_words_per_cycle)` 装填片上配置口，再执行命令。 |
| `dma` | 四条独立输入流、末段一条输出流，每条流各自按整 burst 向上取整，每 burst 的服务周期为 `burst_latency+ceil(burst_bytes/bytes_per_cycle)`。末段握手先收集完整输出 tile，再经 DMA 写回。 |

默认 DMA 为 16 B/拍、64 B/burst、每 burst 启动开销 0。这些是可修改的系统建模假设。Q4 满 tile 的 DMA 读占 464 拍，写占 512 拍，单条命令没有预取重叠。采用两个输入 bank 时，下一描述符的读取允许与上一描述符的命令重叠，隐藏量为 `min(本次读取,上次命令)`。单 bank 全部串行。输出 DMA 写回与计算、输入 DMA 读取采用串行服务。总系统周期等于命令周期加当前 feed 选中的读取与写回周期，再减去已隐藏的读取。默认不模拟 DRAM 行命中、缓存替换、仲裁争用或逐周期结果反压。

`memory.input_bank_bytes` 限定**单个输入 bank** 可容纳的最大单描述符打包读取载荷。`memory.psum_bytes` 限定已分配的 FP32 部分和，按最大描述符 `ceil(t/slices)×slices×rows×lanes×4` 字节计算。两者取 0 时随当前分块分配；显式容量不足将报告错误，可缩小 token tile 或调整阵列。输出暂存按输出 tile 建模。资源检查反映当前数据排布所需的容量，SRAM 的实际字宽、端口、宏分块和布局仍需与实现核对。

## 查看报告和周期轨迹

| JSON 部分 | 读数方法 |
|---|---|
| `config, resources` | 归档实际配置，核对阵列资源、位宽、表与缓冲区需求。 |
| `schedule` | 命令数、输出 tile 数和互斥阶段周期。阶段和等于 `timing.command_cycles`。 |
| `activity.operations` | `rac_lookups_useful` 只计合法通道和含有效 K 的列；`rac_lookups_issued` 计所有有效 token 驱动的物理行列/lane；`rac_slots` 还包含最后一个 token 组的空切片。补零尾列每个有效 token 仍建表，正负选择次数表示译码器使用次数。 |
| `activity.cfg_writes, activity.dram_bytes` | 标量命令接口写次数和打包后的有效载荷。burst 补齐造成的接口传输量另外由内存服务模型处理。 |
| `activity.tile_buffer, activity.local_storage, activity.interconnect_bits` | 片上宽字逻辑读取、键/表/部分和寄存器使用与跨模块位数。广播源位数与到达各切片的总位数分别给出。带 `bits` 和 `bytes` 的量保留各自单位。 |
| `timing, utilization` | 查看命令与系统延时、读计算重叠、发射槽及全命令 RAC 利用率。有效 TOPS 用 `2TNK` 和系统用时换算，使用有效标量 MAC 数，便于跨 q 比较。 |

`--trace` 记录 `command_classes`（按描述符类型压缩的代表轨迹，每类有重复次数）和 `memory_timeline`（按实际顺序最多列出前 64 个描述符），`descriptors_shown/descriptors_total` 给出覆盖范围。阶段 `start,stop` 为左闭右开；代表轨迹的时间零点是该命令接受后。每类轨迹的 `activity_per_command` 给出单条命令的分级流量与操作数。乘以 `command_class.count` 后对各类求和，即可重建全层计数。`memory_timeline` 的时间零点是系统启动时，`command[0]` 加上类内阶段偏移即可定位对应系统周期。流水线中的预对齐、建表、查表、列间传播和缩放退休可并行，操作总数与互斥控制阶段周期分别解释。

## API 与微架构修改入口

以下 Python 片段在本目录运行。前半段创建独立的 DSE 设计点，后半段用同一输入编码非均匀权重并验证查表点积。

```python
from config import load_config, override
from core import analyze
from encoding import lookup_dot, native_bcq, recode_bcq

cfg = override(load_config("baseline.json"), "arch.output_words_per_cycle", 4)
report = analyze(cfg)
print(report["timing"]["system_cycles"])
print(report["activity"]["interconnect_bits"]["tables_between_rows"])

x = [1, -2, 3, 0.5]
g = native_bcq([[-1, 1, -1, 1], [-1, -1, 1, 1]], [0.25, 1.5], offset=0.75)
assert lookup_dot(x, g) == 7.25
assert recode_bcq(g.decode(), g.alpha, g.offset) == g
```

| 文件 | 适合修改的内容与回归位置 |
|---|---|
| [config.py](config.py)、[baseline.json](baseline.json) | 各参数取值与默认值。阵列配置包括几何、装键并行度、发射间隔、纵向链路、生成器/行跳/RAC 级延时、结果接口与 `clock_mhz`。μ 支持 1…16，q 支持 1…8。变更后运行 `test_config`。 |
| [encoding.py](encoding.py) | 物理位面、离线重编码、LUT 深度/加法网络和数值验证。改变表压缩方式时同步修改 `mapping_profile`、建表和读表，运行 `test_encoding`。 |
| [schedule.py](schedule.py) | `segment_pattern` 与 `command_classes` 控制 K 切分及大 GEMM 分类；`phase_cycles` 与轨迹控制分阶段时序。更换流水线或加入结构停顿时运行 `test_schedule`。 |
| [activity.py](activity.py) | `datapath_widths`、`descriptor_activity` 给出 F/I 位宽、每段算力与各层流量。更改驻留/广播、预对齐复用或 lane 门控时，核对 `test_activity`。 |
| [memory.py](memory.py) | `descriptor_service`、`analyze_memory` 和 `memory_timeline` 对各数据流算 burst 开销，计算相邻命令的预取重叠，输出有序访存时间线。改变 bank、DMA 或跨 tile 复用时核对 `test_system`。 |
| [core.py](core.py) | `analyze` 连接调度、事件计数和存储服务，检查缓冲容量，输出资源和利用率指标。 |
| [figlut.py](figlut.py) | CLI 入口，单次分析、CSV 笛卡尔扫参、数值演示。新增指标可同时补充终端摘要或 CSV 列。 |

`encoding.lookup_dot` 在实数运算约定下检查码字、表键、尾部和缩放；精确 FP16 输入、FIGLUT-I 指数对齐和 FP32 舍入顺序见 [数值参考](../figlut_ref.py)。运行 `variant=F` 时按相应的浮点数据流和位宽计数，实际浮点 IP 流水级可通过架构参数赋值。运行时接口、切片映射和对齐约定见 [RTL 手册](../../docs/FIGLUT-RTL-Manual.md) 与 [模拟器实现与微架构对齐指南](../../docs/FIGLUT-模拟器实现与微架构对齐指南.md)。

论文 §III-A/B（表 II、图 3–5）对应工作流，§III-C/D（图 6–10）对应共享读与互补半表，§III-E/F（图 11–12）对应生成器和系统层级。论文表 V 的 0.14 TOPS 来自 OPT-6.7B FP16–Q4 系统评估。复现该指标需要相同的层形状、批量和存储系统；当前模型用于逐层时序及数据搬运 DSE。面积、功耗、困惑度和物理时钟收敛需由各自的综合、后端或模型评测流程给出。[论文原文](../../docs/2025-HPCA-FIGLUT.pdf)

