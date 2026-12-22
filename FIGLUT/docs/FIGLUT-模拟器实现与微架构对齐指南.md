# FIGLUT 模拟器实现与微架构对齐指南

本文使用与 PPT 相同的两 token 算例，覆盖从量化权重到逐周期事件，再到 GEMM 吞吐的实现路径。论文依据为 Gunho Park 等，*FIGLUT: An Energy-Efficient Accelerator Design for FP-INT GEMM Using Look-Up Tables*，HPCA 2025，pp. 1098–1111。[原文 DOI](https://doi.org/10.1109/HPCA61900.2025.00085)

## 1. 固定张量与数值契约

令 X[T,K] 是激活，W[M,K] 是已量化且可重建的实数权重，Y = X Wᵀ。T 是 token 行数，M 是输出通道数，K 是归约维。每个输出通道有 q 个二值位面。对分组量化，g 表示共享缩放和偏移的量化组，h 表示组内每 μ 个激活划出的查表小组。量化组和查表小组可以具有不同大小。论文式 (2)、(3) 中的符号给出以下展开。

```text
w[m,j] = z[m,g] + Σᵢ α[m,g,i] · b[m,i,j]       b ∈ {−1,+1}
S[t,m,g,i] = Σⱼ∈g b[m,i,j] · X[t,j]
Y[t,m] = Σg ( Σᵢ α[m,g,i] · S[t,m,g,i] + z[m,g] · Σⱼ∈g X[t,j] )
```

每个物理 tile 只覆盖量化组的一段时，允许先累积该段的位面和，随后再乘 α。遇到 α 或 z 改变时必须保留量化组边界。若使用无符号码 u、尺度 s、整数零点 Z 且 w=s(u−Z)，采用 bᵢ=2bitᵢ(u)−1 后，αᵢ=s·2ⁱ/2，z=s((2^q−1)/2−Z)。先用极值码和零点码比对反量化结果，再向阵列传键。非均匀 BCQ 直接从模型读取独立 αᵢ。

**半表。** 本指南按表 II 固定 MSB=0 一侧，0 对应 −1，键最左位配激活组的第一项。令低位掩码 L=2^(μ−1)−1，符号位 s=key>>(μ−1)，地址 a=(key & L) XOR (s·L)。RAC 读到的值是 s=0 时 H[a]、s=1 时 −H[a]。μ=4 存 8 项。图 11 画出的树固定 +x₁，可以通过调整符号/地址与上述表示互换。硬件版用两级树生成，第一层含前二项的 2 种、后二项的 4 种，第二层组合为 8 项，共 14 次加法。树的加法顺序会影响有限精度舍入。

**数值变体。** FIGLUT-F 用 FP 表值与 FP RAC。FIGLUT-I 把同一对齐范围内的 FP 转为共同指数和有符号整数尾数，再建表、查表、累加并恢复数值尺度。表 IV 的精度实验用 FP16 激活、Q4 RTN、FP32 累加。把共同指数的范围、尾数/守护位宽、移位舍入、溢出和最终转回 FP 的位置做成独立数值配置；论文未完整披露这些位级细节。首版可在有限且正常的输入上用高精度参考模型比对 F，按 RTL 再补充 I 的 bit-exact 实现。记录累加顺序与 dtype 便于追查舍入。

## 2. 可运行的功能参考

以下 Python 3 程序仅用标准库。复制整个代码块运行。H 只模拟逻辑表项，代码中的复用次数不能当成物理生成器活动数。两条路径独立地产生每个点积，程序另行验证四张半表的全部 64 种键查询。

```python
X = [[1, 2, -1, 3, 2, -2, 1, 1], [0, 1, 2, -1, 1, 0, 2, -2]]
# [输出][位面][输入小组]，每个键含四个符号
keys = [[(0b0011, 0b1010), (0b1010, 0b0011)],
        [(0b1100, 0b0110), (0b0011, 0b1110)],
        [(0b0011, 0b0101), (0b0110, 0b1010)]]
alpha = [(1, .5), (.5, 1.5), (1, .25)]
offset = [.5, -.5, 0]
mu = 4

def sign(key, j):
    return 1 if key & (1 << (mu - 1 - j)) else -1

def signed_dot(x, key):
    return sum(a * sign(key, j) for j, a in enumerate(x))

def lookup(half, key):
    mask = len(half) - 1
    flip = key >= len(half)
    addr = (key & mask) ^ (mask if flip else 0)
    return -half[addr] if flip else half[addr]

outputs, query_count = [], 0
for token, x in enumerate(X):
    groups = [x[i:i+mu] for i in range(0, len(x), mu)]
    tables = [[signed_dot(g, key) for key in range(8)] for g in groups]
    for h, g in zip(tables, groups):
        assert all(lookup(h, key) == signed_dot(g, key) for key in range(16))
    y = []
    for m, planes in enumerate(keys):
        partials = []
        for plane in planes:
            partials.append(sum(lookup(h, k) for h, k in zip(tables, plane)))
            query_count += len(groups)
        result = sum(a * p for a, p in zip(alpha[m], partials)) + offset[m] * sum(x)
        weight = [offset[m] + sum(alpha[m][i] * sign(plane[j//mu], j%mu)
                      for i, plane in enumerate(planes)) for j in range(len(x))]
        assert result == sum(a*w for a, w in zip(x, weight))
        y.append(result)
        print("token", token, "channel", m, "planes", partials, "output", result)
    outputs.append(y)
assert outputs == [[5, -6.5, -4.75], [7, 7.5, -2.75]] and query_count == 24
```

**第一个回归向量。** token 0 右组 G₁=[2,−2,1,1]。按地址 0…7 排出的半表为 [−2,0,0,2,−6,−4,−4,−2]。通道 A 在位面 0 以键 1010 读取 H₁[101] 并翻转符号，读出 +4；左组键 0011 读出 −1。两列合成 S₀=3。位面 1 得 S₁=−3，最终 A=1×3+0.5×(−3)+0.5×7=5。

## 3. 模块接口与状态

下表前两列描述论文结构。事件名称、状态和背压契约是建议的模拟器接口。所有在途事件携带 tile、token、K 段、输出块、量化组与位面标识。填充槽另外带 valid 掩码。对共享表与键寄存器使用版本号，方便检查在途数据。

| 模块及来源 | 输入、输出与职责 | 状态、资源、事件和计数 |
|---|---|---|
| 控制器与分块，图 5、12 | 接受 GEMM 描述、地址与量化元数据，发出装载、执行、写回请求。权重驻留，当前 tile 内先依次处理各位面 | tile、plane 游标和依赖计数。一次装入权重 tile 后流过对应输入行。位面完成后切换键，再流过输入行；全部位面完成后换 tile。计装载等待和尾块 |
| DMA、AXI、共享 DRAM，图 12 | 接受带地址与长度的请求，向片上缓冲返回数据或提交输出 | 总线宽度、频率、突发、启动延迟、并发上限、读写仲裁。记录有效及总线对齐后的字节、完成时刻。主机读共享结果，单独建模必要的回写 |
| Weight/Input/Unified/Psum 缓冲，图 4、12 | 保存位面键、元数据、激活、中间和和 VPU 输出。申请读写端口并提供就绪事件 | 每一 bank 的容量、端口、双缓冲槽与引用计数。空闲→装载→就绪→使用→释放。片上重读与外存流量分别计数 |
| 激活错拍、预对齐，§III-B、IV | 将每 μ 个激活按列送入生成器。I 路径输出共同指数与整数尾数，F 路径传 FP | FIFO、valid、输入组版本、指数元数据。参数含对齐域、端口、延迟 L、发射间隔 II。记录有效组和反压拍 |
| 半表生成器，图 11 | 收到完整激活组后发出 2^(μ−1) 个表项及版本 | 输入槽、两级运算树与输出队列。为每次实际建表增加 gen_count。只在 μ=4 且采用论文树时记 14 次加法；不同 μ 换模板 |
| PE 的 hFFLUT 与纵向转发，图 4、7、10 | 接收本列生成或上一行转发的表，驱动 k 条独立选择器，并向下一行提供此表 | 表槽与版本，读取、装表、链路服务分别预约。跨行转发计一次链路传输，不重复计生成。保证同时访问不同地址不会添加 SRAM bank 冲突 |
| 权重键寄存器与 RAC，图 4、7、10 | 每 lane 保存 μ 位键，解码地址、读表、翻符号并累加左邻部分和，向右邻输出 | 每 lane 的驻留位面、通道和 valid。需要同 token/组/位面的表与部分和。统计有效读、预留发射槽、掩蔽槽、RAC 加法与部分和跳数 |
| 列末缩放、跨位面累加、offset，图 4 | 将列末和乘 α，按 token/通道/量化组归约；在正确范围加 z·sum(X)，写 Psum 或输出 | 累加器标签、位面完成位图、分段覆盖范围、Psum 端口。检测重复提交、丢位面与部分和读改写冲突 |
| VPU、输出提交，§III-F、图 12 | 消费完整 GEMM 结果，按工作负载执行非 GEMM 算子，产出统一缓冲数据 | GEMM-only 模式到指定边界截止。端到端模式配置向量吞吐、操作序列与回写；记录最后提交时刻，区分两种计时范围 |
| 观测与校准，§IV | 消费各模块提交事件，导出轨迹、资源使用、字节、周期、能量 | 使用稳定的事件 schema，把能耗系数版本和数值/微架构配置一起写入结果 |

## 4. 周期引擎和资源仲裁

建议拆成四层。functional 层只提供点积、键打包和半表参考；mapping 层把层描述降低成带依赖的 tile/plane 任务；timing 层调度流水线、队列、SRAM、DMA；metrics 层只观察提交成功的事件。更换微架构时保持层描述、数学参考和统计分母稳定。

**周期语义。** 在周期 c 起点公开 ready_cycle ≤ c 的结果，仲裁依赖满足且输入可读、资源可预约、下游有空间的任务，按固定优先级或轮询只接受一次。在周期末提交消耗、资源预留和新事件。一次发射的结果在 c+L 可用，资源下次允许发射的时刻为 c+II，分别配置 L 和 II。同步传递采用寄存器边界；同拍旁路仅由配置显式允许。队列满时上游保留 payload、valid 与标签，重复评估时不得重复记账。若有消费者尚未完成，禁止覆盖其表或键版本。

```text
for cycle c:
    retire all completions ready at c
    make eligible tasks from valid operands and free destination credits
    arbitrate per shared DMA channel, bank port, gen, PE lane and link
    reserve resources and schedule completions at c + latency
    commit accepted launches and sample queues, occupancy and stalls
stop after last requested write retires and counted tasks drain
```

**一条可单测的波前。** 1 行 2 列，每列 3 个有效 RAC，两个 token、一个位面，首列首个输入就绪。假设各列 L=II=1，生成和缓存已供给，无冲突。拍 0 第一列取得 token 0 左组和；拍 1 第一列处理 token 1，同时第二列把 token 0 的右组加上；拍 2 第二列完成 token 1。按半开区间 [0,3) 计 3 拍，其中有效查询 2×2×3=12。两个位面共 24 次有效查询。实际总延迟另含键装载、表生成、按需排空、重放、缩放与写回；能与计算并行的部分按事件时间线重叠。

**片上容量与映射。** 一个键块的最低有效载荷为“有效输出通道数 × 每位面有效键位数”，按格式分别计压缩位流、字节打包、行对齐与 DMA 突发填充。输入组最后不足 μ 个时补零激活，同时以 valid 区分有意义的标量与硬件占用槽。输出尾块用 lane mask。跨量化组不得把带不同 α/z 的子和并成同一未标记的和。双缓冲仅在另一槽可写、消费者已释放且端口/带宽允许时并行。满 tile 大于槽容量时重新分块，或报告配置不可行。

## 5. 参数、指标与对齐顺序

| 类别 | 已知值或来源 | 推荐配置和校准方式 |
|---|---|---|
| 计算几何 | §III-C–E 使用 μ=4，k=32，每 PE 一张半表，8 项。§IV-B 报告 2×16×4 阵列 | 保存原始维度并明确本模型的 rows、cols、MPU 映射。图 12 有 4 个 MPU。对照 RTL 核定物理副本和广播范围，避免在总数上再乘一次 4 |
| 工艺与精度 | §IV 为 28 nm、100 MHz；F 与 I 两条路径；表 IV 的实验为 FP16-Q4 RTN、FP32 累加 | 数值配置与时序解耦。若修改 k 或 μ，复核扇出、时钟、表规模和加法树，按新综合结果替换延迟、面积、能耗 |
| 时序资源 | 图 4、12 给出连接和双缓冲，未给齐逐级周期、DMA 细节、所有 SRAM 容量与端口 | 配置 L/II、链路宽、bank 映射、各 buffer 字节数、读写端口、DMA 带宽/启动开销、表保留策略、VPU 能力。每项记单位、来源和置信度；归档运行配置 |
| 工作负载 | 层的 T、M、K，逐层或逐组 q，量化系数、输入/输出精度与布局 | 混合 2.4 位由实际各层/组整数 q 与权重数量形成平均值；调度按真实整数位面数。记录每层及全网汇总，交代预填充/解码、批量和边界 |
| 校准点 | 表 V 的 OPT‑6.7B、FP16-Q4，FIGLUT 为 0.14 TOPS、0.29 W、0.47 TOPS/W，正文批量为 32；LUT-GEMM GPU 栏另有 batch=1 限制 | 这些是四舍五入的工作负载结果。按论文 §IV-B 纳入片外传输延迟与能耗，DRAM 面积不计。表 IV 的 WikiText‑2 PPL 用作精度检查，单独评估模型量化 |
| 能耗 | 表 III 的归一化 LUT 功耗 1.000/0.494，对应 FFLUT/hFFLUT；MUX+Decoder 分别 0.003/0.005 | 只在相同实验条件比较模块相对值。获取目标 RTL、SRAM/DRAM 模型的每事件能量和静态功率后再报告绝对 W、TOPS/W |

**性能分母。** 每层稠密等效运算量定义为 2TMK，以一次乘加计两次操作。latency_s=cycles/f_Hz；TOPS=2TMK/latency_s/10¹²。统一分子后再和论文对齐。有效 RAC 查询为 T·M·q·ceil(K/μ)，前提是整段统一 q 且查表小组未被量化组边界再切分。一般形式对通道、量化组分别累加。实际 gen_count 受 token、K 分块、表保留、跨位面/跨输出 tile 重放影响。组建表次数、PE 内装表次数、RAC 查询次数分别记录。

统计每层开始/结束、首个/最后一个结果、DMA/计算重叠时长、各模块忙碌与阻塞拍、外存与片上读写字节、表转发与部分和转发数。利用率 = 有效 lane 发射 / 可用 lane 发射槽数，注明是否含填充、空闲和写回阶段。并发模块耗时不能相加当作端到端耗时。多个阻塞原因可同时存在，另分配一个主因以重建互斥的停顿分布。

E_total=Σ(N_event·e_event)+P_static·latency_s；W=E_total/latency_s；TOPS/W=TOPS/W_avg。把活动和能耗系数发布范围逐项匹配，避免同一条 DRAM 读同时以“每字节”和“每突发总能耗”重复计入。无绝对系数时输出事件、周期和流量，等待标定后回放。

## 6. 从功能正确到 RTL 对齐

1. **功能回归**。运行第 2 节代码，将输入/键/半表/位面和/输出存成固定向量。增加全 0、全 1、互补键、负激活、负偏移、z=0、独立 α、多个量化组、K 不能整除 μ、M 不能整除 lane 数等测试。无穷、NaN 和溢出按目标硬件数值规范再建立断言。
2. **理想资源回归**。锁定上文两列、单周期配置，检查 token 顺序与 12 次查询；加入位面 1 后按实际合并事件统计 24 次。核对每个 (token,channel,plane,group) 只提交一次，每个输出完全覆盖 K。关闭背压、固定宽度时，匹配最小波前的固定延迟。
3. **容量与背压**。逐个收紧 DMA 带宽、Psum 写端口和队列深度，确认吞吐趋于受限资源可提供的上限，输出保持一致。慢下游触发上游停顿，停顿期间不能重放为额外有效计算。限制端口时检查并发请求仲裁与双缓冲覆盖。
4. **RTL 对齐**。在 DMA 完成、表生成/装入、每次 RAC 接受、列末和、scale 提交、输出退休处同时采样。推荐 CSV/JSONL 字段 cycle,event,tile,token,m,g,h,plane,pe,lane,key,table_version,addr,flip,value,valid,stall_reason。分别比较“按标签的数值”和“按周期的 ready/valid”。定位第一个不同事件，从其输入检查依赖、流水线或端口。
5. **逐层性能与 DSE**。先测单列单 token 与长 token 流，标定 L 和 II；再测跨行转发、尾块、位面切换与片上端口，最后加入片外 DMA。每次只变一类参数，保存硬件修订号、配置哈希、工作负载、种子、基线与差值。对照表 V 时同时列出绝对值、差值和差异原因。在缺少逐级时序、带宽或能耗系数时，用参数扫描展示不确定区间。不要通过修改数值参考来拟合性能。

**快速定位。** 若所有首位为 1 的键都出错，查低位互补和翻符号；若非零 z 时所有输出偏同一量级，查是否漏乘输入和、按位面重复加或跨错量化组。若结果正确但 Q4/Q8 周期比例异常，查按真实 q 重放、填充利用率和 DRAM 瓶颈；若小 batch 准确、大 batch 周期偏差迅速增长，检查 II、资源竞争和表版本驻留时间。
