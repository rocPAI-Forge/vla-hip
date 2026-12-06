# 新模型规划

英文版：[new-models.md](new-models.md)。写于 2026-11-17，尚未动手；每个模型完成时更新对应一节。

状态（2026-12-06）：**v0.4.0** 发布了整批模型：TurboVLA、VLA-Adapter、XR0、XR1 和 X-VLA，另外还有两个不在本规划里的模型：LingBot-VA（世界-动作模型，v0.4.0-rc1 已包含）和 LingBot-VLA-V2（rc1 之后加入，带 RoboTwin 2.0 闭环）。X-VLA 从 v0.4.0-rc1 顺延，2026-12-06 完成。模型没达到规划的地方，在各自小节的 **状态** 里说明。

在现有四个模型（SmolVLA、pi0.5、GR00T N1.7、VLA-JEPA）之外再加五个，一次做一个，新工作量最少的先做。每个都是
vla-hip 自己的 HIP 计算图，建在现有内核上；下面列出的引擎只用来核对数值，不是要移植的代码。一个模型达到现有四个模型的
标准（见文末清单）之后，才开始下一个。

| # | 模型 | 权重 | 结构 | vla-hip 需要新做的 | 参照 |
|---|------|------|------|-------------------|------|
| 1 | TurboVLA | `vrfai/turbovla-libero-gguf`，0.86 GB f32（约 2.15 亿参数），四个 suite 共用一个 checkpoint | 两路视角各过 DINOv3 ViT-B/16，指令过 BERT-base，6 层双向注意力融合（每层带文本增强），3 层 ACT 解码器（12 个可学习 query）；单次前向，没有去噪 | DINOv3（RoPE、register token）、BERT（post-LN）、双向注意力融合 | vla.cpp `src/models/turbovla.cpp` |
| 2 | VLA-Adapter | `vrfai/vla-adapter-libero-gguf`，2.78 GB，只有 LIBERO-Object | 224 px 的 DINOv2 + SigLIP 双视觉塔，Qwen2.5-0.5B（24 层、896 宽、14 q / 2 kv 头）带 64 个动作 query，24 块 bridge-attention 动作头，8 步动作块；单次前向 | DINOv2（LayerScale、CLS 和 4 个 register）、bridge attention 及其 tanh 门控 | vla.cpp `src/models/vla_adapter.cpp`、`src/modules/dual_tower.h` |
| 3 | Xiaomi-Robotics-0（XR0） | `XiaomiRobotics/Xiaomi-Robotics-0-LIBERO`，9.45 GB BF16（约 47 亿参数），四个 suite 共用一个 checkpoint | Qwen3-VL-4B：视觉塔与 GR00T N1.7 完全相同（24 层、1024 宽、deepstack 5 / 11 / 17，merger 输出 2560），36 层 LM（2560 宽、32 q / 8 kv 头 x 128、交错 MRoPE 24/20/20、theta 5e6）；16 层 DiT（1024 宽）作用在 [sink、状态、30 个动作] 上，对 LM 第 20-35 层的 K/V 做交叉注意力；5 步 Euler，t 从 0 到 1 | 很少：视觉塔、LM 和 DiT 的部件都是 GR00T N1.7 / VLA-JEPA 的，只是尺寸不同；按层 K/V 交叉注意力是 pi0.5 的模式 | Embodied.cpp `models/xr0.cpp`，并用上游 PyTorch 校准一次 |
| 4 | Xiaomi-Robotics-1（XR1） | `XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa`（另有 `-RoboCasa365`、`-VLABench`），10.1 GB BF16（约 50 亿参数）；没有 LIBERO 的 checkpoint | Qwen3-VL-4B 与 XR0 完全相同；DiT 36 层（1024 宽），第 i 层读 LM 第 i 层的 K/V（Mixture-of-Transformers）；5 步 Euler；状态和动作 60 维（移动操作）；3 路视角 256 px | 做完 XR0 后几乎没有：DiT 层数和它从第几层读 K/V 都来自 config | 上游 PyTorch（`XR1.py`，transformers 4.57.1）；如果 Embodied.cpp 的 XR0 路径能跑这个 checkpoint，也用它 |
| 5 | X-VLA | `2toINF/X-VLA-Libero`，3.52 GB f32（约 9 亿参数），一个 checkpoint | Florence-2 DaViT（4 个 stage，深度 1/1/9/1，宽 256-2048，窗口 12；步进卷积、3x3 深度卷积、窗口注意力与通道注意力交替），12 层 BART 编码器（post-LN），24 块 soft-prompt transformer（1024 宽，按领域选择的线性层），10 步 flow，30 x 20 的 ee6d 动作块 | 整个 DaViT（卷积 stage、深度卷积、窗口和通道注意力）、BART；客户端要支持 ee6d 动作和 LIBERO 的绝对位置控制器 | Embodied.cpp `models/xvla.cpp`，并用上游 PyTorch 校准一次 |

XR0 虽然比 X-VLA 大五倍，仍排在前面：它几乎不需要新代码，而 X-VLA 要新写视觉塔，客户端还要支持新的动作空间。
XR1 紧跟 XR0：XR0 先用 LIBERO 和 C++ 参照把 Qwen3-VL-4B 加 DiT 这条路径验证完，XR1 需要的主要是新的评测环境和协议，
而不是新内核。

## 参照和权重

**TurboVLA、VLA-Adapter：** 和现有四个模型一样。vla.cpp 的 CPU 引擎（`vla-oracle`）是 gate 的参照，它的 ROCm 构建
是延迟对比里的 GPU 一列；GGUF 用 vrfai 的。`tools/oracle.c` 已经走 vla.cpp 的 C API，所以只需要加输入集和架构分发，
不需要新的 oracle。

**XR0、X-VLA：** vla.cpp 不支持。建议：

- 权重：用 Embodied.cpp 的转换脚本（`scripts/convert_xr0_to_gguf.py`、`scripts/convert_xvla_to_gguf.py`），固定在
  `156bed1`（2026-10-17），从固定版本的上游 Hugging Face 快照转换，原样使用：不另起格式。
- gate 参照：Embodied.cpp 的 CPU 路径跑同样的输入（它的 `tools/xr0_parity.cpp`、`tools/xvla_parity.cpp`），并用上游
  PyTorch 核对一次（它的 `scripts/parity_xr0_reference.py`、`scripts/parity_xvla_reference.py`），让参照本身和原版挂钩。
  gate 仍然是余弦相似度和 `max|delta|`。
- 延迟对比：Embodied.cpp 的 CPU 引擎；如果它能用 ggml 的 HIP 后端构建，再加一列 GPU（它的自定义内核是 CUDA，只属于
  Cosmos3 和 LingBot；这两个模型是否用到待确认）。
- AGENTS.md：scope 里写明这两个模型及其参照；“Reporting a model”一节说明 vla.cpp 没有的模型由 Embodied.cpp 的引擎代替。
- 以后 vla.cpp 加了其中某个模型，它的参照就改回 vla.cpp。

**XR1：** vla.cpp 和 Embodied.cpp 都没有列出它。Embodied.cpp 的 XR0 转换脚本把 DiT 读 K/V 的起始层算成 LM 层数减 DiT
层数（XR1 为 0），动作和状态维度也从 config 读，所以它的 XR0 路径可能原样就能转换并运行 XR1 的 checkpoint；转换一次就
知道。能的话，它就像对 XR0 一样作为 gate 的参照；不能的话，参照改用小米的 PyTorch（`xr1/mibot/models/VLA/XR1.py`，
transformers 4.57.1）在 CPU 上跑，权重用 Embodied.cpp 的 XR0 转换脚本，针对不同之处做扩展。

## 1. TurboVLA

- **计算图：** BERT 只在指令变化时重算（像 pi0.5 的前缀一样缓存），然后每个视角过 DINOv3、融合、ACT 解码器：每次预测
  一张图，用 HIP graph 捕获。
- **分词：** WordPiece，词表在 GGUF 里，用 C 实现，CLI 和服务端不需要额外的东西。
- **精度：** GGUF 是 f32。默认像其他模型一样用 BF16 权重，对照 f32 的 CPU 参照检查；哪一部分需要 f32 才能过 gate，
  就用现有的 `vk_gemm_f32`。
- **预期：** GEMM 只有 768 宽、几百个 token，延迟主要来自 kernel 启动和小 kernel；HIP graph 和融合 epilogue 是主要手段。
  vla.cpp 在 RTX 3090 上用 f16 权重是 5.8 ms，在 RX 9060 XT 上是 31.8 ms。目标：10 ms 以内，即策略频率 100 Hz 以上。
- **int8：** 2.15 亿参数大概不值得；看 roofline 再定。
- **LIBERO：** 两个视角 256 px，每次执行 12 步，四个 suite。
- **状态：** 已完成（gate、账本 [docs/turbovla.md](turbovla.md)、四个 suite 的 LIBERO、vla.cpp 的 CPU 和 ROCm 列）。未达到：延迟目标。实测 10.8 ms，目标是 10 ms 以内；融合层的 GEMM 是 f32，BF16 路径是记录在案的后续改动。int8 未实现；上面"大概不值得"的判断只是规划时的猜测，没有实测，roofline 也没有 int8 的版本。

## 2. VLA-Adapter

- **视觉塔：** 224 px 的 SigLIP-so400m/14 就是 pi0.5 的视觉塔；DINOv2-L/14 是新的（CLS 和 4 个 register token 在各层
  之后丢弃，带 LayerScale）。
- **LM：** Qwen2.5-0.5B，因果注意力、GQA、NeoX RoPE：内核都有。
- **动作头：** 24 块 bridge attention（8 头 x 112），读取 LM 每一层的状态：动作 query 之间的自注意力，以及对任务和视觉
  状态的注意力（按可学习门控的 tanh 缩放）；组合方式是新的，GEMM 和注意力用现有的。
- **int8：** LM 和动作头的 GEMM 做 W8A16，和动作专家一样。未实现：账本里的 int8 格是 n/a，因为没有实现也没有测量。
- **LIBERO：** vrfai 只发布了 LIBERO-Object 的 GGUF。Spatial、Goal、LIBERO-10 由上游 Pro 微调在本地转换（见下）。
  闭环结果（2026-11-18/19）在 [docs/vla-adapter.md](vla-adapter.md#libero-closed-loop)。
- **状态：** 四个 suite 已完成（gate、账本、vla.cpp 的 ROCm 和 CPU 列、与 vla.cpp CPU 引擎的 LIBERO 对比）。规划中的 int8 未实现（见上）。

### 另外三个 LIBERO suite

引擎不限定 suite。`vrfai/vla-adapter-libero-gguf` 只由 LIBERO-Object 的微调转换而来。Spatial、Goal、LIBERO-10 来自
`VLA-Adapter/LIBERO-Spatial-Pro`、`LIBERO-Goal-Pro`、`LIBERO-Long-Pro`，2026-11-18 用 vla.cpp 的
`scripts/convert_vla_adapter_to_gguf.py` 转成 `vla-adapter-libero-spatial.gguf`、`vla-adapter-libero-goal.gguf`、
`vla-adapter-libero-long.gguf`。每个文件的 `vla_adapter.statistics_json` 只有一个键（`libero_spatial_no_noops`、
`libero_goal_no_noops`、`libero_10_no_noops`），引擎默认取第一个键，不设置 `VLA_ADAPTER_UNNORM_KEY`。

客户端的本体感觉归一化和 GGUF 是分开的：它读 `--stats-json`，也就是该 suite 的 `dataset_statistics.json`。
`bench/libero.sh` 用 `STATS` 指向这个文件。分词器和 prompt 模板各 suite 都用 Object checkpoint 的（vla.cpp
`eval/client/vla_cpp_client.py` 里的 `VLA_ADAPTER_PROMPT_TPL`）。

用现有的 front 输入集（Object 的 prompt，不是该 suite 的图像）对 vla.cpp 的 CPU 引擎做一次前向：Spatial 余弦
0.999988、`max|delta|` 9.3e-3；Goal 余弦 0.999994、`max|delta|` 4.9e-3；Long 余弦 0.999989、`max|delta|` 1.8e-3。
都在 gate 界限内。这只检查转换后的权重和统计量解析，不是按 suite 的 gate。闭环每个 suite 跑一次：Spatial 两个引擎都是
196/200，Goal 都是 195/200，LIBERO-10 是 vla-hip 191/200、vla.cpp CPU 183/200。vla.cpp 没有发表这三个 suite 的数字。

## 3. Xiaomi-Robotics-0

引擎在 `src/xr0.c`。它读 `xr0.gguf`，以及旁边的 `xr0-mmproj.gguf`（可用 `VLA_XR0_MMPROJ` 指定）。视觉塔是 GR00T N1.7 那套 Qwen3-VL，mmproj 里的两路 F16 卷积折进 patch GEMM，merger 用 tanh 近似的 GELU（clip 的 `FFN_GELU`）。LM 是 36 层 Qwen3-VL；deepstack 加在第 0-2 层之后；第 20-35 层 RoPE 之后的 K 和原始 V 留在显存里。DiT 不是 GR00T 的：16 层、1024 宽，query 是 `[sink, 状态, 30 个动作]`，一次注意力看 `[LM 的 K/V | 自己的 K/V]`（前缀全可见，32 个 query 因果），adaLN 是每层一张表加上时间步嵌入，投影用 tanh 近似的 GELU，5 步 Euler 从 t = 0 开始，最后 `mean + std * a`。

`tests/run_gate_xr0.sh` 用 8 组输入（1 组合成，7 组取自 LIBERO 运行记录；2 个视角，256 px）对 Embodied.cpp 的 CPU `xr0-parity`。2026-11-20，8 组里最差的：BF16 在全部 32 维上 cosine 0.9999981、max|delta| 7.9e-3；int8 DiT（`VLA_HIP_EXPERT_I8=1`）是 0.9999923 和 7.7e-3。所有组下 graph 和 eager 逐位相同。

- **分词：** `python/vla_hip.py` 里的 `vla_hip.Xr0Tokenizer`，放在 pi0.5 的分词器旁边。Qwen 对话模板，每个 2x2 合并后的 patch 一个 `<|image_pad|>`（LIBERO 的 256 px：每个视角 64 个）。
- **int8：** 只量化 DiT 的 GEMM，W8A16。LM 保持 BF16。
- **账本：** [docs/xr0.md](xr0.md)。BF16 p50 84.5 ms，int8 DiT 78.5 ms，Embodied.cpp CPU 1174.7 ms。下限 56.4 ms，LM 的权重读取已经接近带宽屋顶，这一轮不改内核。LIBERO 每个 suite 每次 200 回合，2026-11-20，两个噪声种子外加同一客户端下 Embodied.cpp 的 CPU 引擎：BF16 是 785 和 782（共 800），int8 DiT 是 778 和 779，CPU 是 783；各 suite 的数在 [docs/xr0.md](xr0.md#libero)。
- **LIBERO：** `python/xr0_libero.py`，由 `ARCH=xr0 bench/libero.sh` 启动。vla.cpp 的客户端没有 xr0，所以这个进程自己渲染、组 prompt、调引擎。原始分辨率 256 px，两路相机各转 180°，相对控制，30 步动作块执行 10 步，步数上限用官方评测（spatial 220、object 280、goal 300、libero_10 520）。初始噪声是 bf16 的 torch Philox，这台机器的 torch 有 CUDA 就用 CUDA，否则用 CPU，因此 CPU 版 torch 对不上公布的 CUDA 种子成功率。`--noise-seed N` 是第二个种子，`--oracle` 让同一个客户端调用 Embodied.cpp 的 CPU 引擎（`tools/xr0_oracle.cpp`），`--record DIR` 保存请求给 `bench/noise_floor.py` 用。
- **状态：** 已完成。规划中未做的：没有核对 Embodied.cpp 的 ggml HIP 构建，所以没有 ROCm 列；延迟行只有 Embodied.cpp 的 CPU 引擎。

## 4. Xiaomi-Robotics-1

引擎就是 XR0 的 `src/xr0.c`，读 `xr1.*` 键（arch `xr1`；mmproj 是 `xr1-mmproj.gguf`，可用 `VLA_XR0_MMPROJ` 指定）。
vla.cpp 和 Embodied.cpp 都没有 XR1，所以权重来自 `tools/convert_xr1_to_gguf.py`（在 Embodied.cpp 的 XR0 转换脚本上扩展），
gate 的参照是 checkpoint 自带的 PyTorch 模型，在 CPU 上用 f32 跑（`tools/xr1_reference.py`）。账本：[docs/xr1.md](xr1.md)。

- **计算图：** 沿用 XR0 的，DiT 改为 36 层，第 i 层对 [LM 第 i 层的 K/V、自身的 K/V] 做注意力（起始层 0 而不是 20），
  残差之后没有 norm，状态和动作投影改为 60 维（给打包 GEMM 补零到 64），输出头 1024 -> 1024 -> 60，3 路视角（192 个图像 token）。
  LM 每一层的 K/V 在 5 步之间常驻显存。
- **Gate：** `tests/run_gate_xr1.sh`，8 组合成输入（3 个视角，257 个 token），BF16 和 int8 DiT。最差情况 cosine 0.9999951、
  max|delta| 4.1e-3；graph 和 eager 逐位相同。
- **按读取字节数估算：** BF16 约 80-100 ms，DiT 用 int8 约 65-80 ms。实测 145.9 ms 和 132.3 ms（下限 80.6）：第一次测得
  167.3 ms，发现 prompt 为 257 个 token 时有一个断崖——LM 的 GEMM 被切成两块，权重读了两遍（prefix 在 256 个 token 时是
  70.5 ms，257 时 96.6 ms）；`vk_gemm_packed_mid` 现在可以处理到 384 行，输出逐位不变，prefix 降到 73.4 ms。剩下的差距是通用
  GEMM 的效率，见账本。对照 PyTorch 模型：CPU 上 f32 为 3089 ms，bf16 为 849 ms。
- **协议：** `python/xr1_server.py` 服务小米带长度前缀的 socket 协议（`deploy/server.py` 的那个），让它们自己的客户端和
  processor 不改一行就能驱动 vla-hip（`tests/test_xr1_server.py`）。
- **分词：** 不用我们的：客户端的 HF processor 生成对话模板、图像 patch 和归一化后的状态；服务端把 prompt id 交给引擎，
  并把 `pixel_values` 还原成 3 张 u8 视角图。
- **闭环评测：** 没有 LIBERO 的 checkpoint。用 RoboCasa v0.2（24 个厨房任务，robosuite 和 MuJoCo；小米的 checkpoint 和客户端，
  官方公布 74.2%，README 写 74.5%）代替 LIBERO：`bench/xr1_robocasa.sh` 用他们未经修改的 `eval_robocasa/main.py` 去连服务端。
  这台机器的网络下不了官方地址的资源；账本里写明了资源来自哪个镜像、怎么核对的。需要的话之后再加 RoboCasa365 和 VLABench。
- **结果：** 每个任务 25 回合（种子 0-24），24 个任务，两个噪声种子：BF16 为 72.3% 和 70.5%，int8 DiT 为 73.0% 和 69.3%
  （合并 1200 回合：857 和 854 个成功，71.4% 和 71.2%），官方公布 74.2%：低 2.9 个百分点，是单次运行的 1.6 个标准误，
  只跑了四分之一的种子，无法区分。在 50 条记录下来的请求上对 PyTorch f32 模型的 noise floor：机械臂 max|delta|
  BF16 为 2.0e-3、int8 为 2.7e-3，换一次噪声是 1.6e-1。细节和缩减后的范围见 [docs/xr1.md](xr1.md#results)。
- **状态：** 已完成，用 RoboCasa 代替 LIBERO（没有 LIBERO 的 checkpoint）。未做：RoboCasa365 和 VLABench（以后视需要再做）。没有 ROCm 列，也没有 Embodied.cpp 的参照：参照是 checkpoint 自己的 PyTorch 模型，在 CPU 上跑。

## 5. X-VLA

- **状态：** 2026-12-06 完成（2026-12-03 决定从 v0.4.0-rc1 顺延）：引擎 `src/xvla.c`，对照 Embodied.cpp F32 权重 `xvla-parity` 的 gate，账本 [docs/xvla.md](xvla.md)，绝对控制的 LIBERO 客户端 `python/xvla_libero.py`。全程 BF16：机械臂维度离 F32 参照 5e-4 到 8e-4，与 Embodied.cpp 自己的 BF16 路径一样远。未达规划之处：int8 DiT 比 BF16 慢（为它写了宽 int8 GEMM 后仍是 122.1 对 115.0 ms），Embodied.cpp 的 HIP 构建没有计时。
- **DaViT：** 步进卷积（k7 s4，然后三次 k3 s2；im2col 加 GEMM），每个注意力和 FFN 之前一个 3x3 深度卷积，窗口注意力
  （窗口 12，各窗口作为 batch）与通道注意力交替：都是新内核。
- **BART：** 12 层 post-LN，100 个 token（第一个视角的 50 个图像 token 加 50 个文本 token）；LayerNorm 和精确 GELU 已有。
- **动作 transformer：** 24 块 pre-LN，tanh GELU，按领域选择的线性层（每种机器人一段权重），10 步 flow；夹爪通道在输入
  时置零，输出时过 sigmoid。
- **精度：** checkpoint 是 f32；Embodied.cpp 的记录里 X-VLA 全 BF16 有一个未解决的数值问题，所以部分计算可能要保留 f32。
- **客户端：** ee6d 动作（每行 10 个值：位置、6D 旋转、夹爪），配合 LIBERO 的绝对位置控制器，每次执行完整个 30 步动作块。

## 每个模型的清单

按 AGENTS.md，和现有四个模型相同：

- `engine.c` 按 GGUF 的 `general.architecture` 分发；`vla_hip_*` API 和 CLI 不变。
- `make test` 里有它的 gate 脚本：最多 8 组输入，BF16 和 int8（有 int8 的话），graph 与 eager 逐位相同，对参照 CPU 引擎
  的余弦相似度和 `max|delta|`。
- 它的输入集加入 `tests/bitwise.sh`（逐位检查会超过 52 个输出）、`bench/ab.sh`（并在 `bench/perf_history.py` 的 `CASES`
  里加一行）、`bench/vlacpp.sh`（或 Embodied.cpp 的对应脚本），`bench/roofline/roofline.py` 里加 `build_<arch>()`。
- 性能账本一节：对参照的 CPU 和 GPU 引擎的延迟，按视觉 / 前缀 / 动作拆分，以及参照 GPU 引擎相对它自己 CPU 引擎的偏差。
- README 的行和 LIBERO 闭环：四个 suite 各 200 回合，BF16 和 int8 各两个噪声种子，参照引擎经同一个服务端（`--oracle`），
  有公开数字的也列上；以及录制请求上的噪声底。
- Python 服务端（vla.cpp 协议）支持它。

## 版本

这一批模型全部放进同一个 minor 版本 **v0.4.0**。一个模型要进入这个版本，先过它自己的 gate，有闭环评测的也要跑完；到发版时还没验证完的，留到后面的版本。v0.3.4 的输出在这一系列的每个 tag 上都逐位不变。

集成停在同一个预发布 tag `v0.4.0-rc1` 上，直到这一批模型都进来。rc1 不按模型拆开：TurboVLA、VLA-Adapter，以及后面接着做的模型（XR0 的引擎已经在这条线上）都进这一个 tag。已发布的 tag 不移动，所以 rc1 只在这批模型可以做检查点时打一次，说明里列出其中每个模型和各自过了的检查。之后若还要再打检查点，才用下一个 rc。AGENTS.md 里的发版检查（干净构建、`make test`、对上一个 tag 跑 `tests/bitwise.sh`、一次记入 `docs/perf/history.csv` 的 `bench/ab.sh`）留给最终的 v0.4.0。rc1 已在 2026-12-03 打出，包含 TurboVLA、VLA-Adapter、XR0、XR1 和 LingBot-VA（世界-动作模型，不走 `vla_hip_*` API，有自己的 `lingbot-hip` 与 `liblingbot_hip.so`）；上述检查都已跑过，`tests/bitwise.sh` 确认 v0.3.4 已有模型的 52 个输出逐位不变。X-VLA 不在其中，之后在 `model/xvla` 上完成。v0.4.0 在 rc1 的模型之上加入 X-VLA 和 LingBot-VLA-V2，发版检查见 README 的 Releases。

## 风险

- TurboVLA 很小，主机端工作和 kernel 启动可能占大头；延迟按端到端测，包括分词。
- VLA-Adapter 在 vrfai 上只有一个 suite 的 checkpoint。
- XR0 和 X-VLA 的参照引擎较新；它们的客户端需要新的预处理（XR0 的对话模板，X-VLA 的 ee6d 和绝对控制）。
- XR1 可能根本没有 C++ 参照，只有小米的 PyTorch；它的闭环是新的评测环境（RoboCasa），要单独搭。
- 每个模型的 LIBERO（四个 suite x 200 回合 x 2 个种子 x 2 种精度）要几个小时；XR0 最久。XR1 的 RoboCasa 同样。
- 许可证：TurboVLA 的权重带 DINOv3 许可证；XR1 的代码和 RoboCasa365 checkpoint 是 Apache-2.0；XR0、X-VLA 和 XR1 其他
  checkpoint 的许可证要先读，再在文档里写明它们的权重。
