# GR00T N1.7 的 GEAR-SONIC 检查点

> 本文是 [gr00t-sonic.md](gr00t-sonic.md) 的中文译本，内容以英文版为准。

NVIDIA 的 GEAR-SONIC 全身控制器把一串 64 维的 motion token 转换成 Unitree G1
的关节目标。PyTorch ROCm 基线用一个为 G1 微调的 GR00T N1.7 检查点
`wsagi/GR00T-N1.7-G1-SONIC-BonesSeed-V2` 驱动它，在这颗芯片上用 ROCm 版 PyTorch
运行，并给出了 VLA 的延迟和精度。本文是 vla-hip 关于这个检查点的全部内容，写法上力求
让别人能在另一台 Strix Halo 机器上重复这些测试：每个部件从哪里下载、怎么转换、怎么在它
上面拿 vla-hip 和 vla.cpp 对照、怎么按PyTorch ROCm 基线的约束条件测量、怎么通过 Isaac-GR00T 的
策略服务端协议运行，以及本机测得的结果。通用的 GR00T N1.7 路径（LIBERO 检查点，
`vrfai/gr00tn1d7-libero-gguf`）见 [roofline.md](roofline.md)，不依赖本文的任何内容。

代码来自以下提交：`d784211`（输入、门控、GR00T 的 `VLA_HIP_STEPS`）、`ac29a20`
（重建的闭环）、`7a744a3`（只对 DiT 的 FFN 做 int8、30 分钟长跑）和 `bef8c69`
（Isaac-GR00T 策略服务端协议、每种输入形状一个 graph），都在 v0.2.0 中；`8a45878`
（`bench/gr00t_sonic.py` 的周期调用选项）和 `56a4990`（单独的门控、路径变量）在
v0.2.1 中。

| | PyTorch ROCm 基线（PyTorch，ROCm 7.2.4） | vla-hip |
|-|-------------------------------:|--------:|
| BF16，4 步，GPU 空闲，p50 | 123 ms | 引擎 **61.4 ms**，观测到动作 62.4 ms |
| BF16，4 步，闭环中 5 Hz，p50（p99） | 123（124）ms | 观测到动作 64.6（65.6）ms，在重建闭环的负载旁 |
| 同上，持续 30 分钟，p50（p99） | 123（177）ms | 64.7（66.0）ms，共 9,000 次调用 |
| int8 DiT FFN，2 步，GPU 空闲，p50 | 81 ms | 引擎 **38.0 ms**，int8 范围相同（所有 DiT GEMM 都用 int8 时为 36.0） |
| int8 DiT FFN，2 步，闭环中 5 Hz，p50（p99） | 81（118）ms | 观测到动作 40.9（41.6）ms，在重建闭环的负载旁 |
| 开环 motion token MSE，BF16，4 步 | 0.0022–0.0027 | 0.00242 / 0.00269（两个噪声种子） |
| 落在录制的 FSQ 网格点上的比例 | 约 71% | 71.4% / 70.9% |

## 1. 需要对齐的条件

PyTorch ROCm 基线固定了哪些条件，vla-hip 的测试从哪里取得对应的东西：

| 约束 | PyTorch ROCm 基线 | vla-hip 的做法 |
|------|----------|----------------|
| 芯片 | Ryzen AI MAX+ 395，Radeon 8060S（gfx1151） | 同一型号（40 个 CU） |
| 检查点 | `wsagi/GR00T-N1.7-G1-SONIC-BonesSeed-V2`，BF16 | 同一套文件，转换成 BF16 GGUF（第 5 节） |
| embodiment | `unitree_g1_sonic` | `VLA_GR00T_EMBODIMENT=unitree_g1_sonic`（投影层槽位 11） |
| 观测 | 1 路 640x480 第一视角画面、指令、46 维本体状态 | 训练数据 `wsagi/SONIC-VLA-BonesSeed-V2` 中的画面、指令和状态 |
| 预处理 | Isaac-GR00T 固定在 3df8b38 | 按该提交的评测路径，在 `bench/gr00t_sonic.py` 中重新实现（第 7 节） |
| 输出 | 40 步 ×（64 维 motion token + 2 × 7 个手部关节） | 132 维中的前 78 维，反归一化 |
| flow 步数 | 4；可选配置为 2 | 4；设 `VLA_HIP_STEPS=2` 时为 2（第 6 节） |
| int8 | DiT 的 FFN 权重（Triton），可选 | 设 `VLA_HIP_EXPERT_I8=1 VLA_HIP_GR00T_I8_FFN=1` 时为 DiT 的 FFN 权重；只设 `VLA_HIP_EXPERT_I8=1` 时为所有 DiT GEMM 权重（第 6 节） |
| 计时范围 | 未说明；闭环各行把渲染和观测构建（3.8 ms）单独列出 | 引擎（`vla_hip_predict`）和观测到动作（原始画面到反归一化的动作） |
| 统计量 | GPU 空闲时的 p50；闭环 2.5 Hz 和 5 Hz 时的 p50 / p99 | 引擎 p50（`bench/ab.sh`）；连续调用和 2.5 / 5 Hz 时观测到动作的耗时 |
| 闭环 | 总线 1 kHz 在 15 号核，解码器 50 Hz 在 14 号核，VLA 在 0–7 号核；PREEMPT_RT、SCHED_FIFO、PM QoS | 频率和核分配相同，用公开组件重建，没有实时配置（第 9 节） |
| 时长 | 30 分钟验收测试 | 每种配置 45 秒；BF16 4 步和 int8 FFN 2 步各跑 30 分钟 |
| 精度 | 54 个 episode 中 269 个样本的开环 token MSE 和 FSQ 吻合率 | 同样的指标，270 个样本，每个 episode 5 个（第 10 节） |

## 2. 环境与准备

**机器。** 一台 Strix Halo（Ryzen AI MAX+ 395，Radeon 8060S，gfx1151），装有 ROCm
7.2。闭环（第 9 节）用 EGL 渲染，需要能访问 `/dev/dri`。磁盘：检查点 5.9 GiB，GGUF
6.3 GB，数据集 13 MB，解码器和 G1 模型 69 MB。

**路径。** 各脚本从下面这些变量读取路径；不设时回落到测量本文所用机器上的路径：

| 变量 | 含义 | 读取者 |
|------|------|--------|
| `VLA_CPP` | vla.cpp 的检出目录，CPU 构建在 `build-cpu` 下 | 下面的命令（`make VLA_CPP_DIR=...`） |
| `SONIC_CKPT` | 检查点目录 | `bench/gr00t_sonic.py`、`bench/gr00t_sonic_loop.py`、`tests/test_gr00t_server.py`；也是门控和 `bench/ab.sh` 默认 GGUF 路径的来源 |
| `GR00T_SONIC_GGUF` | 转换出的 GGUF，默认 `$SONIC_CKPT/gr00t-sonic.gguf` | 同上，以及 `tests/run_gate_gr00t_sonic.sh`、`bench/ab.sh` |
| `SONIC_DS` | 数据集 | `bench/gr00t_sonic.py`、`bench/gr00t_sonic_loop.py`、`tests/test_gr00t_server.py` |
| `SONIC_ASSETS` | GEAR-SONIC 解码器和 G1 模型 | `bench/gr00t_sonic_loop.py` |
| `SONIC_TOKENIZER` | 存放 Qwen3-VL `tokenizer.json` 的目录 | `tests/test_gr00t_server.py`（服务端本身用 `--tokenizer` 参数） |

```bash
export VLA_CPP=$HOME/vla.cpp SONIC_CKPT=$HOME/models/gr00t-sonic SONIC_DS=$HOME/models/sonic-vla-ds \
       SONIC_ASSETS=$HOME/models/gear-sonic SONIC_TOKENIZER=$HOME/models/qwen3-vl-tokenizer
export GR00T_SONIC_GGUF=$SONIC_CKPT/gr00t-sonic.gguf
```

**vla.cpp** 提供 CPU 参考实现（`./vla-oracle`）和转换脚本。按本文所用的提交做 CPU
构建：

```bash
git clone https://github.com/VinRobotics/vla.cpp $VLA_CPP && git -C $VLA_CPP checkout 8b86c0c
cmake -S $VLA_CPP -B $VLA_CPP/build-cpu -DCMAKE_BUILD_TYPE=Release
cmake --build $VLA_CPP/build-cpu -j$(nproc)
```

**vla-hip**（v0.2.1 或更新，本文用到的门控脚本和路径变量从这个版本开始才有），在本仓库
根目录下：

```bash
make HIP_ARCH=gfx1151 VLA_CPP_DIR=$VLA_CPP -j$(nproc) vla-hip libvla_hip.so vla-oracle
make HIP_ARCH=gfx1151 bench/gpu_keepalive      # 只有周期调用的探测需要（第 9 节）
```

**Python**：转换脚本、各测试脚本、服务端和闭环共用一个 venv（`.cache/` 已被 git
忽略）：

```bash
uv venv --python 3.10 .cache/sonic-venv
VIRTUAL_ENV=.cache/sonic-venv uv pip install torch --index-url https://download.pytorch.org/whl/cpu
VIRTUAL_ENV=.cache/sonic-venv uv pip install numpy safetensors opencv-python-headless pyarrow av \
    pyzmq msgpack msgpack-numpy tokenizers mujoco onnxruntime pyopengl
PY=.cache/sonic-venv/bin/python
```

这个 venv 于 2026-11-06 建成，版本为 Python 3.10.20、torch 2.14.1+cpu、numpy
2.2.6、safetensors 0.8.0、opencv-python-headless 5.0.0.93、pyarrow 25.0.1、av
17.1.0、pyzmq 27.3.0、msgpack 1.2.4、msgpack-numpy 0.4.8、tokenizers 0.23.3、
mujoco 3.17.0、onnxruntime 1.23.2 和 PyOpenGL 3.1.10。用它运行时：转换脚本写出的
GGUF 逐字节相同（第 5 节）；`bench/gr00t_sonic.py inputs` 写出的输入集与仓库中的逐字节
相同（第 7 节）；门控和服务端测试通过（第 8、11 节）；满负载下 5 Hz 闭环跑 10 秒，
观测到动作 p50 为 64.7 ms。不需要安装 `gguf`：转换脚本使用 vla.cpp 构建目录中的那一份
（第 5 节）。

**测量环境：**

| | |
|-|-|
| 主机 | AMD RYZEN AI MAX+ 395 w/ Radeon 8060S，gfx1151，40 个 CU；操作系统可见 30 GiB 内存 |
| 软件 | Linux 7.0.0-31-generic（非 PREEMPT_RT），ROCm 7.2.1 |
| vla-hip | `d784211`（`ececb8c` 加上 GR00T 的 `VLA_HIP_STEPS`）；只量化 FFN 的选项、闭环和 30 分钟长跑用的是 `7a744a3` 和 `ac29a20` 的代码；周期调用的复测在 `8a45878` 上 |
| vla.cpp | `8b86c0c`（2026-10-19）：转换脚本和 `./vla-oracle` 的 CPU 引擎；用 `47685d4`（2026-11-09）生成门控的 8 份参考输出，逐字节相同 |
| Isaac-GR00T | `3df8b3825d67`（2026-05-07，"Add SONIC embodiment"），只用来阅读它的预处理 |
| Python | 测试脚本：Python 3.10.20，numpy 1.26.4、opencv 4.10.0、pyarrow 12.0.1、av 15.1.0、safetensors 0.8.0、torch 2.9.1+cpu、tokenizers 0.23.3；闭环：上面列出的版本 |

## 3. 下载

所有部件都是公开的，不需要 Hugging Face token。

**检查点**（`wsagi/GR00T-N1.7-G1-SONIC-BonesSeed-V2`，放到 `$SONIC_CKPT`）：三个
BF16 分片，分别为 2,493,353,808、2,485,427,600 和 1,309,388,056 字节（共 5.86
GiB），以及转换脚本要读的附属文件。按约 10 MB/s，分片要下载约 19 分钟。curl 可能提前
中断某个分片却仍然返回 0（本机就遇到过，第三个分片停在 319,205,369 字节），所以每个
分片都要和 Hugging Face tree API 列出的 sha256 核对，不完整的用 `curl -C -` 续传：

```bash
R=wsagi/GR00T-N1.7-G1-SONIC-BonesSeed-V2
for f in config.json embodiment_id.json processor_config.json statistics.json \
         model.safetensors.index.json experiment_cfg/dataset_statistics.json \
         model-00001-of-00003.safetensors model-00002-of-00003.safetensors model-00003-of-00003.safetensors; do
    mkdir -p "$SONIC_CKPT/$(dirname "$f")"
    curl -sSfL --retry 5 -C - "https://huggingface.co/$R/resolve/main/$f" -o "$SONIC_CKPT/$f"
done
curl -sfL "https://huggingface.co/api/models/$R/tree/main" | python3 -c 'import json, sys
for e in json.load(sys.stdin):
    if e["path"].endswith(".safetensors"): print(e["lfs"]["oid"] + "  " + e["path"])' |
    (cd "$SONIC_CKPT" && sha256sum -c -)     # 有文件不完整时：重跑上面的循环，curl -C - 会续传
```

```
69a3e112f6a926f4ab1bfb2c2604f2fb3ceef629ee6ca29aa59a98890bfc92d1  model-00001-of-00003.safetensors
85173449264d2ded202e223f8d12455dddf1340a159d3b1e671e2db414d6ec3e  model-00002-of-00003.safetensors
922d8f94b789b09d96acd65a4c30b4c170343669756db1d5f9256dcba9b8c175  model-00003-of-00003.safetensors
```

**数据集**（`wsagi/SONIC-VLA-BonesSeed-V2`，LeRobot v2.1，放到 `$SONIC_DS`）：117 个
文件，12,553,796 字节，等于 tree API 列出的大小之和。54 个 episode（每个一个 parquet
和一段 H.264 编码、640x480、50 fps 的第一视角视频），`meta/tasks.jsonl` 中有 8 条指令
（"dance"、"do a forward lunge"、"dance the macarena"、"kick"、"squat"、"stand"、
"jump on one leg"、"walk and turn around"），列布局见 `meta/modality.json`。录制的
motion token 都是 1/16 的整数倍（在 [-0.8125, 0.8125] 内共 27 个不同取值）。

```bash
curl -sfL "https://huggingface.co/api/datasets/wsagi/SONIC-VLA-BonesSeed-V2/tree/main?recursive=1" |
    python3 -c 'import json, sys
for e in json.load(sys.stdin):
    if e["type"] == "file": print(e["path"])' |
    while read -r f; do
        mkdir -p "$SONIC_DS/$(dirname "$f")"
        curl -sSfL --retry 5 "https://huggingface.co/datasets/wsagi/SONIC-VLA-BonesSeed-V2/resolve/main/$f" -o "$SONIC_DS/$f"
    done
```

**闭环组件**（只用于第 9 节，放到 `$SONIC_ASSETS`）：`nvidia/GEAR-SONIC` 的发布版
解码器，也就是PyTorch ROCm 基线用的那个（`model_decoder.onnx`，40,900,688 字节；另存为新的
文件名，这样第二次下载就不会写进已经校验过的文件），它的配置文件，以及 gear_sonic 的
`g1_29dof_with_hand` MJCF 和 50 个网格文件（30 MB），来自
`NVlabs/GR00T-WholeBodyControl` 1e1ec4f。网格文件是 LFS 对象；没有 git-lfs 时可以从
`media.githubusercontent.com` 下载：

```bash
A=$SONIC_ASSETS; mkdir -p $A/g1/meshes
for f in model_decoder.onnx observation_config.yaml config.json; do
    curl -sSfL --retry 5 "https://huggingface.co/nvidia/GEAR-SONIC/resolve/main/$f" -o $A/$f
done
mv $A/model_decoder.onnx $A/model_decoder.release.onnx
echo "c7241a123eaa36b5d64bad19540efde93cac1ad443bd4572fd12ca99898118ed  $A/model_decoder.release.onnx" | sha256sum -c -
W=https://github.com/NVlabs/GR00T-WholeBodyControl C=1e1ec4f5f27e6c3e03048f693bd7c60cce04afda
G=gear_sonic/data/robot_model/model_data/g1
git clone --filter=blob:none --no-checkout $W gr00t-wbc
for f in g1_29dof_with_hand.xml scene_43dof.xml; do git -C gr00t-wbc show $C:$G/$f > $A/g1/$f; done
for f in $(grep -o 'file="[^"]*"' $A/g1/g1_29dof_with_hand.xml | sed 's/file="//; s/"$//' | sort -u); do
    curl -sSfL "https://media.githubusercontent.com/media/NVlabs/GR00T-WholeBodyControl/$C/$G/meshes/$f" \
        -o $A/g1/meshes/$f
done
```

**分词器**（只用于第 11 节，放到 `$SONIC_TOKENIZER`）。检查点自带的分词器
（`nvidia/Cosmos-Reason2-2B`）需要授权才能下载。Qwen3-VL-2B-Instruct 的
`tokenizer.json`（git blob `c6cc1014`）对聊天模板和全部 8 条指令给出的 id，与
`vrfai/Cosmos-Reason2-2B-NVFP4` 中的公开副本相同，两者也都与 `bench/gr00t_sonic.py`
中写定的 id 一致（第 7 节）：

```bash
mkdir -p $SONIC_TOKENIZER
curl -sSfL https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/resolve/main/tokenizer.json -o $SONIC_TOKENIZER/tokenizer.json
```

**Isaac-GR00T 源码**（可选，用于阅读第 7 节的预处理）。未认证的 GitHub API 请求被限流
后会返回 403；blobless clone 不受影响：

```bash
git clone --filter=blob:none --no-checkout https://github.com/NVIDIA/Isaac-GR00T.git
git -C Isaac-GR00T show 3df8b38:gr00t/model/gr00t_n1d7/image_augmentations.py
```

## 4. 这个检查点是什么

`config.json` 是一个 `Gr00tN1d7`，形状与 vla-hip 已经在跑的 libero_object 检查点
相同（第 5 节逐个键比较了两个 GGUF）：24 层 Qwen3-VL 视觉塔，16 层 LM
（`select_layer` 16），4 层 VL 自注意力，32 层 AlternateVLDiT（32 个头 × 48），4 个
flow 步，40 个动作，256 像素的视图（每路 64 个 token），状态和动作宽 132。embodiment
`unitree_g1_sonic`（`embodiment_id.json` 中 id 为 11）接受：

- 1 路第一视角画面，单帧（`delta_indices [0]`）；
- 状态分组 left_leg 6、right_leg 6、waist 3、left_arm 7、right_arm 7、left_hand 7、
  right_hand 7、projected_gravity 3（共 46 维）；
- 动作分组 motion_token 64、left_hand_joints 7、right_hand_joints 7（共 78 维），
  都是绝对值；
- q01 / q99 归一化（`use_percentiles`）并截断，统计量来自
  `experiment_cfg/dataset_statistics.json`。

## 5. 转换为 GGUF

```bash
PYTHONPATH=$VLA_CPP/build-cpu/_deps/llama-src/gguf-py $PY \
    $VLA_CPP/scripts/convert_gr00t_n1_7_to_gguf.py --ckpt $SONIC_CKPT --out $GR00T_SONIC_GGUF
sha256sum $GR00T_SONIC_GGUF    # a5337a3c589f424454a05a901db3738703387da8a6e338e08ac43a1a0e0e7399
```

vla.cpp 的转换脚本（`scripts/convert_gr00t_n1_7_to_gguf.py`）直接读取 GR00T N1.7 的
快照目录。它需要 torch、safetensors，以及 vla.cpp 构建目录中自带的 `gguf` 模块
（llama.cpp 的 `gguf-py`），所以要设 `PYTHONPATH`。它在 6–15 秒内写出
`gr00t-sonic.gguf`（6,292,436,096 字节，sha256
`a5337a3c589f424454a05a901db3738703387da8a6e338e08ac43a1a0e0e7399`）：1030 个张量
保持 BF16，文件里没有做任何量化。第 2 节的 venv（torch 2.14.1）和最初用的那个（torch
2.9.1）写出的字节完全相同。与 `gr00tn1d7-libero-object.gguf` 相比（用 gguf-py 读取），
全部 58 个数值键、两个架构字符串和全部 1030 个张量形状都相同；只有三个字符串不同：
embodiment 映射、处理器配置和统计量。`use_relative_action` 为 0。

两个引擎默认都用 `libero_sim` 槽位（id 2），只有明确指定时才运行其他 embodiment：
`./vla-hip` 和 `./vla-oracle` 都要设 `VLA_GR00T_EMBODIMENT=unitree_g1_sonic`。不设的话，
它们会在这个检查点上用 LIBERO 的投影层运行，而且不报错。设置生效时 `./vla-oracle` 会
打印 `embodiment=11`；vla-hip 不打印任何相关信息，所以它的结果要和 oracle 的对照
（第 8 节）。

## 6. int8 DiT 权重与 2 个 flow 步

没有单独的量化文件。设 `VLA_HIP_EXPERT_I8=1` 时，vla-hip 在加载 BF16 GGUF 时对 DiT
的 GEMM 权重做量化（`vk_quant_pack_i8`）：只量化权重的 int8，每个输出行一个对称缩放
因子，scale = max|W[n]| / 127，Q = rint(W / scale)。GEMM 用 BF16 激活乘 int8 权重，
再乘上该行的缩放因子（W8A16）。它覆盖全部 32 个 DiT 层中的自注意力 Q/K/V、交叉注意力
的 Q 和 K/V、输出投影和两个 FFN 矩阵，以及 `proj_out2`。视觉塔、LM、VL 自注意力和
embodiment 的 MLP 保持 BF16 / f32。

PyTorch ROCm 基线的可选 int8 只覆盖 DiT 的 FFN（Triton kernel）。在 `VLA_HIP_EXPERT_I8=1` 之外
再设 `VLA_HIP_GR00T_I8_FFN=1` 就是这个范围：每个 DiT 层的两个 FFN 矩阵用 int8（每个
flow 步读取的 832M 权重中的 604M，占 72.6%），注意力、交叉注意力的 K/V 和 `proj_out2`
保持 BF16。PyTorch ROCm 基线如何量化这些权重（缩放粒度、取整方式）写在它引用的一份未公开的报告
里，所以范围一致，方案未必一致。这个选项适用于任何 GR00T N1.7 或 VLA-JEPA 的 GGUF；
加入时它也通过了 LIBERO 的门控输入（arm max|Δ| 1.6e-3 到 1.1e-2），GEAR-SONIC 门控
在它的 8 组输入上运行这个模式（第 8 节）。默认路径和全部 int8 的输出与之前逐位相同
（`tests/bitwise.sh`，52 个输出）。

GR00T 原先只从 GGUF 读取步数（`num_inference_timesteps` 4）。现在 `VLA_HIP_STEPS=N`
（1..4）可以覆盖它，与 `VLA_HIP_STEPS` 在 pi0.5 上的作用一样，对应 vla.cpp 的
`{"runtime": {"num_steps": N}}`：

- 在 LIBERO 的 front 输入上用 2 步，与 `num_steps` 设为 2 的 `./vla-oracle --config`
  对照：arm 余弦相似度 0.9999985，max|Δ| 2.4e-3（BF16）；0.9999977，3.1e-3（int8
  DiT）。同一输出与 4 步参考的余弦相似度为 0.992，说明覆盖确实生效；
- 不设时，构建产生的 52 个输出与 `ececb8c` 逐位相同（`tests/bitwise.sh`）。

## 7. 输入

`bench/gr00t_sonic.py` 重新实现了 Isaac-GR00T 3df8b38 的评测路径
（`gr00t/model/gr00t_n1d7/processing_gr00t_n1d7.py`、`image_augmentations.py`、
`gr00t/data/state_action/state_action_processor.py`、`gr00t/data/utils.py`），vla.cpp
的客户端也是这么做的：

- **图像**（`use_albumentations`）：用黑边补成正方形（640x480 补成 640x640，上下各
  80 行），最短边缩放到 256（INTER_AREA），中心裁剪 int(256 × 0.95) = 243，再把最短边
  缩放到 256（INTER_AREA）。`config.json` 里的 `letter_box_transform: false` 并不会关掉
  补边：albumentations 的评测变换总是先做这一步。视频帧用 PyAV 解码为 rgb24。
- **指令**：转小写、去掉标点，放进不带生成提示的 Qwen3-VL 聊天模板：
  `<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{prompt}<|im_end|>\n`，
  图像占位符展开为 64 个图像 token，总长 72–76 个 token。模板对应的分词器
  （`nvidia/Cosmos-Reason2-2B`）需要授权；Qwen3-VL 的分词器文件给出相同的 id，已用
  transformers 的 `apply_chat_template` 对 8 条指令逐一核对。脚本里直接写入了这些 id：

  | 指令 | 文本 id | token 数 |
  |------|---------|-------:|
  | dance | 98875 | 72 |
  | do a forward lunge | 2982 264 4637 326 13884 | 76 |
  | dance the macarena | 98875 279 8978 30527 | 75 |
  | kick | 55793 | 72 |
  | squat | 82 72983 | 73 |
  | stand | 2685 | 72 |
  | jump on one leg | 43296 389 825 2472 | 75 |
  | walk and turn around | 19059 323 2484 2163 | 75 |

- **状态**：按 `meta/modality.json` 从 `observation.state`（43 维）和
  `observation.projected_gravity`（3 维）中切出 8 个分组，按处理器的顺序拼接。原始向量
  中 left_hand（22:29）在 right_arm（29:36）之前，而处理器的顺序是 left_arm、right_arm、
  left_hand、right_hand，所以向量要按分组拼，不能直接切片。每个值从 [q01, q99] 映射到
  [-1, 1] 并截断；q01 = q99 的维度取 0。引擎把这 46 个值补零到 132 维。
- **动作**：取 [40][132] 输出块的第 0–77 维，截断到 [-1, 1]，再按分组映射回
  [q01, q99]。

`$PY bench/gr00t_sonic.py inputs` 为每条指令写一组输入到
`tests/data/gr00t_sonic/<prompt>/`（`image0.rgb` 256x256x3、`tokens.i32`、`state.f32`
46 个值、`noise.f32` 40 × 132），取自该指令的第一个 episode，位置在"之后还剩 40 帧"
的那段帧的中点：dance 为 episode 0 第 228 帧，do_a_forward_lunge 7 / 179，
dance_the_macarena 14 / 667，kick 20 / 62，squat 29 / 192，stand 36 / 55，
jump_on_one_leg 40 / 230，walk_and_turn_around 47 / 207。画面是训练场景：补边的黑条
之间，灰色背景墙和瓷砖地面。这些输入已经提交到仓库；用第 2 节的 venv 运行这条命令，
会逐字节写出相同的 32 个文件。

## 8. 与 vla.cpp CPU 引擎对照

```bash
REGEN=1 tests/run_gate_gr00t_sonic.sh     # 先用 ./vla-oracle 重新生成每组的 ref.f32，再做检查
tests/run_gate_gr00t_sonic.sh             # 只做检查；最后一行是 "gate(gr00t-sonic): PASS"
```

每组输入的 `ref.f32` 来自设置了 embodiment 的 `./vla-oracle`（vla.cpp 的 CPU 引擎，
BF16 权重）；仓库里提交的就是下表对应的文件。门控在引擎返回的归一化空间中比较全部 40
步的全部 78 维，标准为余弦相似度 >= 0.9999、max|Δ| <= 3e-2：

| 指令 | BF16 余弦 | max\|Δ\| | int8 DiT 余弦 | max\|Δ\| | int8 DiT FFN 余弦 | max\|Δ\| |
|------|---------:|---------:|-------------:|---------:|-----------------:|---------:|
| dance | 0.9999996 | 1.4e-3 | 0.9999982 | 2.9e-3 | 0.9999991 | 2.3e-3 |
| dance the macarena | 0.9999992 | 2.7e-3 | 0.9999982 | 3.3e-3 | 0.9999988 | 2.8e-3 |
| do a forward lunge | 0.9999995 | 2.5e-3 | 0.9999989 | 3.3e-3 | 0.9999993 | 3.8e-3 |
| jump on one leg | 0.9999992 | 2.5e-3 | 0.9999980 | 3.3e-3 | 0.9999986 | 3.1e-3 |
| kick | 0.9999803 | 1.6e-2 | 0.9999796 | 1.6e-2 | 0.9999798 | 1.6e-2 |
| squat | 0.9999993 | 2.3e-3 | 0.9999986 | 2.9e-3 | 0.9999990 | 2.2e-3 |
| stand | 0.9999996 | 1.3e-3 | 0.9999987 | 2.6e-3 | 0.9999992 | 2.0e-3 |
| walk and turn around | 0.9999994 | 1.7e-3 | 0.9999980 | 3.8e-3 | 0.9999990 | 2.5e-3 |

kick 这一帧最敏感，三种模式都是如此。门控还会在三种模式下以 eager 方式
（`--no-graph`）运行 squat 这组，要求与 HIP graph 的输出逐位相同。
`GR00T_SONIC_GGUF`（默认 `$SONIC_CKPT/gr00t-sonic.gguf`）存在时，
`make HIP_ARCH=gfx1151 test` 会运行它，否则跳过。

## 9. 延迟

### 引擎：`bench/ab.sh -s gr00t-sonic`

```bash
bench/ab.sh -s gr00t-sonic -w 900 ./vla-hip
```

沿用性能台账的规则：每次运行一个进程，预热之后做 30 次 HIP graph 重放，用主机时钟计时
`vla_hip_predict` 的全过程（上传预处理好的输入、计算、下载 [40][132] 输出块）；每次
运行前 GPU 空闲 15 秒，且没有其他进程使用 `/dev/kfd`（`-w` 会等待）；取 3 次运行的
中位数。除特别注明外用 squat 这组（73 个 token）；2026-11-05：

| 用例 | 配置 | p50 | p95 |
|------|------|----:|----:|
| `sonic` | BF16，4 步 | **61.37** | 61.97 |
| `sonic_i8` | int8 DiT，4 步 | 49.72 | 50.32 |
| `sonic_s2` | BF16，2 步 | 42.07 | 42.23 |
| `sonic_s2_i8` | int8 DiT，2 步 | **36.04** | 36.95 |
| `sonic_i8ffn` | int8 DiT 只量化 FFN，4 步 | 53.29 | 53.70 |
| `sonic_s2_i8ffn` | int8 DiT 只量化 FFN，2 步 | **38.02** | 38.62 |
| `sonic_t76` | BF16，4 步，76 个 token（do a forward lunge） | 61.59 | 63.02 |

两行只量化 FFN 的数据来自第二轮测试（21:13），这一轮里其他用例与第一轮相差不到
0.15 ms。

分阶段计时（eager 调用，在阶段边界打事件，用例 `sonic_phase` 和 `sonic_s2_i8_phase`）：
视觉 9.81 ms，前缀 12.21 ms，去噪 39.44 ms（BF16，4 步）；9.82 / 11.68 / 14.15 ms
（int8 DiT，2 步）。指令长度几乎没有影响（73 到 76 个 token：+0.2 ms）；40 个动作的
DiT 占了三分之二的时间。

单视角 ViT 的 1024 宽 GEMM 改用 64 x 16 的 wave tile（`VLA_HIP_WIDE_CFG` 的 cfg 3，
最多 256 行；逐位一致，16 个 GEAR-SONIC 输出相同），以及 VLA-JEPA 的 o / down 改动，
在 2026-11-11 合入，对照 `966ecd6` 测量（`bench/ab.sh -s gr00t,vlajepa,gr00t-sonic`，
3 轮中位数，每轮前空闲 15 s，同样的 squat 和 lunge 输入）：`sonic` 59.87 -> 59.59 ms，
`sonic_i8` 43.68 -> 43.48，`sonic_s2` 41.14 -> 40.98，`sonic_s2_i8` 32.73 -> 32.59，
`sonic_i8ffn` 48.24 -> 47.85，`sonic_s2_i8ffn` 35.29 -> 34.95，`sonic_t76` 59.99 ->
59.59。视觉 9.82 -> 9.58 ms（BF16），9.90 -> 9.59（int8，2 步）。上面的表格保留的是
2026-11-05 那次构建的数字；此后这台机器的基线有漂移，只在同一次会话内比较。

### 观测到动作：`bench/gr00t_sonic.py timing`

```bash
$PY bench/gr00t_sonic.py timing
VLA_HIP_EXPERT_I8=1 VLA_HIP_STEPS=2 $PY bench/gr00t_sonic.py timing
VLA_HIP_EXPERT_I8=1 VLA_HIP_GR00T_I8_FFN=1 VLA_HIP_STEPS=2 $PY bench/gr00t_sonic.py timing
taskset -c 0-7 $PY bench/gr00t_sonic.py timing --hz 0,5
```

取 squat episode 的一帧原始 640x480 画面（episode 29，第 0 帧）、指令字符串和原始
状态，经 Python 绑定完成：预处理、分词、状态归一化、生成噪声（numpy）、
`vla_hip_predict`、反归一化 78 维。先预热 10 次，然后连续调用 100 次，再在每个频率下
各跑 60 秒（2.5 Hz 150 次，5 Hz 300 次），每次调用按绝对时间表触发。"引擎"一列是同一批
调用中引擎自己的计时（`Stats.ms_total`）。单位 ms，p50（p99）：

| 配置 | 频率 | 观测到动作 | 引擎 | 主机侧开销 |
|------|------|-----------:|-----:|-----------:|
| BF16，4 步 | 连续调用 | 62.4（66.5） | 61.5（63.4） | 0.9 |
| BF16，4 步 | 2.5 Hz | 65.6（66.7），最大 66.9 | 63.9（64.8） | 1.7 |
| BF16，4 步 | 5 Hz | 65.7（66.9），最大 67.1 | 64.0（64.9） | 1.7 |
| int8 DiT，2 步 | 连续调用 | 37.0（38.6） | 36.1（37.6） | 0.9 |
| int8 DiT，2 步 | 2.5 Hz | 40.2（41.3），最大 42.2 | 38.4（39.2） | 1.8 |
| int8 DiT，2 步 | 5 Hz | 40.3（41.5），最大 42.0 | 38.5（39.6） | 1.8 |

`taskset -c 0-7`（PyTorch ROCm 基线分给 VLA 的核）没有影响（BF16 5 Hz 65.7（66.9）；int8 DiT
2 步 40.2（41.4））。

### 周期调用

```bash
$PY bench/gr00t_sonic.py timing --hz 0,5 --seconds 30 --phase
$PY bench/gr00t_sonic.py timing --hz 0,5 --seconds 30 --keepalive 2000
$PY bench/gr00t_sonic.py timing --hz 0,5 --seconds 30 --phase --keepalive 2000
taskset -c 1-7 $PY bench/gr00t_sonic.py timing --hz 5 --seconds 30 --busy-cores 0,8
```

周期调用比连续调用在引擎内多约 2.5 ms，在主机侧多约 0.8 ms。两次调用之间 GPU 空闲
130–360 ms，下一次调用从空闲的 GPU 开始。按阶段拆开（eager，BF16，4 步，`--phase`），
多出的时间都在调用开头：视觉阶段 10.86 ms，连续调用时为 9.74 ms；阶段之外 2.1 ms，
连续调用时为 0.5 ms（上传输入、首次启动）；前缀和去噪不变（12.20 / 39.37，连续调用时为
12.22 / 39.34）。让 GPU 不空闲可以消除大部分差距：另开一个进程每 2 ms 发一个单 wave
的 kernel（`--keepalive 2000`，`bench/gpu_keepalive`），5 Hz 时引擎 p50 从 64.2 降到
62.2 ms（连续调用时它只增加 0.2 ms），视觉阶段回到 9.92 ms。改为让 CPU 保持唤醒（每个
CCD 留一个空转核，`--busy-cores 0,8`，脚本本身跑在 1–7 号核；这是PyTorch ROCm 基线在没有 root
权限时防止封装进入深度 C-state 的办法）反而没用（65.2 ms）：空转核占用了封装功耗和
内存带宽。这些数字最初来自一个临时探测脚本；上面的命令可以复现（2026-11-06，每次 5 Hz
150 次调用）：5 Hz 时引擎 64.0 ms，连续调用 61.8 ms；视觉阶段 10.46 对 9.79 ms，阶段
之外 1.98 对 0.47 ms；加保活后 62.2 ms，视觉阶段 9.82 ms；加空转核后 65.0 ms。PyTorch ROCm 基线
的 VLA 每次推理前都先在 GPU 上渲染画面，这会唤醒 GPU，所以它 5 Hz 时的 p50 等于空闲时
的 p50；vla-hip 在渲染旁运行时，引擎耗时与连续调用相差不到 1 ms（62.5 对 61.5；见下一节）。

### 在闭环负载旁：`bench/gr00t_sonic_loop.py`

```bash
PY=$PY bench/gr00t_sonic_loop.sh          # 3 种配置 × 3 种负载 × 2.5 / 5 Hz，每次 45 秒
$PY bench/gr00t_sonic_loop.py --load full --hz 5 --seconds 45     # 单次运行
```

PyTorch ROCm 基线中 2.5 Hz 和 5 Hz 的结果来自它的闭环，而闭环的代码没有公开。
`bench/gr00t_sonic_loop.py` 用公开组件（第 3 节）按PyTorch ROCm 基线的频率和核分配重建了这个
闭环：

| 进程 | 核 | 周期 | 工作 |
|------|----|------|------|
| bus | 15 | 1 ms | EtherCAT 主站模拟：读取 RxPDO 映像，按驱动器的 PD 控制律（CSP）对 G1 做两次 0.5 ms 的 MuJoCo 步进，写入 TxPDO 映像 |
| wbc | 14 | 20 ms | 读取 TxPDO；按仿真时间从最新的输出块中取 token，吸附到 1/16 网格；构造解码器观测（994 个值）；在 ONNX Runtime 的 CPU EP 上单线程运行解码器；写入 RxPDO |
| vla | 0–7 | 1 / 频率 | 读取 TxPDO 快照，用 EGL 从自己的模型渲染 640x480 的骨盆视角，然后走 `bench/gr00t_sonic.py` 的观测到动作流程；通过 ZMQ 推送输出块 |
| 父进程 | 8–13 | | 整个运行期间在骨盆上挂一根弹性绳；负责计时 |

组件：

- **解码器**：`nvidia/GEAR-SONIC` 的发布版解码器（输入 [1, 994]，输出 [1, 29]；单独
  在 14 号核上运行 p50 0.70 ms）。
- **机器人**：gear_sonic 的 `g1_29dof_with_hand` MJCF 及其 50 个网格（43 个驱动关节，
  qpos 50 维，与PyTorch ROCm 基线一致）。
- **控制器**：增益、默认姿态、动作缩放和关节顺序取自 `gear_sonic_deploy` 的
  `policy_parameters.hpp`。观测按 `g1_deploy_onnx_ref.cpp` 构造：先是 token，然后是
  基座角速度、相对默认姿态的关节位置、关节速度、上一次的动作和重力方向，各 10 帧，从旧
  到新，按 IsaacLab 顺序。目标为 default + action × scale。
- **场景和状态**：一个水平的骨盆相机，对着灰色背景墙和地面，与PyTorch ROCm 基线对它自己场景的
  描述一致。VLA 从仿真中构造数据集格式的 43 维状态：先是 IsaacLab 顺序的 29 个身体
  关节，其余为 0。数据集里存的就是这样，尽管 `meta/info.json` 按 MJCF 的顺序给这 43 个
  值命名：它的统计量里两个膝关节在第 9、10 维（0.15-2.3 rad），第 29 维以后全是 0。

三种负载，每次 45 秒，每次都在 GPU 安静时运行（没有其他进程使用 `/dev/kfd`，再空闲
15 秒；`bench/gr00t_sonic_loop.sh`，2026-11-05）：

- `none`：只有 VLA，用一帧录制的画面；
- `render`：每次推理前渲染，没有 bus 和 wbc；
- `full`：四个进程都在。

观测到动作，单位 ms，p50（p99）；渲染和状态构建单独计时（满负载下 p50 4.8 ms；设计
文档给出的渲染加观测构建为 3.8 ms）：

| 配置 | 频率 | PyTorch ROCm 基线 | none | render | full | 加速比（full） |
|------|------|-------:|-----:|-------:|-----:|---------------:|
| BF16，4 步 | 2.5 Hz | 124（163） | 65.8（67.1） | 63.8（64.8） | 64.4（65.5） | 1.9x |
| BF16，4 步 | 5 Hz | 123（124） | 65.7（67.3） | 63.9（64.9） | 64.6（65.6） | 1.9x |
| int8 DiT，2 步 | 2.5 Hz | | 40.1（41.4） | 38.0（39.0） | 38.8（39.9） | |
| int8 DiT，2 步 | 5 Hz | | 40.1（41.6） | 38.2（39.1） | 39.1（40.1） | |
| int8 DiT 只量化 FFN，2 步 | 2.5 Hz | | 41.9（42.9） | 40.0（41.4） | 40.8（41.7） | |
| int8 DiT 只量化 FFN，2 步 | 5 Hz | 81（118） | 41.9（43.6） | 40.1（43.2） | 40.9（41.6） | 2.0x |

PyTorch ROCm 基线的 int8 一行是只量化 FFN 的范围，所以它的加速比按那一行计算（若与所有 DiT GEMM
都用 int8 相比则为 2.1x）。只量化 FFN、5 Hz 的 `none` 运行中有一次调用耗时 167 ms
（`render` 运行中最慢的一次为 74.5 ms），期间没有发现其他 `/dev/kfd` 用户；重跑该用例
（22:53）得到 42.0（43.4），最慢 43.9 ms。其他运行中最慢的调用都在各自 p99 的 2 ms
以内。

负载的影响：

- **渲染反而有帮助。** 推理前先渲染能缩短约 2 ms（引擎 p50 从 64.0 降到 62.4 BF16，从
  38.4 降到 36.6 int8 DiT），因为渲染先把 GPU 唤醒了（见上面的周期调用）。
- **CPU 上的两个循环代价很小。** bus 和 wbc 进程在只渲染的基础上再多 0.5–0.8 ms（引擎
  62.9 / 63.2 BF16，37.4 / 37.6 int8 DiT）：CPU 和 GPU 共用封装功耗和内存带宽。
- **观测时效。** wbc 取用的 token 序号（p50）：BF16 在 2.5 Hz 时为 13，5 Hz 时为 9；
  int8 DiT 2 步时为 13 和 7。PyTorch ROCm 基线的数值为 16、11 和 10。每个值约等于（延迟 + 半个
  周期）/ 20 ms。脚本打印的最大值 39 来自第一个计入统计的输出块之前的预热输出块。

闭环本身的计时没有PyTorch ROCm 基线的 SCHED_FIFO、隔离核和 PM QoS 请求（本机需要 root 权限），
运行在普通内核上：

- **wbc**：没有错过任何 20 ms 周期。解码器 p50 0.88–0.95 ms，p99.9 1.60–2.25 ms，
  最大 4.1 ms；PyTorch ROCm 基线的 p99.9 为 1.80–2.42 ms。
- **bus**：每个周期的计算量与PyTorch ROCm 基线相当：p50 120–129 µs，p99.9 214–246 µs，最大
  362 µs，PyTorch ROCm 基线为 175 / 296 / 463 µs。但唤醒最多晚 2.8 ms（p99.9 1.3–1.4 ms），所以
  约 45,000 个周期中有 63–96 个超过 1 ms，而PyTorch ROCm 基线一个都没有。

VLA 的耗时不受这些影响。与PyTorch ROCm 基线的闭环相比，仍有以下不同：

- **运动**：弹性绳在整个运行期间托住骨盆，所以机器人不会像PyTorch ROCm 基线的运行那样下蹲或
  行走；但解码器、PD 控制和物理仿真每个周期都照常运行（6–8 个接触点，状态数值正常）。
- **观测构建和场景**：这里是按公开资料重写的；PyTorch ROCm 基线自己的版本没有公开。
- **录像**：PyTorch ROCm 基线的编排进程可以用自己的渲染器录 mp4；计时运行期间是否开着录像，
  文档没有说明。

### 5 Hz 持续 30 分钟

```bash
CONFIGS=bf16_4 LOADS=full RATES=5 RUN_SECONDS=1800 PY=$PY bench/gr00t_sonic_loop.sh
CONFIGS=i8ffn_2 LOADS=full RATES=5 RUN_SECONDS=1800 PY=$PY bench/gr00t_sonic_loop.sh
```

PyTorch ROCm 基线的验收测试持续 30 分钟。这里同样在满负载下运行（2026-11-05 21:29 和 21:59，
没有其他 `/dev/kfd` 用户）：

| | BF16，4 步 | int8 DiT FFN，2 步 | PyTorch ROCm 基线，BF16，4 步 |
|-|----------:|-------------------:|---------------------:|
| VLA 调用次数 | 9,000 | 9,000 | 9,011 个输出块 |
| 观测到动作 p50 / p99 / 最大，ms | 64.7 / 66.0 / 75.6 | 40.9 / 41.8 / 49.8 | 123 / 177 / - |
| 引擎 p50 / p99，ms | 63.3 / 64.5 | 39.5 / 40.4 | |
| wbc 周期数，其中超过 20 ms 的 | 90,005，0 | 90,003，0 | 90,676，0 |
| 解码器 p99.9 / 最大，ms | 1.93 / 4.73 | 1.76 / 4.16 | 2.42 / - |
| bus 周期数，其中超过 1 ms 的 | 1,800,071，3,306 | 1,800,047，3,175 | 1,813,576，0 |
| bus 执行时间 p99.9 / 最大，µs | 250 / 1838 | 260 / 610 | 302 / 500 |

半小时里，vla-hip 的 p50 与 45 秒运行的结果一致（64.7 对 64.6，40.9 对 40.9），p99 比
p50 高不到 1.4 ms，而PyTorch ROCm 基线的 p99 比它的 p50 高 54 ms。bus 的超时来自本机的实时配置
（见上一节），两次运行中都占 0.18% 的周期。

### 与PyTorch ROCm 基线对比

| 配置 | PyTorch ROCm 基线 | vla-hip | 加速比 |
|------|-------:|--------:|-------:|
| BF16，4 步，GPU 空闲，p50 | 123（优化前 287） | 引擎 61.4 / 观测到动作 62.4 | 2.0x（相对 287 为 4.7x） |
| BF16，4 步，闭环 2.5 Hz，p50（p99） | 124（163） | 在重建闭环旁 64.4（65.5）；单独运行 65.6（66.7） | 1.9x |
| BF16，4 步，闭环 5 Hz，p50（p99） | 123（124） | 64.6（65.6）；单独运行 65.7（66.9） | 1.9x |
| BF16，4 步，闭环 5 Hz 持续 30 分钟，p50（p99） | 123（177） | 64.7（66.0） | 1.9x（p99 2.7x） |
| int8 DiT FFN，2 步，GPU 空闲，p50 | 81 | 引擎 38.0；所有 DiT GEMM 用 int8 时 36.0 | 2.1x（2.25x） |
| int8 DiT FFN，2 步，闭环 5 Hz，p50（p99） | 81（118） | 在重建闭环旁 40.9（41.6）；所有 DiT GEMM 用 int8 时 39.1（40.1） | 2.0x（2.1x） |

仍然不同的地方：

- **int8 方案**：量化范围相同（只量化 FFN，`VLA_HIP_GR00T_I8_FFN`），但PyTorch ROCm 基线的缩放
  粒度和取整方式没有公开（第 6 节）。
- **闭环**：用公开组件重建（见上文），不是PyTorch ROCm 基线自己的闭环，也没有它的实时配置。
- **计时范围**：PyTorch ROCm 基线没有说明 VLA 的计时从哪里开始；它的闭环各行把渲染和观测构建
  （3.8 ms）单独列出，所以从渲染好的画面开始计时的"观测到动作"一列与它更接近。
- **软件**：PyTorch ROCm 基线是 ROCm 7.2.4 加 PREEMPT_RT 6.18 内核，本机是 ROCm 7.2.1 加普通
  7.0 内核；PyTorch ROCm 基线用 PyTorch BF16、SDPA 和它自己的融合 kernel，这里用 vla-hip 的
  HIP graph。

## 10. 开环精度

```bash
$PY bench/gr00t_sonic.py openloop
VLA_HIP_EXPERT_I8=1 $PY bench/gr00t_sonic.py openloop
VLA_HIP_EXPERT_I8=1 VLA_HIP_STEPS=2 $PY bench/gr00t_sonic.py openloop
VLA_HIP_EXPERT_I8=1 VLA_HIP_GR00T_I8_FFN=1 $PY bench/gr00t_sonic.py openloop
VLA_HIP_EXPERT_I8=1 VLA_HIP_GR00T_I8_FFN=1 VLA_HIP_STEPS=2 $PY bench/gr00t_sonic.py openloop
```

PyTorch ROCm 基线的指标：从一帧录制画面预测 40 步，把 40 × 64 个 motion token 值与录制值比较，
一是吸附前的 MSE，二是吸附到 1/16 网格后与录制值相同的比例。`openloop` 从每个 episode
取 5 帧（均匀分布，每帧之后都还有 40 帧），共 270 个样本；每个种子一条噪声流：

| | 噪声种子 0 | 种子 1 |
|-|----------:|-------:|
| vla-hip BF16，4 步 | 0.00242，71.4% | 0.00269，70.9% |
| vla-hip int8 DiT，4 步 | 0.00242，71.3% | 0.00269，70.9% |
| vla-hip int8 DiT，2 步 | 0.00210，70.3% | 0.00230，70.0% |
| vla-hip int8 DiT 只量化 FFN，4 步 | 0.00242，71.4% | 0.00269，70.9% |
| vla-hip int8 DiT 只量化 FFN，2 步 | 0.00210，70.3% | 0.00230，70.0% |
| PyTorch ROCm 基线，BF16，4 步（269 个样本） | 多次运行在 0.0022–0.0027 之间，约 71% | |

int8 权重在表中所示的位数上不改变这些指标；2 个 flow 步会让 MSE 和网格吻合率都略微
下降。PyTorch ROCm 基线认为它的可选配置"在多次运行的波动范围之内"。

模型卡给出的范围是 0.001–0.003。PyTorch ROCm 基线的第三个指标，即解码后关节目标的偏差（0.030
rad），需要 SONIC 解码器，这里没有复现。

## 11. Isaac-GR00T 的策略服务端协议

为了让 vla-hip 替代演示中的 VLA（模型卡里的 `run_gr00t_server` 那一步），
`python/vla_hip_gr00t_server.py` 在 GR00T N1.7 的 GGUF 上替代 Isaac-GR00T 的
`python -m gr00t.eval.run_gr00t_server`（3df8b38 版），这样 Isaac-GR00T 的客户端
（`PolicyClient`、GEAR-SONIC 演示的 VLA 客户端）无需修改就能驱动 vla-hip：

```bash
$PY python/vla_hip_gr00t_server.py --gguf $GR00T_SONIC_GGUF \
    --embodiment-tag unitree_g1_sonic --tokenizer $SONIC_TOKENIZER --port 5555   # [--use-sim-policy-wrapper]
$PY tests/test_gr00t_server.py      # 它的测试；最后一行是 "test_gr00t_server: PASS"
```

协议与 Isaac-GR00T 相同：`tcp://HOST:PORT` 上的 ZeroMQ REP，msgpack-numpy 编码的请求
`{"endpoint", "data", "api_token"}`，接口有 `ping`、`kill`、`reset`、
`get_modality_config`（按 Isaac-GR00T 序列化器的格式发送该 embodiment 的
`ModalityConfig`）和 `get_action`（输入 `{"observation", "options"}`，输出
`[action, info]`）。观测可以是 `Gr00tPolicy` 的嵌套格式
（`video {key: uint8 (B, T, H, W, 3)}`、`state {key: float32 (B, T, D)}`、
`language {key: [[str]] per item}`），也可以在加 `--use-sim-policy-wrapper` 时用扁平
格式（`video.key`、`state.key`，语言键每项一个 `[str]`）。动作以机器人单位返回：
`{key（扁平格式为 action.key）: float32 (B, horizon, D)}`，附带
`info = {"vla_hip_ms", "pre_ms", "post_ms": [每项一个]}`：引擎自身的耗时，以及服务端在
它之前（图像、指令、状态）和之后（反归一化）的耗时。加 `--oracle LIBVLA` 时，同一个协议
背后换成 vla.cpp 的 `libvla.so`（CPU 版或 ROCm 版），经由 `python/vla_hip_server.py` 的
`OracleModel`。

服务端也做了客户端那部分工作。embodiment 的模态配置、统计量、投影层槽位和图像尺寸都从
GGUF 读取（vla.cpp 的转换脚本把它们存在里面）；观测按 Isaac-GR00T 的评测预处理处理，
与 `bench/gr00t_sonic.py` 相同（第 7 节）；动作做反归一化。它需要 pyzmq、msgpack-numpy、
tokenizers 和 opencv（第 2 节的 venv 里都有），以及放在 `--tokenizer` 目录下的 Qwen3-VL
`tokenizer.json`（第 3 节）。启动时如果遇到相对动作、sin / cos 或 mean / std 状态编码，
会直接拒绝。`options={"noise": float32 [40, 132]}` 可以固定一次调用的噪声。

`tests/test_gr00t_server.py` 在这个检查点上做检查：两帧数据集画面（squat、walk and
turn around）放在一个 batch 里，嵌套和扁平两种格式，结果都要与 `bench/gr00t_sonic.py`
的路径逐位相同；用 Qwen3-VL-2B-Instruct 的分词器和 vrfai 的 Cosmos-Reason2-2B 副本都能
通过。经过协议，一帧 640x480 画面连续调用时 p50 为 63.9 ms（p99 65.6），其中引擎
62.4 ms：msgpack、ZeroMQ 和预处理加起来约 1.5 ms。batch 中的各项依次执行。每种指令长度
是一种输入形状，有自己的 HIP graph，第一次调用时捕获（约为这次调用耗时的两倍），之后
重放；vla-hip 保留最近 8 个，所以交替使用不同指令时也是重放。

### 仿真演示：G1 通过协议运行

```bash
$PY bench/gr00t_sonic_demo.py run     # 实时运行 40 s，写出 outputs/sonic_demo/run.npz
$PY bench/gr00t_sonic_demo.py render outputs/sonic_demo/run.npz outputs/sonic_demo/g1_demo.mp4
```

`bench/gr00t_sonic_demo.py` 把上面的服务端放进第 9 节的闭环，并松开 G1：骨盆上的
弹性带只托住前 2 s，之后机器人完全靠 GEAR-SONIC 的解码器站立、下蹲、弓步和行走。
它的 VLA 进程是一个 Isaac-GR00T 策略客户端：每 0.2 s 渲染骨盆相机画面，从仿真中构造
观测，通过 ZeroMQ 向 `python/vla_hip_gr00t_server.py` 发送 `get_action`，再把 40 步
的动作块交给 wbc。bus 和 wbc 沿用闭环里的进程，bus 另外以 50 Hz 记录 qpos。指令按时间
表切换（`--script`；默认 stand 0-3 s、squat 3-11、stand 11-15、do a forward lunge
15-23、stand 23-27、walk and turn around 27-40），每条指令在正式运行前先调用一次，
所以 HIP graph 的捕获不会落在运行期间。`render` 事后按日志合成 1280x720、50 fps 的
视频：跟随骨盆的第三人称镜头、角落里的机器人相机画面，以及每次调用的指令、引擎耗时和
往返耗时。

2026-11-13 用默认时间表跑了三次（BF16，4 步，5 Hz，每次 199 次调用）：往返 p50
63.6-63.7 ms（p99 64.4-67.5），引擎 p50 61.2 ms；三次都没有摔倒；下蹲时骨盆从 0.78 m
降到 0.47 m，行走距离 5-10 m。时间表这样安排的原因：

- 下蹲途中切换到弓步（squat 从 5 s 开始，lunge 从 15 s 开始），G1 在 1.2 s 后摔倒。
  动作之间插入 4 s 的 stand 后，三次运行都没有摔倒；训练数据的每个 episode 都从站立
  开始。
- 下蹲依赖数据集的状态排布（见上文"场景和状态"）：按 `meta/info.json` 给出的顺序填入
  关节时，骨盆始终高于 0.74 m。

#### 网页，以及同一闭环里的三个引擎

在一台没有做过本页任何准备的机器上，[g1-demo-zh.md](g1-demo-zh.md) 用一个脚本
（`bench/gr00t_sonic_demo_setup.sh`）从全新克隆一直走到网页。

```bash
PY=$PY bench/gr00t_sonic_demo.sh     # vla-hip、vla.cpp ROCm、vla.cpp CPU；然后生成网页和 zip
```

`bench/gr00t_sonic_demo.sh` 让同一个服务端背后依次换上每个引擎，各跑一次默认时间表
（`run --oracle` 把 vla.cpp 的 `libvla.so` 放到服务端后面；它的 CPU 引擎用 8 个线程，
跑在客户端的核 0-7 上），给每次运行渲染一段干净的视频（`render --clean`：只有机器人相机
小窗，没有叠加文字），然后写出 `index.html`（模板 `bench/gr00t_sonic_demo.html`，内嵌各次
运行的数据）、各段视频和它们的 zip。可切换中英文，共四个标签：vla-hip 的运行回放（指令、
每次调用的延迟、GPU 占用与余量、封装功率、各进程的 CPU，都与视频同步）；按运行硬件着色的
分层架构，以及每个引擎 1.2 秒的时序图；三个引擎并排对比；关键数字。可以直接从磁盘打开
`index.html`，或者用支持 HTTP Range 请求的服务器提供（Python 的 `http.server` 不支持，
视频就无法拖动）。

`bench/gr00t_sonic_grid.py` 把一次会话的几段干净视频按同一时钟并排放在一起，每格画上
该次运行在那一刻记录的数据：指令、策略频率（最近 2 s 内的应答数）和往返时间中位数、
最近 0.5 s 的 GPU 占用、服务端 CPU 核数和封装功率、动作计划的“年龄”（用到最后一个
token 时显示 PLAN USED UP），骨盆低于 0.30 m 时显示 FALLEN。它只需要 Pillow 和
ffmpeg；README 里的 `docs/img/g1_sonic_engines.webp` 就是 v0.3.3 网页那次会话的 2 倍速版本：

```bash
python3 bench/gr00t_sonic_grid.py g1_grid.mp4 outputs/sonic_demo/hip \
    outputs/sonic_demo/vlacpp_rocm outputs/sonic_demo/vlacpp_cpu
SPEED=2 bench/libero_video/preview.sh g1_grid.mp4 docs/img/g1_sonic_engines.webp
```

运行期间，主进程（核 8-13）每 50 ms 采样一次：GPU 占用率（amdgpu 的
`gpu_busy_percent`，是一个滑动平均值）；客户端在 GPU 图形引擎上的时间（DRM fdinfo；
引擎的计算任务经由 KFD 提交，fdinfo 不统计，所以推理占比用总占用减去渲染得到）；封装功率
（amdgpu 的 PPT，即整颗 APU，服务端加载前先测 3 s 空闲值）；以及调度器记录的每个进程的
运行时间（`/proc/PID/task/*/schedstat`）。这里不能用 `/proc/stat` 的每核占用：它来自
1 kHz 的时钟节拍（`CONFIG_HZ=1000`），会和总线的 1 kHz 循环产生混叠，核 15 的读数可以在
1% 到 27% 之间任意跳。服务端还会返回它自己的耗时拆分（`pre_ms`、`post_ms`），wbc 也会
记录它用到的是动作块里的第几个 token，所以网页能显示机器人执行时动作计划已经“多旧”。

2026-11-16 对三个引擎各跑了三轮（BF16，4 步，默认时间表，40 s）：

| 引擎 | 往返 p50 | 每秒调用次数 | 动作块使用时的“年龄” p50 | 动作块用完 | GPU 占用 | 封装功率（空闲 11-13 W） |
|------|---------:|-------------:|-------------------------:|-----------:|---------:|-------------------------:|
| vla-hip | 63.6-63.7 ms | 4.8-4.9 | 160 ms | 0% | 32.5-32.6% | 49.1-49.3 W |
| vla.cpp ROCm | 177.3-177.5 ms | 4.7-4.8 | 280 ms | 0-0.4% | 84.5-85.5% | 80.1-80.3 W |
| vla.cpp CPU，8 线程 | 379-527 ms | 1.3-1.7 | 680-780 ms | 33-66% | 0.1-0.5% | 64.8-68.3 W |

“动作块用完”指 wbc 的周期中，动作块已经越过第 40 步的那部分：解码器只能重复最后一个
token，直到下一个动作块到达。同一个闭环，vla-hip 只用三分之一的 GPU，封装功率比 vla.cpp
的 ROCm 后端低 31 W。摔倒和行走并非每次都一样（噪声是随机采样的，时序也有差异）：在
默认时间表的所有录制运行中，vla-hip 8 次都没有摔倒，7 次走了起来；vla.cpp ROCm 4 次中
摔倒 1 次（16.6 s，弓步开始时），走起来 2 次；vla.cpp CPU 4 次中摔倒 2 次（7.0 s 和
25.0 s），走起来 3 次。网页按同样的方式统计（`web --history`）；它的视频选的是 CPU 引擎在
25.0 s 摔倒的那一轮。

#### VLA 该多久调用一次

演示每 0.2 s 调用一次 VLA，原因有两个：它依照的PyTorch ROCm 基线就是这样定的（SONIC 的 VLA 5 Hz、
解码器 50 Hz、机器人 1 kHz）；而一个 40 token 的动作块持续 800 ms，5 Hz 的策略只用到每个
计划的前五分之一。算上每次调用前约 5 ms 的渲染，vla-hip 在 BF16 下（往返 64 ms）最高可到约 14 Hz，
int8 DiT 权重加 2 个 flow 步（往返 37 ms）可到约 24 Hz。`bench/gr00t_sonic_hz.sh` 回答提高频率值不值：默认时间表，VLA 分别
以 5、7.5、10、14 Hz（BF16，4 步）和 10、15 Hz（int8 DiT，2 步；`VLA_HIP_EXPERT_I8=1
VLA_HIP_STEPS=2`）调用，三轮，各设置交替进行，每次运行独占 GPU：

```bash
PY=$PY CHART_PY=<装了 matplotlib 的 python> bench/gr00t_sonic_hz.sh   # outputs/sonic_demo/hz，约 25 分钟
```

2026-11-19 的三轮（所用引擎构建的输出与 v0.3.3 逐位相同；取三次运行的均值，各次不同时
括号里给出范围）：

| 设置 | 每秒调用 | 往返 p50 | 使用时的计划年龄 p50 | 关节加速度 RMS（rad/s²） | 骨盆倾角 p95 | GPU 忙 | 封装功率（空闲 12-13 W） | 摔倒 | 行走 |
|------|--------:|--------:|--------------------:|------------------------:|------------:|------:|-----------------------:|----:|----:|
| BF16，4 步，5 Hz | 4.9 | 63.8 ms | 160 ms | 23.8（21.3-25.7） | 10.3° | 33% | 49.3 W | 0/3 | 3/3 |
| BF16，4 步，7.5 Hz | 7.3 | 63.8 ms | 120 ms | 27.3（25.4-29.4） | 9.8° | 48% | 65.7 W | 0/3 | 3/3 |
| BF16，4 步，10 Hz | 9.7 | 63.8 ms | 107 ms（100-120） | 46.5（32.0-59.2） | 11.0° | 63% | 80.7 W | 0/3 | 3/3 |
| BF16，4 步，14 Hz | 13.4 | 65.9 ms | 100 ms | 36.2（28.3-40.3） | 31.2°（9.8-73.6） | 85% | 87.5 W | 1/3（24.6 s） | 2/3 |
| int8 DiT，2 步，10 Hz | 9.7 | 36.8 ms | 80 ms | 26.7（20.8-33.4） | 11.4° | 37% | 55.1 W | 0/3 | 3/3 |
| int8 DiT，2 步，15 Hz | 14.6 | 36.7 ms | 60 ms | 30.4（26.8-32.4） | 10.3° | 54% | 73.3 W | 0/3 | 3/3 |

计划年龄是 wbc 所用 token 的序号乘 20 ms，大约等于往返时间加半个调用周期，以 20 ms 为
单位。关节加速度是机器人自由站立期间，50 Hz 日志里 29 个身体关节二阶差分的 RMS：越低
越平顺。所有设置都没有出现动作块用完。

- 频率越高，计划越新，但动作并不更平顺。BF16 从 5 Hz 提到 14 Hz，计划年龄从 160 ms 降到
  100 ms，关节加速度却上升（23.8 到 36-47），封装功率从 49 W 升到 88 W。每个回答都是用新
  噪声重新采样的，wbc 会立即切换过去：回答越多，切换越多。
- 160 到 100 ms 的下限就是往返时间。BF16 超过 10 Hz 后只有功率在涨；14 Hz 超出了 64 ms
  往返能给出的频率（实际 13.4），GPU 忙到 85%，三次中摔倒一次。
- int8 DiT 权重加 2 步把往返时间减半（36.8 ms），所以 10 Hz 时计划只有 80 ms，动作和
  BF16 5 Hz 一样平顺（26.7 对 23.8，在各次运行的波动之内），功率只比 BF16 5 Hz 多 6 W，
  比 BF16 10 Hz 少 26 W。15 Hz 时计划年龄到 60 ms。
- 演示默认仍用 BF16 5 Hz：动作最平顺、功率最低、GPU 还空着三分之二。需要反应快的场合
  （移动的目标、中途打断），用 int8 加 2 步、10 Hz。int8 和 2 步在精度上的代价见第 6 节和
  第 10 节。

`bench/gr00t_sonic_hz.py` 生成汇总（`summary`：上表和 `summary.json`）、每个设置第 1 轮
按同一时钟拼成的 3 x 2 视频（`grid`，每格下方是它的数字和三轮的统计）和四联图（`chart`：
计划年龄、关节加速度、功率、GPU）：

![六个设置的计划年龄、关节加速度、功率和 GPU](img/g1_sonic_hz_chart.png)

演示的常见问题和回答（包括这次扫描）见 [g1-demo-faq-zh.md](g1-demo-faq-zh.md)。

后续还没做的：在同一块 GPU 上、VLA 旁边再跑第二个模型（FoundationStereo 的 HIP 移植，
双目深度，用网页上显示的那部分余量）；检查点的更多指令（kick、dance、jump on one leg）；在这台机器上提供、可以由观众下
指令的实时版；以及在接入实体 G1 之前，离线检查真实相机画面与训练画面的差距。对这个差距在
仿真里的初步测试（把画面换成照片和真实感场景，开环和闭环），以及途中发现的、与相机无关的行走
起步问题，见 [g1-real2sim2real-zh.md](g1-real2sim2real-zh.md)。

它就是第 9 节的闭环，所以限制相同（没有 SCHED_FIFO、独立核和 PM QoS；场景和观测构造
是用公开资料重建的），机器人相机看到的是训练画面里那种灰色场景。换成实体 G1 时，需要
用它自己的总线接口替换 MuJoCo，并检查真实相机画面与训练画面的差距（G1 没有骨盆相机；
[g1-real2sim2real-zh.md](g1-real2sim2real-zh.md#3-相机)）。

## 12. 端到端复现

准备好第 2 节的变量、构建和 venv，以及第 3 节的下载之后：

```bash
# GGUF（第 5 节）
PYTHONPATH=$VLA_CPP/build-cpu/_deps/llama-src/gguf-py $PY \
    $VLA_CPP/scripts/convert_gr00t_n1_7_to_gguf.py --ckpt $SONIC_CKPT --out $GR00T_SONIC_GGUF
sha256sum $GR00T_SONIC_GGUF      # a5337a3c589f424454a05a901db3738703387da8a6e338e08ac43a1a0e0e7399

# 输入（已提交；这条命令会逐字节重写出相同的文件）、vla.cpp 参考输出、门控（第 7、8 节）
$PY bench/gr00t_sonic.py inputs
REGEN=1 tests/run_gate_gr00t_sonic.sh

# 引擎、观测到动作、周期调用（第 9 节）
bench/ab.sh -s gr00t-sonic -w 900 ./vla-hip
$PY bench/gr00t_sonic.py timing
VLA_HIP_EXPERT_I8=1 VLA_HIP_STEPS=2 $PY bench/gr00t_sonic.py timing
VLA_HIP_EXPERT_I8=1 VLA_HIP_GR00T_I8_FFN=1 VLA_HIP_STEPS=2 $PY bench/gr00t_sonic.py timing
taskset -c 0-7 $PY bench/gr00t_sonic.py timing --hz 0,5
$PY bench/gr00t_sonic.py timing --hz 0,5 --seconds 30 --phase
$PY bench/gr00t_sonic.py timing --hz 0,5 --seconds 30 --keepalive 2000
$PY bench/gr00t_sonic.py timing --hz 0,5 --seconds 30 --phase --keepalive 2000
taskset -c 1-7 $PY bench/gr00t_sonic.py timing --hz 5 --seconds 30 --busy-cores 0,8

# 闭环：先跑 45 秒的各组，再跑 30 分钟（第 9 节）
PY=$PY bench/gr00t_sonic_loop.sh
CONFIGS=bf16_4 LOADS=full RATES=5 RUN_SECONDS=1800 PY=$PY bench/gr00t_sonic_loop.sh
CONFIGS=i8ffn_2 LOADS=full RATES=5 RUN_SECONDS=1800 PY=$PY bench/gr00t_sonic_loop.sh

# 开环精度（第 10 节）
$PY bench/gr00t_sonic.py openloop
VLA_HIP_EXPERT_I8=1 $PY bench/gr00t_sonic.py openloop
VLA_HIP_EXPERT_I8=1 VLA_HIP_STEPS=2 $PY bench/gr00t_sonic.py openloop
VLA_HIP_EXPERT_I8=1 VLA_HIP_GR00T_I8_FFN=1 $PY bench/gr00t_sonic.py openloop
VLA_HIP_EXPERT_I8=1 VLA_HIP_GR00T_I8_FFN=1 VLA_HIP_STEPS=2 $PY bench/gr00t_sonic.py openloop

# Isaac-GR00T 的策略服务端协议和仿真演示（第 11 节）
$PY tests/test_gr00t_server.py
$PY bench/gr00t_sonic_demo.py run
$PY bench/gr00t_sonic_demo.py render outputs/sonic_demo/run.npz outputs/sonic_demo/g1_demo.mp4
PY=$PY bench/gr00t_sonic_demo.sh          # 三个引擎、网页和它的 zip
PY=$PY CHART_PY=<装了 matplotlib 的 python> bench/gr00t_sonic_hz.sh   # VLA 该多久调用一次
```

测延迟需要机器安静：没有其他 `/dev/kfd` 用户，也没有占 CPU 的任务（它们共用内存
带宽）。`bench/ab.sh -w` 和 `bench/gr00t_sonic_loop.sh` 会等待 GPU 空闲，其他命令不会。

## 13. 踩过的坑

- curl 把第三个分片下载到四分之一就停了，却仍然返回 0：每个分片都要和 tree API 核对
  大小和 sha256（第 3 节）。
- 不设 embodiment 就会用 LIBERO 的投影层，而且不报错：vla-hip 和 vla-oracle 都要设
  `VLA_GR00T_EMBODIMENT=unitree_g1_sonic`（第 5 节）。
- 在 Isaac-GR00T 的 albumentations 路径上，`letter_box_transform: false` 并不表示
  不补边（第 7 节）。
- 状态要按处理器的顺序逐组拼接，不能直接切原始的 43 维向量（第 7 节）。
- 模板的分词器需要授权；Qwen3-VL-2B-Instruct 的分词器给出相同的 id（第 3、7 节）。
- `gguf` 来自 vla.cpp 的构建目录，不在 venv 里（第 5 节）。
- GitHub API 对未认证的请求限流；blobless clone 不受影响（第 3 节）。
- 一条下载命令跑了两次，两个 curl 写同一个输出文件；解码器多出 86 KB，无法解析。与 tree
  API 核对 sha256 发现了问题（所以第 3 节下载到新的文件名）。
- 周期调用从空闲的 GPU 开始；推理前的渲染或任何其他 GPU 工作都能掩盖这一点（第 9 节）。
- gear_sonic 的网格文件是 LFS 对象；没有 git-lfs 时可以从 `media.githubusercontent.com`
  下载（第 3 节）。

## 14. 文件

| 路径 | 内容 |
|------|------|
| `$SONIC_CKPT` | 检查点和 `gr00t-sonic.gguf` |
| `$SONIC_DS` | 数据集：`data/`、`videos/`、`meta/` |
| `$SONIC_ASSETS` | SONIC 解码器（`model_decoder.release.onnx`）、它的配置文件、`g1/`（MJCF 和网格） |
| `$SONIC_TOKENIZER` | Qwen3-VL 的 `tokenizer.json` |
| `bench/gr00t_sonic.py` | 预处理；`inputs`、`openloop`、`timing`（`--phase`，以及辅助负载 `--keepalive`、`--busy-cores`） |
| `bench/gpu_keepalive.hip` | `--keepalive` 用的辅助负载，每 N µs 一个单 wave 的 kernel（`make HIP_ARCH=gfx1151 bench/gpu_keepalive`） |
| `bench/gr00t_sonic_loop.py`、`bench/gr00t_sonic_loop.sh` | 重建的闭环及其各次运行 |
| `bench/ab.sh`，用例集 `gr00t-sonic` | 引擎用例 |
| `tests/data/gr00t_sonic/<prompt>/` | 8 组输入及对应的 vla.cpp `ref.f32` |
| `tests/run_gate_gr00t_sonic.sh` | 门控：对照 vla.cpp 的 24 项检查和 graph 与 eager 一致性检查；GGUF 存在时由 `make test` 运行 |
| `python/vla_hip_gr00t_server.py`、`tests/test_gr00t_server.py` | 基于 vla-hip 的 Isaac-GR00T 策略服务端协议，以及它与 `bench/gr00t_sonic.py` 的对照测试 |
| `bench/gr00t_sonic_demo.py`、`bench/gr00t_sonic_demo.html`、`bench/gr00t_sonic_demo.sh` | 仿真演示：闭环里松开的 G1，通过协议驱动；`run`（含 CPU 与 GPU 采样）、`render`、`web` 及其网页模板 |
| `bench/gr00t_sonic_grid.py` | 一次会话的各引擎按同一时钟并排，每格画上记录的频率、往返时间、GPU、CPU、功率、计划年龄和摔倒（README 里的 WebP） |
| `bench/gr00t_sonic_hz.sh`、`bench/gr00t_sonic_hz.py` | VLA 该多久调用一次：六个设置、三轮；`summary`、`grid`（3 x 2 视频）、`chart` |
| `src/gr00t.c` | GR00T N1.7 和 VLA-JEPA 的 `VLA_HIP_STEPS`；`VLA_HIP_GR00T_I8_FFN`；最近 8 种输入形状各一个 graph |
| 测量机器上的日志（不在 git 中） | `outputs/ab/sonic-20261105-183336.log`、`outputs/ab/sonic-ffn-20261105.log`、`outputs/sonic/loop-20261105.log`、`outputs/sonic/loop-ffn-20261105.log`、`outputs/sonic/loop-30min-{bf16,i8ffn}-20261105.log`、`outputs/sonic/paced-20261106.log` |
