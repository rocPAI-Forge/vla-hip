# 在 AMD 机器上运行 RoboTwin 2.0

English: [robotwin.md](robotwin.md).

本文说明 RoboTwin 2.0 在这台机器上（Strix Halo，gfx1151，ROCm，没有 NVIDIA 驱动）怎么运行、和上游的 CUDA 环境有哪些不同，以及常见问题。在 RoboTwin 里跑过的模型及其结果写在各自的账本里，目前是 LingBot-VLA-V2，见 [lingbot-vla2.md](lingbot-vla2.md#robotwin-closed-loop)。

RoboTwin 有两处默认依赖 NVIDIA：curobo 运动规划器和渲染器的降噪器，两者都只支持 CUDA。本文的处理方式是：curobo 用一个桩替代（因此没有运动规划）；降噪改为渲染之后，在 AMD GPU 上用 OIDN 2.5.1（HIP）对画面降噪。

## 1. 环境搭建

RoboTwin 固定在 `13c3c47`，并打上本仓库的一个补丁：

```bash
git clone https://github.com/RoboTwin-Platform/RoboTwin.git && cd RoboTwin
git checkout 13c3c47
git apply /path/to/vla-hip.c/tools/robotwin_curobo_stub.patch
```

补丁在 `envs/robot/planner.py` 里加了一个 `CuroboPlanner` 桩。原因是 `robot.py` 会无条件导入 `CuroboPlanner`，而没有 CUDA 就装不了 curobo。这个桩接受构造参数和点云更新；`plan_grippers` 与 `MplibPlanner` 的线性插值相同；其他规划调用会抛出 `NotImplementedError`。

Python 3.10 环境，按 RoboTwin 的 `script/requirements.txt` 安装，但去掉 curobo 和 pytorch3d：

```bash
uv venv venv --python 3.10 && . venv/bin/activate
uv pip install -r script/requirements.txt        # sapien 3.0.0b1、mplib 0.2.1、open3d 等
uv pip install "setuptools==69.5.1"               # sapien 需要 pkg_resources
uv pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
uv pip install transformers==4.57.1               # 策略的 tokenizer
```

策略通过 vla-hip（`libvla_hip.so`，`VLA_HIP_LIB`）在 GPU 上运行，不走 torch，所以 torch 装 CPU 版即可；RoboTwin 自己的脚本需要它。

资产（含压缩包约 30 GB），步骤与 `script/_download_assets.sh` 相同：

```bash
cd assets && python _download.py         # TianxingChen/RoboTwin2.0：background_texture、embodiments、objects
unzip background_texture.zip && unzip embodiments.zip && unzip objects.zip && cd ..
python script/update_embodiment_config_path.py
```

sapien 通过系统在 Radeon 上的 Vulkan 驱动渲染，可用 `script/test_render.py` 检查。

## 2. 降噪：在 AMD GPU 上运行 OIDN 2.5.1

RoboTwin 用光线追踪渲染相机画面（`rt` shader），每像素 32 次采样、路径深度 8（`envs/_base_task.py`）。这样的采样数下画面有噪点，渲染器依赖 Intel Open Image Denoise（OIDN）去噪。

**sapien 自带的降噪器为什么在这里失败。** sapien 3.0.0b1 的 `libsvulkan2.so` 自己调用 `oidnNewCUDADevice`，并通过静态链接的 CUDA 运行时，把渲染结果放在 Vulkan 与 CUDA 共享的显存里交给 OIDN。它自带的 OIDN 2.0.1 只有 CPU 和 CUDA 设备。没有 NVIDIA 驱动时，日志会出现 `CUDA Error: cudaErrorInsufficientDriver` 和 `Failed to initialize denoiser`，画面保持原始的带噪状态。换成新版 OIDN 也无济于事，因为渲染器根本不会请求 CUDA 以外的设备。要让渲染器自己降噪，得用另一种设备和显存路径重新编译 svulkan2，目前没有做。

**现在的做法。** OIDN 2.5.1 的 Linux 发行包带 HIP 设备，能识别 Radeon 8060S（gfx1151）。`python/oidn_denoise.py` 通过 C API 调用它；闭环脚本的 `--denoise hip` 在渲染之后、策略和视频读取之前，对每路相机画面降噪：

```bash
curl -L -O https://github.com/RenderKit/oidn/releases/download/v2.5.1/oidn-2.5.1.x86_64.linux.tar.gz
tar xzf oidn-2.5.1.x86_64.linux.tar.gz
export OIDN_DIR=$PWD/oidn-2.5.1.x86_64.linux
export LD_LIBRARY_PATH=$OIDN_DIR/lib:/opt/rocm/lib    # HIP 插件需要 ROCm 运行时
ROBOTWIN_DIR=/path/to/RoboTwin python python/lingbot_robotwin.py --seeds 0 --video --denoise hip
```

| 设备 | 240 x 320 一帧 | 合成噪声图上的 RMSE（降噪前 0.138） |
|---|---:|---:|
| HIP（Radeon 8060S） | 2.0 ms | 0.0434 |
| CPU（Ryzen AI MAX+ 395） | 10.4 ms | 0.0434 |

`--denoise cpu` 输出相同，只是更慢。HIP 设备创建失败时，`Denoiser("hip")` 会直接报错，不会退回 CPU。

**和上游的差别。** 渲染器自己调用 OIDN 时，会传入颜色、反照率和法线三个缓冲；这里只有颜色图（观测里只有这个）。所以画面接近上游策略看到的输入，但不完全相同。LingBot-VLA-V2 在 `beat_block_hammer` 上，原始画面和降噪画面的成功率一样（都是 10/10）；与上游精确输入之间的差距没有测量。

## 3. 常见问题

**视频颗粒感很重，为什么？** 那是没加 `--denoise` 录的。sapien 自带降噪器需要 CUDA（第 2 节），所以画面是每像素 32 次采样的原始光追结果。加上 `--denoise hip` 重跑即可。

**加了 `--denoise hip`，日志里还有 `CUDA Error: cudaErrorInsufficientDriver`？** 那是 sapien 自带降噪器启动时仍在尝试 CUDA，不影响结果。画面随后由 HIP 上的 OIDN 2.5.1 降噪。

**OIDN 必须用 NVIDIA GPU 吗？** 不是。OIDN 能在 CPU 上运行，2.x 版本起还支持 GPU 设备（CUDA、HIP、SYCL）。绑定 CUDA 的只是 sapien 的这个构建。

**能让 sapien 渲染器直接用 HIP 版 OIDN（带反照率和法线）吗？** 发布的 wheel 不行（第 2 节），需要按 sapien 3.0.0b1 的精确版本重新编译 svulkan2。

**为什么没有运动规划？为什么只跑一个任务？** curobo 只支持 CUDA，所以用桩替代。脚本化专家依赖 curobo 规划，因此跑不了；而 RoboTwin 任务指令里的占位符来自专家的 episode 信息。`beat_block_hammer` 的占位符可以从场景本身推出（用积木所在一侧的手臂），所以先接入了这个任务；其他任务需要专家，或者为占位符找别的来源。

**启动时提示 `missing pytorch3d`？** 没有安装 pytorch3d，它只用于点云观测；策略用的是相机和关节观测，不需要它。

**权重从哪里来？** LingBot-VLA-V2 的 RoboTwin GGUF 由 `robbyant/lingbot-vla-v2-6b-robotwin` 转换而来，见 [gguf-provenance.md](gguf-provenance.md)。

## 4. 在 RoboTwin 中运行的模型

| 模型 | 脚本 | 任务 | 结果 | 账本 |
|---|---|---|---|---|
| LingBot-VLA-V2（RoboTwin 后训练 checkpoint） | `python/lingbot_robotwin.py` | `beat_block_hammer`，clean 配置 | 10/10 seeds，原始画面和降噪画面都是 | [lingbot-vla2.md](lingbot-vla2.md#robotwin-closed-loop) |

这是冒烟级别的闭环，不是基准测试：一个任务、十个 seed、clean 配置，没有和上游公布的成功率比较。
