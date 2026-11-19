# G1 仿真演示：从零搭建

GR00T N1.7 的 GEAR-SONIC 检查点在一颗 Strix Halo 上实时驱动 MuJoCo 里的宇树 G1：vla-hip
在 GPU 上运行模型，对外提供 NVIDIA Isaac-GR00T 的策略服务端协议；GEAR-SONIC 的全身控制器
和机器人的 1 kHz 循环分别运行在各自的 CPU 核上。本页从一台全新的机器一直走到演示网页。
演示测了什么、为什么这样测，见
[gr00t-sonic-zh.md](gr00t-sonic-zh.md#仿真演示g1-通过协议运行)（英文版：
[g1-demo.md](g1-demo.md)）；关于它的常见问题和回答：[g1-demo-faq-zh.md](g1-demo-faq-zh.md)。

展示有两种方式：

- **回放**：2026-11-16 录制的网页，挂在
  [v0.3.3 release](https://github.com/rocPAI-Forge/vla-hip.c/releases/tag/v0.3.3) 上
  （`vla-hip-g1-demo-v0.3.3.zip`）。解压后用任意浏览器打开 `index.html` 即可：不需要
  GPU、不需要网络、不用安装任何东西，本页的步骤都用不到。
- **实际运行**：在 Strix Halo 上按本页搭建。闭环按真实时间运行（每个引擎 40 秒），运行
  期间没有画面；视频和网页在运行结束后根据日志绘制，大约晚一分钟。

## 需要什么

| | |
|-|-|
| 机器 | Strix Halo，gfx1151（在 Ryzen AI Max+ 395 / Radeon 8060S 上验证）；vla-hip 只针对这块 GPU 编译和验证过 |
| 系统 | Linux 加 ROCm 7.2（在 Ubuntu 24.04、内核 7.0、ROCm 7.2.1 上验证） |
| 磁盘 | `DEMO_HOME` 占 16 GB（检查点 5.9 GiB、转换后的 GGUF 6.3 GB、vla.cpp 及其构建、Python 环境）；脚本要求至少 20 GB 剩余空间 |
| 网络 | huggingface.co、github.com、media.githubusercontent.com、pypi.org、download.pytorch.org；不需要账号或 token |
| 时间 | 10 MB/s 网速下约 25 分钟，加上用于对比的 vla.cpp 两个引擎约 30 分钟，大部分时间在下载检查点；之后运行演示 4 分钟（实测见文末） |

## 1. 准备机器

ROCm 7.2：按 AMD 的 Ubuntu 安装指南（[rocm.docs.amd.com](https://rocm.docs.amd.com)，
"Quick start installation guide"）安装；装好后 GPU 应显示为 gfx1151：

```bash
rocminfo | grep gfx1151
sudo usermod -aG render,video $USER      # 然后重新登录：让当前用户能访问 /dev/kfd 和 /dev/dri
```

安装编译工具、闭环渲染要用的库（MuJoCo 经 EGL 在 GPU 上渲染），以及用来建 Python 环境
的 uv：

```bash
sudo apt install build-essential git curl cmake libegl1 libegl-mesa0 libgl1
curl -LsSf https://astral.sh/uv/install.sh | sh
```

## 2. 获取代码

仓库目前是私有的，需要有访问权限：

```bash
git clone git@github.com:rocPAI-Forge/vla-hip.c.git
cd vla-hip.c
```

## 3. 运行安装脚本

```bash
bench/gr00t_sonic_demo_setup.sh ~/g1-demo                 # 只搭 vla-hip
WITH_VLACPP=1 bench/gr00t_sonic_demo_setup.sh ~/g1-demo   # 同时编译 vla.cpp 的 CPU 版和 ROCm 版引擎
```

除了仓库本身，所有东西都放在 `DEMO_HOME`（这里是 `~/g1-demo`）。脚本按顺序执行下面各步，
每一步打印它检查到的结果；缺了什么就停下并说明原因。修好之后再运行一次即可：已经完成并
校验通过的部分会保留，所以第二次运行只需一两分钟。`STEPS="download convert"` 只运行指定
的步骤。

| 步骤 | 做什么 |
|------|--------|
| `check` | `rocminfo` 里有 gfx1151，能访问 `/dev/kfd` 和 `/dev/dri`，工具齐全，有 `libEGL.so.1`，剩余空间 20 GB |
| `build` | `make HIP_ARCH=gfx1151 vla-hip libvla_hip.so`（日志：`DEMO_HOME/build.log`） |
| `venv` | `DEMO_HOME/venv`，Python 3.10，装的是演示录制时的版本（转换用的 torch 2.14.1 CPU 版、mujoco 3.17.0、onnxruntime 1.23.2 等） |
| `download` | 检查点 `wsagi/GR00T-N1.7-G1-SONIC-BonesSeed-V2`、数据集 `wsagi/SONIC-VLA-BonesSeed-V2`、GEAR-SONIC 的发布版解码器（`nvidia/GEAR-SONIC`）、G1 的 MJCF 和 50 个网格（`NVlabs/GR00T-WholeBodyControl` 1e1ec4f）、Qwen3-VL 的 `tokenizer.json`。`bench/gr00t_sonic_fetch.py` 按 Hugging Face 列出的大小和 sha256（或 git blob id）逐个校验，下载中断的文件会续传 |
| `vlacpp` | 在 `DEMO_HOME/vla.cpp` 获取 vla.cpp `47685d4` 并完成配置（这一步会拉取 llama.cpp，转换脚本要用它的 `gguf-py`）；加 `WITH_VLACPP=1` 时还会编译它的 CPU 版和 ROCm 版 |
| `convert` | 用 vla.cpp 的转换脚本把检查点转成 `gr00t-sonic.gguf`，并与记录的 sha256 核对 |
| `smoke` | 机器人相机在 GPU 上渲染（不是 llvmpipe 软件渲染）；`tests/test_gr00t_server.py`（服务端返回的动作与进程内直接调用逐位一致）；一次 10 秒的闭环运行 |

最后写出 `DEMO_HOME/demo.env`，里面是演示要读取的各个路径。

## 4. 运行演示

```bash
. ~/g1-demo/demo.env
bench/gr00t_sonic_demo.sh
```

每个引擎跑一次 40 秒（vla-hip；加了 `WITH_VLACPP=1` 时还有同一个服务端背后的 vla.cpp ROCm
版和 CPU 版），每次都在 GPU 空闲时开始：如果有其他进程占着 `/dev/kfd`，脚本会等待。之后为
每次运行渲染一段干净的视频，生成网页和 zip：

```
outputs/sonic_demo/runs-web-<日期>/   各次运行的日志和视频
outputs/sonic_demo/web-<日期>/        index.html、demo.mp4、compare_*.mp4
outputs/sonic_demo/web-<日期>.zip     拷贝到别处用的网页包
```

直接从磁盘打开 `index.html`。可以多运行几次脚本：网页会统计同一目录下所有 `runs-*/` 里
的摔倒和行走次数，而这些每次运行都会不同。只跑部分引擎：`ENGINES="vla-hip vla.cpp-rocm"`。
手动跑一次、换一个指令时间表：

```bash
$PY bench/gr00t_sonic_demo.py run --script "0:stand,3:kick,11:stand,15:dance" --log outputs/sonic_demo/my.npz
$PY bench/gr00t_sonic_demo.py render --clean outputs/sonic_demo/my.npz outputs/sonic_demo/my.mp4
$PY bench/gr00t_sonic_demo.py web outputs/sonic_demo/my.npz outputs/sonic_demo/my.mp4 outputs/sonic_demo/my-web
```

这个检查点认得 8 条指令：stand、squat、do a forward lunge、walk and turn around、kick、
dance、dance the macarena、jump on one leg。两个动作之间要插入 stand：训练数据的每个
episode 都从站立开始，在一个动作进行中切到另一个动作，可能让机器人摔倒。

## 常见问题

| 现象 | 原因与处理 |
|------|------------|
| `no gfx1151 GPU` | 不是 Strix Halo，或者 ROCm 没有识别到它：运行 `rocminfo` 查看 |
| `no access to /dev/kfd` | 把用户加入 `render` 和 `video` 组，然后重新登录 |
| `EGL renders on the CPU`（`llvmpipe`） | 缺 Mesa 的 EGL，或者当前用户无权访问 GPU 的渲染节点：安装 `libegl-mesa0`，检查 `ls -l /dev/dri` 和 `render` 组 |
| 下载中断 | 再运行一次脚本：下载工具会续传并校验字节；反复失败的文件会被删除 |
| `vla.cpp configure failed` | 查看 `DEMO_HOME/vlacpp-cpu.log`；脚本已经关掉了需要 protobuf 的部分（`VLA_SPM`、`VLA_BUILD_SERVER`）。配置这一步要从 GitHub 下载 llama.cpp |
| `warning: ... sha256 ..., not the recorded` | GGUF 是用与记录不同的转换脚本或 torch 版本生成的；冒烟检查仍会告诉你它能不能正常运行 |
| 演示一直在等待（`/dev/kfd held by ...`） | 有其他程序在用 GPU，计时会不准，所以脚本会等它结束 |
| 网页里的视频是黑的 | 浏览器没有 H.264 解码器（部分 Linux 版 Firefox 和 Chromium）：改用 Chrome 或 Edge |
| 通过 HTTP 访问时视频无法拖动 | 服务器不支持 Range 请求（例如 Python 的 `http.server`）：直接从磁盘打开，或者用 nginx、Apache |

## 实测环境

本页的从零验证于 2026-11-16 完成：在录制演示的同一台机器上（Ryzen AI Max+ 395，Ubuntu
24.04.4，ROCm 7.2.1），用全新克隆的仓库和空的 `DEMO_HOME`，下载速度约 10 MB/s。这台机器上
uv 的包缓存是现成的，所以换到一台新机器，`venv` 这一步还要加上下载各个 wheel 的时间（其中
torch 的 CPU 版最大）。

| 步骤 | 耗时 |
|------|-----:|
| `check`、`build` | 1.5 分钟 |
| `venv` | 1 分钟 |
| `download`：检查点 | 10 分钟 |
| `download`：数据集、解码器、G1 模型、tokenizer | 4 分钟 |
| `vlacpp`：克隆、配置（会拉取 llama.cpp） | 2 分钟 |
| `vlacpp`，`WITH_VLACPP=1`：CPU 版和 ROCm 版编译 | 1 分钟和 4 分钟 |
| `convert` | 不到 1 分钟；GGUF 的 sha256 与记录一致 |
| `smoke` | 1 分钟：GL 走 radeonsi，协议测试通过，10 秒闭环往返 p50 63.9 ms |
| `bench/gr00t_sonic_demo.sh`，三个引擎 | 4 分钟：往返 p50 63.7 / 177.8 / 541.6 ms，GPU 占用 32.5 / 86.0 / 0.0%，封装功率 49.2 / 80.9 / 63.4 W |

验证过程中发现、现在脚本已经处理好的问题：vla.cpp 的配置需要 protobuf，除非关掉
`VLA_SPM` 和 `VLA_BUILD_SERVER`（脚本已关掉，与录制演示时所用的 vla.cpp 构建一致）；
管道末尾的 `grep -q` 在 `pipefail` 下会让机器检查误判失败。
