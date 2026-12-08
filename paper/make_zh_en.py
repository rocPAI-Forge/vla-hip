#!/usr/bin/env python3
"""Build the nested ZH/EN review draft from main.tex (review aid, not for arXiv).

    python3 paper/make_zh_en.py      # writes paper/main_vla-hip-paper_zh_en.tex

The English text is main.tex verbatim; Chinese blocks are inserted after the
lines below, so the line numbers refer to main.tex as of the Andy Luo author change.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent

PREAMBLE = r"""% Nested ZH/EN review draft of main.tex (review aid, not the arXiv submission).
\documentclass[11pt]{article}
\usepackage[margin=0.9in]{geometry}
\usepackage{fontspec}
\usepackage{microtype}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{multirow}
\usepackage{amsmath}
\usepackage{xcolor}
\usepackage{placeins}
\usepackage[hidelinks]{hyperref}
\usepackage{caption}
\captionsetup{font=small}

\setmainfont{Liberation Serif}[
  BoldFont = Liberation Serif Bold,
  ItalicFont = Liberation Serif Italic,
  BoldItalicFont = Liberation Serif Bold Italic]
\newfontfamily\zhfont{Noto Serif CJK SC}[BoldFont = Noto Serif CJK SC Bold, Script=CJK]

\newcommand{\vh}{\textsc{vla-hip}}

\XeTeXlinebreaklocale "zh"
\XeTeXlinebreakskip = 0pt plus 1pt minus 0.1pt
\XeTeXlinebreakpenalty = 0

\newcommand{\zh}[1]{%
  \par\nopagebreak\vspace{0.35em}%
  \noindent{\color{black!22}\vrule width 2.2pt}\hspace{0.55em}%
  \begin{minipage}[t]{\dimexpr\linewidth-2.2pt-0.55em\relax}
    \zhfont\color{black!60}\small
    \setlength{\parindent}{2em}\hyphenpenalty=10000\tolerance=2000\emergencystretch=1.5em
    \ignorespaces #1\par
  \end{minipage}\par\vspace{0.6em}}
\newcommand{\zhtitle}[1]{%
  \par\nopagebreak\vspace{0.1em}%
  \noindent\hspace{\dimexpr 2.2pt+0.55em\relax}{\zhfont\color{black!52}\small #1}\par\vspace{0.3em}}
\newcommand{\zhcap}[1]{%
  \par\vspace{0.2em}{\centering\zhfont\color{black!60}\small #1\par}}

\title{\vh: Real-Time Vision-Language-Action Inference on an AMD APU\\
with HIP Kernels and Reference-Gated Numerics\\[0.6em]
{\zhfont\large \vh{}：用 HIP 内核与参考门禁数值在 AMD APU 上\\实现实时视觉—语言—动作推理}}
\author{Alex He\qquad Andy Luo\\\small Advanced Micro Devices, Inc. (AMD)\\\small \texttt{alehe@amd.com} (\href{https://github.com/alexhegit}{github.com/alexhegit})\quad\texttt{andy.luo@amd.com}}
\date{December 2026\quad/\quad{\zhfont 中英嵌套审阅稿}}

\begin{document}
\maketitle

\noindent{\zhfont\small\color{black!55}说明：英文与正稿 main.tex 逐字相同；其下带竖线的中文为对照译文，图表标题下为中文图注。表格内容保持英文。本文件仅供审阅，不是 arXiv 提交稿。}
"""

# Section / subsection headings: Chinese title inserted after the given line.
TITLES = {
    53: "引言", 111: "背景与相关工作", 153: "平台与负载", 202: "引擎设计",
    262: "正确性方法", 293: "评测", 426: "闭环",
    487: "系统案例：GR00T N1.7 + GEAR-SONIC", 640: "经验", 666: "局限",
    685: "可用性", 694: "致谢",
}

# Run-in \paragraph headings: the line is split after the heading.
PARA = {
    113: "VLA 策略及其动作生成器", 133: "推理运行时", 143: "性能刻画",
    236: "常驻", 241: "面向少行的 GEMM", 250: "注意力", 256: "图与精度",
    344: "与其他引擎对比", 350: "与同一 GPU 上的 PyTorch 对比", 362: "跨平台参考",
    379: "消融", 402: "能耗", 413: "时间花在哪里", 467: "与墙钟对比",
    495: "架构与部署", 564: "全栈负载下的延迟", 576: "稳定性与资源分区",
    589: "精度", 596: "自由全身运动", 621: "APU 的 CPU 一半",
}

# Figure/table captions: Chinese caption inserted after the \label line.
CAPS = {
    189: r"Radeon 8060S（gfx1151）在持续频率下测得的性能上限，来自 \texttt{bench/roofline/hw\_probe.hip}；在 2.9\,GHz 峰值频率下 WMMA 理论约 59\,TFLOP/s，与 AMD 标称的 60\,TFLOPS FP16 一致。",
    233: r"支持的模型。骨干从 DINOv3 + BERT（TurboVLA）到 Qwen3-VL-4B（Xiaomi-Robotics-0/1、LingBot-VLA-V2）不等。所有权重均为开源；GGUF 文件由 vrfai 发布，或用仓库中注明的转换器从上游权重转换而来。",
    333: r"单次调用延迟（ms）及 \vh{} BF16 的加速比。CPU 参考：除标注外为 vla.cpp 的 CPU 引擎（16 线程）；$^d$Embodied.cpp 的 CPU 引擎；$^e$该权重自带的 PyTorch 策略，CPU 上 f32；$^f$同上，bf16。同 GPU 上的 PyTorch（ROCm 7.2、PyTorch 2.14）：$^a$LeRobot 加 \texttt{torch.compile} max-autotune，本文实测；$^b$VLA-HWBench 在同一芯片上的最佳配置；$^c$Isaac-GR00T 的编译方案，动作块为 16 个动作，而 \vh{} 跑 40 个。世界—动作模型 LingBot-VA 在缓存满时每次预测 5.78\,s（INT8 为 5.34\,s），其 CPU 上的 PyTorch 参考为 41--45\,s。",
    341: r"单次调用延迟（对数坐标）。缺少的柱：该模型没有 vla.cpp ROCm 版本，或在这颗 GPU 上没有 PyTorch 测量。",
    376: r"消融阶梯：从引擎仍保留的参考路径（hipBLAS GEMM、FP32 注意力、eager 启动）开始，每根柱多打开一项优化，直到默认构建。三次运行的中位数。",
    399: r"由 APU 封装功耗计算的单次推理能耗（amdgpu PPT：CPU、GPU、NPU 和内存控制器；不含 DRAM 和系统其余部分），对数坐标。",
    455: r"LIBERO 成功率（\%），为所跑套件的平均值。CPU 引擎为 vla.cpp 的，Xiaomi-Robotics-0 和 X-VLA 为 Embodied.cpp 的；LingBot-VA 没有 C++ 引擎。分套件的数字见仓库 README。",
    482: r"一台 Ryzen AI Max+ 395 上的 LIBERO-10 第 3 个任务，第 10 秒。行：$\pi_{0.5}$、SmolVLA、GR00T N1.7；列：vla.cpp 的 CPU 引擎、\vh{} BF16、\vh{} INT8。每个面板显示该引擎的策略频率（Hz）以及 GPU 和 CPU 占用；机器人等待每一次推理，以 20\,Hz 执行动作。",
    527: r"一颗 APU 上的 GEAR-SONIC 部署。VLA 的运动 token 输入解码器，解码器输出的 29 个关节目标送往带 PD 驱动器的模拟 EtherCAT 总线，驱动 G1（上游栈通过 DDS 以 500\,Hz 下发）；虚线为反馈（渲染画面和状态回到 VLA，机器人状态回到解码器）。各阶段以各自的频率运行在各自的核上，共享 LPDDR5X。",
    536: r"一个 5\,Hz 策略周期（200\,ms）。彩色部分是总线和解码器满负载下观测到动作的 p50；黑色刻度是有测量时 30 分钟运行的 p99；剩余灰色为余量。",
    561: r"GEAR-SONIC 观测到动作延迟（ms），p50（p99）。PyTorch ROCm 为本芯片上的对照基线；除标注外，\vh{} 是在满负载（总线 + 解码器 + EGL 渲染）旁测得的。$^a$仅引擎（\texttt{vla\_hip\_predict}）；$^b$连续调用时的观测到动作。余量为 200\,ms 策略周期减去 p50。",
    618: r"骨盆放开后由 GEAR-SONIC 控制的 G1：同一个 40\,s 时间表，三个引擎接在同一个策略服务端后面（一次会话；插图是 VLA 的相机画面）。在这次会话中，CPU 引擎的 G1 在 25.0\,s 摔倒。视频见项目页。",
}

# Body paragraphs and list items: Chinese block inserted after the given line.
ZH = {
    50: r"视觉—语言—动作（VLA）策略部署在机器人旁的小型计算机上，推理延迟决定了控制频率。针对 NVIDIA GPU 和 CPU 已有优化的 VLA 推理，但在 AMD 硬件上只有通用的编译手段；近期一项在 AMD Ryzen AI Max+ 395 上的基准测试发现，那里没有面向 VLA 的融合内核或低比特路径。我们提出 \vh{}：一个单一的 HIP 推理引擎，在这颗芯片的 Radeon 8060S 核显（gfx1151）上运行 11 个开源策略：SmolVLA、$\pi_{0.5}$、GR00T N1.7、VLA-JEPA、TurboVLA、VLA-Adapter、Xiaomi-Robotics-0 和 -1、LingBot-VLA-V2、X-VLA，以及世界—动作模型 LingBot-VA。每个模型都相对独立的 CPU 参考做数值门禁（有 C++ 参考的模型，动作余弦 $\geq 0.9999$），每次发布都与上一版逐位比对，每个模型都在仿真闭环中运行，任务成功率与参考引擎相当。\vh{} 比 CPU 参考引擎快 7.9--22.7$\times$，比 vla.cpp 自己的 ROCm 后端快 2.4--8.1$\times$，比同一 GPU 上最佳的 PyTorch 配置快 1.7--3.7$\times$，单次推理能耗比 vla.cpp 的引擎低 3--13$\times$。在仿真 Unitree G1 上的 GEAR-SONIC 全身控制栈中，同一个 GR00T N1.7 权重的观测到动作延迟是本芯片上 PyTorch ROCm 路径的一半（5\,Hz 下约 65\,ms 对 123\,ms），并在 30 分钟内保持这一优势，同时把各自的 CPU 核留给 1\,kHz 总线和 50\,Hz 解码器。消融实验表明，收益来自针对 VLA 调用中少行矩阵设计的 GEMM 和注意力内核，而非启动开销：图捕获对延迟的影响至多 2\%。代码、门禁和全部测量脚本均已开源。",
    61: r"VLA 策略把相机图像、语言指令和机器人状态映射为一段未来动作（动作块）。当前多数策略结构相同：视觉—语言骨干网络把前缀编码一次，再由动作头生成动作块，通常要在几十个动作 token 上做若干步流匹配或扩散。在机器人上，一次调用的耗时决定了策略多久能重新规划一次；调用慢，就只能执行很长的开环动作块。",
    71: r"部分模型已有面向部署的运行时：TensorRT 和 FlashRT 面向 NVIDIA GPU；vla.cpp 和 Embodied.cpp 是基于 ggml 的可移植 C++ 运行时。在 AMD 的 Strix Halo APU 上情况不同：它在一个封装里集成 40 个 CU 的 RDNA~3.5 GPU 和 16 个 Zen~5 核，共享 LPDDR5X 内存。VLA-HWBench 在这颗芯片上测了 18 个 VLA，发现「那里只有编译」，优化反而把与 NVIDIA Jetson AGX Thor 的差距从 2.0--2.5$\times$ 拉大到 5.7--7.8$\times$，而且视觉阶段大多没有用上矩阵单元。",
    78: r"这颗芯片的意义不止于桌面。AMD 的 Ryzen AI 嵌入式 X100 系列把同样的 Zen~5 核、RDNA~3.5 GPU 和 NPU 集成在一颗 SoC 上，面向机器人等实体 AI 系统；AMD 用按 X199 频率和功耗限制配置的 Ryzen AI Max+ 395 来评估该系列的顶配 X199。因此，在这颗芯片上的结果直接对应这个机器人平台。",
    81: r"本报告介绍 \vh{}——直接用 HIP 为这颗 GPU（gfx1151）编写的推理引擎——以及它取得的结果。主要贡献如下：",
    89: r"\textbf{一个引擎，十一个模型。} 十个 VLA 策略共用一套 C API，涵盖：对骨干 KV 做联合注意力的流匹配动作专家（$\pi_{0.5}$、SmolVLA，以及带 32 专家 MoE 的 LingBot-VLA-V2）；对骨干各层做交叉注意力的 DiT（GR00T N1.7、VLA-JEPA、Xiaomi-Robotics-0/1、X-VLA）；单遍解码器（TurboVLA、VLA-Adapter）。另有一个世界—动作模型 LingBot-VA，在独立的图族上做视频扩散（\S\ref{sec:engine}）。",
    94: r"\textbf{面向机器人关键推理的参考门禁数值。} 每个模型都有相对独立参考的数值门禁；图执行与 eager 执行逐位一致；每次发布都与上一版在 228 路输出上逐位比对；噪声地板检验把引擎之间的差异与策略自身采样噪声的离散度相比较（\S\ref{sec:correctness}）。",
    98: r"\textbf{在同一颗 APU 上的测量。} 相对 CPU 引擎、vla.cpp 的 ROCm 后端以及同一 GPU 上开启 \texttt{torch.compile} 的 PyTorch 的延迟；各项优化的消融；单次推理能耗；屋顶线分析（\S\ref{sec:eval}）。",
    103: r"\textbf{闭环证据。} 八个 VLA 在 LIBERO 全部四个套件上、LingBot-VA 在 LIBERO-10 上的结果；Xiaomi-Robotics-1 的 RoboCasa；LingBot-VLA-V2 的 RoboTwin~2.0；以及按墙钟时间的 LIBERO 对比，更快的引擎更早到达目标（\S\ref{sec:closedloop}）。",
    108: r"\textbf{全身系统案例。} GR00T N1.7 驱动 NVIDIA 的 GEAR-SONIC 控制器控制仿真 Unitree G1，并与同一 APU 上的 PyTorch ROCm 路径对照：部署架构、总线和解码器满负载下的延迟、30 分钟稳定性、核分区，以及开环 token 精度（\S\ref{sec:sonic}）。",
    131: r"OpenVLA 一类模型逐 token 解码动作。$\pi_0$/$\pi_{0.5}$ 和 SmolVLA 等流匹配策略使用独立的动作专家，对骨干的键和值做注意力，在 50 个动作的动作块上迭代 10 步。GR00T N1 及其后续版本使用作用于动作 token 的 DiT，对骨干特征做交叉注意力；X-VLA 为每种机器人形态加入软提示；VLA-Adapter 通过桥接注意力头一遍预测出动作块。本文的引擎覆盖 SmolVLA、$\pi_{0.5}$、GR00T N1.7（GR00T N1 的后续）、VLA-JEPA、TurboVLA、VLA-Adapter、Xiaomi-Robotics-0 和 -1、LingBot-VLA-V2、X-VLA，以及世界—动作模型 LingBot-VA；其中几个基于 Qwen3-VL。无论动作头是哪种，一次调用的形状都相同：几百个 token 的前缀处理一次，再在 10--60 个 token 上运行一次或几次动作头。",
    141: r"TensorRT 和 FlashRT 借助融合内核、CUDA 图和 FP8/NVFP4 权重，在 Jetson AGX Thor 上把 $\pi_{0.5}$ 和 GR00T N1.7 做到几十毫秒；FlashRT 还有面向 CDNA 数据中心 GPU（MI300X、MI350X）的 ROCm 后端，但不支持 RDNA APU。vla.cpp 和 Embodied.cpp 是基于 ggml 的可移植 C++ 运行时，带 CPU 和 GPU 后端，其中 vla.cpp 支持 ROCm。LeRobot 用 PyTorch 运行多种策略，可选 \texttt{torch.compile}；Isaac-GR00T 是 GR00T N1.7 的参考代码。",
    150: r"VLA-HWBench 在 Jetson AGX Thor 和本文所用的 Ryzen AI Max+ PRO 395 上测量了 18 个开源 VLA，并把每次调用拆成七个阶段；Vishwanathan 等人指出动作生成是边缘架构上的瓶颈。VLA-HWBench 呼吁把内核融合和低比特权重推广到更多模型和平台，\vh{} 把这一方案落到 AMD APU 上，我们也把它在同一芯片上的 PyTorch 测量作为基线之一（\S\ref{sec:eval}）。",
    169: r"Ryzen AI Max+ 395 集成了 Radeon 8060S GPU（gfx1151，RDNA~3.5，40 个计算单元，wave32，WMMA 矩阵指令）、16 个 Zen~5 核、一个 \vh{} 不使用的 XDNA~2 NPU，以及由它们共享的 256-bit LPDDR5X-8000 内存系统。我们的测试机是 GMKtec NucBox EVO-X2，128\,GB 内存，其中 96\,GB 分配给 GPU。这颗芯片的可配置 TDP 为 45--120\,W；这台机器设在接近上限的位置，稠密 GEMM 运行时功耗升到约 117\,W，随后 GPU 频率从约 2.44\,GHz 降到 2.25\,GHz。本报告中的功耗数字均为 amdgpu 驱动报告的封装功耗（PPT：CPU、GPU、NPU 和内存控制器），不是插墙功耗。表~\ref{tab:ceilings} 列出了用仓库中的微基准测得的性能上限。有两点决定了引擎的设计：其一，BF16、FP16 和 INT8 的 WMMA 吞吐相同，约 48--50\,TFLOP/s（INT8 为 TOP/s），所以 INT8 节省的是字节而不是算力；其二，DRAM 带宽约 240\,GB/s，前面有一个约 1\,TB/s 的 32\,MB 末级缓存（MALL）。",
    199: r"在这类硬件上，一次 VLA 调用由行数很少的矩阵主导：前缀有几百行（视觉 patch 和提示词 token），动作头只有 10--60 行。一个有 $T$ 行、权重为 $K\times N$ 的 GEMM，在 $2KN$ 字节的权重上做 $2TKN$ 次运算，所以当 $T\leq 64$ 时它严重受访存限制（屋脊点约为每字节 200 次运算），耗时就是把权重读一遍的时间。厂商的 GEMM 库针对大 $T$ 调优；在小 $T$ 下，它们的分块会让 GPU 大部分闲置，或者重复读取权重。",
    207: r"\vh{} 用 C 和 HIP 编写，不依赖框架。模型从 GGUF 文件加载；\texttt{engine.c} 按架构分发到对应的模型文件，所有模型共用一套内核。表~\ref{tab:models} 列出了这些模型。",
    239: r"所有权重只上传一次，并打包成内核读取的布局。前缀每次调用运行一次，它的键和值留在 GPU 上供动作头使用；去噪步之间没有任何激活回传主机。",
    248: r"核心是一族按行数选择的 BF16 WMMA GEMM：$T\leq64$ 时用打包内核，把预先打包的权重流式读一遍，每个 wave 计算一条窄列带；65--256 行用中等尺寸内核，做 K 分块并轮换 K 的起点以分散 DRAM 页；视觉塔用宽分块内核；大前缀用带 LDS 双缓冲的分块内核。偏置、激活（GELU、GeGLU）、RoPE、残差加法和自适应归一化调制，按模型需要熔合进 epilogue。",
    254: r"短序列注意力使用 FP16 WMMA，softmax 用 FP32 累加：前缀用 flash 式内核；动作专家对缓存的前缀键值做联合注意力（$\pi_{0.5}$）；DiT 块对骨干各层做交叉注意力；在通过门禁的模型上（VLA-JEPA、Xiaomi-Robotics-1），ViT 注意力也用 FP16 WMMA。",
    259: r"在模型允许时，整次调用（包括去噪循环）被捕获进一个 HIP 图。默认精度为 BF16；可选的 W8A16 路径把动作头的 GEMM 权重存为 INT8，每个输出列一个缩放因子，激活保持 BF16。",
    264: r"动作是机器人的指令，所以每项改动都要先校验，再计时。",
    279: r"\textbf{数值门禁。} 每个模型有 8 组输入（SmolVLA 为 2 组），包括图像、提示词、状态和噪声，以及来自独立引擎的参考动作块：vla.cpp 的 CPU 引擎、Embodied.cpp 的 CPU 引擎（X-VLA 用 f32 权重），或该权重自带的 PyTorch 策略在 CPU 上的输出（表~\ref{tab:models}）。对 C++ 参考和 Xiaomi-Robotics-1 的 PyTorch 策略，标准是臂关节维度上动作余弦 $\geq0.9999$、$\max|\Delta|\leq3\cdot10^{-2}$，BF16 和 INT8 都要满足；X-VLA 更严格（BF16 为 0.99999 和 $10^{-2}$，INT8 为 0.99998 和 $2\cdot10^{-2}$）。夹爪维度在两种状态之间切换，按符号（$\pi_{0.5}$、GR00T N1.7）或相对 0.5 的一侧（VLA-JEPA）比较。LingBot-VLA-V2 在全部 14 个关节上与其 bf16 PyTorch 策略比较，标准为余弦 $\geq0.999$、$\max|\Delta|\leq0.3$（INT8 为 0.998 和 0.4），处于该策略自身 bf16 与 fp32 动作专家之间的差异范围内（余弦 0.994--0.999）。",
    281: r"\textbf{图执行等于 eager。} 在每组输入上，图回放与 eager 启动的输出逐位相同。",
    285: r"\textbf{逐位回归。} 声称不改变数值的改动，必须逐位复现上一构建的全部 228 路门禁输出（\texttt{tests/bitwise.sh}）；v0.4.0 逐位复现了上一版的全部 196 路输出，并新增 32 路。",
    289: r"\textbf{噪声地板。} 改变数值的改动，在闭环中录制的 LIBERO 请求上比较：它与参考引擎的距离，必须小于参考引擎自身两个噪声种子之间的距离。",
    300: r"所有测量都在同一台 Ryzen AI Max+ 395 上进行，ROCm 7.2.1。延迟来自 \texttt{bench/ab.sh}：每个用例在独立进程中运行三次，每次前让 GPU 空闲 15\,s，预热后回放 30 次图（$\pi_{0.5}$ 以 eager 方式启动，调用 50 次）；我们报告三次 p50 的中位数。\vh{} 的数字来自 v0.4.0 构建的一次测量会话。",
    348: r"表~\ref{tab:latency} 和图~\ref{fig:latency} 把 \vh{} 与三类基线比较。相对 CPU 参考引擎快 7.9--22.7$\times$；相对用 ggml 的 HIP 内核运行同一批 GGUF 文件的 vla.cpp ROCm 后端快 2.4--8.1$\times$。",
    360: r"为确认 VLA-HWBench 的 PyTorch 数字适用于这台机器，我们在本机复现了它的 SmolVLA 配置（LeRobot 0.6.1、PyTorch 2.14.1+rocm7.2、\texttt{HuggingFaceVLA/smolvla\_libero}）：\texttt{torch.compile} max-autotune 为 78.2\,ms，VLA-HWBench 为 77.7\,ms；reduce-overhead 为 117.4\,ms 对 109\,ms；eager 为 179.3\,ms 对 140\,ms。我们用来比较的编译后数字相差在 1\% 以内。\vh{} 比编译后的 PyTorch 快：SmolVLA 1.7$\times$，VLA-Adapter 和 X-VLA 1.8$\times$，$\pi_{0.5}$ 3.4$\times$，GR00T N1.7 3.7$\times$。PyTorch 调用被编译覆盖得越少，收益越大：Isaac-GR00T 只编译动作头，LeRobot 会填充 $\pi_{0.5}$ 的提示词。",
    368: r"作为参考，VLA-HWBench 报告在 Jetson AGX Thor 上：FlashRT 运行 10 个动作的 $\pi_{0.5}$ 为 72.8\,ms（FP16）和 44.4\,ms（NVFP4），运行 16 个动作的 GR00T N1.7 为 80.7\,ms（FP16）和 45.6\,ms（NVFP4）。\vh{} 在这颗 APU 上运行 10 个动作的 $\pi_{0.5}$ 为 124.2\,ms（INT8 为 111.5\,ms），运行 40 个动作的 GR00T N1.7 为 69.3\,ms（INT8 为 53.8\,ms）；两者的提示词长度和动作块大小不同，所以这只是参考，不是同条件对比。",
    391: r"图~\ref{fig:ablation} 利用引擎为校验而保留的参考路径，逐项打开各项优化。SmolVLA：把 hipBLAS 换成打包的 WMMA GEMM，调用从 372\,ms 降到 246\,ms；融合的 FP16 注意力降到 47.7\,ms；HIP 图降到 47.0\,ms；INT8 专家权重降到 44.7\,ms，合计 8.3$\times$。$\pi_{0.5}$：GEMM 带来 4.65$\times$（916 降到 197\,ms），注意力 1.51$\times$，INT8 1.11$\times$，合计 7.8$\times$。GR00T N1.7：图捕获几乎没有影响（69.8 到 69.5\,ms），INT8 DiT 权重节省 22\%（54.1\,ms）。VLA-JEPA：图捕获使延迟变化 2\%，FP16 ViT 注意力节省 4\%。图捕获是 PyTorch 中 \texttt{torch.compile} 的主要收益（它把 $\pi_{0.5}$ 的内核启动从约 13{,}000 次降到 15 次），在这里作用很小，因为引擎发出的是少量的大内核，时间花在内核本身。",
    411: r"在引擎连续运行时每 100\,ms 采样一次 APU 封装功耗：无论哪个引擎，平均都在 85--93\,W，只有稠密前缀阶段接近 120\,W 的上限，所以单次推理能耗随延迟变化（图~\ref{fig:energy}）：SmolVLA 在 \vh{} 上为 4.3\,J，在 vla.cpp 的 CPU 引擎上为 39.5\,J，在其 ROCm 后端上为 32.7\,J；$\pi_{0.5}$ 为 11.5\,J，对 148.3\,J 和 34.2\,J；GR00T N1.7 为 6.2\,J（INT8 为 5.0\,J），对 52.0\,J 和 18.6\,J。空闲功耗约 9\,W。\vh{} 还几乎不占用 CPU：默认情况下预测时占两个核，开启阻塞同步时占一个核，而 vla.cpp 的 CPU 引擎会占满全部 16 个核。",
    423: r"根据每个模型的 GEMM 和注意力形状建立的逐算子屋顶线（\texttt{bench/roofline/roofline.py}），对详细分析过的模型给出的理论下界是实测端到端时间的 61--72\%（例如 $\pi_{0.5}$ 实测 130.0\,ms、下界 87\,ms；SmolVLA 46.8 对 32；GR00T N1.7 69.0 对 50；LingBot-VLA-V2 356.6 对 217.7）。去噪步骤受访存限制，所以 INT8 权重能加速动作头；$\pi_{0.5}$ 的稠密前缀受算力限制，并运行在封装功耗上限。INT8 并不总是有益：X-VLA 的 DiT 有 262 行，这时 GEMM 已不再受访存限制，字节到 BF16 的转换开销超过了权重字节减半带来的节省（122.7 对 115.7\,ms）。",
    432: r"速度只有在策略仍然成功时才有意义。表~\ref{tab:libero} 汇总了 LIBERO 的结果：使用 vla.cpp 的客户端和设置，每个套件 200 个回合；对使用噪声的模型，\vh{} 取两个噪声种子的平均；并与经同一客户端和服务端运行的 vla.cpp（或 Embodied.cpp）CPU 引擎并列。",
    465: r"在八个 VLA 模型上，\vh{} BF16 的平均成功率与同一测试框架下 CPU 引擎的差距在 1.1 个百分点以内，INT8 与 BF16 的差距在 1.0 个百分点以内，都处于 200 回合套件的运行间波动范围内。LIBERO 之外，Xiaomi-Robotics-1 通过小米自己的评测客户端运行 RoboCasa；LingBot-VLA-V2 的 RoboTwin~2.0 权重在 \texttt{beat\_block\_hammer} 的 10 个种子上全部成功，无论用原始渲染还是用 GPU 上 OIDN 降噪后的渲染。GEAR-SONIC 全身控制栈作为一个系统在 \S\ref{sec:sonic} 中测量。",
    473: r"当仿真机器人等待每一次推理、以 20\,Hz 执行动作时，策略频率就是延迟的倒数：$\pi_{0.5}$ 在 vla.cpp 的 CPU 引擎上为 0.6\,Hz，在 \vh{} 上为 7.5\,Hz（在 v0.3.1 引擎上录制）；SmolVLA 为 1.9 对 20\,Hz；GR00T N1.7 为 1.8 对 14\,Hz。在 LIBERO-10 场景中，\vh{} 到达 LIBERO 成功判定的墙钟时间早 1.5--3.2$\times$（$\pi_{0.5}$：14--26\,s 对 46--69\,s）。图~\ref{fig:libero_grid} 是这组对比中的一帧，视频见项目页。",
    493: r"前面的表测量的是单次策略调用。人形机器人的全身控制栈还要问：在同一封装上与高频控制器并存时，这次调用是否仍然装得下。本节就是这样一个系统案例：GR00T N1.7 作为 VLA，NVIDIA 的 GEAR-SONIC 作为全身控制器，仿真 Unitree G1 作为被控对象，全部运行在一颗 Ryzen AI Max+ 395 上。",
    516: r"图~\ref{fig:sonic_stack} 是数据通路。一路 640$\times$480 的第一视角画面、一条语言指令和 46 维本体状态输入为 G1 微调的 GR00T N1.7 权重（\texttt{wsagi/GR00T-N1.7-G1-SONIC-BonesSeed-V2}）。与 NVIDIA 的 GR00T-WholeBodyControl 栈一样，VLA 取代了 SONIC 的规划器和编码器：它输出的 40 步动作块中每一步有 78 维，其中 64 维运动 token 填入解码器的 \texttt{token\_state} 输入，另有 14 个手部关节。解码器把 token 与十帧本体感知（基座角速度、关节位置和速度、上一步动作、重力方向）一起作为输入，输出 29 个关节目标，再由总线和 PD 回路作用到 G1 上。上游栈以 2.5\,Hz 运行 VLA，并通过 DDS 以 500\,Hz 向机器人驱动器下发电机指令；这里 VLA 以 5\,Hz（200\,ms 周期）运行在核~0--7，解码器以 50\,Hz 运行在核~14，核~15 模拟一个 1\,kHz 的 EtherCAT 主站和位置模式驱动器，以 2\,kHz 步进 MuJoCo。我们把权重转换为 GGUF，相对 vla.cpp 的 CPU 引擎做门禁，并用上游的解码器、MJCF 和增益搭建这个栈（\texttt{bench/gr00t\_sonic\_loop.py}），没有使用实时内核。Isaac-GR00T 的策略服务端客户端可以通过 \texttt{python/vla\_hip\_gr00t\_server.py} 驱动同一个 GGUF。本节的 PyTorch ROCm 数字是同一芯片、同一权重、同样频率和核分配下的对照基线；脚本和日志见 \texttt{docs/gr00t-sonic.md}。",
    574: r"图~\ref{fig:sonic_headroom} 和表~\ref{tab:sonic} 把 VLA 放在 5\,Hz 的总线和解码器旁。\vh{} BF16 四个流步的观测到动作为 64.6\,ms p50（p99 65.6\,ms），PyTorch ROCm 为 123\,ms（124\,ms）：调用时间约为一半，在 200\,ms 周期中余出 135\,ms，而 PyTorch 只剩约 77\,ms。可选配置（DiT FFN 权重 INT8、两个流步）为 40.9\,ms 对 81\,ms。在每次调用前用 GPU 渲染第一视角画面会唤醒 GPU，相比按节拍调用的空闲状态反而\emph{减少}约 2\,ms 引擎时间；总线和解码器再只增加 0.5--0.8\,ms，因此共享的 LPDDR5X 和封装功耗预算可以容纳控制栈而不抹掉收益。",
    587: r"在 5\,Hz 的 30 分钟验收运行中（满负载下 9{,}000 次调用），\vh{} 的 p50 保持在 64.7\,ms，p99 为 66.0\,ms，只比 p50 高 1.3\,ms，而 PyTorch ROCm 的 p99 升到 177\,ms。解码器没有错过任何一个 20\,ms 节拍（p99.9 $\leq$1.93\,ms）；总线每周期的工作在 p99.9 时低于 260\,\textmu{}s。把 VLA 绑定到核~0--7 不改变其延迟，引擎本身预测时只占一两个核（\S\ref{sec:eval}）：封装的其余部分留给 1\,kHz 总线和解码器。这就是能耗结果在系统层面的含义：在一颗 CPU 和 GPU 共享同一功耗预算和同一内存系统的 APU 上，更快的 VLA 同时也是给真正驱动机器人的控制器留出带宽和核的配置。",
    594: r"在 270 个留出帧上，开环运动 token 的 MSE 在两个噪声种子下为 0.00242 / 0.00269（71.4\% / 70.9\% 的 token 落在录制的 1/16 FSQ 网格点上），与同一权重在 PyTorch 下报告的约 0.0022--0.0027 / 约 71\% 的范围一致；INT8 DiT 权重不改变这些数字。上述计时运行用弹性带固定骨盆，使每种配置承受相同的负载。",
    609: r"另一组演示放开了机器人。VLA 进程变成 Isaac-GR00T 的策略客户端，每 0.2\,s 向 \vh{} 的策略服务端发送 \texttt{get\_action}；固定 2\,s 后，G1 仅依靠 GEAR-SONIC 解码器执行 40\,s 的指令时间表（站立、下蹲、前弓步、行走并转身）。同一个闭环也接入 vla.cpp 的 ROCm 后端和 CPU 引擎（在 VLA 的核上用 8 线程），走同一个服务端（图~\ref{fig:g1_engines}）。三次会话中，\vh{} 的往返为 63.6\,ms p50，GPU 忙碌 32.5\%，封装功耗 49\,W；vla.cpp ROCm 为 177\,ms、85\%、80\,W；CPU 引擎为 379--527\,ms，慢到解码器在 33--66\% 的节拍上已经用完 40 步计划。在该时间表的全部记录运行中，G1 在 \vh{} 上 8 次摔倒 0 次，在 vla.cpp ROCm 上 4 次摔倒 1 次，在 CPU 引擎上 4 次摔倒 2 次。更快的引擎因此能保持计划新鲜，而且只用 vla.cpp ROCm 后端三分之一的 GPU 时间，功耗低 31\,W。",
    638: r"全身控制器完全不使用 GPU。GEAR-SONIC 的解码器（release 版，约 1000 万参数）用 ONNX Runtime 的 CPU 后端单线程运行在一个 Zen~5 核上。在 \vh{} 的一次自由运动会话中，它每个 20\,ms 节拍耗时 0.89\,ms p50、1.86\,ms p99.9（2{,}001 个节拍无一超时），控制器进程（含构造观测）让核~14 忙碌 5.7\%（中位数；p95 为 8.1\%）；在 30 分钟运行中，p99.9 为 1.93\,ms，90{,}005 个节拍无一超时。作为量级参考，SONIC 作者报告在 Jetson Orin GPU 上用 TensorRT 和 CUDA 图运行其最大的 4200 万参数模型，每次策略前向 1--2\,ms；模型、硬件和计时口径都不同，因此只是参考，不是同条件对比。在 APU 上放在 CPU 的好处是隔离：GPU 留给 VLA，控制器的时序只通过共享内存带宽受 VLA 影响。这种影响可以测到：旁边换成让 GPU 85\% 时间忙碌的 vla.cpp ROCm 后端时，同一核上的同一解码器耗时 1.44\,ms p50（p99.9 2.17\,ms），进程占核 7.7\%，而在 \vh{} 旁为 0.89\,ms 和 5.7\%。所以更快的 VLA 也给控制器留出了更多内存带宽。",
    645: r"\textbf{按行数塑造 GEMM。} 消融中最大的单项收益来自在 10--300 行上只把权重读一遍的 GEMM，而不是图捕获或逐元素操作的熔合。",
    648: r"\textbf{INT8 在受访存限制处才划算。} BF16 与 INT8 的 WMMA 吞吐相同，INT8 权重能加速动作头（GR00T N1.7 最多 22\%），但在有几百行的 GEMM 上反而变慢（X-VLA）。",
    652: r"\textbf{让门禁决定默认值。} 改变数值的更快变体保持为可选，直到通过门禁和噪声地板检验：FP16 ViT 注意力经过检验后成为 VLA-JEPA 的默认，而在 GR00T N1.7 上仍为可选。",
    655: r"\textbf{功耗跟着时间走。} 每个引擎平均消耗相近的 85--93\,W 封装功耗，所以在这颗芯片上更快也意味着更省能；只有稠密前缀会触及功耗上限。",
    659: r"\textbf{系统余量与微基准同样重要。} 在 GEAR-SONIC 栈上，把调用时间砍半的同一套内核，也让 p99 在 30 分钟内保持平稳，并把核留给 1\,kHz / 50\,Hz 控制通路；在 200\,ms 周期里跑 123\,ms 的 PyTorch 调用做不到这一点。",
    663: r"\textbf{用好 APU 的两半。} GPU 运行 VLA，一个 CPU 核运行 50\,Hz 全身控制器且 p99.9 低于 2\,ms，另一个核运行 1\,kHz 总线；控制器不需要 GPU 时间，它与 VLA 之间只通过共享内存系统相互影响。",
    683: r"\vh{} 只在一种 ISA（gfx1151）上构建和测试过；CDNA 移植已在计划中但尚未完成。所有测量使用的系统配置在这颗芯片 45--120\,W cTDP 区间的上端，推理时封装功耗平均 85--93\,W；Ryzen AI 嵌入式 X199 以 45--55\,W 运行同一颗芯片，在那里稠密前缀和视觉塔等受算力限制的阶段会比受访存限制的去噪步骤慢得更多。X199 实机上的测量留待本报告的后续版本。所有闭环都在仿真中进行。这颗 GPU 上的 PyTorch 基线除我们复测的 SmolVLA 外都来自 VLA-HWBench，且部分工作负载与 \vh{} 不同（GR00T N1.7 的动作块、$\pi_{0.5}$ 的提示词）。RoboTwin 评测只覆盖一个任务，其降噪渲染只用了彩色图像。LingBot-VA 和 LingBot-VLA-V2 的参考是 CPU 上的 PyTorch 策略，没有第二个 C++ 实现。GEAR-SONIC 的对比使用本芯片上的对照 PyTorch ROCm 基线和用公开部件重建的闭环，没有实时内核。其计时运行固定了骨盆；自由运动演示只统计了每个引擎少数几次运行中的摔倒次数，说明的是趋势，不是成功率。",
    692: r"代码、门禁、输入集、测量脚本以及本报告每个数字背后的日志：\url{https://github.com/rocPAI-Forge/vla-hip}（Apache License 2.0），版本 v0.4.1，其引擎和输出与 v0.4.0 相同。GGUF 文件来自 vrfai，或用仓库中的转换器从上游权重转换而来。LIBERO 对比、G1 演示和 RoboTwin 的视频见项目页 \url{https://rocpai-forge.github.io/vla-hip/}。",
    699: r"本工作建立在 vla.cpp 和 Embodied.cpp 之上，它们的 CPU 引擎用作参考，也建立在各模型作者开源的权重之上。代码的开发和本报告的起草使用了 AI 编程助手；作者们核查了全部代码、数据和文字。",
}


def main():
    lines = (HERE / "main.tex").read_text().split("\n")
    start = lines.index(r"\begin{abstract}")
    out = [PREAMBLE]
    for no, line in enumerate(lines, 1):
        if no - 1 < start:
            continue
        if no in PARA:
            assert line.startswith(r"\paragraph{"), (no, line)
            head_end = line.index("}") + 1
            out.append(line[:head_end])
            out.append(rf"\zhtitle{{{PARA[no]}}}")
            out.append(line[head_end:].lstrip())
        else:
            out.append(line)
        if no in TITLES:
            out.append(rf"\zhtitle{{{TITLES[no]}}}")
        if no in CAPS:
            assert r"\label{" in line, (no, line)
            out.append(rf"\zhcap{{{CAPS[no]}}}")
        if no in ZH:
            out.append(rf"\zh{{{ZH[no]}}}")
    (HERE / "main_vla-hip-paper_zh_en.tex").write_text("\n".join(out))
    print("wrote main_vla-hip-paper_zh_en.tex:", len(ZH), "paragraphs,", len(CAPS), "captions,",
          len(TITLES) + len(PARA), "headings")


if __name__ == "__main__":
    main()
