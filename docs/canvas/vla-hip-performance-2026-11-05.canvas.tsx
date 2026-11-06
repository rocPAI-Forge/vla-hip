import {
  BarChart,
  Callout,
  Divider,
  Grid,
  H1,
  H2,
  H3,
  Row,
  Stack,
  Stat,
  Table,
  Text,
} from "cursor/canvas";

const cpuRows = [
  ["SmolVLA", "1", "10 步 × 50 动作，前缀 113 token", "267.7", "35.1", "32.8", "7.6× / 8.2×"],
  ["SmolVLA", "2", "10 步 × 50 动作，前缀 177 token", "548.4", "47.3", "44.5", "11.6× / 12.3×"],
  ["π0.5", "2", "10 步 × 50 动作，提示词 50 token", "1783", "133.7", "121.4", "13.3× / 14.7×"],
  ["GR00T N1.7", "2", "4 步 × 40 动作，148 token", "537.5", "71.3", "60.1", "7.5× / 8.9×"],
  ["GR00T N1.7", "1", "4 步 × 40 动作，82 token", "284.2", "61.8", "50.2", "4.6× / 5.7×"],
  ["VLA-JEPA", "2", "4 步 × 7 动作，226 token", "542.8", "52.9", "51.7", "10.3× / 10.5×"],
  ["VLA-JEPA", "1", "4 步 × 7 动作，160 token", "343.6", "37.3", "36.2", "9.2× / 9.5×"],
];

const pi05Rows = [
  [
    "13 token，525 行，10 动作",
    "124.0 / 112.3",
    "FlashRT 本机实测（同一颗 gfx1151，BF16）",
    "218.8",
    "vla-hip 快 1.76×",
    "checkpoint 不同；对方计时含前后处理",
  ],
  [
    "13 token，525 行，10 动作",
    "124.0 / 112.3",
    "FlashRT 公布 · Jetson AGX Thor · FP8 / NVFP4",
    "40.7 / 20.3",
    "对方快 3.0× / 6.1×",
    "硬件、精度、CUDA Graph；OpenPI checkpoint 的提示词不含状态",
  ],
  [
    "任务文本，10 动作",
    "124.0 / 112.3",
    "FlashRT 公布 · RTX 5090 · FP8 / NVFP4",
    "13.1 / 8.75",
    "对方快 9.5× / 14×",
    "同上",
  ],
  [
    "62 token，574 行，10 动作",
    "127.1 / 113.8",
    "FlashRT on Thor（VLA-HWBench 测）· FP16 / FP8 / NVFP4",
    "72.8 / 47.9 / 44.4",
    "对方快 1.7× / 2.7× / 2.9×",
    "硬件、精度",
  ],
  [
    "144 token，656 行，10 动作",
    "143.1 / 130.5",
    "FlashRT 本机实测 · BF16",
    "264.9",
    "vla-hip 快 1.85×",
    "checkpoint（同一架构）；对方计时含前后处理",
  ],
  [
    "144 token，656 行，50 动作",
    "149.5 / —",
    "FlashRT 本机实测 · BF16",
    "317.6",
    "vla-hip 快 2.1×",
    "同上",
  ],
  [
    "200 token，712 行，10 动作",
    "152.6 / 140.8",
    "VLA-HWBench · LeRobot PyTorch · Halo · eager / torch.compile",
    "631 / 347",
    "vla-hip 快 4.1× / 2.3×（INT8 2.5×）",
    "LeRobot 补齐加掩码，vla-hip 用 200 个真实 token（计算量相同）；对方计时多 0.8 ms 主机前后处理",
  ],
  [
    "200 token，712 行，10 动作",
    "152.6 / 140.8",
    "VLA-HWBench · LeRobot PyTorch · Thor · eager / torch.compile",
    "318 / 128",
    "vla-hip 快 2.1× / 对方快 1.2×",
    "跨平台：硬件不同",
  ],
  [
    "3 个图像槽，200 token，968 行，50 动作",
    "215.8 / 203.1",
    "VLA-HWBench · LeRobot PyTorch · Halo · eager / torch.compile",
    "781 / 442",
    "vla-hip 快 3.6× / 2.0×（INT8 2.2×）",
    "第三个图像槽复制第一路图像；其余同上",
  ],
  [
    "3 个图像槽，200 token，968 行，50 动作",
    "215.8 / 203.1",
    "VLA-HWBench · LeRobot PyTorch · Thor · eager / torch.compile",
    "405 / 159",
    "vla-hip 快 1.9× / 对方快 1.4×",
    "跨平台：硬件不同",
  ],
];

const pi05Tones: Array<"success" | undefined> = [
  "success",
  undefined,
  undefined,
  undefined,
  "success",
  "success",
  "success",
  undefined,
  "success",
  undefined,
];

const sameShapeCategories = [
  "vla-hip BF16 · gfx1151",
  "vla-hip INT8 动作专家 · gfx1151",
  "FlashRT BF16 · gfx1151",
  "FlashRT FP8 · Thor",
  "FlashRT NVFP4 · Thor",
  "FlashRT FP8 · RTX 5090",
  "FlashRT NVFP4 · RTX 5090",
];

const sameShapeSeries = [
  { name: "p50 延迟（ms）", data: [124.0, 112.3, 218.8, 40.7, 20.3, 13.1, 8.75] },
];

const smolRows = [
  ["eager（参考）", "140", "vla-hip 快 2.39×", "191", "vla-hip 快 3.27×"],
  ["torch.compile reduce-overhead", "109", "vla-hip 快 1.86×", "66.4", "vla-hip 快 1.14×（INT8 1.18×）"],
  ["torch.compile max-autotune", "77.7", "vla-hip 快 1.33×（INT8 1.38×）", "71.9", "vla-hip 快 1.23×"],
];

const grootRows = [
  ["VLA-HWBench · Halo · 作者 PyTorch eager", "297", "vla-hip 快 4.2×"],
  ["VLA-HWBench · Halo · torch.compile", "258", "vla-hip 快 3.6×（INT8 DiT 4.3×）"],
  ["VLA-HWBench · Thor · FlashRT FP16", "80.7", "vla-hip BF16 快 1.13×"],
  ["VLA-HWBench · Thor · FlashRT FP8", "60.9", "vla-hip INT8 DiT 基本持平（快 1.01×）"],
  ["VLA-HWBench · Thor · FlashRT NVFP4", "45.6", "对方快 1.3×（对 INT8 DiT）"],
];

const sonicRows = [
  ["BF16，4 步，GPU 空闲，p50", "123（优化前 287）", "61.4（引擎）；62.4（观测到动作）", "vla-hip 快 2.0×"],
  ["BF16，4 步，5 Hz 闭环，p50（p99）", "123（124）", "64.6（65.6）", "vla-hip 快 1.9×"],
  ["BF16，4 步，5 Hz 闭环 30 分钟，p50（p99）", "123（177）", "64.7（66.0），9,000 次调用", "vla-hip 快 1.9×（p99 快 2.7×）"],
  ["INT8 DiT FFN，2 步，GPU 空闲，p50", "81", "38.0（引擎；全部 DiT 量化为 36.0）", "vla-hip 快 2.1×"],
  ["INT8 DiT FFN，2 步，5 Hz 闭环，p50（p99）", "81（118）", "40.9（41.6）", "vla-hip 快 2.0×"],
  ["开环 motion token MSE / 落在录制网格点的比例", "0.0022–0.0027 / 约 71%", "0.00242 / 0.00269，71.4% / 70.9%", "一致"],
];

const sonicTones: Array<"success" | undefined> = ["success", "success", "success", "success", "success", undefined];

export default function VlaHipPerformance20261105() {
  return (
    <Stack gap={20}>
      <Stack gap={6}>
        <H1>vla-hip 当前性能与对标平台（2026-11-05）</H1>
        <Text tone="secondary" size="small">
          本机：Strix Halo（Ryzen AI Max+ 395，Radeon 8060S，gfx1151），ROCm 7.2.1。vla-hip 在 5862f02 上用 bench/ab.sh 测量：每轮前 GPU 空闲 15 秒，期间没有其他进程打开 /dev/kfd，取 3 轮中位数。SmolVLA、GR00T N1.7、VLA-JEPA 取 HIP graph 30 次重放的 p50；π0.5 还没有 graph 路径，取逐个下发 50 次调用的 p50。vla.cpp CPU 列沿用之前测得的数据（vla-oracle --bench 5，16 线程）。外部平台的数字摘自公开结果或 FlashRT 项目在本机的实测，本机没有复测。2026-11-06 修订：加入 GR00T N1.7 GEAR-SONIC 检查点对 PyTorch ROCm 基线一节；v0.2.0 发布附件是修订前的版本。
        </Text>
      </Stack>

      <Row gap={32} wrap>
        <Stat value="47.3 ms" label="SmolVLA，2 路相机；vla.cpp CPU 548 ms，快 11.6×" />
        <Stat value="133.7 ms" label="π0.5，10 步 × 50 动作；CPU 1783 ms，快 13.3×" />
        <Stat value="71.3 ms" label="GR00T N1.7，2 路相机；CPU 537 ms，快 7.5×" />
        <Stat value="52.9 ms" label="VLA-JEPA，2 路相机；CPU 543 ms，快 10.3×" />
      </Row>

      <Callout tone="info" title="怎么读这些对比">
        每个对比都按对方的工作量重跑：图像槽位数、提示词 token 数（补齐的也算）、去噪步数、动作块长度都一致。剩下的差别（硬件、精度、checkpoint、计时边界、统计口径）写在每行最后。同一颗 gfx1151 上的对比（FlashRT 本机实测、VLA-HWBench 的 Halo 数据、PyTorch ROCm 基线）比的是实现；Thor、RTX 5090 比的是平台，硬件和精度的差异都算在里面。完整口径见 vla-hip.c 的 docs/pi05-comparison.md，“Matching the work” 一节。
      </Callout>

      <H2>四个模型：vla-hip 对 vla.cpp CPU（同一台机器、同一组输入）</H2>
      <Table
        headers={["模型", "相机", "工作量", "vla.cpp CPU（ms）", "vla-hip BF16（ms）", "vla-hip INT8（ms）", "加速比 BF16 / INT8"]}
        rows={cpuRows}
        columnAlign={["left", "right", "left", "right", "right", "right", "right"]}
      />
      <Text tone="tertiary" size="small">
        INT8 是可选的 W8A16（VLA_HIP_EXPERT_I8=1）：SmolVLA 和 π0.5 量化动作专家权重，GR00T N1.7 和 VLA-JEPA 量化 DiT 权重，激活仍为 BF16。vla.cpp CPU 的时间在不同时段之间最多相差约 15%；GR00T N1.7 和 VLA-JEPA 的 CPU 数字为 2026-11-05 测得。VLA-JEPA 没有外部 GPU 数据，只和 vla.cpp CPU 比。
      </Text>

      <Divider />

      <H2>π0.5：同工作量下的外部平台（10 步去噪）</H2>
      <Grid columns="2fr 3fr" gap={24} align="start">
        <Stack gap={8}>
          <H3>同一形状的 p50 延迟（13 token，10 步 × 10 动作，ms）</H3>
          <BarChart
            categories={sameShapeCategories}
            series={sameShapeSeries}
            horizontal
            valueSuffix=" ms"
            height={260}
          />
          <Text tone="tertiary" size="small">
            来源：vla-hip 为 2026-11-05 本机测量；FlashRT gfx1151 为 FlashRT 项目 2026-10-22 在本机的实测（baaf5398）；Thor、RTX 5090 为 FlashRT 官方公布的数字（RTX 5090 用固定的任务文本做提示词）。
          </Text>
        </Stack>
        <Stack gap={8}>
          <H3>对标表（vla-hip 列为 BF16 / INT8 动作专家，ms）</H3>
          <Table
            headers={["工作量（提示词 / 前缀行 / 动作）", "vla-hip", "对方", "对方（ms）", "对比", "还有哪些差别"]}
            rows={pi05Rows}
            columnAlign={["left", "right", "left", "right", "left", "left"]}
            rowTone={pi05Tones}
          />
          <Text tone="tertiary" size="small">
            前缀行数 = 256 × 图像槽数 + 提示词 token 数。前缀 GEMM 按 64 或 96 行一块计算，13 到 62 token（525–574 行）补齐后都是 576 行，耗时基本相同；144 token 起多算 1–2 块。绿色行表示 vla-hip 更快。
          </Text>
        </Stack>
      </Grid>

      <Divider />

      <Grid columns="1fr 1fr" gap={24} align="start">
        <Stack gap={8}>
          <H2>SmolVLA 对 VLA-HWBench（LeRobot PyTorch）</H2>
          <Text tone="secondary" size="small">
            同一工作量：3 路相机、LeRobot 补齐的 48 token 提示词、50 动作、10 步去噪。vla-hip 为 58.5 ms（BF16）和 56.1 ms（INT8 动作专家）。
          </Text>
          <Table
            headers={["VLA-HWBench 配置", "Halo（ms）", "vla-hip 相对 Halo", "Thor（ms）", "vla-hip 相对 Thor"]}
            rows={smolRows}
            columnAlign={["left", "right", "left", "right", "left"]}
          />
          <Text tone="tertiary" size="small">
            第三路相机复制第一路图像。VLA-HWBench 的计时从主机拿到观测到拿回动作，多含约 0.7 ms CPU 预处理；vla-hip 的计时围绕 vla_hip_predict，不含这部分。
          </Text>
        </Stack>
        <Stack gap={8}>
          <H2>GR00T N1.7 对 VLA-HWBench</H2>
          <Text tone="secondary" size="small">
            vla-hip 为 71.3 ms（BF16）和 60.1 ms（INT8 DiT），2 路相机、148 token、4 步去噪、40 个动作。
          </Text>
          <Table
            headers={["对方", "延迟（ms）", "对比"]}
            rows={grootRows}
            columnAlign={["left", "right", "left"]}
          />
          <Text tone="tertiary" size="small">
            工作量并不完全相同：VLA-HWBench 跑 16 个动作（DiT 每步 17 行），vla-hip 跑 GGUF 规定的 40 个动作（41 行），去噪部分 vla-hip 算得更多。分阶段：VLA-HWBench 的 Halo torch.compile 视觉 99.5 ms、预填充 49.8 ms、每步 24.2 ms；vla-hip 为 15.3、15.8、9.9 ms（INT8 DiT 每步 7.1 ms）。
          </Text>
        </Stack>
      </Grid>

      <Divider />

      <Stack gap={20} style={{ breakBefore: "page" }}>
        <H2>GR00T N1.7 GEAR-SONIC 检查点：对 PyTorch ROCm 基线（同型号芯片上的 PyTorch）</H2>
        <Text tone="secondary" size="small">
          PyTorch ROCm 基线在同型号芯片上用 PyTorch（ROCm 7.2.4）跑 Unitree G1 的 wsagi/GR00T-N1.7-G1-SONIC-BonesSeed-V2。vla-hip 用 vla.cpp 的转换脚本把同一检查点转成 GGUF，输入取它的训练数据：1 路 640×480 第一视角画面、8 条指令，按 Isaac-GR00T 3df8b38 的评测预处理；4 步去噪、40 个动作、输出 78 维（motion token 64 维，两只手各 7 维）。
        </Text>
        <Grid columns="3fr 2fr" gap={24} align="start">
          <Stack gap={8}>
            <H3>同口径的延迟和精度（ms）</H3>
            <Table
              headers={["配置", "PyTorch ROCm 基线（PyTorch）", "vla-hip", "对比"]}
              rows={sonicRows}
              columnAlign={["left", "right", "right", "left"]}
              rowTone={sonicTones}
            />
            <Text tone="tertiary" size="small">
              “引擎”是 vla_hip_predict 本身（bench/ab.sh，HIP graph p50）；“观测到动作”从原始画面算到反归一化的动作，含预处理，和基线的计时范围一致。闭环各行在重建的闭环负载旁测得（bench/gr00t_sonic_loop.py）：总线进程在 15 号核以 1 kHz 跑 MuJoCo G1，WBC 进程在 14 号核以 50 Hz 跑 GEAR-SONIC 解码器（ONNX Runtime CPU），VLA 进程在 0–7 号核，每次先用 EGL 渲染骨盆相机再推理。INT8 只量化 DiT 的 FFN（VLA_HIP_GR00T_I8_FFN=1），和基线的量化范围相同；开环精度为 BF16 4 步、两个噪声种子。绿色行表示 vla-hip 更快。
            </Text>
          </Stack>
          <Stack gap={8}>
            <H3>测出来的几件事</H3>
            <Text size="small">
              周期调用：5 Hz 比连续调用慢约 2.5 ms，原因是两次调用之间 GPU 空闲。推理前先在 GPU 上渲染一帧（基线的 VLA 就是这样），或另开进程让 GPU 保持忙碌，能拿回大部分；让 CPU 核空转反而更慢。
            </Text>
            <Text size="small">
              长跑：30 分钟 9,000 次调用，p99 只比 p50 高 1.3 ms，最慢一次 75.6 ms；同期 WBC 的 90,005 个周期没有一次超时。
            </Text>
            <Text size="small">
              和 vla.cpp CPU 比：8 条指令各取一帧，78 维全比，BF16、INT8 DiT、只量化 FFN 三种都过门控。
            </Text>
            <H3>还对不齐的地方</H3>
            <Text size="small">
              ROCm 7.2.4 和 PREEMPT_RT 6.18 内核需要 sudo 和重启，本机仍是 ROCm 7.2.1 和普通内核；SCHED_FIFO 和 PM QoS 需要 root。基线的闭环代码没有公开，闭环负载按基线的频率和核分配用公开组件重建。
            </Text>
          </Stack>
        </Grid>
      </Stack>

      <Text tone="tertiary" size="small">
        数据出处：vla-hip.c 的 README、docs/smolvla.md、docs/pi05.md、docs/pi05-comparison.md、docs/roofline.md（提交 3f35829、ececb8c），GEAR-SONIC 检查点见 docs/gr00t-sonic.md（2026-11-05 测量，提交 d784211、ac29a20、7a744a3）；PyTorch ROCm 基线 v0.5 的延迟和精度表；VLA-HWBench 见 arXiv 2610.34717v2 表 3、7、9、12、14、15；FlashRT 见其 README 和 docs/thor/pi05.md 等文档，以及 FlashRT 项目在本机的结果文件（results/gfx1151_pi05_20261022/）。
      </Text>
    </Stack>
  );
}
