import {
  BarChart,
  Callout,
  Card,
  CardBody,
  CardHeader,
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

const ARROW = "→";

const sourceRows = [
  [
    "VLA-HWBench",
    "NUS 与 0G Labs 发表的基准测试（arXiv 2610.34717v2）",
    "Ryzen AI Max+ PRO 395（Halo）；Jetson AGX Thor",
    "Halo：LeRobot 的 PyTorch eager 与 torch.compile（BF16，π0.5 视觉塔 FP32）。Thor：另跑 FlashRT FP16 / FP8 / NVFP4 和 TensorRT",
    "2026-10 发表，本机未复测",
  ],
  [
    "FlashRT 本机实测",
    "FlashRT 项目，在本机测量",
    "Ryzen AI Max+ 395（Halo，与 vla-hip 同一台）",
    "FlashRT 的 HIP 路径，BF16，无整模型 Graph",
    "2026-10-22，FlashRT baaf5398",
  ],
  [
    "FlashRT 官方公布",
    "FlashRT 项目的 README 与文档",
    "Jetson AGX Thor；RTX 5090",
    "FlashRT，CUDA Graph，FP8 / NVFP4",
    "本机未复测",
  ],
  [
    "vla-hip",
    "本项目",
    "Ryzen AI Max+ 395（Halo，同一台）",
    "vla-hip.c，BF16，可选 INT8 动作专家",
    "2026-10-28，vla-hip 6dee57a",
  ],
];

const platformRows = [
  ["GPU", "Blackwell，2560 CUDA 核，1.57 GHz", "RDNA 3.5，40 CU，2.9 GHz", "同一颗 gfx1151（Ryzen AI Max+ 395，非 PRO）"],
  ["CPU", "14 × Neoverse-V3AE，2.6 GHz", "16 × Zen 5，5.1 GHz", "同"],
  ["内存", "128 GB LPDDR5X，273 GB/s", "128 GB LPDDR5X-8000，256 GB/s", "实测约 235 GB/s"],
  ["FP16 / FP32 峰值", "258 / 8.1 TFLOP/s", "59.4 / 29.7 TFLOP/s（按 CU 数和频率推算）", "WMMA 实测 46–49 TFLOP/s（约 117 W 功耗墙）"],
  ["FP8 / FP4 峰值", "517 / 1035 TFLOP/s", "无", "无 FP8；IU8 与 BF16 同速"],
  ["功耗", "40–130 W", "45–120 W", "—"],
  ["软件", "CUDA 13.2，PyTorch 2.11", "ROCm 7.2，PyTorch 2.14", "ROCm 7.2.1；vla-hip 不用 PyTorch"],
];

const pi05HwbRows = [
  [
    "10 动作、2 个图像槽、200 token（前缀 712 行；VLA-HWBench 称为 FlashRT 工作量）",
    "631",
    "347",
    "128",
    "165",
    "154",
    "2.1× / 2.3×",
  ],
  [
    "50 动作、3 个图像槽、200 token（前缀 968 行；LeRobot 的 LIBERO 配置）",
    "781",
    "442",
    "159",
    "227",
    "216",
    "1.9× / 2.0×",
  ],
];

const stageCategories = [
  "VLA-HWBench · Halo · torch.compile",
  "vla-hip BF16",
  "vla-hip INT8",
  "VLA-HWBench · Thor · FlashRT NVFP4",
];

const stageSeries = [
  { name: "视觉编码", data: [123.6, 22.8, 23.3, 5.7] },
  { name: "预填充", data: [115.9, 100.5, 100.3, 15.2] },
  { name: "动作生成（10 步）", data: [80.9, 38.3, 26.9, 19.2] },
  { name: "其他（CPU、调度、拷贝）", data: [26.5, 3.0, 3.4, 4.3] },
];

const stageRoofRows = [
  ["视觉编码", "123.6 ms · 8.4×（FP32，无矩阵指令）", "22.8 ms · 3.1×", "5.66 ms · 3.7×（FP8）", "5.4×"],
  ["预填充（712 行）", "115.9 ms · 2.4×（BF16 峰值的 42%）", "100.5 ms · 2.1×（BF16 峰值的 49%）", "15.20 ms · 3.7×（NVFP4 + FP8，574 行）", "1.15×"],
  ["单步去噪", "8.09 ms · 3.3×", "3.83 ms · 1.5×（INT8：2.69 ms）", "1.92 ms · 1.6×（FP8）", "2.1×（INT8 3.0×）"],
];

const flashrtLocalRows = [
  ["13 token，10 步 × 10 动作", "218.76", "134.3", "122.6", "1.63×"],
  ["144 token，10 步 × 10 动作", "264.93", "153.1", "142.4", "1.73×"],
  ["144 token，10 步 × 50 动作", "317.62", "163.3", "—", "1.95×"],
];

const flashrtNvidiaRows = [
  ["FlashRT 官方公布", "Jetson AGX Thor", "FP8", "13 token", "40.71", "134.3 / 122.6", "3.3×"],
  ["FlashRT 官方公布", "Jetson AGX Thor", "NVFP4 + FA4", "13 token", "20.33", "134.3 / 122.6", "6.6×"],
  ["FlashRT 官方公布", "RTX 5090", "FP8 / NVFP4", "任务文本", "13.10 / 8.75", "134.3（13 token）", "10× / 15×"],
  ["VLA-HWBench 实测的 FlashRT", "Jetson AGX Thor", "FP16 / FP8 / NVFP4", "574 行（62 token）", "72.8 / 47.9 / 44.4", "135.9 / 124.9", "1.9× / 2.8× / 3.1×"],
];

const flashrtPhaseRows = [
  ["视觉编码（SigLIP，27 层）", "6.3", "22.5", "3.6×"],
  ["预填充（Gemma-2B，18 层）", "19.8", "71.2", "3.6×"],
  ["去噪（18 层 × 10 步）", "24.5", "36.4（INT8：25.2）", "1.5×（INT8：1.03×）"],
  ["端到端", "44（现为 40.71）", "134.3", "3.3×"],
];

const smolRows = [
  ["eager 参考配置", "140", "191", "2.13×", "2.30×", "2.39×"],
  ["torch.compile reduce-overhead", "109", "66.4", "1.66×", "1.79×", "1.86×"],
  ["torch.compile max-autotune", "77.7", "71.9", "1.18×", "1.28×", "1.33×"],
];

const smolStageRows = [
  ["VLA-HWBench · Halo · eager", "40.8", "10.9", "87.5", "140"],
  ["vla-hip 6dee57a（2026-10-29 重测）", "28.2", "12.9", "25.2", "66.3"],
  ["vla-hip 39332b5 · BF16", "28.1", "12.3", "21.2", "61.6"],
  ["vla-hip 39332b5 · INT8 专家", "28.1", "12.3", "18.9", "59.3"],
  ["vla-hip 39332b5 BF16 对 VLA-HWBench eager", "1.45×", "0.89×", "4.1×", "2.27×"],
];

const fidelityRows = [
  ["VLA-HWBench 实测：Halo 上 π0.5 eager → torch.compile", "同平台的 eager 输出", "0.967", "2.0（夹爪翻转）"],
  ["VLA-HWBench 实测：Thor 上 FlashRT FP16 → FP8", "FlashRT FP16 输出", "0.998", "0.124"],
  ["VLA-HWBench 实测：Thor 上 FlashRT FP16 → NVFP4", "FlashRT FP16 输出", "0.934", "0.677"],
  ["vla-hip BF16（标准输入）", "vla.cpp CPU 参考，同一噪声", "0.9999999", "7.1e-4"],
  ["vla-hip（8 组输入 × BF16 / INT8 中最差）", "vla.cpp CPU 参考，同一噪声", "0.99994", "1.75e-2（INT8）"],
];

const table7 = [
  ["X-VLA", "76.7", "75.8–78.8", "2.6", "206", "206–209", "6.9", "2.69"],
  ["VLA-Adapter", "92.7", "72.8–102", "11.6", "114", "113–115", "14.2", "1.23"],
  ["GR00T N1.7", "119", "111–126", "7.4", "297", "296–300", "18.6", "2.50"],
  ["SimpleVLA-RL", "129", "120–135", "16.1", "446", "444–449", "55.7", "3.46"],
  ["SmolVLA", "191", "187–195", "3.8", "140", "140–142", "2.8", "0.73"],
  ["InstructVLA", "235", "228–244", "29.4", "357", "356–367", "44.7", "1.52"],
  ["OpenVLA-OFT", "250", "243–360", "31.3", "495", "492–498", "61.8", "1.98"],
  ["π0.5", "405", "392–426", "8.1", "781", "778–784", "15.6", "1.93"],
  ["NORA-1.5", "405", "399–412", "81.0", "335", "334–338", "67.0", "0.83"],
  ["RIPT-VLA", "419", "410–435", "52.3", "940", "936–944", "117", "2.24"],
  ["Evo-1", "453", "442–467", "9.1", "711", "710–713", "14.2", "1.57"],
  ["FastWAM", "523", "515–529", "16.4", "1101", "1089–1119", "34.4", "2.10"],
  ["MolmoAct2 (flow)", "553", "544–565", "55.3", "459", "457–462", "45.9", "0.83"],
  ["pi0-FAST", "989", "985–993", "98.9", "2497", "2493–2502", "250", "2.52"],
  ["InternVLA-A1.5", "1232", "1177–1296", "154", "830", "809–890", "104", "0.67"],
  ["MolmoAct2 (discrete)", "1275", "1271–1281", "128", "1830", "1828–1831", "183", "1.43"],
  ["DeepThinkVLA (CoT)", "2396", "2384–2411", "240", "5828", "5821–5836", "583", "2.43"],
  ["MolmoAct2-Think (cold)", "4457", "4441–4464", "446", "6188", "6185–6240", "619", "1.39"],
  ["VLA-0", "6293", "6244–6310", "787", "17889", "17877–17896", "2236", "2.84"],
];

const table9 = [
  ["X-VLA", "2.8", "0.4", ARROW, "51.5", "154.3", "0.1", "0.1", "209"],
  ["VLA-Adapter", "5.9", "0.3", "60.2", "29.7", "15.8", "1.8", "0.1", "114"],
  ["GR00T N1.7", "2.4", "0.9", "98.6", "49.6", "145.3", "0.1", "0.7", "298"],
  ["SimpleVLA-RL", "3.3", "0.3", "32.7", "408.4", ARROW, "1.0", "-0.0", "446"],
  ["SmolVLA", "0.7", ARROW, "40.8", "10.9", "87.5", "0.1", "0.0", "140"],
  ["InstructVLA", "3.8", ARROW, "49.5", "71.8", "224.6", "7.5", "0.5", "358"],
  ["OpenVLA-OFT", "6.0", "0.3", "62.2", "423.4", "3.5", "1.2", "0.2", "497"],
  ["π0.5", "0.7", ARROW, "286.0", "278.1", "215.9", "0.1", "0.2", "781"],
  ["NORA-1.5", "1.0", ARROW, "56.3", "99.3", "175.2", "0.1", "2.9", "335"],
  ["RIPT-VLA", "6.3", "0.3", "126.9", "593.8", "210.6", "1.7", "0.4", "940"],
  ["Evo-1", "4.3", "1.0", ARROW, "362.6", "342.7", "0.4", "0.1", "711"],
  ["FastWAM", "1.4", ARROW, "50.2", "402.4", "648.3", "0.2", "0.3", "1103"],
  ["MolmoAct2 (flow)", "7.4", ARROW, "58.4", "156.8", "236.5", "0.4", "0.2", "460"],
  ["pi0-FAST", "1.9", ARROW, "286.9", "272.1", "1936.5", "0.6", "0.1", "2498"],
  ["InternVLA-A1.5", "4.5", "0.8", "97.4", "158.2", "569.0", "0.1", "7.0", "837"],
  ["MolmoAct2 (discrete)", "6.7", ARROW, "58.3", "157.3", "1608.3", "0.2", "0.0", "1831"],
  ["DeepThinkVLA (CoT)", "2.6", "0.7", "42.0", "186.5", "5552.0", "52.3", "1.0", "5837"],
  ["MolmoAct2-Think (cold)", "6.4", ARROW, "58.9", "165.6", "5945.7", "0.0", "38.5", "6215"],
  ["VLA-0", "3.4", ARROW, "92.6", ARROW, "17795.7", "0.1", "0.4", "17892"],
];

const table8 = [
  ["X-VLA", "6.0", "0.9", ARROW, "19.1", "51.7", "0.1", "0.4", "78"],
  ["VLA-Adapter", "22.8", "0.8", "27.0", "20.8", "21.7", "2.4", "0.8", "96"],
  ["GR00T N1.7", "14.2", "1.0", "19.6", "19.4", "67.7", "0.2", "1.2", "123"],
  ["SimpleVLA-RL", "20.1", "0.9", "23.5", "85.7", ARROW, "2.2", "-3.0", "129"],
  ["SmolVLA", "4.3", ARROW, "20.9", "15.0", "146.6", "0.1", "0.2", "187"],
  ["InstructVLA", "9.6", ARROW, "24.8", "36.2", "149.1", "17.5", "0.7", "238"],
  ["OpenVLA-OFT", "49.3", "1.1", "44.0", "154.6", "2.1", "3.0", "0.2", "254"],
  ["π0.5", "3.0", ARROW, "163.1", "69.4", "168.1", "0.1", "-0.2", "403"],
  ["NORA-1.5", "3.8", ARROW, "34.7", "47.4", "319.0", "0.1", "4.5", "410"],
  ["RIPT-VLA", "26.4", "0.9", "71.6", "223.6", "99.5", "2.5", "-1.1", "423"],
  ["Evo-1", "7.9", "0.6", ARROW, "261.1", "219.5", "0.2", "1.4", "491"],
  ["FastWAM", "3.5", ARROW, "18.2", "137.0", "361.7", "0.2", "0.2", "521"],
  ["MolmoAct2 (flow)", "23.2", ARROW, "38.2", "100.4", "392.8", "0.3", "-1.8", "553"],
  ["pi0-FAST", "5.7", ARROW, "168.4", "66.2", "774.1", "1.3", "0.1", "1016"],
  ["InternVLA-A1.5", "16.4", "0.5", "22.1", "127.8", "1066.1", "0.2", "2.9", "1236"],
  ["MolmoAct2 (discrete)", "26.2", ARROW, "33.8", "87.6", "1131.4", "0.4", "-0.5", "1279"],
  ["DeepThinkVLA (CoT)", "6.0", "0.6", "24.3", "53.2", "2186.3", "172.4", "0.0", "2443"],
  ["MolmoAct2-Think (cold)", "20.5", ARROW, "33.1", "95.3", "4436.1", "0.0", "49.7", "4635"],
  ["VLA-0", "11.3", ARROW, "47.9", ARROW, "6235.8", "0.2", "1.9", "6297"],
];

const optRows = [
  ["π0.5 torch.compile reduce-overhead", "405 → 157（2.58×）", "781 → 682（1.14×）"],
  ["π0.5 torch.compile max-autotune（LeRobot 默认打开）", "405 → 159（2.55×）", "781 → 442（1.77×）"],
  ["π0.5 max-autotune，FlashRT 工作量（10 动作、2 槽）", "318 → 128（2.48×）", "631 → 347（1.82×）"],
  ["π0.5 编译后的 LeRobot → FlashRT FP16（同工作量）", "128 → 72.8（1.76×）", "—（VLA-HWBench 只在 Thor 上跑 FlashRT）"],
  ["π0.5 FlashRT FP16 → FP8", "72.8 → 47.9（1.52×）", "—"],
  ["π0.5 FlashRT FP16 → NVFP4", "72.8 → 44.4（1.64×）", "—"],
  ["SmolVLA torch.compile reduce-overhead", "191 → 66.4（2.88×）", "140 → 109（1.28×）"],
  ["SmolVLA torch.compile max-autotune", "191 → 71.9（2.66×）", "140 → 77.7（1.80×）"],
];

const fitRows = [
  ["π0.5 eager 参考", "14.7 / 259", "21.3 / 568"],
  ["π0.5 max-autotune（默认）", "6.8 / 90", "8.4 / 358"],
  ["π0.5 reduce-overhead", "6.5 / 91", "17.3 / 507"],
  ["SmolVLA eager 参考", "14.5 / 41", "8.6 / 54"],
  ["SmolVLA reduce-overhead", "2.7 / 40", "5.9 / 50"],
  ["SmolVLA max-autotune", "2.4 / 41", "—"],
];

const stageHeaders = ["模型", "S0 CPU 预处理", "S1 H2D", "S2 视觉", "S3 预填充", "S4 动作生成", "S5 后处理", "S6 残差", "合计"];
const stageAlign: Array<"left" | "right"> = ["left", "right", "right", "right", "right", "right", "right", "right", "right"];

export default function VlaHwbenchHaloBaseline() {
  return (
    <Stack gap={20}>
      <Stack gap={6}>
        <H1>π0.5 / SmolVLA 性能基线：vla-hip 对 VLA-HWBench 与 FlashRT（Strix Halo）</H1>
        <Text tone="secondary" size="small">
          VLA-HWBench：[Where the Time Goes When VLA Models Run on Edge Hardware](https://arxiv.org/html/2610.34717v2)（NUS 与 0G Labs，v2）。FlashRT：本机实测与官方公布的数据，均摘自 vla-hip 仓库的 docs/pi05-comparison.md。vla-hip π0.5：2026-10-28 在本机 gfx1151 上用 6dee57a 测量，每项取两次“连续 50 次调用的中位数”的平均，测量前后都确认没有其他进程占用 GPU。vla-hip SmolVLA：2026-10-29 用 39332b5 测量，每轮测量期间全程没有其他进程打开 /dev/kfd 才采用，取 3 轮“连续 50 次调用的中位数”中的最小值。
        </Text>
      </Stack>

      <Row gap={32} wrap>
        <Stat value="2.1×" label="π0.5 比 VLA-HWBench 在 Halo 上的 torch.compile 快（347 → 165 ms，BF16）" tone="success" />
        <Stat value="1.6×" label="π0.5 比 FlashRT 本机实测快（13 token：218.8 → 134.3 ms，BF16）" tone="success" />
        <Stat value="1.28×" label="SmolVLA 比 VLA-HWBench 在 Halo 上的 torch.compile 快（77.7 → 60.8 ms，48 token，BF16；INT8 专家 58.6 ms）" tone="success" />
        <Stat value="3.1×" label="π0.5 离 VLA-HWBench 在 Thor 上测的 FlashRT NVFP4 还差多少（574 行：44.4 对 135.9 ms）" tone="info" />
      </Row>

      <Callout tone="info" title="结论">
        VLA-HWBench 在 Halo 上的数字全部来自 LeRobot 的 PyTorch：参考配置是 eager，最快的是 torch.compile。相同工作量下，vla-hip 的 π0.5 比 VLA-HWBench 的 torch.compile 快 1.9–2.3 倍，比 eager 快 3.4–4.1 倍。在同一台机器上，FlashRT 本机实测的 π0.5 比 vla-hip 慢 1.6–1.7 倍（13 / 144 token）。和 NVIDIA 平台比：FlashRT 官方公布的 Thor FP8 比 vla-hip 快 3.3 倍；在同样 574 行的工作量下，VLA-HWBench 在 Thor 上测的 FlashRT NVFP4 快 3.1 倍。SmolVLA 经过视觉编码和去噪两轮优化（BF16 输出逐位不变），比 VLA-HWBench 在 Halo 上的 torch.compile 快 1.28 倍，也比 VLA-HWBench 在 Thor 上的最快值（66.4 ms）快 9%；可选的 INT8 专家再快 2.2 ms。π0.5 的预填充对 VLA-HWBench 的 torch.compile 只领先 1.15 倍，而且已经顶到功耗墙。
      </Callout>

      <H2>数据来源</H2>
      <Table
        headers={["名称", "谁测的", "平台", "软件 / 精度", "时间"]}
        rows={sourceRows}
        columnAlign={["left", "left", "left", "left", "left"]}
      />
      <Text tone="tertiary" size="small">
        FlashRT 在本机的数字是 10-22 测的，vla-hip 是 10-28 测的，两边是同一台机器。同一时段里，vla-hip 10-22 的旧版本（821a2fc）在 13 token 下测得 131.4 ms，和它 10-22 的 131.3 ms 一致，说明两天的机器状态相同。
      </Text>

      <Divider />

      <H2>π0.5 对 VLA-HWBench：同一颗芯片上的 LeRobot PyTorch</H2>
      <Text tone="secondary" size="small">
        VLA-HWBench 的提示词由 LeRobot 补齐到 200 token；vla-hip 用 200 个真实 token 代替补齐加掩码，计算量相同。10 步去噪，单位 ms。最后一列是 vla-hip 相对 VLA-HWBench 在 Halo 上的 torch.compile 的倍数，斜杠前后分别是 BF16 和 INT8。
      </Text>
      <Table
        headers={["形状", "VLA-HWBench · Halo · eager", "VLA-HWBench · Halo · torch.compile", "VLA-HWBench · Thor · torch.compile", "vla-hip BF16", "vla-hip INT8 动作专家", "vla-hip 对 Halo torch.compile"]}
        rows={pi05HwbRows}
        columnAlign={["left", "right", "right", "right", "right", "right", "right"]}
        rowTone={["success", "success"]}
      />

      <Grid columns="3fr 2fr" gap={24} align="start">
        <Stack gap={8}>
          <H3>π0.5 各阶段耗时（10 动作、2 个图像槽，ms）</H3>
          <BarChart
            categories={stageCategories}
            series={stageSeries}
            stacked
            horizontal
            valueSuffix=" ms"
            height={240}
          />
          <Text tone="tertiary" size="small">
            来源：VLA-HWBench 表 12、15（它测得的 Halo torch.compile 和 Thor FlashRT NVFP4，各自的最快配置）；vla-hip 各阶段为 `--phase` 计时的均值，总延迟为连续 50 次调用的中位数。“其他”为总延迟减去各 GPU 阶段之和。Thor FlashRT 的前缀只有 574 行（不补齐），Halo torch.compile 和 vla-hip 是 712 行。
          </Text>
        </Stack>
        <Stack gap={8}>
          <H3>各阶段的瓶颈</H3>
          <Text size="small">
            视觉：VLA-HWBench 在 Halo 上用的 LeRobot 以 FP32 跑视觉塔，而 RDNA 3.5 没有 FP32 矩阵指令，所以离下限 8.4 倍。vla-hip 用 BF16 WMMA，快 5.4 倍。
          </Text>
          <Text size="small">
            预填充：两边都受算力限制，分别用到 BF16 峰值的 42% 和 49%，vla-hip 只快 1.15 倍。vla-hip 的 GEMM 已达持续 WMMA 速率的 63–79%，剩下的差距主要来自功耗墙。VLA-HWBench 指出 712 行里有五分之一是 LeRobot 的补齐 token；vla-hip 不补齐时（50 token，562 行）预填充约 71 ms。
          </Text>
          <Text size="small">
            去噪：每步只处理 10–41 个 token，受内存带宽限制。vla-hip 的 BF16 每步离读权重的下限 1.5 倍，和 VLA-HWBench 在 Thor 上测的 FlashRT（1.6 倍）相当。
          </Text>
        </Stack>
      </Grid>

      <Table
        headers={["阶段", "VLA-HWBench · Halo · torch.compile", "vla-hip BF16", "VLA-HWBench · Thor · FlashRT", "vla-hip 对 Halo torch.compile"]}
        rows={stageRoofRows}
        columnAlign={["left", "left", "left", "left", "right"]}
      />
      <Text tone="tertiary" size="small">
        “·”后面是离理论下限的倍数，即耗时 ÷ max(F/P, W/B)。F、W 取自 VLA-HWBench 表 15（视觉 439.7 GFLOP；预填充 2896.8 GFLOP、3964 MB；每步去噪 636 MB 的 BF16 权重），P、B 取 VLA-HWBench 表 3 里各数值格式的峰值（Halo BF16 59.4 TFLOP/s、256 GB/s）。按本机实测的 46–49 TFLOP/s 和 235 GB/s 计算，vla-hip 的倍数还会更小。
      </Text>

      <Divider />

      <H2>π0.5 对 FlashRT</H2>
      <Grid columns="1fr 1fr" gap={24} align="start">
        <Stack gap={8}>
          <H3>同一台机器（gfx1151，ms）</H3>
          <Table
            headers={["形状", "FlashRT 本机实测（BF16）", "vla-hip BF16", "vla-hip INT8", "FlashRT ÷ vla-hip BF16"]}
            rows={flashrtLocalRows}
            columnAlign={["left", "right", "right", "right", "right"]}
          />
          <Text tone="tertiary" size="small">
            两路 224×224 相机、10 步去噪。13 token 是 FlashRT 在 Thor 示例里用的提示词，144 token 是 FlashRT 在本机所用 LeRobot checkpoint 的提示词。144 token、50 动作这一行只测了一轮；同一时段 821a2fc 为 165.1 ms。
          </Text>
        </Stack>
        <Stack gap={8}>
          <H3>NVIDIA 平台（10 步 × 10 动作，ms）</H3>
          <Table
            headers={["来源", "平台", "精度", "提示词 / 前缀", "FlashRT", "vla-hip BF16 / INT8", "FlashRT 快多少（对 BF16）"]}
            rows={flashrtNvidiaRows}
            columnAlign={["left", "left", "left", "left", "right", "right", "right"]}
          />
          <Text tone="tertiary" size="small">
            FlashRT 官方公布的数字是 CUDA Graph 下的稳态调用。VLA-HWBench 在 Thor 上跑的 FlashRT 不补齐提示词，前缀 574 行，vla-hip 用 62 个 token 对齐到同样的 574 行。精度不同：FlashRT 用 FP8 / NVFP4，gfx1151 没有 FP8 WMMA。
          </Text>
        </Stack>
      </Grid>

      <Grid columns="1fr 1fr" gap={24} align="start">
        <Stack gap={8}>
          <H3>分阶段：对 FlashRT 官方公布的 Thor FP8（ms）</H3>
          <Table
            headers={["阶段", "FlashRT 官方公布 · Thor FP8", "vla-hip BF16，13 token", "vla-hip ÷ Thor"]}
            rows={flashrtPhaseRows}
            columnAlign={["left", "right", "right", "right"]}
          />
          <Text tone="tertiary" size="small">
            Thor 的分阶段取自 FlashRT 文档 docs/optimization-details.md §2.1（一次 44 ms 的运行，10 token 提示词）。vla-hip 为 `--phase` 计时的 20 次均值；INT8 的去噪取 144 token 的测量。
          </Text>
        </Stack>
        <Stack gap={8}>
          <H3>怎么读</H3>
          <Text size="small">
            同一台机器上，vla-hip 比 FlashRT 本机实测快 1.6–1.7 倍（50 动作时 1.95 倍），差距几乎都在编码器部分。
          </Text>
          <Text size="small">
            和 NVIDIA 平台的差距集中在视觉和预填充，它们受算力限制：Thor 的 FP16 峰值是 Halo 的 4.3 倍，FP8 是 8.7 倍，FP4 是 17 倍，而 gfx1151 没有 FP8 WMMA，IU8 也只和 BF16 同速。去噪受带宽限制（Thor 只高 7%），vla-hip 用 INT8 动作专家时和 Thor FP8 持平（25.2 对 24.5 ms）。
          </Text>
          <Text size="small">
            测量口径：FlashRT 本机实测的计时包含预处理、拷贝和解码，热身 3 次后计时 50 次（13 token 为 30 次）；vla-hip 的计时不含预处理，热身 3 次后计时 50 次。
          </Text>
        </Stack>
      </Grid>

      <Divider />

      <H2>SmolVLA 对 VLA-HWBench（FlashRT 没有 SmolVLA 的数据）</H2>
      <Grid columns="1fr 1fr" gap={24} align="start">
        <Stack gap={8}>
          <H3>端到端（3 路相机、50 动作、10 步，ms）</H3>
          <Table
            headers={["VLA-HWBench 的配置", "VLA-HWBench · Halo", "VLA-HWBench · Thor", "vla-hip 6dee57a（65.6）对 Halo", "vla-hip 39332b5 BF16（60.8）对 Halo", "vla-hip 39332b5 INT8 专家（58.6）对 Halo"]}
            rows={smolRows}
            columnAlign={["left", "right", "right", "right", "right", "right"]}
            rowTone={[undefined, undefined, "success"]}
          />
          <Text tone="tertiary" size="small">
            vla-hip 为 HIP graph 模式下连续 50 次调用的中位数，用 LeRobot 补齐后的 48 token 测量；11 token 时同样是 60.8 ms。VLA-HWBench 在 Thor 上测得的最快值是 66.4 ms，vla-hip 现在比它快 9%（INT8 专家快 13%）。6dee57a 在 2026-10-28 记录的是 69.4 ms，当时没有逐轮排除机器上的其他 GPU 任务；用同样的干净测法重测是 65.6 ms，这里按重测值比较。
          </Text>
        </Stack>
        <Stack gap={8}>
          <H3>分阶段（ms）</H3>
          <Table
            headers={["", "视觉", "前缀", "去噪", "合计"]}
            rows={smolStageRows}
            columnAlign={["left", "right", "right", "right", "right"]}
          />
          <Text tone="tertiary" size="small">
            两边的阶段边界不完全一样：交叉注意力层对前缀 K/V 的投影，vla-hip 放在前缀阶段只做一次，LeRobot 则在每步去噪里重做。所以前缀和去噪两列不能单独比，视觉和合计可以直接比。VLA-HWBench 没有公布 torch.compile 下的分阶段数据。
          </Text>
        </Stack>
      </Grid>
      <Grid columns="1fr 1fr" gap={24} align="start">
        <Callout tone="success" title="SmolVLA 视觉编码：34.6 → 28.1 ms（输出逐位不变）">
          原先 3 路相机的视觉编码只比 VLA-HWBench 测的 PyTorch eager 快 1.18 倍。attention 重写后每次调用从 833 µs 降到 470 µs：K 与 Vᵀ 用 16 字节暂存进单个 LDS 缓冲，操作数用 lds_v16x 并保持 rocWMMA 的 lane 顺序，规约换成 DPP。视觉 GEMM 换成按形状挑选的单缓冲 tile，快 13–17%。剩余瓶颈：GEMM 受 LDS 限制（约 27 TFLOP/s）；attention 受精确 expf 的 VALU 开销限制。
        </Callout>
        <Callout tone="success" title="SmolVLA 去噪：25.2 → 21.2 ms（BF16 输出逐位不变），INT8 专家 18.9 ms">
          去噪 attention 保持原来的切分和算术，V 改为每个 wave 自己转置进 LDS，下一块的 K、V、mask 提前载入交替的两组寄存器，每次调用从约 10 µs 降到 7.7 µs。专家层的 SwiGLU、RoPE 以及 q/K/V 和 fp16 副本的写入并进 GEMM 的 epilogue：加载时重排权重行，让同一个 16 列 tile 里正好放着需要配对的列。每次推理的 kernel 从 3847 个减到 2772 个（1 路相机）。可选的 INT8 专家（W8A16）把权重读取量减半，但这些 T = 50 的 GEMM 主要受冷权重延迟限制，所以只再快 2.2 ms。
        </Callout>
      </Grid>

      <Divider />

      <H2>平台规格（VLA-HWBench 表 3）</H2>
      <Table
        headers={["", "Jetson AGX Thor (T5000)", "Ryzen AI Max+ PRO 395（Halo）", "本机（vla-hip 与 FlashRT 本机实测）"]}
        rows={platformRows}
        columnAlign={["left", "left", "left", "left"]}
      />

      <Grid columns="1fr 1fr" gap={24} align="start">
        <Stack gap={8}>
          <H3>VLA-HWBench 的测量口径</H3>
          <Text size="small">
            每个配置都处理同一帧真实的 LIBERO-10 观测：两张 256×256 相机图像、机器人状态和任务指令。每个配置单独起一个进程，先热身 20 次，再计时最多 100 次（限 90 s，至少 20 次），每次调用前后做设备同步，报告中位数。
          </Text>
          <Text size="small">
            计时从主机上的观测开始，到主机上拿到动作块结束，分为 7 个阶段：CPU 预处理、拷贝到 GPU、视觉、预填充、动作生成、后处理、残差。参考配置是 LeRobot 或作者代码的 eager PyTorch，所有可选优化都关掉。实时性判据：每个动作的平均耗时（总延迟 ÷ 动作块长度）小于 50 ms，即跟得上 LIBERO 的 20 Hz。按这个判据，Thor 上 19 个配置有 10 个跟得上，Halo 上有 9 个。
          </Text>
        </Stack>
        <Stack gap={8}>
          <H3>vla-hip 与 VLA-HWBench 口径的差别</H3>
          <Text size="small">
            vla-hip 的计时从已经预处理好的输入开始（224×224 RGB、token id），到主机上拿到动作为止，不含 VLA-HWBench 在 Halo 上测得约 0.8 ms 的 S0 和 S5。
          </Text>
          <Text size="small">
            这里报告连续 50 次调用的中位数。持续负载下时钟会从 2.44 GHz 降到 2.25 GHz，所以只跑 30 次时中位数最多会低约 8 ms。跑 50 次时，中位数也取决于有多少次调用赶在功耗到顶之前完成：13 token 连续跑 200 次时，6dee57a 为 136.9 ms，821a2fc 为 139.3 ms。
          </Text>
        </Stack>
      </Grid>

      <H2>动作精度</H2>
      <Table
        headers={["配置", "对比对象", "最差 cos", "最大 |Δ|"]}
        rows={fidelityRows}
        columnAlign={["left", "left", "right", "right"]}
        rowTone={["danger", undefined, "warning", "success", "success"]}
      />
      <Text tone="tertiary" size="small">
        VLA-HWBench 的数据来自它的表 14，在 11 帧上比较优化前后的动作。vla-hip 的数据来自门控测试，在 8 组输入上与 vla.cpp CPU 参考比较，使用同一噪声。两者的对比对象不同，只能看量级：torch.compile 会让 π0.5 的夹爪指令翻转，而 vla-hip 的偏差比它小两个数量级以上。
      </Text>

      <H2>VLA-HWBench 的主要发现</H2>
      <Stack gap={6}>
        <Text size="small">
          1. 在 Thor 上，19 个配置中有 14 个的最大阶段是动作生成，占 42–99%。延迟跟着动作生成的迭代次数走，和模型参数量关系不大：对数参数量只能解释 Thor 上 9%、Halo 上 15% 的对数延迟方差。
        </Text>
        <Text size="small">
          2. 只有把整个模型都捕获进去，编译才有用。在 Thor 上，π0.5 经过编译、换成 FlashRT、再降到 FP8 / NVFP4，从 318 ms 降到 44 ms。Halo 上只能用 torch.compile，所以优化之后两个平台的差距从 2.0–2.5 倍拉大到 5.7–7.8 倍。
        </Text>
        <Text size="small">
          3. 优化之后：去噪步受内存带宽限制（Thor 上 FlashRT 离下限 1.6–1.8 倍，Halo 上编译后 2.8–3.3 倍）；长预填充受内核实现限制；Halo 上的视觉没用上矩阵单元；CPU 预处理受主机软件限制。
        </Text>
      </Stack>
      <Text tone="secondary" size="small">
        补充（vla-hip 的推算，不是 VLA-HWBench 的结论）：换成 vla-hip 后，Halo 和 Thor 在 π0.5 上的差距从 VLA-HWBench 给出的 7.8 倍（347 对 44.4 ms）缩到 3.1 倍（在同样 574 行下，135.9 对 44.4 ms）。
      </Text>

      <Divider />

      <Card collapsible defaultOpen={false}>
        <CardHeader trailing="VLA-HWBench 表 7">全部 19 个参考配置的端到端延迟（ms）</CardHeader>
        <CardBody style={{ padding: 0 }}>
          <Table
            framed={false}
            striped
            headers={["模型", "Thor p50", "Thor p5–p95", "Thor 每动作", "Halo p50", "Halo p5–p95", "Halo 每动作", "Halo / Thor"]}
            rows={table7}
            columnAlign={["left", "right", "right", "right", "right", "right", "right", "right"]}
          />
        </CardBody>
      </Card>

      <Card collapsible defaultOpen={false}>
        <CardHeader trailing="VLA-HWBench 表 9">Halo（Ryzen AI Max+ PRO 395）各阶段耗时（ms，→ 表示并入其他阶段）</CardHeader>
        <CardBody style={{ padding: 0 }}>
          <Table framed={false} striped headers={stageHeaders} rows={table9} columnAlign={stageAlign} />
        </CardBody>
      </Card>

      <Card collapsible defaultOpen={false}>
        <CardHeader trailing="VLA-HWBench 表 8">Thor 各阶段耗时（ms，→ 表示并入其他阶段）</CardHeader>
        <CardBody style={{ padding: 0 }}>
          <Table framed={false} striped headers={stageHeaders} rows={table8} columnAlign={stageAlign} />
        </CardBody>
      </Card>

      <Card collapsible defaultOpen={false}>
        <CardHeader trailing="VLA-HWBench 表 10、12、13">π0.5 与 SmolVLA 的优化路径和单步成本</CardHeader>
        <CardBody>
          <Stack gap={12}>
            <Table
              headers={["优化", "VLA-HWBench · Thor（ms）", "VLA-HWBench · Halo（ms）"]}
              rows={optRows}
              columnAlign={["left", "right", "right"]}
            />
            <Table
              headers={["按步数拟合 T = a + b·N", "VLA-HWBench · Thor b / a（ms）", "VLA-HWBench · Halo b / a（ms）"]}
              rows={fitRows}
              columnAlign={["left", "right", "right"]}
            />
            <Text tone="tertiary" size="small">
              b 是每多一步去噪增加的耗时，a 是其余固定开销。作为对照，vla-hip 的 π0.5 每步 3.83 ms（BF16）/ 2.69 ms（INT8），SmolVLA 每步约 2.1 ms（BF16）/ 1.9 ms（INT8 专家）；这几个值是去噪阶段耗时除以 10，不是拟合出的斜率。
            </Text>
          </Stack>
        </CardBody>
      </Card>
    </Stack>
  );
}
