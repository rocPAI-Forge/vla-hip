import {
  Callout,
  Divider,
  Grid,
  H1,
  H2,
  H3,
  Pill,
  Row,
  Stack,
  Table,
  Text,
  useCanvasState,
  useHostTheme,
} from "cursor/canvas";
import type { CSSProperties } from "cursor/canvas";

/* ------------------------------------------------------------------ diagram primitives */

type Pt = [number, number];
type Kind = "core" | "ext" | "note" | "accent";

type NodeSpec = {
  id: string;
  x: number;
  y: number;
  w: number;
  h: number;
  lines: string[];
  kind?: Kind;
  dashed?: boolean;
  diamond?: boolean;
};

type EdgeSpec = {
  pts: Pt[];
  dashed?: boolean;
  arrow?: boolean;
  label?: string;
  lx?: number;
  ly?: number;
};

type BandSpec = { y: number; h: number; label: string; sub?: string };
type FreeText = { x: number; y: number; s: string };

function textWidth(s: string, size: number): number {
  let w = 0;
  for (const ch of s) w += ch.charCodeAt(0) > 0x2e7f ? size : size * 0.58;
  return w;
}

function NodeView({ n }: { n: NodeSpec }) {
  const t = useHostTheme();
  const stroke =
    n.kind === "accent" ? t.accent.primary : n.kind === "core" || !n.kind ? t.stroke.primary : t.stroke.secondary;
  const fill = n.kind === "ext" ? t.bg.editor : n.kind === "note" ? t.fill.quaternary : t.fill.tertiary;
  const lineH = 15;
  const y0 = n.y + n.h / 2 - ((n.lines.length - 1) * lineH) / 2 + 4;
  const cx = n.x + n.w / 2;
  const dash = n.dashed ? "5 4" : undefined;
  return (
    <g>
      {n.diamond ? (
        <polygon
          points={`${cx},${n.y} ${n.x + n.w},${n.y + n.h / 2} ${cx},${n.y + n.h} ${n.x},${n.y + n.h / 2}`}
          fill={fill}
          stroke={stroke}
          strokeDasharray={dash}
        />
      ) : (
        <rect x={n.x} y={n.y} width={n.w} height={n.h} rx={6} fill={fill} stroke={stroke} strokeDasharray={dash} />
      )}
      {n.lines.map((s, i) => (
        <text
          key={i}
          x={cx}
          y={y0 + i * lineH}
          textAnchor="middle"
          fill={i === 0 ? t.text.primary : t.text.secondary}
          fontSize={i === 0 ? 12.5 : 11}
          fontWeight={i === 0 ? 600 : 400}
        >
          {s}
        </text>
      ))}
    </g>
  );
}

function EdgeView({ e, marker }: { e: EdgeSpec; marker: string }) {
  const t = useHostTheme();
  const d = e.pts.map((p, i) => `${i ? "L" : "M"} ${p[0]} ${p[1]}`).join(" ");
  const lw = e.label ? textWidth(e.label, 10.5) : 0;
  return (
    <g>
      <path
        d={d}
        fill="none"
        stroke={t.text.tertiary}
        strokeWidth={1.2}
        strokeDasharray={e.dashed ? "5 4" : undefined}
        markerEnd={e.arrow === false ? undefined : `url(#${marker})`}
      />
      {e.label && e.lx !== undefined && e.ly !== undefined ? (
        <g>
          <rect x={e.lx - lw / 2 - 4} y={e.ly - 11} width={lw + 8} height={15} rx={3} fill={t.bg.editor} />
          <text x={e.lx} y={e.ly} textAnchor="middle" fill={t.text.tertiary} fontSize={10.5}>
            {e.label}
          </text>
        </g>
      ) : null}
    </g>
  );
}

function Diagram(props: {
  id: string;
  title: string;
  width: number;
  height: number;
  nodes: NodeSpec[];
  edges: EdgeSpec[];
  bands?: BandSpec[];
  texts?: FreeText[];
}) {
  const t = useHostTheme();
  const marker = `arrow-${props.id}`;
  return (
    <svg
      viewBox={`0 0 ${props.width} ${props.height}`}
      width="100%"
      role="img"
      aria-label={props.title}
      style={{ display: "block", fontFamily: "inherit" }}
    >
      <defs>
        <marker
          id={marker}
          viewBox="0 0 10 10"
          refX={9}
          refY={5}
          markerWidth={7}
          markerHeight={7}
          orient="auto-start-reverse"
        >
          <path d="M 0 0 L 10 5 L 0 10 z" fill={t.text.tertiary} />
        </marker>
      </defs>
      {(props.bands ?? []).map((b, i) => (
        <g key={`band-${i}`}>
          <rect x={0} y={b.y} width={props.width} height={b.h} rx={4} fill={i % 2 === 0 ? t.fill.quaternary : "none"} />
          <text x={14} y={b.y + b.h / 2 + (b.sub ? -3 : 4)} fill={t.text.secondary} fontSize={12.5} fontWeight={600}>
            {b.label}
          </text>
          {b.sub ? (
            <text x={14} y={b.y + b.h / 2 + 13} fill={t.text.tertiary} fontSize={10.5}>
              {b.sub}
            </text>
          ) : null}
        </g>
      ))}
      {props.nodes.map((n) => (
        <NodeView key={n.id} n={n} />
      ))}
      {props.edges.map((e, i) => (
        <EdgeView key={`edge-${i}`} e={e} marker={marker} />
      ))}
      {(props.texts ?? []).map((x, i) => (
        <text key={`txt-${i}`} x={x.x} y={x.y} textAnchor="middle" fill={t.text.tertiary} fontSize={10.5}>
          {x.s}
        </text>
      ))}
    </svg>
  );
}

function Caption({ children }: { children: string }) {
  return (
    <Text size="small" tone="tertiary">
      {children}
    </Text>
  );
}

/* ------------------------------------------------------------------ 1. layered architecture */

const archBands: BandSpec[] = [
  { y: 8, h: 76, label: "调用方", sub: "外部" },
  { y: 92, h: 76, label: "接口层", sub: "Python · CLI" },
  { y: 176, h: 76, label: "C API", sub: "libvla_hip.so" },
  { y: 260, h: 76, label: "引擎", sub: "分派 · GGUF" },
  { y: 344, h: 90, label: "模型实现", sub: "每个模型一个文件" },
  { y: 442, h: 76, label: "内核库", sub: "68 个 vk_* 函数" },
  { y: 526, h: 76, label: "运行时", sub: "ROCm · gfx1151" },
];

const archNodes: NodeSpec[] = [
  { id: "c_libero", x: 150, y: 20, w: 190, h: 52, lines: ["vla.cpp LIBERO 客户端", "提示词 · 归一化 · 回放"], kind: "ext" },
  { id: "c_robot", x: 365, y: 20, w: 185, h: 52, lines: ["机器人程序 / 脚本", "直接调 Python 或 C"], kind: "ext" },
  { id: "c_flashrt", x: 565, y: 20, w: 185, h: 52, lines: ["FlashRT 异步执行器", "flash_rt.runtime"], kind: "ext" },
  { id: "c_dev", x: 765, y: 20, w: 225, h: 52, lines: ["测试与基准脚本", "tests/ · bench/ · 命令行"], kind: "ext" },

  { id: "i_server", x: 150, y: 104, w: 190, h: 52, lines: ["vla_hip_server.py", "ZeroMQ REP · vla.proto"] },
  { id: "i_py", x: 365, y: 104, w: 385, h: 52, lines: ["python/vla_hip.py（ctypes）", "Model · Pi05Tokenizer · Pi05Policy"] },
  { id: "i_cli", x: 765, y: 104, w: 225, h: 52, lines: ["vla-hip 命令行", "src/vla_cli.c · --bench · --phase"] },

  {
    id: "a_api",
    x: 365,
    y: 188,
    w: 385,
    h: 52,
    lines: ["src/vla_hip.h → libvla_hip.so", "load · predict · predict_reuse_prefix · free"],
    kind: "accent",
  },
  { id: "a_io", x: 765, y: 188, w: 225, h: 52, lines: ["src/io.h · io.c", "vla_inputs_host · 输入目录读写"] },

  { id: "e_engine", x: 365, y: 272, w: 240, h: 52, lines: ["src/engine.c", "按 general.architecture 分派"] },
  { id: "e_gguf", x: 630, y: 272, w: 120, h: 52, lines: ["src/gguf.c", "mmap 读 GGUF"] },
  { id: "e_env", x: 765, y: 272, w: 225, h: 52, lines: ["VLA_* 环境变量（27 个）", "模型级加载时读，内核级只读一次"], kind: "note" },

  {
    id: "m_oracle",
    x: 150,
    y: 356,
    w: 190,
    h: 66,
    lines: ["vla.cpp libvla.so", "CPU 参考引擎", "--oracle · vla-oracle"],
    kind: "ext",
    dashed: true,
  },
  { id: "m_smol", x: 365, y: 356, w: 185, h: 66, lines: ["src/smolvla.c", "SmolVLA", "1,110 行"] },
  { id: "m_pi05", x: 565, y: 356, w: 185, h: 66, lines: ["src/pi05.c", "π0.5", "1,124 行"] },
  { id: "m_gr00t", x: 765, y: 356, w: 225, h: 66, lines: ["src/gr00t.c", "GR00T N1.7 + VLA-JEPA", "1,488 行"] },

  { id: "k_wmma", x: 365, y: 454, w: 300, h: 52, lines: ["kernels/vla_wmma.hip（3,135 行）", "GEMM 各变体 · fp16 注意力（WMMA）· 打包"] },
  { id: "k_misc", x: 680, y: 454, w: 310, h: 52, lines: ["kernels/vla_kernels.hip（1,227 行）", "f32 注意力 · 归一化 · RoPE · 逐元素 · 搬运"] },

  { id: "r_hip", x: 365, y: 538, w: 300, h: 52, lines: ["HIP / ROCm 7.2.1", "每个模型 1 个 stream · HIP graph"] },
  { id: "r_gpu", x: 690, y: 538, w: 145, h: 52, lines: ["gfx1151", "wave32 WMMA"] },
  { id: "r_blas", x: 850, y: 538, w: 140, h: 52, lines: ["hipBLAS", "SmolVLA / π0.5 参考"], dashed: true, kind: "note" },
];

const archEdges: EdgeSpec[] = [
  { pts: [[245, 72], [245, 104]] },
  { pts: [[457, 72], [457, 104]] },
  { pts: [[657, 72], [657, 104]] },
  { pts: [[877, 72], [877, 104]] },
  { pts: [[340, 130], [365, 130]] },
  { pts: [[557, 156], [557, 188]], label: "ctypes", lx: 592, ly: 176 },
  { pts: [[800, 156], [800, 172], [720, 172], [720, 188]], label: "静态链接", lx: 760, ly: 176 },
  { pts: [[930, 156], [930, 188]] },
  { pts: [[485, 240], [485, 272]] },
  { pts: [[605, 298], [630, 298]] },
  { pts: [[485, 324], [457, 356]] },
  { pts: [[485, 324], [657, 356]] },
  { pts: [[485, 324], [877, 356]] },
  { pts: [[170, 156], [170, 356]], dashed: true, label: "--oracle", lx: 206, ly: 262 },
  { pts: [[457, 422], [457, 438]], arrow: false },
  { pts: [[657, 422], [657, 438]], arrow: false },
  { pts: [[877, 422], [877, 438]], arrow: false },
  { pts: [[457, 438], [877, 438]], arrow: false },
  { pts: [[515, 438], [515, 454]] },
  { pts: [[835, 438], [835, 454]] },
  { pts: [[515, 506], [515, 538]] },
  { pts: [[835, 506], [835, 522], [620, 522], [620, 538]] },
  { pts: [[665, 564], [690, 564]] },
];

const entryRows = [
  [
    "C API",
    "src/vla_hip.h → libvla_hip.so",
    "load · predict · predict_reuse_prefix（π0.5）· get_dims · get_state_quantiles · free；opts 只有 use_graph / gelu_fp16_lut / phase_timing",
    "C 程序、Python 绑定",
  ],
  [
    "命令行 vla-hip",
    "src/vla_cli.c（静态链接）",
    "--gguf --inputs --out；--bench N · --phase · --no-graph · --cache-frames · --gelu-fp16；输入是一个原始文件目录",
    "门控、基准脚本",
  ],
  [
    "Python 绑定",
    "python/vla_hip.py（ctypes）",
    "Model.predict（uint8 或 float32 图像）· predict_reuse_prefix · Pi05Tokenizer（sentencepiece）· Pi05Policy（FlashRT 适配）",
    "机器人程序、FlashRT 异步执行器",
  ],
  [
    "协议服务端",
    "python/vla_hip_server.py",
    "vla.cpp vla-server 协议（ZeroMQ REP + vla.proto）；--oracle 换成 vla.cpp CPU；--seed · --record · --timing",
    "vla.cpp 的 LIBERO 客户端",
  ],
];

const sizeRows = [
  ["接口层", "python/vla_hip.py · vla_hip_server.py · examples/ · src/vla_cli.c", "992"],
  ["C API 与引擎", "src/vla_hip.h · engine.c · gguf.c/.h · io.c/.h", "611"],
  ["模型实现", "src/smolvla.c · pi05.c · gr00t.c（含内部头文件）", "3,773"],
  ["内核库", "kernels/vla_wmma.hip · vla_kernels.hip · vla_kernels.h", "4,807"],
  ["测试", "tests/test_kernels.hip · run_gate*.sh · gen_*_gate.py · compare.py · bitwise.sh · test_python.py", "2,056"],
  ["评估与仿真", "bench/ab.sh · bench.sh · prof.sh · libero.sh · noise_floor.py · roofline/ · libero_video/", "1,742"],
  ["工具", "tools/oracle.c（vla-oracle）", "141"],
];

function ArchitectureTab() {
  return (
    <Stack gap={14}>
      <Text tone="secondary">
        四种接口都收敛到 C API；`engine.c` 按 GGUF 的 `general.architecture` 分派到三个模型文件，GR00T N1.7 和
        VLA-JEPA 共用 `gr00t.c`。模型文件按“视觉 → 前缀 → 去噪”调用内核库，内核直接跑在 HIP 上，没有中间框架。
        虚线是可选或只用于参考的路径。
      </Text>
      <Diagram
        id="arch"
        title="vla-hip.c 分层架构"
        width={1000}
        height={610}
        bands={archBands}
        nodes={archNodes}
        edges={archEdges}
      />
      <Caption>来源：仓库源码（main @ 0211d0f）；行数用 wc -l 统计。</Caption>
      <H3>对外入口</H3>
      <Table
        headers={["入口", "实现", "能力", "典型调用方"]}
        rows={entryRows}
        columnAlign={["left", "left", "left", "left"]}
      />
      <H3>各层代码量</H3>
      <Table
        headers={["层", "文件", "行数"]}
        rows={sizeRows}
        columnAlign={["left", "left", "right"]}
      />
      <Caption>合计 14,122 行。来源：wc -l，2026-11-05。</Caption>
    </Stack>
  );
}

/* ------------------------------------------------------------------ 2. load / predict flow */

const loadNodes: NodeSpec[] = [
  { id: "l1", x: 20, y: 10, w: 420, h: 46, lines: ["vla_hip_load(gguf, max_views, opts)", "opts：use_graph · gelu_fp16_lut · phase_timing"], kind: "accent" },
  { id: "l2", x: 20, y: 72, w: 420, h: 46, lines: ["可选：VLA_HIP_BLOCKING_SYNC=1", "hipSetDeviceFlags：等 GPU 时用中断，不空转"], kind: "note", dashed: true },
  { id: "l3", x: 20, y: 134, w: 420, h: 46, lines: ["gguf_open：mmap 整个文件", "读 general.architecture，分派到对应模型"] },
  { id: "l4", x: 20, y: 196, w: 420, h: 46, lines: ["<模型>_model_load：读配置键", "校验几何：头数 · patch · RoPE 分段"] },
  { id: "l5", x: 20, y: 258, w: 420, h: 46, lines: ["上传并打包权重", "BF16：vk_pack_bf16 / _grp；VLA_HIP_EXPERT_I8：int8"] },
  { id: "l6", x: 20, y: 320, w: 420, h: 46, lines: ["预计算常量", "RoPE 表 · 位置嵌入 · adaLN 调制 · 归一化统计"] },
  { id: "l7", x: 20, y: 382, w: 420, h: 46, lines: ["按 max_views、max_seq 一次分配激活缓冲", "之后的预测不再分配显存"] },
];

const loadEdges: EdgeSpec[] = [56, 118, 180, 242, 304, 366].map((y) => ({ pts: [[230, y], [230, y + 16]] as Pt[] }));

const predictNodes: NodeSpec[] = [
  { id: "p1", x: 20, y: 10, w: 360, h: 46, lines: ["vla_hip_predict(m, inputs, actions, stats)", "engine.c → <模型>_model_predict"], kind: "accent" },
  { id: "p2", x: 20, y: 72, w: 360, h: 46, lines: ["检查输入", "视角数 · 像素边长 · 噪声长度 · 图像占位 token"] },
  { id: "p3", x: 20, y: 134, w: 360, h: 46, lines: ["upload_inputs（CPU）", "图像 → patch · token → embedding · 位置 · 状态"] },
  { id: "p4", x: 20, y: 196, w: 360, h: 46, lines: ["H2D 拷贝", "模型自己的非阻塞 stream"] },
  { id: "p5", x: 100, y: 258, w: 200, h: 60, lines: ["几何变了？", "视角数 · token 数"], diamond: true },
  { id: "p5b", x: 400, y: 264, w: 150, h: 48, lines: ["先 eager 跑一遍", "再捕获 HIP graph"], kind: "note" },
  { id: "p6", x: 20, y: 334, w: 360, h: 46, lines: ["HIP graph 重放：视觉 → 前缀 → 去噪", "π0.5 没有 Graph，逐个 launch"] },
  { id: "p7", x: 20, y: 396, w: 360, h: 46, lines: ["D2H 动作，等 stream 完成", "默认空转等待；BLOCKING_SYNC 时等中断"] },
  { id: "p8", x: 20, y: 458, w: 360, h: 46, lines: ["输出口径", "SmolVLA / π0.5 引擎内反归一化；GR00T / VLA-JEPA 原样"] },
  { id: "p9", x: 20, y: 520, w: 360, h: 46, lines: ["返回 [chunk][action_dim] 与 vla_hip_stats", "ms_total；--phase 时另有分阶段耗时"] },
  { id: "p10", x: 400, y: 396, w: 150, h: 60, lines: ["π0.5 帧缓存", "predict_reuse_prefix", "复用上次前缀，只跑去噪"], kind: "note", dashed: true },
];

const predictEdges: EdgeSpec[] = [
  { pts: [[200, 56], [200, 72]] },
  { pts: [[200, 118], [200, 134]] },
  { pts: [[200, 180], [200, 196]] },
  { pts: [[200, 242], [200, 258]] },
  { pts: [[300, 288], [400, 288]], label: "是", lx: 350, ly: 284 },
  { pts: [[475, 312], [475, 357], [380, 357]] },
  { pts: [[200, 318], [200, 334]], label: "否", lx: 216, ly: 330 },
  { pts: [[200, 380], [200, 396]] },
  { pts: [[200, 442], [200, 458]] },
  { pts: [[200, 504], [200, 520]] },
];

const phaseRows = [
  ["视觉", "每个视角切 patch，跑 ViT 和合并层", "SmolVLA 1 路 8.4 ms；GR00T / VLA-JEPA 1 路约 10 ms，2 路约 15 ms"],
  ["前缀", "图像 token + 文本 token（+ 状态）过 LM，K/V 或条件行留在显存", "π0.5 Gemma-2B 18 层最重（13 token 时 71 ms）"],
  ["去噪", "按流匹配做 N 步 Euler；每步读一遍动作专家 / DiT 权重", "GR00T 40 个动作 × 4 步 39.6 ms；VLA-JEPA 7 个动作 × 4 步 6.8 ms"],
];

function FlowTab() {
  return (
    <Stack gap={14}>
      <Text tone="secondary">
        加载只做一次：权重在加载时打包成 GEMM 直接读取的布局，激活缓冲按上限一次分配。每次预测只在 CPU 上准备输入，
        之后整段前向跑在一个 stream 上，中间结果不回主机。
      </Text>
      <Grid columns="minmax(0, 1fr) minmax(0, 1.2fr)" gap={20} align="start">
        <Stack gap={6}>
          <H3>加载：vla_hip_load</H3>
          <Diagram id="load" title="加载流程" width={460} height={440} nodes={loadNodes} edges={loadEdges} />
        </Stack>
        <Stack gap={6}>
          <H3>预测：vla_hip_predict</H3>
          <Diagram id="predict" title="预测流程" width={560} height={576} nodes={predictNodes} edges={predictEdges} />
        </Stack>
      </Grid>
      <H3>前向的三段</H3>
      <Table headers={["阶段", "做什么", "量级（vla-hip BF16）"]} rows={phaseRows} />
      <Caption>耗时来源：docs/smolvla.md、docs/pi05-comparison.md、docs/roofline.md 的台账。</Caption>
    </Stack>
  );
}

/* ------------------------------------------------------------------ 3. model data flow */

type FlowCell = { title: string; detail: string; shared?: boolean };
type ModelRow = { name: string; gguf: string; timing: string; cells: FlowCell[] };

const modelRows: ModelRow[] = [
  {
    name: "SmolVLA",
    gguf: "smolvla-libero.gguf",
    timing: "2 路：16.8 / 10.0 / 20.9 ms",
    cells: [
      { title: "SigLIP 12 层，768 宽", detail: "512 px，1024 patch → pixel shuffle → 每路 64 token" },
      { title: "VLM 32 层，960 宽", detail: "15q / 5kv × 64；图像 + 文本 + 状态 token，K/V 常驻" },
      { title: "专家 32 层，480 宽", detail: "10 步 × 50 动作；自注意力与交叉注意力隔层交替" },
      { title: "引擎内反归一化", detail: "GGUF 里的均值 / 标准差；[50][32]，真实 7 维" },
    ],
  },
  {
    name: "π0.5",
    gguf: "pi05-libero.gguf",
    timing: "10 × 10、13 token：17.1 / 71.1 / 36.4 ms",
    cells: [
      { title: "SigLIP So400m 27 层，1152 宽", detail: "224 px，每路 256 token" },
      { title: "Gemma-2B 18 层，2048 宽", detail: "8q / 1kv × 256；状态分桶后写进提示词" },
      { title: "Gemma 300M 专家 18 层，adaRMS", detail: "10 步 × 50 动作；可复用前缀 K/V（帧缓存）" },
      { title: "引擎内反归一化", detail: "[50][32]，真实 7 维" },
    ],
  },
  {
    name: "GR00T N1.7",
    gguf: "gr00tn1d7-libero-*.gguf",
    timing: "2 路：15.5 / 16.9 / 39.6 ms",
    cells: [
      { title: "Qwen3-VL ViT 24 层，1024 宽", detail: "256 px，每路 64 token；第 5 / 11 / 17 层 deepstack", shared: true },
      { title: "Qwen3-VL LM 16 层 + 4 层 VLSA", detail: "LM 层与 VLA-JEPA 共用，deepstack 加在第 0–2 层；VL 层归一化和 VLSA 只有 GR00T 有", shared: true },
      { title: "AlternateVLDiT 32 层，1536 宽", detail: "4 步；1 状态 + 40 动作；交叉注意力在文本 / 图像间交替" },
      { title: "原始归一化 [40][132]", detail: "客户端用 dataset_statistics.json 反归一化" },
    ],
  },
  {
    name: "VLA-JEPA",
    gguf: "vla-jepa.gguf",
    timing: "2 路：15.2 / 31.2 / 6.8 ms",
    cells: [
      { title: "同一个 Qwen3-VL ViT", detail: "与 GR00T 共用代码和内核", shared: true },
      { title: "Qwen3-VL LM 28 层", detail: "无最后的 norm；取 32 个 <|embodied_action|> 行作条件", shared: true },
      { title: "DiT-B 16 层，768 宽", detail: "4 步；状态 + 32 future token + 7 动作；偶数层交叉注意力" },
      { title: "原始归一化 [7][7]", detail: "客户端用 LeRobot 统计量反归一化" },
    ],
  },
];

function ModelFlow({ rows }: { rows: ModelRow[] }) {
  const t = useHostTheme();
  const cols = "128px minmax(0,1fr) 14px minmax(0,1fr) 14px minmax(0,1fr) 14px minmax(0,1fr)";
  const box = (shared?: boolean): CSSProperties => ({
    border: `1px solid ${shared ? t.accent.primary : t.stroke.tertiary}`,
    borderRadius: 6,
    padding: "8px 10px",
    background: t.fill.quaternary,
  });
  const center: CSSProperties = { display: "flex", alignItems: "center", justifyContent: "center" };
  const cells: Array<ReturnType<typeof Text>> = [];
  ["模型", "视觉", "", "前缀", "", "去噪", "", "输出"].forEach((h, i) =>
    cells.push(
      <Text key={`head-${i}`} size="small" tone="tertiary" weight="semibold">
        {h}
      </Text>,
    ),
  );
  rows.forEach((r) => {
    cells.push(
      <div key={`${r.name}-name`} style={{ padding: "6px 0" }}>
        <Text weight="semibold">{r.name}</Text>
        <Text size="small" tone="tertiary">
          {r.gguf}
        </Text>
        <Text size="small" tone="secondary">
          {r.timing}
        </Text>
      </div>,
    );
    r.cells.forEach((c, i) => {
      cells.push(
        <div key={`${r.name}-c${i}`} style={box(c.shared)}>
          <Text size="small" weight="semibold">
            {c.title}
          </Text>
          <Text size="small" tone="secondary">
            {c.detail}
          </Text>
        </div>,
      );
      if (i < r.cells.length - 1)
        cells.push(
          <div key={`${r.name}-a${i}`} style={center}>
            <Text tone="tertiary">→</Text>
          </div>,
        );
    });
  });
  return <div style={{ display: "grid", gridTemplateColumns: cols, gap: 8, alignItems: "stretch" }}>{cells}</div>;
}

const latencyRows = [
  ["SmolVLA", "2 路，前缀 177 行，10 步 × 50", "16.8", "10.0", "20.9", "47.1", "548.4"],
  ["π0.5", "2 路，13 token，10 步 × 10", "17.1", "71.1", "36.4", "124.3", "—"],
  ["GR00T N1.7", "2 路，148 token，4 步 × 40", "15.5", "16.9", "39.6", "72.5", "537.5"],
  ["VLA-JEPA", "2 路，226 token，4 步 × 7", "15.2", "31.2", "6.8", "55.5", "542.8"],
];

function ModelsTab() {
  return (
    <Stack gap={14}>
      <Text tone="secondary">
        四个模型都是“视觉 → 前缀 → 去噪”三段，前缀只算一次，去噪按流匹配跑多步。蓝框是 GR00T N1.7 与 VLA-JEPA
        共用的部分：同一个视觉塔和同一套 LM 层代码，`gr00t.c` 里用 `jepa` 标志切换两者不同的地方。
      </Text>
      <ModelFlow rows={modelRows} />
      <Caption>每行下的耗时依次是视觉 / 前缀 / 去噪（vla-hip BF16，eager 分阶段计时）。</Caption>
      <H3>分阶段耗时与 vla.cpp CPU</H3>
      <Table
        headers={["模型", "形状", "视觉 ms", "前缀 ms", "去噪 ms", "端到端 ms", "vla.cpp CPU ms"]}
        rows={latencyRows}
        columnAlign={["left", "left", "right", "right", "right", "right", "right"]}
      />
      <Caption>
        来源：docs/smolvla.md、docs/pi05-comparison.md、docs/roofline.md。π0.5 的分阶段只有 10 步 × 10、13 token
        这个形状的数据，所以这一行和其他行形状不同。
      </Caption>
      <Callout tone="info" title="共同的数值约定">
        BF16 权重乘 BF16 激活（就近舍入），f32 累加；归一化、RoPE、softmax、注意力和残差流保持 f32；编解码用的小 MLP
        在 f32 上算。可选的 int8 只用于动作专家 / DiT 的 GEMM 权重（W8A16）。这些都跟 vla.cpp 的 CPU 路径对齐。
      </Callout>
    </Stack>
  );
}

/* ------------------------------------------------------------------ 4. evaluation & simulation */

const ladderRows = [
  ["内核单元测试", "tests/test_kernels.hip", "双精度 CPU 结果；同一求和顺序的变体", "相对误差在容差内；变体之间 0 differ", "make test"],
  ["数值门控", "tests/run_gate*.sh（4 个）", "vla.cpp CPU 生成的 ref.f32", "手臂 cos ≥ 0.9999、max|Δ| ≤ 3e-2；夹爪按模式；Graph 与 eager 逐位相同（π0.5：两次运行逐位相同）", "make test；任何数值改动"],
  ["逐位回归", "tests/bitwise.sh", "上一个构建的 52 个输出", "逐位相同", "声称逐位不变的改动"],
  ["噪声底", "bench/noise_floor.py", "录下的 LIBERO 请求上新版 / 旧版 / vla.cpp", "新版离 vla.cpp 不比旧版远，离旧版不比离 vla.cpp 远", "改变求和顺序的改动"],
  ["延迟", "bench/ab.sh · bench/bench.sh · bench/roofline/", "交替 A/B；vla-oracle 的 CPU 时间；roofline 下限", "3 轮中位数，每轮前 GPU 空闲 15 s", "写进台账的数字"],
  ["闭环", "bench/libero.sh", "vla-hip BF16 / int8 × 2 个种子；vla.cpp CPU 同一服务端；vla.cpp 官方", "4 个套件 × 200 回合的成功率", "新模型；数值改动之后"],
  ["视频", "bench/libero_video/", "同一场景、同一种子下的三个引擎", "按墙钟到达成功的时间", "展示"],
];

const gateNodes: NodeSpec[] = [
  { id: "g_in", x: 20, y: 50, w: 210, h: 50, lines: ["tests/gen_*.py", "每个模型 2–8 组输入"] },
  { id: "g_orc", x: 290, y: 10, w: 200, h: 50, lines: ["vla-oracle", "tools/oracle.c + vla.cpp CPU"], kind: "ext" },
  { id: "g_ref", x: 550, y: 10, w: 200, h: 50, lines: ["tests/data/*/ref.f32", "提交在仓库；REGEN=1 重新生成"], kind: "note" },
  { id: "g_hip", x: 290, y: 90, w: 200, h: 50, lines: ["vla-hip（BF16 / int8）", "Graph 和 eager 各跑一次"] },
  { id: "g_cmp", x: 810, y: 50, w: 170, h: 50, lines: ["tests/compare.py", "cos · max|Δ| · 夹爪"], kind: "accent" },
];

const gateEdges: EdgeSpec[] = [
  { pts: [[230, 68], [290, 35]] },
  { pts: [[230, 82], [290, 115]] },
  { pts: [[490, 35], [550, 35]] },
  { pts: [[750, 35], [810, 68]] },
  { pts: [[490, 115], [810, 82]] },
];

const loopNodes: NodeSpec[] = [
  {
    id: "drv",
    x: 270,
    y: 10,
    w: 520,
    h: 44,
    lines: ["bench/libero.sh", "起服务端 → 逐任务跑客户端 → 汇总成功率；ARCH · SUITE · LIBERO_PY"],
    kind: "accent",
  },
  { id: "sim", x: 20, y: 84, w: 200, h: 66, lines: ["LIBERO 仿真", "robosuite 1.4 · MuJoCo 2.3.2", "EGL 渲染"], kind: "ext" },
  { id: "client", x: 270, y: 84, w: 230, h: 66, lines: ["vla.cpp 客户端", "run_sim_client_direct.py", "提示词 · 归一化 · 回放 N 步"], kind: "ext" },
  { id: "server", x: 600, y: 84, w: 190, h: 66, lines: ["vla_hip_server.py", "解码图像 · 噪声（--seed）", "--record · --timing"] },
  { id: "hip", x: 830, y: 70, w: 150, h: 46, lines: ["vla_hip.Model", "libvla_hip.so · GPU"] },
  { id: "orc", x: 830, y: 128, w: 150, h: 44, lines: ["--oracle", "vla.cpp CPU 引擎"], kind: "ext", dashed: true },
  { id: "o_log", x: 270, y: 200, w: 230, h: 46, lines: ["client_task*.log · summary.txt", "成功率 → 文档表格"], kind: "note" },
  { id: "o_rec", x: 600, y: 200, w: 190, h: 46, lines: ["req_*.bin", "→ bench/noise_floor.py"], kind: "note" },
  { id: "o_tim", x: 830, y: 200, w: 150, h: 46, lines: ["timing.jsonl", "→ bench/libero_video"], kind: "note" },
];

const loopEdges: EdgeSpec[] = [
  { pts: [[390, 54], [390, 84]] },
  { pts: [[690, 54], [690, 84]] },
  { pts: [[220, 106], [270, 106]], label: "观测", lx: 245, ly: 102 },
  { pts: [[270, 130], [220, 130]], label: "动作", lx: 245, ly: 145 },
  { pts: [[500, 106], [600, 106]], label: "PredictRequest", lx: 550, ly: 102 },
  { pts: [[600, 130], [500, 130]], label: "PredictResponse", lx: 550, ly: 145 },
  { pts: [[790, 100], [830, 93]] },
  { pts: [[790, 134], [830, 150]], dashed: true },
  { pts: [[385, 150], [385, 200]] },
  { pts: [[695, 150], [695, 200]] },
  { pts: [[770, 150], [770, 186], [905, 186], [905, 200]] },
];

function EvalTab() {
  return (
    <Stack gap={14}>
      <Text tone="secondary">
        数值以 vla.cpp 的 CPU 引擎为基准，验证从下往上一层层加：内核 → 单次推理的动作块 → 与上一个构建逐位比较 →
        真实请求上的噪声底 → 延迟 → 仿真里的成功率。哪一层必须跑，取决于改动是否声称逐位不变。
      </Text>
      <H3>验证阶梯</H3>
      <Table headers={["层级", "工具", "和谁比", "判据", "什么时候跑"]} rows={ladderRows} />
      <H3>门控的数据流</H3>
      <Diagram id="gate" title="门控数据流" width={1000} height={150} nodes={gateNodes} edges={gateEdges} />
      <Caption>参考输出由 vla.cpp 的 CPU 构建生成并提交在 tests/data；vla-hip 每次 make test 都和它比。</Caption>
      <H3>LIBERO 闭环拓扑</H3>
      <Diagram
        id="loop"
        title="LIBERO 闭环拓扑"
        width={1000}
        height={256}
        nodes={loopNodes}
        edges={loopEdges}
        texts={[{ x: 550, y: 168, s: "ZeroMQ REQ/REP · vla.proto" }]}
      />
      <Caption>
        vla.cpp 的客户端原样使用：提示词、状态归一化、动作反归一化都在客户端，服务端只跑模型。--oracle 让 vla.cpp
        的 CPU 引擎走同一个服务端，所以对照组共享仿真器、渲染和客户端。
      </Caption>
      <Callout tone="neutral" title="客户端环境">
        GR00T N1.7、π0.5、SmolVLA 用 setup_libero.sh 建的 LIBERO 环境（transformers 4.51.3、torch 2.5.1）；VLA-JEPA
        的客户端要用 Qwen3-VL 处理器，用的是这个环境的副本（transformers 5.20.2、torch 2.9.1）。两者都在本机 .cache
        下，搭建命令在 bench/libero.sh 的头部。
      </Callout>
    </Stack>
  );
}

/* ------------------------------------------------------------------ 5. review notes */

const invariantRows = [
  ["前缀算一次，去噪跑多步", "前缀 K/V 或条件行常驻显存，步与步之间不回主机", "AGENTS.md Key constraints"],
  ["数值跟 vla.cpp CPU 对齐", "BF16 × BF16 → f32 累加；归一化、RoPE、softmax、注意力用 f32", "各模型文件头注释"],
  ["只用 vla.cpp / vrfai 的 GGUF", "不另造权重格式；打包只在加载时、在显存里做", "AGENTS.md Scope"],
  ["默认 BF16，int8 显式打开", "VLA_HIP_EXPERT_I8=1 只作用于动作专家 / DiT 的 GEMM 权重", "AGENTS.md Key constraints"],
  ["改动分两类", "逐位不变（bitwise.sh 52 个输出）；否则过门控、噪声底，必要时跑闭环", "AGENTS.md Build"],
  ["每个模型两张对比表", "推理延迟（vla.cpp CPU / BF16 / int8）和 LIBERO 闭环", "AGENTS.md Reporting a model"],
];

const reviewRows = [
  [
    "模型代码组织",
    "每个模型一个 1,110–1,488 行的文件；GR00T N1.7 与 VLA-JEPA 共用 gr00t.c，有 29 处 jepa 分支；dmalloc、up_f32、打包等加载辅助函数在三个文件里各写一份（5–6 个）",
    "src/smolvla.c · pi05.c · gr00t.c",
    "下一个模型是复制一份，还是先抽出共用的加载和 GEMM 分派层？",
  ],
  [
    "输出口径",
    "SmolVLA、π0.5 在引擎内反归一化，返回机器人单位；GR00T N1.7、VLA-JEPA 返回原始归一化动作块，由客户端反归一化",
    "smolvla.c action_std · pi05.c unnormalize_actions · gr00t.c get_dims",
    "沿用的是 vla.cpp 各架构的约定；调用方需要按模型区分",
  ],
  [
    "状态输入",
    "SmolVLA 在引擎内按均值 / 标准差归一化；π0.5 的状态由 Python 端的 Pi05Tokenizer 分桶后写进提示词；GR00T、VLA-JEPA 要求客户端先归一化",
    "smolvla.c upload_inputs · vla_hip.py",
    "同一个 predict 接口下，state 的含义随模型不同",
  ],
  [
    "错误处理",
    "src/*.c 里 55 处 exit(2) / exit(3)：HIP 错误、缺张量、形状不支持都直接结束进程",
    "CHECK_HIP 宏 · vla_hip.py 文档",
    "在服务端或机器人主进程里，一次错误就会带走整个进程",
  ],
  [
    "显存释放",
    "*_model_free 释放主机内存、stream 和 graph，不释放显存（注释：随进程释放，CLI 只加载一个模型）",
    "smol_model_free · pi05_model_free · gr00t_model_free",
    "长期运行的进程里反复加载模型会泄漏显存",
  ],
  [
    "并发与批处理",
    "每个模型一个非阻塞 stream、一套激活缓冲，一次一个观测；同一个模型不能并发调用（Pi05Policy 自己加锁）",
    "engine.c · vla_hip.py",
    "多机器人、多相机组要靠多进程或多个模型实例",
  ],
  [
    "HIP Graph",
    "SmolVLA 按视角数各缓存一张；GR00T / VLA-JEPA 只缓存最近一种几何（视角数、token 数），变了就重新捕获；π0.5 没有 Graph",
    "smolvla.c graph[V] · gr00t.c gkey",
    "提示长度常变时会反复捕获；这几个模型上 Graph 本身省不到 1 ms",
  ],
  [
    "配置方式",
    "公开的 opts 只有 3 项；另有 27 个 VLA_* 环境变量：模型级的在加载时读，vla_wmma.hip 的 16 个调优开关在进程内只读一次",
    "src/vla_hip.h · getenv",
    "部分行为不在 API 里，同一进程内也不能按模型分别设置",
  ],
  [
    "依赖",
    "hipBLAS 只在 SmolVLA、π0.5 的参考路径（VLA_HIP_BLAS=1）里用，但总是链接",
    "Makefile -lhipblas",
    "部署时多一个运行时库",
  ],
  [
    "硬件范围",
    "内核按 gfx11 的 wave32 WMMA 写，VLA_WAVE 在编译期确定；CDNA（MFMA、wave64）没有构建，也没测",
    "Makefile · AGENTS.md",
    "移植 CDNA 需要另写 MFMA 路径",
  ],
  [
    "数值基准",
    "门控参考 ref.f32 由本机的 vla.cpp CPU 构建（libvla.so）生成并提交；重新生成需要这个构建",
    "tools/oracle.c · run_gate*.sh",
    "vla.cpp 升级后要重新生成参考并复核门控",
  ],
  [
    "评估环境",
    "两套 LIBERO 客户端环境并存（transformers 4.51.3 和 5.20.2），都在 .cache 下，不进仓库",
    "bench/libero.sh 头部",
    "两套环境要分别维护",
  ],
];

function ReviewTab() {
  return (
    <Stack gap={14}>
      <Text tone="secondary">
        先列当前刻意遵守的约束，再列核实过的现状。后者每条都给了出处和一个可以讨论的问题，不代表一定要改。
      </Text>
      <H3>当前遵守的设计约束</H3>
      <Table headers={["约束", "具体做法", "写在哪里"]} rows={invariantRows} />
      <H3>可以重新审视的现状</H3>
      <Table headers={["方面", "现状", "出处", "可以讨论的问题"]} rows={reviewRows} striped />
      <Caption>依据：main @ 0211d0f 的源码；数字用 rg / wc 统计，2026-11-05。</Caption>
    </Stack>
  );
}

/* ------------------------------------------------------------------ page */

const TABS = [
  { id: "arch", label: "分层架构", Panel: ArchitectureTab },
  { id: "flow", label: "推理流程", Panel: FlowTab },
  { id: "models", label: "模型数据流", Panel: ModelsTab },
  { id: "eval", label: "评估与仿真", Panel: EvalTab },
  { id: "review", label: "审视要点", Panel: ReviewTab },
];

export default function VlaHipArchitecture() {
  const [tab, setTab] = useCanvasState<string>("tab", "arch");
  return (
    <Stack gap={16} style={{ padding: 4 }}>
      <Stack gap={4}>
        <H1>vla-hip.c 架构与工作流程</H1>
        <Text tone="tertiary" size="small">
          main @ 0211d0f · 2026-11-05 · 依据仓库源码整理（gfx1151，ROCm 7.2.1）。之后的变化：GR00T N1.7 / VLA-JEPA
          改为按输入形状缓存最近 8 个 HIP graph（bef8c69），前缀 GEMM 又快了一些（8b09f2e、510af76），当前数字见
          docs/roofline.md。
        </Text>
      </Stack>
      <Text>
        单进程、单模型、单 HIP stream 的 VLA 推理引擎：SmolVLA、π0.5、GR00T N1.7、VLA-JEPA 四个模型，接口层（C API、命令行、
        Python 绑定、vla.cpp 协议服务端）都收敛到 `libvla_hip.so`。评估层以 vla.cpp 的 CPU 引擎为基准，从内核单测一直到
        LIBERO 闭环。
      </Text>
      <Row gap={8} wrap>
        {TABS.map((x) => (
          <span key={x.id} data-tab-target={x.id}>
            <Pill active={tab === x.id} onClick={() => setTab(x.id)}>
              {x.label}
            </Pill>
          </span>
        ))}
      </Row>
      <Divider />
      {TABS.map((x) => (
        <div key={x.id} data-tab={x.id} data-title={x.label} style={{ display: tab === x.id ? "block" : "none" }}>
          <x.Panel />
        </div>
      ))}
    </Stack>
  );
}
