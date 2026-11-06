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
  ["SmolVLA", "1", "10 steps × 50 actions, 113-token prefix", "267.7", "35.1", "32.8", "7.6× / 8.2×"],
  ["SmolVLA", "2", "10 steps × 50 actions, 177-token prefix", "548.4", "47.3", "44.5", "11.6× / 12.3×"],
  ["π0.5", "2", "10 steps × 50 actions, 50-token prompt", "1783", "133.7", "121.4", "13.3× / 14.7×"],
  ["GR00T N1.7", "2", "4 steps × 40 actions, 148 tokens", "537.5", "71.3", "60.1", "7.5× / 8.9×"],
  ["GR00T N1.7", "1", "4 steps × 40 actions, 82 tokens", "284.2", "61.8", "50.2", "4.6× / 5.7×"],
  ["VLA-JEPA", "2", "4 steps × 7 actions, 226 tokens", "542.8", "52.9", "51.7", "10.3× / 10.5×"],
  ["VLA-JEPA", "1", "4 steps × 7 actions, 160 tokens", "343.6", "37.3", "36.2", "9.2× / 9.5×"],
];

const pi05Rows = [
  [
    "13 tokens, 525 rows, 10 actions",
    "124.0 / 112.3",
    "FlashRT, run on this machine (same gfx1151, BF16)",
    "218.8",
    "vla-hip 1.76× faster",
    "checkpoint; the other side's timer includes pre- and postprocessing",
  ],
  [
    "13 tokens, 525 rows, 10 actions",
    "124.0 / 112.3",
    "FlashRT published · Jetson AGX Thor · FP8 / NVFP4",
    "40.7 / 20.3",
    "other side 3.0× / 6.1× faster",
    "hardware, precision, CUDA Graph; the OpenPI checkpoint's prompt has no state",
  ],
  [
    "task text, 10 actions",
    "124.0 / 112.3",
    "FlashRT published · RTX 5090 · FP8 / NVFP4",
    "13.1 / 8.75",
    "other side 9.5× / 14× faster",
    "as above",
  ],
  [
    "62 tokens, 574 rows, 10 actions",
    "127.1 / 113.8",
    "FlashRT on Thor (measured by VLA-HWBench) · FP16 / FP8 / NVFP4",
    "72.8 / 47.9 / 44.4",
    "other side 1.7× / 2.7× / 2.9× faster",
    "hardware, precision",
  ],
  [
    "144 tokens, 656 rows, 10 actions",
    "143.1 / 130.5",
    "FlashRT, run on this machine · BF16",
    "264.9",
    "vla-hip 1.85× faster",
    "checkpoint (same architecture); the other side's timer includes pre- and postprocessing",
  ],
  [
    "144 tokens, 656 rows, 50 actions",
    "149.5 / —",
    "FlashRT, run on this machine · BF16",
    "317.6",
    "vla-hip 2.1× faster",
    "as above",
  ],
  [
    "200 tokens, 712 rows, 10 actions",
    "152.6 / 140.8",
    "VLA-HWBench · LeRobot PyTorch · Halo · eager / torch.compile",
    "631 / 347",
    "vla-hip 4.1× / 2.3× faster (int8 2.5×)",
    "LeRobot pads and masks, vla-hip runs 200 real tokens (the same compute); the other side's timer adds 0.8 ms of host pre- and postprocessing",
  ],
  [
    "200 tokens, 712 rows, 10 actions",
    "152.6 / 140.8",
    "VLA-HWBench · LeRobot PyTorch · Thor · eager / torch.compile",
    "318 / 128",
    "vla-hip 2.1× faster / other side 1.2× faster",
    "cross-platform: different hardware",
  ],
  [
    "3 image slots, 200 tokens, 968 rows, 50 actions",
    "215.8 / 203.1",
    "VLA-HWBench · LeRobot PyTorch · Halo · eager / torch.compile",
    "781 / 442",
    "vla-hip 3.6× / 2.0× faster (int8 2.2×)",
    "the third slot repeats the first view; otherwise as above",
  ],
  [
    "3 image slots, 200 tokens, 968 rows, 50 actions",
    "215.8 / 203.1",
    "VLA-HWBench · LeRobot PyTorch · Thor · eager / torch.compile",
    "405 / 159",
    "vla-hip 1.9× faster / other side 1.4× faster",
    "cross-platform: different hardware",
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
  "vla-hip int8 expert · gfx1151",
  "FlashRT BF16 · gfx1151",
  "FlashRT FP8 · Thor",
  "FlashRT NVFP4 · Thor",
  "FlashRT FP8 · RTX 5090",
  "FlashRT NVFP4 · RTX 5090",
];

const sameShapeSeries = [
  { name: "p50 latency (ms)", data: [124.0, 112.3, 218.8, 40.7, 20.3, 13.1, 8.75] },
];

const smolRows = [
  ["eager (reference)", "140", "vla-hip 2.39× faster", "191", "vla-hip 3.27× faster"],
  ["torch.compile reduce-overhead", "109", "vla-hip 1.86× faster", "66.4", "vla-hip 1.14× faster (int8 1.18×)"],
  ["torch.compile max-autotune", "77.7", "vla-hip 1.33× faster (int8 1.38×)", "71.9", "vla-hip 1.23× faster"],
];

const grootRows = [
  ["VLA-HWBench · Halo · authors' PyTorch, eager", "297", "vla-hip 4.2× faster"],
  ["VLA-HWBench · Halo · torch.compile", "258", "vla-hip 3.6× faster (int8 DiT 4.3×)"],
  ["VLA-HWBench · Thor · FlashRT FP16", "80.7", "vla-hip BF16 1.13× faster"],
  ["VLA-HWBench · Thor · FlashRT FP8", "60.9", "vla-hip int8 DiT about equal (1.01× faster)"],
  ["VLA-HWBench · Thor · FlashRT NVFP4", "45.6", "other side 1.3× faster (than int8 DiT)"],
];

const sonicRows = [
  ["BF16, 4 steps, idle GPU, p50", "123 (287 before optimization)", "61.4 (engine); 62.4 (observation to action)", "vla-hip 2.0× faster"],
  ["BF16, 4 steps, 5 Hz closed loop, p50 (p99)", "123 (124)", "64.6 (65.6)", "vla-hip 1.9× faster"],
  ["BF16, 4 steps, 5 Hz closed loop for 30 minutes, p50 (p99)", "123 (177)", "64.7 (66.0), 9,000 calls", "vla-hip 1.9× faster (p99 2.7×)"],
  ["int8 DiT FFN, 2 steps, idle GPU, p50", "81", "38.0 (engine; int8 for the whole DiT 36.0)", "vla-hip 2.1× faster"],
  ["int8 DiT FFN, 2 steps, 5 Hz closed loop, p50 (p99)", "81 (118)", "40.9 (41.6)", "vla-hip 2.0× faster"],
  ["Open-loop motion-token MSE / share on the recorded grid point", "0.0022–0.0027 / ~71%", "0.00242 / 0.00269, 71.4% / 70.9%", "same"],
];

const sonicTones: Array<"success" | undefined> = ["success", "success", "success", "success", "success", undefined];

export default function VlaHipPerformance20261105En() {
  return (
    <Stack gap={20}>
      <Stack gap={6}>
        <H1>vla-hip: current performance and the platforms it is compared with (2026-11-05)</H1>
        <Text tone="secondary" size="small">
          This machine: Strix Halo (Ryzen AI Max+ 395, Radeon 8060S, gfx1151), ROCm 7.2.1. vla-hip measured on 5862f02 with bench/ab.sh: the GPU idles for 15 s before each run, no other process has /dev/kfd open, median of 3 runs. SmolVLA, GR00T N1.7 and VLA-JEPA: p50 of 30 HIP graph replays; π0.5 has no graph path yet: p50 of 50 eagerly launched calls. The vla.cpp CPU column reuses earlier measurements (vla-oracle --bench 5, 16 threads). Numbers for other platforms come from their published results or from the FlashRT project's own run on this machine; none was remeasured here. Revised 2026-11-06: adds GR00T N1.7 on the GEAR-SONIC checkpoint against the PyTorch ROCm baseline; the v0.2.0 release assets are the version before this revision.
        </Text>
      </Stack>

      <Row gap={32} wrap>
        <Stat value="47.3 ms" label="SmolVLA, 2 cameras; vla.cpp CPU 548 ms, 11.6× faster" />
        <Stat value="133.7 ms" label="π0.5, 10 steps × 50 actions; CPU 1783 ms, 13.3× faster" />
        <Stat value="71.3 ms" label="GR00T N1.7, 2 cameras; CPU 537 ms, 7.5× faster" />
        <Stat value="52.9 ms" label="VLA-JEPA, 2 cameras; CPU 543 ms, 10.3× faster" />
      </Row>

      <Callout tone="info" title="How to read the comparisons">
        Every comparison reruns the other side's work: the same number of image slots, prompt tokens (padding included), denoising steps and action-chunk length. What still differs (hardware, precision, checkpoint, timer boundaries, statistic) is listed at the end of each row. Comparisons on the same gfx1151 chip (FlashRT's run on this machine, VLA-HWBench's Halo numbers, the PyTorch ROCm baseline) compare implementations; Thor and RTX 5090 compare platforms, hardware and precision included. The full method is in vla-hip.c's docs/pi05-comparison.md, section "Matching the work".
      </Callout>

      <H2>Four models: vla-hip against vla.cpp's CPU engine (same machine, same inputs)</H2>
      <Table
        headers={["Model", "Cameras", "Work", "vla.cpp CPU (ms)", "vla-hip BF16 (ms)", "vla-hip int8 (ms)", "Speedup, BF16 / int8"]}
        rows={cpuRows}
        columnAlign={["left", "right", "left", "right", "right", "right", "right"]}
      />
      <Text tone="tertiary" size="small">
        int8 is the opt-in W8A16 (VLA_HIP_EXPERT_I8=1): action-expert weights for SmolVLA and π0.5, DiT weights for GR00T N1.7 and VLA-JEPA; activations stay BF16. vla.cpp's CPU times vary by up to ~15% between sessions; the GR00T N1.7 and VLA-JEPA CPU numbers are from 2026-11-05. VLA-JEPA has no external GPU numbers and is compared with vla.cpp's CPU engine only.
      </Text>

      <Divider />

      <H2>π0.5: other platforms on the same work (10 denoising steps)</H2>
      <Grid columns="2fr 3fr" gap={24} align="start">
        <Stack gap={8}>
          <H3>p50 latency at the same shape (13 tokens, 10 steps × 10 actions, ms)</H3>
          <BarChart
            categories={sameShapeCategories}
            series={sameShapeSeries}
            horizontal
            valueSuffix=" ms"
            height={260}
          />
          <Text tone="tertiary" size="small">
            Sources: vla-hip measured on this machine on 2026-11-05; FlashRT gfx1151 is the FlashRT project's run on this machine on 2026-10-22 (baaf5398); Thor and RTX 5090 are FlashRT's published numbers (RTX 5090 with a fixed task-text prompt).
          </Text>
        </Stack>
        <Stack gap={8}>
          <H3>Comparison table (vla-hip column: BF16 / int8 expert, ms)</H3>
          <Table
            headers={["Work (prompt / prefix rows / actions)", "vla-hip", "Other side", "Other side (ms)", "Comparison", "What still differs"]}
            rows={pi05Rows}
            columnAlign={["left", "right", "left", "right", "left", "left"]}
            rowTone={pi05Tones}
          />
          <Text tone="tertiary" size="small">
            Prefix rows = 256 × image slots + prompt tokens. The prefix GEMMs work on 64- or 96-row tiles, so 13 to 62 tokens (525–574 rows) all fill 576 rows and cost about the same; 144 tokens add one or two tiles. Green rows: vla-hip is faster.
          </Text>
        </Stack>
      </Grid>

      <Divider />

      <Grid columns="1fr 1fr" gap={24} align="start">
        <Stack gap={8}>
          <H2>SmolVLA against VLA-HWBench (LeRobot PyTorch)</H2>
          <Text tone="secondary" size="small">
            Same work: 3 cameras, LeRobot's padded 48-token prompt, 50 actions, 10 denoising steps. vla-hip takes 58.5 ms (BF16) and 56.1 ms (int8 expert).
          </Text>
          <Table
            headers={["VLA-HWBench configuration", "Halo (ms)", "vla-hip vs Halo", "Thor (ms)", "vla-hip vs Thor"]}
            rows={smolRows}
            columnAlign={["left", "right", "left", "right", "left"]}
          />
          <Text tone="tertiary" size="small">
            The third camera repeats the first view. VLA-HWBench times from the host observation to the host action chunk, including ~0.7 ms of CPU preprocessing; vla-hip's timer wraps vla_hip_predict and leaves that out.
          </Text>
        </Stack>
        <Stack gap={8}>
          <H2>GR00T N1.7 against VLA-HWBench</H2>
          <Text tone="secondary" size="small">
            vla-hip takes 71.3 ms (BF16) and 60.1 ms (int8 DiT) with 2 cameras, 148 tokens, 4 denoising steps and 40 actions.
          </Text>
          <Table
            headers={["Other side", "Latency (ms)", "Comparison"]}
            rows={grootRows}
            columnAlign={["left", "right", "left"]}
          />
          <Text tone="tertiary" size="small">
            The work is not quite the same: VLA-HWBench runs 16 actions (17 DiT rows per step), vla-hip the GGUF's 40 actions (41 rows), so vla-hip does more denoising work. By stage, VLA-HWBench's Halo torch.compile takes 99.5 ms for vision, 49.8 ms for prefill and 24.2 ms per step; vla-hip 15.3, 15.8 and 9.9 ms (int8 DiT 7.1 ms per step).
          </Text>
        </Stack>
      </Grid>

      <Divider />

      <Stack gap={20} style={{ breakBefore: "page" }}>
        <H2>GR00T N1.7 on the GEAR-SONIC checkpoint: against the PyTorch ROCm baseline (PyTorch on the same chip model)</H2>
        <Text tone="secondary" size="small">
          The PyTorch ROCm baseline runs wsagi/GR00T-N1.7-G1-SONIC-BonesSeed-V2 for the Unitree G1 in PyTorch (ROCm 7.2.4) on the same chip model. vla-hip runs the same checkpoint, converted to GGUF with vla.cpp's converter, on frames of its training data: one 640×480 ego view, 8 prompts, Isaac-GR00T 3df8b38's eval preprocessing; 4 denoising steps, 40 actions, 78 output dims (a 64-dim motion token and 7 per hand).
        </Text>
        <Grid columns="3fr 2fr" gap={24} align="start">
          <Stack gap={8}>
            <H3>Latency and accuracy under the same constraints (ms)</H3>
            <Table
              headers={["Configuration", "the PyTorch ROCm baseline (PyTorch)", "vla-hip", "Comparison"]}
              rows={sonicRows}
              columnAlign={["left", "right", "right", "left"]}
              rowTone={sonicTones}
            />
            <Text tone="tertiary" size="small">
              "Engine" is vla_hip_predict itself (bench/ab.sh, HIP graph p50); "observation to action" runs from the raw frame to unnormalized actions, preprocessing included, the span the PyTorch ROCm baseline times. The closed-loop rows run next to a rebuilt closed loop's load (bench/gr00t_sonic_loop.py): the bus process steps MuJoCo's G1 at 1 kHz on core 15, the WBC process runs the GEAR-SONIC decoder at 50 Hz on core 14 (ONNX Runtime, CPU), and the VLA process on cores 0–7 renders the pelvis camera with EGL before each inference. int8 covers the DiT FFN weights only (VLA_HIP_GR00T_I8_FFN=1), the PyTorch ROCm baseline's int8 scope; open-loop accuracy is BF16, 4 steps, two noise seeds. Green rows: vla-hip is faster.
            </Text>
          </Stack>
          <Stack gap={8}>
            <H3>What the runs showed</H3>
            <Text size="small">
              Paced calls: at 5 Hz a call takes about 2.5 ms longer than back to back, because the GPU idles between calls. Rendering a frame on the GPU just before the inference (as the PyTorch ROCm baseline's VLA does), or a separate process keeping the GPU busy, wins most of it back; keeping CPU cores busy makes it slower.
            </Text>
            <Text size="small">
              Long run: over 30 minutes and 9,000 calls, p99 sits 1.3 ms above p50 and the slowest call takes 75.6 ms; the WBC missed none of its 90,005 ticks meanwhile.
            </Text>
            <Text size="small">
              Against vla.cpp's CPU engine: one frame per prompt, all 78 dims; BF16, int8 DiT and int8 FFN only all pass the gate.
            </Text>
            <H3>What still differs</H3>
            <Text size="small">
              ROCm 7.2.4 and a PREEMPT_RT 6.18 kernel need sudo and a reboot; this machine still runs ROCm 7.2.1 on the stock kernel. SCHED_FIFO and PM QoS need root. The PyTorch ROCm baseline's closed-loop code is not public; the load is rebuilt from public parts at its rates and on its cores.
            </Text>
          </Stack>
        </Grid>
      </Stack>

      <Text tone="tertiary" size="small">
        Sources: vla-hip.c's README, docs/smolvla.md, docs/pi05.md, docs/pi05-comparison.md and docs/roofline.md (commits 3f35829, ececb8c), and for the GEAR-SONIC checkpoint docs/gr00t-sonic.md (measured 2026-11-05 on commits d784211, ac29a20, 7a744a3); the PyTorch ROCm baseline v0.5's latency and accuracy tables; VLA-HWBench: arXiv 2610.34717v2, Tables 3, 7, 9, 12, 14 and 15; FlashRT: its README and documents such as docs/thor/pi05.md, and the FlashRT project's result files from this machine (results/gfx1151_pi05_20261022/).
      </Text>
    </Stack>
  );
}
