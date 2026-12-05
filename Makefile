HIPCC := hipcc
CC := gcc
ROCM_PATH ?= /opt/rocm

# No hardware probe. Pass HIP_ARCH to match the GPU you are building for:
#   gfx1151  Strix Halo (RDNA 3.5, wave32)
#   gfx90a   MI210 / MI250X (CDNA2, wave64)
#   gfx942   MI300X (CDNA3, wave64)
ifneq ($(MAKECMDGOALS),clean)
  ifndef HIP_ARCH
    $(error HIP_ARCH is required. Supported: gfx1151 (Strix Halo), gfx90a (MI210/MI250X), gfx942 (MI300X). Example: make HIP_ARCH=gfx1151)
  endif
endif

ifneq ($(filter gfx11% gfx12%,$(HIP_ARCH)),)
  VLA_WAVE := 32
else
  VLA_WAVE := 64
endif

# vla.cpp CPU build that provides libvla.so for the numeric oracle, and a ROCm/HIP build of
# vla.cpp (-DGGML_HIP=ON) for bench/vlacpp.sh's comparison with vla.cpp's own GPU backend.
VLA_CPP_DIR        ?= /home/amd/Repo/vla.cpp
VLA_CPP_BUILD      ?= $(VLA_CPP_DIR)/build-cpu
VLA_CPP_ROCM_BUILD ?= $(VLA_CPP_DIR)/build-rocm

# -fPIC everywhere: the same objects link vla-hip and libvla_hip.so (python/vla_hip.py)
CFLAGS := -std=c11 -O3 -fPIC -MMD -MP -Wall -Wextra -Wshadow -D_GNU_SOURCE \
	-D__HIP_PLATFORM_AMD__ -Isrc -Ikernels -I$(ROCM_PATH)/include
HIPFLAGS := -std=c++17 -O3 -fPIC -MMD -MP -Wall -Isrc -Ikernels \
	-DVLA_WAVE=$(VLA_WAVE) --offload-arch=$(HIP_ARCH)
LDLIBS := -L$(ROCM_PATH)/lib -lamdhip64 -lhipblas -lm -pthread

LIB_OBJ := src/gguf.o src/io.o src/engine.o src/smolvla.o src/pi05.o src/gr00t.o src/turbovla.o src/vla_adapter.o src/xr0.o \
	src/lingbot_vla2.o src/xvla.o kernels/vla_kernels.o kernels/vla_wmma.o

# LingBot-VA (world-action model): its own graph family and kernels (kernels/wam.hip).
WAM_OBJ := src/lingbot.o src/lingbot_vae.o src/lingbot_t5.o kernels/wam.o

.PHONY: all clean oracle oracle-rocm xr0-oracle xvla-oracle test bench

all: vla-hip libvla_hip.so lingbot-hip

lingbot-hip: src/lingbot_cli.o src/gguf.o $(WAM_OBJ)
	$(HIPCC) -o $@ $^ $(LDLIBS)

# python/lingbot_vae.py binds the VAE encoder (and the transformer) through ctypes.
liblingbot_hip.so: src/gguf.o $(WAM_OBJ)
	$(HIPCC) -shared -o $@ $^ $(LDLIBS)

vla-hip: src/vla_cli.o $(LIB_OBJ)
	$(HIPCC) -o $@ $^ $(LDLIBS)

libvla_hip.so: $(LIB_OBJ)
	$(HIPCC) -shared -o $@ $^ $(LDLIBS)

oracle: vla-oracle

vla-oracle: tools/oracle.c src/io.c
	$(CC) -std=c11 -O2 -Wall -D_GNU_SOURCE -Isrc -I$(VLA_CPP_DIR)/include -o $@ $^ \
		-L$(VLA_CPP_BUILD) -Wl,-rpath,$(VLA_CPP_BUILD) -Wl,-rpath,$(VLA_CPP_BUILD)/bin -lvla -lm

oracle-rocm: vla-oracle-rocm

vla-oracle-rocm: tools/oracle.c src/io.c
	$(CC) -std=c11 -O2 -Wall -D_GNU_SOURCE -Isrc -I$(VLA_CPP_DIR)/include -o $@ $^ \
		-L$(VLA_CPP_ROCM_BUILD) -Wl,-rpath,$(VLA_CPP_ROCM_BUILD) -Wl,-rpath,$(VLA_CPP_ROCM_BUILD)/bin -lvla -lm

# Embodied.cpp's CPU build (-DMODEL_BUILD_VLA_XR0=ON) is the reference for models vla.cpp lacks;
# libxr0_oracle.so is tools/xr0_oracle.cpp over its C++ API, for python/xr0_oracle.py.
EMBODIED_DIR   ?= /home/amd/Repo/Embodied.cpp
EMBODIED_BUILD ?= $(EMBODIED_DIR)/build-cpu

xr0-oracle: libxr0_oracle.so

libxr0_oracle.so: tools/xr0_oracle.cpp
	g++ -std=c++17 -O2 -fPIC -shared -Wall -I$(EMBODIED_DIR) -I$(EMBODIED_DIR)/runtime -o $@ $< \
		-L$(EMBODIED_BUILD) -Wl,-rpath,$(EMBODIED_BUILD) -Wl,-rpath,$(EMBODIED_BUILD)/bin -lvla_core

# libxvla_oracle.so is tools/xvla_oracle.cpp, for python/xvla_oracle.py; a build
# of Embodied.cpp with X-VLA (its xvla-parity's build directory).
EMBODIED_XVLA_BUILD ?= $(EMBODIED_DIR)/build-xvla-cpu

xvla-oracle: libxvla_oracle.so

libxvla_oracle.so: tools/xvla_oracle.cpp
	g++ -std=c++17 -O2 -fPIC -shared -Wall -I$(EMBODIED_DIR) -I$(EMBODIED_DIR)/runtime -o $@ $< \
		-L$(EMBODIED_XVLA_BUILD) -Wl,-rpath,$(EMBODIED_XVLA_BUILD) -Wl,-rpath,$(EMBODIED_XVLA_BUILD)/bin -lvla_core

src/%.o: src/%.c
	$(CC) $(CFLAGS) -c -o $@ $<

kernels/%.o: kernels/%.hip
	$(HIPCC) $(HIPFLAGS) -c -o $@ $<

tests/bench_wam_gemm.o: tests/bench_wam_gemm.hip
	$(HIPCC) $(HIPFLAGS) -c -o $@ $<

tests/bench_wam_gemm: tests/bench_wam_gemm.o kernels/wam.o
	$(HIPCC) -o $@ $^ $(LDLIBS)

tests/test_wam_attn.o: tests/test_wam_attn.hip
	$(HIPCC) $(HIPFLAGS) -c -o $@ $<

tests/test_wam_attn: tests/test_wam_attn.o kernels/wam.o
	$(HIPCC) -o $@ $^ $(LDLIBS)

tests/test_kernels.o: tests/test_kernels.hip
	$(HIPCC) $(HIPFLAGS) -c -o $@ $<

tests/test_kernels: tests/test_kernels.o kernels/vla_kernels.o kernels/vla_wmma.o
	$(HIPCC) -o $@ $^ $(LDLIBS)

test: vla-hip libvla_hip.so tests/test_kernels tests/test_wam_attn vla-oracle lingbot-hip liblingbot_hip.so
	./tests/test_kernels
	./tests/run_gate.sh
	chmod +x tests/run_gate_pi05.sh tests/run_gate_gr00t.sh tests/run_gate_gr00t_sonic.sh tests/run_gate_vlajepa.sh \
		tests/run_gate_turbovla.sh tests/run_gate_vla_adapter.sh tests/run_gate_xr0.sh tests/run_gate_xr1.sh \
		tests/run_gate_lingbot_vla2.sh tests/run_gate_xvla.sh
	./tests/run_gate_pi05.sh
	./tests/run_gate_gr00t.sh
	./tests/run_gate_gr00t_sonic.sh
	./tests/run_gate_vlajepa.sh
	./tests/run_gate_turbovla.sh
	./tests/run_gate_vla_adapter.sh
	./tests/run_gate_xr0.sh
	./tests/run_gate_xr1.sh
	./tests/run_gate_lingbot_vla2.sh
	./tests/run_gate_xvla.sh
	./tests/test_wam_attn
	chmod +x tests/run_gate_lingbot.sh tests/run_gate_lingbot_vae.sh tests/run_gate_lingbot_t5.sh
	./tests/run_gate_lingbot.sh
	VLA_HIP_EXPERT_I8=1 ./tests/run_gate_lingbot.sh
	./tests/run_gate_lingbot_vae.sh
	./tests/run_gate_lingbot_t5.sh

bench: vla-hip vla-oracle
	./bench/bench.sh

# Side load for bench/gr00t_sonic.py timing --keepalive; not part of all.
bench/gpu_keepalive: bench/gpu_keepalive.hip
	$(HIPCC) -std=c++17 -O2 -Wall --offload-arch=$(HIP_ARCH) -o $@ $<

clean:
	rm -f vla-hip lingbot-hip vla-oracle vla-oracle-rocm libvla_hip.so liblingbot_hip.so libxr0_oracle.so libxvla_oracle.so tests/test_kernels tests/bench_wam_gemm tests/test_wam_attn tests/test_wam_attn.o src/*.o src/*.d kernels/*.o kernels/*.d tools/*.o \
		tests/*.o tests/*.d bench/gpu_keepalive

-include $(wildcard src/*.d kernels/*.d tests/*.d)
