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
	kernels/vla_kernels.o kernels/vla_wmma.o

.PHONY: all clean oracle oracle-rocm test bench

all: vla-hip libvla_hip.so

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

src/%.o: src/%.c
	$(CC) $(CFLAGS) -c -o $@ $<

kernels/%.o: kernels/%.hip
	$(HIPCC) $(HIPFLAGS) -c -o $@ $<

tests/test_kernels.o: tests/test_kernels.hip
	$(HIPCC) $(HIPFLAGS) -c -o $@ $<

tests/test_kernels: tests/test_kernels.o kernels/vla_kernels.o kernels/vla_wmma.o
	$(HIPCC) -o $@ $^ $(LDLIBS)

test: vla-hip libvla_hip.so tests/test_kernels vla-oracle
	./tests/test_kernels
	./tests/run_gate.sh
	chmod +x tests/run_gate_pi05.sh tests/run_gate_gr00t.sh tests/run_gate_gr00t_sonic.sh tests/run_gate_vlajepa.sh \
		tests/run_gate_turbovla.sh tests/run_gate_vla_adapter.sh tests/run_gate_xr0.sh
	./tests/run_gate_pi05.sh
	./tests/run_gate_gr00t.sh
	./tests/run_gate_gr00t_sonic.sh
	./tests/run_gate_vlajepa.sh
	./tests/run_gate_turbovla.sh
	./tests/run_gate_vla_adapter.sh
	./tests/run_gate_xr0.sh

bench: vla-hip vla-oracle
	./bench/bench.sh

# Side load for bench/gr00t_sonic.py timing --keepalive; not part of all.
bench/gpu_keepalive: bench/gpu_keepalive.hip
	$(HIPCC) -std=c++17 -O2 -Wall --offload-arch=$(HIP_ARCH) -o $@ $<

clean:
	rm -f vla-hip vla-oracle vla-oracle-rocm libvla_hip.so tests/test_kernels src/*.o src/*.d kernels/*.o kernels/*.d tools/*.o \
		tests/*.o tests/*.d bench/gpu_keepalive

-include $(wildcard src/*.d kernels/*.d tests/*.d)
