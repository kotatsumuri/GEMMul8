#===============
# options
#===============
BACKEND  ?= auto
CUDA_PATH ?= /usr/local/cuda
HIP_PATH  ?= /opt/rocm
GPU_ARCH  ?= auto

#===============
# Auto-detect backend
#===============
ifeq ($(BACKEND),auto)
ifneq ($(shell command -v nvidia-smi 2>/dev/null),)
override BACKEND := cuda
else ifneq ($(shell command -v rocminfo 2>/dev/null),)
override BACKEND := hip
else ifneq ($(MAKECMDGOALS),clean)
$(error Neither NVIDIA (CUDA) nor AMD (ROCm) GPU environment detected!)
endif
endif

#===============
# CUDA setup
#===============
ifeq ($(BACKEND),cuda)

ifeq ($(GPU_ARCH),auto)
override GPU_ARCH := $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '.')
endif

export PATH             := $(CUDA_PATH)/bin:$(PATH)
export LD_LIBRARY_PATH  := $(CUDA_PATH)/lib64:$(LD_LIBRARY_PATH)

COMPILER := nvcc
FLAGS    := -std=c++20 -O3 -diag-suppress 177 -I../include -I../test/common
ARCH     := -gencode arch=compute_$(GPU_ARCH),code=sm_$(GPU_ARCH)
LIBS     := -lcublas -lcublasLt -lcudart -lcuda -lnvidia-ml -ldl ../lib/libgemmul8.a

endif

#===============
# HIP setup
#===============
ifeq ($(BACKEND),hip)

ifeq ($(GPU_ARCH),auto)
override GPU_ARCH := $(shell \
    if command -v amd-smi >/dev/null 2>&1; then \
        amd-smi static --asic --csv 2>/dev/null | grep -oE 'gfx[0-9]+[a-z]*' | head -n 1; \
    else \
        rocminfo 2>/dev/null | awk '/Name:[[:space:]]*gfx/ {print $$2; exit}'; \
    fi)
endif

export PATH             := $(HIP_PATH)/bin:$(PATH)
export LD_LIBRARY_PATH  := $(HIP_PATH)/lib:$(LD_LIBRARY_PATH)

COMPILER := hipcc
FLAGS    := -std=c++20 -O3 -I../include -I../test/common
FLAGS    += -ffp-contract=off
FLAGS    += -Wno-unused-result -Wno-unused-command-line-argument -Wno-unused-value
FLAGS    += -DOCML_BASIC_ROUNDED_OPERATIONS
ARCH     := --offload-arch=$(GPU_ARCH)
LIBS     := -lamd_smi -lamdhip64 -lhipblas -lhipblaslt -ldl -Wl,../lib/libgemmul8.a

endif

#===============
# Files
#===============
TARGETS := scaler_all_one_mat_test scaler_random_mat_test log2f_error_test
SRCS    := scaler_all_one_mat_test.cu scaler_random_mat_test.cu log2f_error_test.cu
OBJS    := $(SRCS:.cu=.o)
TEMPDIR ?= tmp
export TMPDIR := $(abspath $(TEMPDIR))

#===============
# Rules
#===============
.DEFAULT_GOAL := all
.PHONY: all clean

all: $(TARGETS)

$(TARGETS): %: %.o
	$(COMPILER) $(FLAGS) $(ARCH) $^ -o $@ $(LIBS)

$(OBJS): %.o: %.cu util.hpp | $(TEMPDIR)
	$(COMPILER) $(FLAGS) $(ARCH) -c $< -o $@

$(TEMPDIR):
	mkdir -p $(TEMPDIR)

clean:
	rm -f $(OBJS) $(TARGETS)
	rm -rf $(TEMPDIR)
