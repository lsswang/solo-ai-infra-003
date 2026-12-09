# 配电房采集验收程序 —— 原生构建入口
# 产物：
#   build/libacq_kernel.so        Python ctypes 调用的 C++ 共享库
#   build/acq_native_selftest      原生内核独立自检可执行文件
# 仅依赖系统 g++/make，无需联网、无需第三方库。
PYTHON ?= python3
CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -Wpedantic -fPIC -DNDEBUG
ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
BUILD := $(ROOT)/build
NATIVE := $(ROOT)/native
LIB := $(BUILD)/libacq_kernel.so
KERNEL_OBJ := $(BUILD)/acq_kernel.o
SELFTEST := $(BUILD)/acq_native_selftest

.PHONY: all native selftest run-selftest build-py numerics bench replay accept clean

all: native selftest

$(BUILD):
	mkdir -p $(BUILD)

$(KERNEL_OBJ): $(NATIVE)/acq_kernel.cpp $(NATIVE)/acq_kernel.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $(NATIVE)/acq_kernel.cpp -o $@

$(LIB): $(KERNEL_OBJ)
	$(CXX) -shared $(KERNEL_OBJ) -o $@

$(SELFTEST): $(NATIVE)/selftest.cpp $(KERNEL_OBJ) $(NATIVE)/acq_kernel.h
	$(CXX) $(CXXFLAGS) $(NATIVE)/selftest.cpp $(KERNEL_OBJ) -o $@

# 真实原生构建（共享库 + 自检程序）
native: $(LIB)
selftest: $(SELFTEST)

run-selftest: $(SELFTEST)
	$(SELFTEST)

# Python 上层阶段（会按需确保原生库已构建）
build-py: native
	$(PYTHON) -m acq.cli build

numerics: native
	$(PYTHON) -m acq.cli numerics

bench: native
	$(PYTHON) -m acq.cli bench

# 一键完整验收：构建 -> 自检 -> 数值对照 -> 基准 -> 回执重放 -> 汇总
accept: native
	bash $(ROOT)/scripts/run_acceptance.sh

clean:
	rm -rf $(BUILD)

.PHONY: force
force:
