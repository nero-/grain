CXX := clang++
CXXFLAGS := -std=c++20 -fobjc-arc -O2 -Wall -Wextra -Werror -Iinclude -Iharness
LDFLAGS := -framework Metal -framework Foundation

BUILD_DIR := build
COMMON_SRC := harness/grain_metal4.mm
COMMON_HDR := harness/grain_metal4.h harness/grain_ref.h harness/grain_m1_gate.h \
	harness/grain_m2_gate.h harness/grain_m2_w4_gate.h harness/grain_m3_gate.h \
	harness/grain_w2a_gate.h \
	include/grain/common.h include/grain/packed_numeric.h \
	include/grain/abi/linear.h include/grain/abi/norm_rope.h \
	include/grain/abi/attention.h include/grain/abi/state.h \
	include/grain/abi/sampling.h include/grain/abi/moe.h \
	include/grain/abi/hybrid_sidecar.h include/grain/abi/m3_spec_loop.h

.PHONY: all clean gate smoke-bw smoke-roofline smoke-w1 smoke-w2 smoke-w3 smoke-w4 smoke-m3

all: $(BUILD_DIR)/grain_gate $(BUILD_DIR)/m0_bandwidth $(BUILD_DIR)/m0_matmul_roofline $(BUILD_DIR)/w1_pqa8_roofline $(BUILD_DIR)/w2_4o6kv_bench $(BUILD_DIR)/w3_moe_roofline $(BUILD_DIR)/w4_hybrid_sidecar_bench $(BUILD_DIR)/m3_spec_loop_bench

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/grain_gate: harness/grain_gate.mm $(COMMON_SRC) $(COMMON_HDR) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) harness/grain_gate.mm $(COMMON_SRC) $(LDFLAGS) -o $@

$(BUILD_DIR)/m0_bandwidth: benchmarks/m0_bandwidth.mm $(COMMON_SRC) $(COMMON_HDR) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) benchmarks/m0_bandwidth.mm $(COMMON_SRC) $(LDFLAGS) -o $@

$(BUILD_DIR)/m0_matmul_roofline: benchmarks/m0_matmul_roofline.mm $(COMMON_SRC) $(COMMON_HDR) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) benchmarks/m0_matmul_roofline.mm $(COMMON_SRC) $(LDFLAGS) -o $@

$(BUILD_DIR)/w1_pqa8_roofline: benchmarks/w1_pqa8_roofline.mm $(COMMON_SRC) $(COMMON_HDR) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) benchmarks/w1_pqa8_roofline.mm $(COMMON_SRC) $(LDFLAGS) -o $@

$(BUILD_DIR)/w2_4o6kv_bench: benchmarks/w2_4o6kv_bench.mm $(COMMON_SRC) $(COMMON_HDR) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) benchmarks/w2_4o6kv_bench.mm $(COMMON_SRC) $(LDFLAGS) -o $@

$(BUILD_DIR)/w3_moe_roofline: benchmarks/w3_moe_roofline.mm $(COMMON_SRC) $(COMMON_HDR) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) benchmarks/w3_moe_roofline.mm $(COMMON_SRC) $(LDFLAGS) -o $@

$(BUILD_DIR)/w4_hybrid_sidecar_bench: benchmarks/w4_hybrid_sidecar_bench.mm $(COMMON_SRC) $(COMMON_HDR) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) benchmarks/w4_hybrid_sidecar_bench.mm $(COMMON_SRC) $(LDFLAGS) -o $@

$(BUILD_DIR)/m3_spec_loop_bench: benchmarks/m3_spec_loop_bench.mm $(COMMON_SRC) $(COMMON_HDR) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) benchmarks/m3_spec_loop_bench.mm $(COMMON_SRC) $(LDFLAGS) -o $@

gate: $(BUILD_DIR)/grain_gate
	./$(BUILD_DIR)/grain_gate

smoke-bw: $(BUILD_DIR)/m0_bandwidth
	./$(BUILD_DIR)/m0_bandwidth --sizes 64 --warmup 2 --iters 5

smoke-roofline: $(BUILD_DIR)/m0_matmul_roofline
	./$(BUILD_DIR)/m0_matmul_roofline --quick

smoke-w1: $(BUILD_DIR)/w1_pqa8_roofline
	./$(BUILD_DIR)/w1_pqa8_roofline --quick

smoke-w2: $(BUILD_DIR)/w2_4o6kv_bench
	./$(BUILD_DIR)/w2_4o6kv_bench --quick

smoke-w3: $(BUILD_DIR)/w3_moe_roofline
	./$(BUILD_DIR)/w3_moe_roofline --quick

smoke-w4: $(BUILD_DIR)/w4_hybrid_sidecar_bench
	./$(BUILD_DIR)/w4_hybrid_sidecar_bench --quick

smoke-m3: $(BUILD_DIR)/m3_spec_loop_bench
	./$(BUILD_DIR)/m3_spec_loop_bench --quick

clean:
	rm -rf $(BUILD_DIR)
