CXX      := g++
HAS_AVX2 := $(shell grep -m1 -o '\bavx2\b' /proc/cpuinfo 2>/dev/null)
HAS_FMA  := $(shell grep -m1 -o '\bfma\b' /proc/cpuinfo 2>/dev/null)
HAS_F16C := $(shell grep -m1 -o '\bf16c\b' /proc/cpuinfo 2>/dev/null)

SIMD_FLAGS :=
ifeq ($(HAS_AVX2)$(HAS_FMA)$(HAS_F16C),avx2fmaf16c)
    SIMD_FLAGS := -mavx2 -mfma -mf16c
endif

CXXFLAGS := -std=c++20 -O3 $(SIMD_FLAGS) -Wall -Wextra -Isrc
LDFLAGS  := -lsqlite3 -lpthread -llzma

BUILD_DIR  := build
OBJ_DIR    := $(BUILD_DIR)/obj
TEST_DIR   := $(BUILD_DIR)/tests
BIN        := $(BUILD_DIR)/yaver
POPUP_BIN  := $(BUILD_DIR)/yaver-popup
HAS_WEBKIT := $(shell pkg-config --exists gtk+-3.0 webkit2gtk-4.1 && echo 1)

POPUP_SRC := src/popup/popup_helper.cpp
ALL_SRCS  := $(shell find src -name '*.cpp' | sort)
MAIN_SRC  := src/main.cpp
LIB_SRCS  := $(filter-out $(MAIN_SRC) $(POPUP_SRC),$(ALL_SRCS))
LIB_OBJS  := $(patsubst src/%.cpp,$(OBJ_DIR)/%.o,$(LIB_SRCS))
MAIN_OBJ  := $(OBJ_DIR)/main.o

TEST_NAMES := test_inference_ml test_memory_tools test_tts_tui test_app_e2e \
    $(if $(wildcard tests/test_library04k.cpp),test_library04k) \
    $(if $(wildcard tests/test_compositional_compute.cpp),test_compositional_compute) \
    $(if $(wildcard tests/test_visual_teaching.cpp),test_visual_teaching) \
    $(if $(wildcard tests/test_eval_ablation.cpp),test_eval_ablation)

.PHONY: all test install clean

all: $(BIN) $(if $(HAS_WEBKIT),$(POPUP_BIN))

$(BIN): $(LIB_OBJS) $(MAIN_OBJ)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -o $@ $(LIB_OBJS) $(MAIN_OBJ) $(LDFLAGS)
	@strip --strip-unneeded $@ 2>/dev/null || true
	@printf "[YAVER] Built %s (SIMD: %s, stripped size: %s)\n" \
		"$@" "$(if $(SIMD_FLAGS),$(SIMD_FLAGS),scalar)" "$$(du -h $@ | cut -f1)"

ifneq ($(HAS_WEBKIT),)
WEBKIT_CFLAGS := $(shell pkg-config --cflags gtk+-3.0 webkit2gtk-4.1)
WEBKIT_LIBS   := $(shell pkg-config --libs gtk+-3.0 webkit2gtk-4.1)

$(POPUP_BIN): $(POPUP_SRC) src/popup/popup_protocol.hpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) -std=c++20 -O2 -Wall -Wextra -Isrc $(WEBKIT_CFLAGS) -o $@ $(POPUP_SRC) $(WEBKIT_LIBS)
	@strip --strip-unneeded $@ 2>/dev/null || true
	@printf "[YAVER] Built %s (WebKitGTK popup helper, stripped size: %s)\n" \
		"$@" "$$(du -h $@ | cut -f1)"
endif

$(OBJ_DIR)/%.o: src/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -MMD -MP -c $< -o $@

-include $(shell find $(OBJ_DIR) -name '*.d' 2>/dev/null)

test: $(LIB_OBJS)
	@mkdir -p $(TEST_DIR)
	@set -e; \
	for t in $(TEST_NAMES); do \
		echo "[TEST] Building $$t..."; \
		$(CXX) $(CXXFLAGS) -o $(TEST_DIR)/$$t tests/$$t.cpp $(LIB_OBJS) $(LDFLAGS); \
		echo "[TEST] Running $$t..."; \
		OMP_NUM_THREADS=4 $(TEST_DIR)/$$t; \
		rm -f $(TEST_DIR)/$$t; \
	done; \
	rmdir $(TEST_DIR) 2>/dev/null || true
	@echo "[TEST] All $(words $(TEST_NAMES)) test suites passed."

install: $(BIN) $(if $(HAS_WEBKIT),$(POPUP_BIN))
	./install_launcher.sh

clean:
	rm -rf $(BUILD_DIR)

.PHONY: bench
MODEL ?= $(firstword $(wildcard models/*.yvr))
bench: $(BUILD_DIR)/bench_runtime
	$(BUILD_DIR)/bench_runtime "$(MODEL)"

$(BUILD_DIR)/bench_runtime: tools/bench_runtime.cpp $(LIB_OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDFLAGS)

.PHONY: eval
eval: $(BUILD_DIR)/eval_suite
	$(BUILD_DIR)/eval_suite

$(BUILD_DIR)/eval_suite: tools/eval_suite.cpp $(LIB_OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDFLAGS)

.PHONY: test-terminal
test-terminal: $(BIN)
	python3 tests/test_terminal.py $(BIN)
