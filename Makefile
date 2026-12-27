CXX      := g++
HAS_AVX2 := $(shell grep -m1 -o '\bavx2\b' /proc/cpuinfo 2>/dev/null)
HAS_FMA  := $(shell grep -m1 -o '\bfma\b' /proc/cpuinfo 2>/dev/null)
HAS_F16C := $(shell grep -m1 -o '\bf16c\b' /proc/cpuinfo 2>/dev/null)

SIMD_FLAGS :=
ifeq ($(HAS_AVX2)$(HAS_FMA)$(HAS_F16C),avx2fmaf16c)
    SIMD_FLAGS := -mavx2 -mfma -mf16c
endif

CXXFLAGS := -std=c++20 -O3 $(SIMD_FLAGS) -fopenmp -Wall -Wextra -Isrc
LDFLAGS  := -lsqlite3 -lpthread -fopenmp

BUILD_DIR := build
OBJ_DIR   := $(BUILD_DIR)/obj
TEST_DIR  := $(BUILD_DIR)/tests
BIN       := $(BUILD_DIR)/yaver

ALL_SRCS := $(shell find src -name '*.cpp' | sort)
MAIN_SRC := src/main.cpp
LIB_SRCS := $(filter-out $(MAIN_SRC),$(ALL_SRCS))
LIB_OBJS := $(patsubst src/%.cpp,$(OBJ_DIR)/%.o,$(LIB_SRCS))
MAIN_OBJ := $(OBJ_DIR)/main.o

TEST_NAMES := test_inference_ml test_memory_tools test_tts_tui test_app_e2e

.PHONY: all test install clean

all: $(BIN)

$(BIN): $(LIB_OBJS) $(MAIN_OBJ)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -o $@ $(LIB_OBJS) $(MAIN_OBJ) $(LDFLAGS)
	@strip --strip-unneeded $@ 2>/dev/null || true
	@printf "[YAVER] Built %s (SIMD: %s, stripped size: %s)\n" \
		"$@" "$(if $(SIMD_FLAGS),$(SIMD_FLAGS),scalar)" "$$(du -h $@ | cut -f1)"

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
	@echo "[TEST] All 4 test suites passed."

install: $(BIN)
	./install_launcher.sh

clean:
	rm -rf $(BUILD_DIR)
