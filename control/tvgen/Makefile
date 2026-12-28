ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
OUT := $(ROOT)/out
CXX ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -I$(ROOT)/app

OP_SRCS := $(wildcard $(ROOT)/op/janus_*/*.cpp)
SRCS := $(ROOT)/app/app_json_parser.cpp \
        $(ROOT)/app/fp16_utils.cpp \
        $(OP_SRCS)

.PHONY: all clean
all: $(OUT)/janus_tvgen_objects

$(OUT):
	@mkdir -p $(OUT)

$(OUT)/janus_tvgen_objects: $(SRCS) | $(OUT)
	$(CXX) $(CXXFLAGS) -c $(SRCS)
	@echo "[OK] Janus standalone control sources compile"
	@touch $@

clean:
	rm -rf $(OUT) *.o
