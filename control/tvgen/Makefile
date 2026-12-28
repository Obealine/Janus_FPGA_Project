ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
OUT := $(ROOT)/out
CXX ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra
CPPFLAGS ?= -I$(ROOT) -I$(ROOT)/app -I$(ROOT)/iq -I$(ROOT)/hal -I$(ROOT)/op/common
LDFLAGS ?=

# Complete host-side TVGen. Janus operators and GPLPU primitive backends are
# compiled into one registry so Janus schedules use the same IQ encoder and
# golden-data path as the original Llama project.
APP_SRCS := $(wildcard $(ROOT)/app/*.cpp)
IQ_SRCS := $(wildcard $(ROOT)/iq/*.cpp) $(wildcard $(ROOT)/iq/modules/*.cpp)
OP_SRCS := $(wildcard $(ROOT)/op/*/*.cpp)
SRCS := $(APP_SRCS) $(IQ_SRCS) $(OP_SRCS)

.PHONY: all clean list-sources

all: $(OUT)/janus_tvgen

$(OUT):
	@mkdir -p $(OUT)

$(OUT)/janus_tvgen: $(SRCS) | $(OUT)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(SRCS) $(LDFLAGS) -o $@
	@echo "[OK] Janus TVGen executable: $@"

list-sources:
	@printf '%s\n' $(SRCS)

clean:
	rm -rf $(OUT)
