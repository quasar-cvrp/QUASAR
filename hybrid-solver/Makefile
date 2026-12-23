# ==============================================================================
# Compiler selection:
# By default, the Makefile uses g++. 
# To compile with a different compiler (e.g., clang++), you can:
#
# 1. Pass it as a command line argument:
#    make CXX=clang++
#
# 2. Set it as an environment variable:
#    export CXX=clang++
#    make
#
# 3. To go back to g++ (if exported):
#    make CXX=g++
# ==============================================================================
CXX ?= g++

# OS Detection
UNAME_S := $(shell uname -s)

# Base flags
BASE_CXXFLAGS = -std=c++17 -Wall -Wextra -Iinclude
OPT_FLAGS      = -O3 -ffast-math -march=native
DEBUG_FLAGS    = -g -DDEBUG -O0

# OpenMP Detection and Configuration
ifeq ($(UNAME_S),Darwin)
    # macOS Logic
    ifeq ($(findstring clang,$(CXX)),clang)
        # Clang on macOS requires Homebrew's libomp
        LIBOMP_PREFIX = $(shell brew --prefix libomp 2>/dev/null)
        ifneq ($(LIBOMP_PREFIX),)
            OMP_CXXFLAGS = -Xpreprocessor -fopenmp -I$(LIBOMP_PREFIX)/include
            OMP_LDFLAGS  = -L$(LIBOMP_PREFIX)/lib -lomp
        else
            $(warning libomp not found via brew. OpenMP might fail to compile.)
            OMP_CXXFLAGS = -fopenmp
            OMP_LDFLAGS  = -fopenmp
        endif
    else
        # GCC on macOS (e.g. from Homebrew)
        OMP_CXXFLAGS = -fopenmp
        OMP_LDFLAGS  = -fopenmp
    endif
else
    # Linux Logic (standard for both GCC and Clang)
    OMP_CXXFLAGS = -fopenmp
    OMP_LDFLAGS  = -fopenmp
endif

# Final Flags (default to optimized)
CXXFLAGS = $(BASE_CXXFLAGS) $(OPT_FLAGS) $(OMP_CXXFLAGS)
LDFLAGS  = $(OMP_LDFLAGS)

TARGET  = hybrid_tsp
SRCS    = src/main.cpp src/Solvers.cpp src/TSPProblem.cpp src/Utils.cpp src/QuantumAnnealing.cpp

all: $(TARGET)

$(TARGET): $(SRCS)
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDFLAGS)

clean:
	rm -f $(TARGET)

# Debug build: run 'make debug'
debug:
	$(MAKE) all CXXFLAGS="$(BASE_CXXFLAGS) $(DEBUG_FLAGS) $(OMP_CXXFLAGS)" LDFLAGS="$(OMP_LDFLAGS)"

.PHONY: all clean debug
