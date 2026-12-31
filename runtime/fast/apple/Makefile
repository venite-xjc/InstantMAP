CXX := xcrun clang++
CXXFLAGS := -O3 -std=c++17 -fobjc-arc -Wall -Wextra -ffp-contract=off
LINK := -framework Foundation -framework Metal
OUT := build/libinstantmap_apple.dylib
SOURCES := matcher.mm sift.mm verify.mm images.mm
PYTHON ?= python3

.PHONY: all
all: $(OUT) build/selection.py

build/selection.py: build_policy.py ../gpu/pipeline.py ../gpu/engine.py ../gpu/geometry9.py ../gpu/verify9.cu ../gpu/verify.cu ../gpu/shared_rgb.py ../gpu/sfm10.py
	"$(PYTHON)" build_policy.py

$(OUT): $(SOURCES) backend.hpp build/selection.py
	mkdir -p build
	$(CXX) $(CXXFLAGS) -dynamiclib $(SOURCES) -o $@ $(LINK)

include solver.mk
