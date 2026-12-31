CXX := xcrun clang++
FLAGS := -O3 -std=c++17 -fobjc-arc -fblocks -Wall -Wextra -ffp-contract=off
METAL := project.metal raster.metal optimize.metal frequency.metal quality.metal bounds.metal

.PHONY: all
all: build/instantgs.metal build/instantgs_packed.metal build/instantgs_live.metal build/instantpgsr.metal build/pgsr_train.metal build/zipdepth.metal build/instantgs.dylib build/fixed_ba.so
build/zipdepth.metal: project.metal pgsr.metal zipdepth.metal | build
	{ echo '#define IM_PGSR 1'; cat $^; } > $@
build/pgsr_train.metal: project.metal pgsr.metal raster.metal optimize.metal | build
	{ echo '#define IM_PGSR 1'; cat $^; } > $@
build/instantpgsr.metal: project.metal planes.metal | build
	cat $^ > $@
build/fixed_ba.so: ../bundle_adjust.cpp ../build/solve/ba_math.inc | build
	$(CXX) -std=c++17 -O3 -fno-strict-aliasing -ffp-contract=off -DNDEBUG -DV6_FIXED -dynamiclib $< -framework Accelerate -o $@
build:
	mkdir -p build
build/instantgs.metal: $(METAL) | build
	cat $^ > $@
build/instantgs_packed.metal: build/instantgs.metal
	{ echo '#define IM_PACKED_STATE 1'; cat $^; } > $@
build/instantgs_live.metal: build/instantgs.metal ../build/solve/transport.metal live.metal
	{ echo '#define IM_ONLINE_GS 1'; cat $^; } > $@
build/instantgs.dylib: runner.mm ../backend.hpp density.hpp pgsr.hpp | build
	$(CXX) $(FLAGS) -dynamiclib runner.mm -framework Foundation -framework Metal -o $@
