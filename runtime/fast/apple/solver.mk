# Build a private runtime for the original global photo solver.
EIGEN ?= /opt/homebrew/include/eigen3
SOL := build/solve
HOSTFLAGS := -std=c++17 -O3 -fno-strict-aliasing -ffp-contract=off -DNDEBUG -dynamiclib
HOST_NAMES := _fast_pose _coupling _tracks10 _tri9 _memory_model _errors9
HOST := $(addsuffix .so,$(addprefix $(SOL)/,$(HOST_NAMES))) $(SOL)/_tri_async.so $(SOL)/fast_position.so $(SOL)/tracks.so
STREAM := ../../stream
STREAM_PY := $(addsuffix /__init__.py,$(addprefix $(SOL)/,asyncba localba fastpose))
SOL_PY := direct tri9 tri_async fast_pose bearing10 motion10 resect10 memory_model bundle
SOURCE_PY := $(addsuffix .py,$(addprefix ../gpu/,$(SOL_PY)))

.PHONY: sfm host
host: $(HOST)
sfm: all host $(SOL)/pose.so $(SOL)/ba.so $(SOL)/solver.py
sfm: $(SOL)/_stream_map.so $(SOL)/fastpose/_pose.so $(SOL)/localba/_localba.so $(SOL)/asyncba/_globalba.so $(STREAM_PY)

$(SOL):
	mkdir -p $@

$(SOL)/_%.so: ../gpu/%.cc | $(SOL)
	$(CXX) $(HOSTFLAGS) $< -o $@

$(SOL)/tracks.so: ../gpu/tracks.cc | $(SOL)
	$(CXX) $(HOSTFLAGS) $< -o $@

$(SOL)/_tri_async.so: ../triangulate.cc | $(SOL)
	$(CXX) $(HOSTFLAGS) -I"$(EIGEN)" $< -o $@

$(SOL)/fast_position.so: ../gpu/fast_position.cc | $(SOL)
	$(CXX) $(HOSTFLAGS) -DPOSITION_SERIAL_LLT -I"$(EIGEN)" $< -o $@

$(SOL)/solver.py: build_solver.py build_policy.py $(SOURCE_PY) ../gpu/sfm10.py ../gpu/bridge9.py ../gpu/sequence9.py ../export_model.py ../gpu/pose.cu ../gpu/ba.cu ../../stream/geometry_filter.py ../../stream/onlinegs/stability.py | $(SOL)
	"$(PYTHON)" build_solver.py

$(SOL)/pose.so: pose.cpp $(SOL)/solver.py
	$(CXX) $(HOSTFLAGS) -fblocks $< -o $@

$(SOL)/ba.so: bundle_adjust.cpp $(SOL)/solver.py
	$(CXX) $(HOSTFLAGS) -framework Accelerate $< -o $@
	ln -sf ba.so $(SOL)/_ba9.so

$(SOL)/solver.py: $(STREAM)/localba/ba.cu $(STREAM)/gssink/__init__.py $(STREAM)/onlinegs/__init__.py $(STREAM)/onlinegs/history.py
$(SOL)/solver.py: $(STREAM)/onlinegs/warp.py $(STREAM)/onlinegs/deform.cu
$(SOL)/solver.py: $(STREAM)/onlinegs/coverage.cu ../../../instantmap/instantgs/online.py
$(SOL)/solver.py: $(STREAM)/onlinegs/save.py
$(SOL)/solver.py: $(STREAM)/pickup_gs.py

$(STREAM_PY): $(SOL)/%/__init__.py: $(STREAM)/%/__init__.py | $(SOL)
	mkdir -p $(@D)
	cp $< $@

$(SOL)/_stream_map.so: $(STREAM)/native.cc | $(SOL)
	$(CXX) $(HOSTFLAGS) $< -o $@

$(SOL)/fastpose/_pose.so: $(STREAM)/fastpose/pose.cc | $(SOL)/fastpose/__init__.py
	$(CXX) $(HOSTFLAGS) $< -o $@

$(SOL)/stream_ba.so: bundle_adjust.cpp $(SOL)/solver.py
	$(CXX) $(HOSTFLAGS) -DIM_STREAM_BA -framework Accelerate $< -o $@

$(SOL)/localba/_localba.so: $(SOL)/stream_ba.so | $(SOL)/localba/__init__.py
	ln -sf ../stream_ba.so $@

$(SOL)/asyncba/_globalba.so: $(SOL)/stream_ba.so | $(SOL)/asyncba/__init__.py
	ln -sf ../stream_ba.so $@
