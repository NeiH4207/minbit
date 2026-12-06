CXX := clang++
CC  := clang
CXXFLAGS := -std=c++20 -O3 -mcpu=native -flto -pthread -Wall -Wextra -Wpedantic -DNDEBUG
LIBFLAGS := -std=c++20 -O3 -mcpu=native -fPIC -fvisibility=hidden -fvisibility-inlines-hidden -pthread -Wall -Wextra -Wpedantic -DNDEBUG
TESTFLAGS := -std=c++20 -O2 -mcpu=native -pthread -Wall -Wextra -Wpedantic
CFLAGS := -std=c11 -O2 -Wall -Wextra -Wpedantic -Werror

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
    SHLIB := build/libminbit.dylib
    SHLIB_LDFLAGS := -dynamiclib -install_name @rpath/libminbit.dylib
    RPATH_FLAG := -Wl,-rpath,@executable_path
else
    SHLIB := build/libminbit.so
    SHLIB_LDFLAGS := -shared -Wl,-soname,libminbit.so.3
    RPATH_FLAG := -Wl,-rpath,'$$ORIGIN'
endif

HEADERS := $(wildcard include/*.h src/core/*.hpp src/models/*.hpp src/transforms/*.hpp src/codec/*.hpp)

.PHONY: all lib test test-c test-py asan asan-c fuzz fuzz-stress fuzz-libfuzzer cross-simd bench bench-speed bench-canterbury bench-calgary bench-enwik8-10m bench-silesia analyze clean

all: build/minbit lib

lib: build/libminbit.a $(SHLIB)

build/minbit: src/main.cpp $(HEADERS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -Isrc src/main.cpp -o build/minbit

build/c_api.o: src/c_api.cpp $(HEADERS)
	@mkdir -p build
	$(CXX) $(LIBFLAGS) -DMINBIT_BUILDING_SHARED -Iinclude -Isrc -c src/c_api.cpp -o build/c_api.o

build/libminbit.a: build/c_api.o
	ar rcs build/libminbit.a build/c_api.o

$(SHLIB): build/c_api.o
	$(CXX) $(SHLIB_LDFLAGS) -pthread build/c_api.o -o $(SHLIB)

build/test_minbit: tests/test_minbit.cpp $(HEADERS)
	@mkdir -p build
	$(CXX) $(TESTFLAGS) -Isrc tests/test_minbit.cpp -o build/test_minbit

build/test_c_api: tests/test_c_api.c $(SHLIB) include/minbit.h
	@mkdir -p build
	$(CC) $(CFLAGS) -Iinclude tests/test_c_api.c -Lbuild -lminbit $(RPATH_FLAG) -o build/test_c_api

test: build/test_minbit test-c
	./build/test_minbit

test-c: build/test_c_api
	./build/test_c_api

test-py: $(SHLIB) build/minbit
	PYTHONPATH=python python3 -m unittest discover -s python/tests -v

asan: $(HEADERS) tests/test_minbit.cpp
	@mkdir -p build
	$(CXX) -std=c++20 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -pthread -Wall -Wextra -Wpedantic -Isrc tests/test_minbit.cpp -o build/test_asan
	./build/test_asan

asan-c: $(HEADERS) src/c_api.cpp tests/test_c_api.c
	@mkdir -p build
	$(CXX) -std=c++20 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -pthread -Wall -Wextra -Wpedantic -Iinclude -Isrc -c src/c_api.cpp -o build/c_api_asan.o
	$(CC) $(CFLAGS) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Iinclude -c tests/test_c_api.c -o build/test_c_api_asan.o
	$(CXX) -fsanitize=address,undefined -pthread build/c_api_asan.o build/test_c_api_asan.o -o build/test_c_api_asan
	./build/test_c_api_asan

fuzz: build/minbit
	python3 tests/fuzz_codec.py

fuzz-stress: $(HEADERS) src/c_api.cpp tests/fuzz_stress.cpp
	@mkdir -p build
	$(CXX) -std=c++20 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -pthread -Wall -Wextra -Wpedantic -Iinclude -Isrc -c src/c_api.cpp -o build/c_api_asan.o
	$(CXX) -std=c++20 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -pthread -Wall -Wextra -Wpedantic -Iinclude -Isrc tests/fuzz_stress.cpp build/c_api_asan.o -o build/fuzz_stress_asan
	./build/fuzz_stress_asan

fuzz-libfuzzer: $(HEADERS) src/c_api.cpp tests/fuzz_libfuzzer.cpp
	@mkdir -p build
	$(CXX) -std=c++20 -O1 -g -fsanitize=fuzzer,address,undefined -fno-omit-frame-pointer -pthread -Wall -Wextra -Wpedantic -Iinclude -Isrc tests/fuzz_libfuzzer.cpp src/c_api.cpp -o build/fuzz_libfuzzer
	./build/fuzz_libfuzzer -max_total_time=15 -max_len=16384

cross-simd:
	bash tests/test_cross_simd.sh

bench: build/minbit
	python3 bench/benchmark.py

bench-speed: build/minbit
	python3 bench/bench_speed.py

bench-canterbury: build/minbit
	python3 bench/bench_standard.py --corpus canterbury --threads 1

bench-calgary: build/minbit
	python3 bench/bench_standard.py --corpus calgary --threads 1

bench-enwik8-10m: build/minbit
	python3 bench/bench_standard.py --corpus enwik8_10m --fast-mt

bench-silesia: build/minbit
	python3 bench/bench_standard.py --corpus silesia --fast-mt

analyze: build/minbit
	python3 bench/analyze_entropy.py --weights
	python3 bench/ablation.py

clean:
	rm -rf build
