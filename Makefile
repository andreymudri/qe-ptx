# qe — qwen3 engine with hand-written PTX. Host: C11 + libcuda (driver API) only.
CC      ?= gcc
CFLAGS  ?= -O2 -march=native -Wall -Wno-unused-result
CUDA    ?= /opt/cuda
MODEL   ?= /var/lib/ollama/blobs/sha256-d3d1f4bba1791055f8906f95aa63fc80d03ddde9ae2ef8a78f46654892a8720b

SRC = src/main.c src/engine.c src/cu.c src/gguf.c src/tokenizer.c src/quant.c src/ref.c

# the hand-written PTX is assembled for sm_75 at build time (no JIT at start: 0.38 s cold, <1 ms for cubin)
build/%.cubin: src/%.ptx
	@mkdir -p build; $(CUDA)/bin/ptxas -arch=sm_75 -O3 $< -o $@

# the cubins are embedded LZMA-compressed (decoded at start on the context thread: ~8 ms)
build/kernels.lz: build/kernels.cubin build/kernels_mma.cubin build/kernels_mv.cubin tools/pack_cubin.py
	python3 -I tools/pack_cubin.py $@ build/kernels.cubin build/kernels_mma.cubin build/kernels_mv.cubin

# host code is size-optimized: it only parses, tokenizes and enqueues (startup and tok/s within noise of -O2, 20 KB smaller)
QEFLAGS ?= -Os -ffunction-sections -fdata-sections -fno-asynchronous-unwind-tables
QELDFLAGS ?= -Wl,--gc-sections -Wl,-z,noseparate-code -Wl,--build-id=none
qe: $(SRC) src/*.h build/kernels.lz
	$(CC) $(CFLAGS) $(QEFLAGS) -I$(CUDA)/include $(SRC) -o $@ $(QELDFLAGS) -lcuda -lm -lpthread
	strip $@

build/test_tokenizer: tests/test_tokenizer.c src/gguf.c src/tokenizer.c
	@mkdir -p build; $(CC) $(CFLAGS) $^ -o $@

build/test_ref: tests/test_ref.c src/gguf.c src/tokenizer.c src/quant.c src/ref.c
	@mkdir -p build; $(CC) $(CFLAGS) -fopenmp $^ -o $@ -lm

build/logit_gap: tests/logit_gap.c src/gguf.c src/quant.c src/ref.c
	@mkdir -p build; $(CC) $(CFLAGS) -fopenmp $^ -o $@ -lm

build/test_gemm: tests/test_gemm.c src/cu.c src/gguf.c src/quant.c src/ref.c
	@mkdir -p build; $(CC) $(CFLAGS) -I$(CUDA)/include $^ -o $@ -lcuda -lm -lpthread

build/test_kernels: tests/test_kernels.c src/cu.c src/gguf.c src/quant.c src/ref.c
	@mkdir -p build; $(CC) $(CFLAGS) -fopenmp -I$(CUDA)/include $^ -o $@ -lcuda -lm -lpthread

ptxcheck:
	$(CUDA)/bin/ptxas -arch=sm_75 src/kernels.ptx -o /dev/null
	$(CUDA)/bin/ptxas -arch=sm_75 src/kernels_mma.ptx -o /dev/null
	$(CUDA)/bin/ptxas -arch=sm_75 src/kernels_mv.ptx -o /dev/null

# fast tests (GPU kernels + tokenizer); the CPU-reference greedy test is `make test-ref` (~90 s)
test: qe build/test_tokenizer build/test_kernels build/test_gemm ptxcheck
	python3 -I tests/tok_cases.py | build/test_tokenizer $(MODEL)
	build/test_kernels $(MODEL) src/kernels.ptx src/kernels_mma.ptx src/kernels_mv.ptx
	build/test_gemm $(MODEL) src/kernels.ptx src/kernels_mma.ptx src/kernels_mv.ptx
	python3 -I tests/test_fused.py
	python3 -I tests/test_engine.py
	python3 -I tests/test_engine.py --kv8
	python3 -I tests/test_prefill.py
	python3 -I tests/test_spec.py
	python3 -I tests/test_spec.py --kv8
	python3 -I tests/test_resident.py

test-ref: build/test_ref
	python3 -I tests/ref_case.py 0 | nice -n 19 build/test_ref $(MODEL) 32 8

clean:
	rm -f qe build/test_*

.PHONY: test test-ref clean ptxcheck
