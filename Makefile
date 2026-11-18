CC = gcc
NVCC = nvcc
CFLAGS = -O3 -mcpu=native -Wall -Wextra
BIN = stream_per_iter bw_kernel compute_kernel gpu_bw

all: $(BIN)

stream_per_iter: src/stream_per_iter.c
	$(CC) $(CFLAGS) -fopenmp -o $@ $< -lm

bw_kernel: src/bw_kernel.c
	$(CC) $(CFLAGS) -o $@ $<

compute_kernel: src/compute_kernel.c
	$(CC) $(CFLAGS) -o $@ $<

gpu_bw: src/gpu_bw.cu
	$(NVCC) -O3 -arch=sm_87 -o $@ $<

clean:
	rm -f $(BIN)

.PHONY: all clean
