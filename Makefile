NVCC = nvcc
NVCCFLAGS = -O3 -arch=sm_89 -Xcompiler -pthread

.PHONY: all clean

all: sequential prefetch pipeline

sequential: src/sequential.cu include/kernels.cuh include/verify.cuh
	$(NVCC) $(NVCCFLAGS) src/sequential.cu -o sequential

prefetch: src/prefetch.cu include/kernels.cuh include/verify.cuh
	$(NVCC) $(NVCCFLAGS) src/prefetch.cu -o prefetch

pipeline: src/pipeline.cu include/kernels.cuh include/verify.cuh
	$(NVCC) $(NVCCFLAGS) src/pipeline.cu -o pipeline

clean:
	rm -f sequential prefetch pipeline