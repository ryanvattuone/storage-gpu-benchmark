NVCC = nvcc
ARCH = sm_89
NVCCFLAGS = -O3 -arch=$(ARCH) -Xcompiler -pthread

.PHONY: all clean

all: sequential prefetch pipeline

sequential: src/sequential.cu src/storage.cpp include/kernels.cuh include/verify.cuh include/storage.h
	$(NVCC) $(NVCCFLAGS) src/sequential.cu src/storage.cpp -o sequential

prefetch: src/prefetch.cu src/storage.cpp include/kernels.cuh include/verify.cuh include/storage.h
	$(NVCC) $(NVCCFLAGS) src/prefetch.cu src/storage.cpp -o prefetch

pipeline: src/pipeline.cu src/storage.cpp include/kernels.cuh include/verify.cuh include/storage.h
	$(NVCC) $(NVCCFLAGS) src/pipeline.cu src/storage.cpp -o pipeline

clean:
	rm -f sequential prefetch pipeline