#ifndef STORAGE_H
#define STORAGE_H

#include <cstddef>
#include <cstdint>
#include <vector>

class StorageReader {
public:
    StorageReader(const char* filename, bool direct_io);
    ~StorageReader();

    size_t readChunk(void* buffer, size_t bytes, uint64_t offset);
    uint64_t size();

private:
    int fd;
    bool direct;
};

std::vector<uint64_t> chunkOffsets(uint64_t file_size, size_t chunk_size, bool random, int seed);

#endif
