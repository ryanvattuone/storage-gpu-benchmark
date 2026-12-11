#include "../include/storage.h"

#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <string>
#include <random>
#include <algorithm>

const uint64_t ALIGNMENT = 4096;

static void fail(std::string message) {
    throw std::runtime_error(message + ": " + strerror(errno));
}

StorageReader::StorageReader(const char* filename, bool direct_io) {
    direct = direct_io;

    int flags = O_RDONLY;
    if (direct) {
        flags = flags | O_DIRECT;
    }

    fd = open(filename, flags);
    if (fd < 0) {
        fail("open failed");
    }
}

StorageReader::~StorageReader() {
    close(fd);
}

uint64_t StorageReader::size() {
    struct stat info;
    if (fstat(fd, &info) < 0) {
        fail("fstat failed");
    }
    return info.st_size;
}

size_t StorageReader::readChunk(void* buffer, size_t bytes, uint64_t offset) {
    if (direct) {
        uint64_t address = (uint64_t)buffer;
        if (address % ALIGNMENT != 0 || offset % ALIGNMENT != 0 || bytes % ALIGNMENT != 0) {
            throw std::runtime_error("direct I/O needs buffer, offset, and size to be multiples of 4096");
        }
    }

    char* data = (char*)buffer;
    size_t total = 0;

    while (total < bytes) {
        ssize_t n = pread(fd, data + total, bytes - total, offset + total);

        if (n < 0) {
            fail("pread failed");
        }

        if (n == 0) {
            break;
        }

        total = total + n;

        if (direct && total % ALIGNMENT != 0) {
            break;
        }
    }

    return total;
}

std::vector<uint64_t> chunkOffsets(uint64_t file_size, size_t chunk_size, bool random, int seed) {
    std::vector<uint64_t> offsets;

    for (uint64_t offset = 0; offset < file_size; offset = offset + chunk_size) {
        offsets.push_back(offset);
    }

    if (random) {
        std::mt19937 rng(seed);
        std::shuffle(offsets.begin(), offsets.end(), rng);
    }

    return offsets;
}
