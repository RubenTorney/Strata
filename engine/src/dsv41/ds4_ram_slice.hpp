// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya, v1.1.83).
// Ported into Strata (third_party/project-maya/NOTICE.md, LICENSE); changes are in the git history of this file.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>

namespace strata::ds4 {
struct RamSlice {
    int part;
    size_t source, destination, bytes;
};

// The RAM copy is split into equal contiguous row ranges on NH NUMA nodes.
// Reassemble only [offset, offset + bytes) into a packed staging region.
inline int ram_slices(size_t part_bytes, int parts, size_t offset, size_t bytes,
                      std::array<RamSlice, 2>& out) {
    if (parts < 1 || parts > 2 || offset > part_bytes * parts || bytes > part_bytes * parts - offset)
        return -1;
    int count = 0;
    for (int part = 0; part < parts; ++part) {
        const size_t begin = std::max(offset, (size_t) part * part_bytes);
        const size_t end = std::min(offset + bytes, (size_t) (part + 1) * part_bytes);
        if (begin < end)
            out[count++] = {part, begin - (size_t) part * part_bytes, begin - offset, end - begin};
    }
    return count;
}
}  // namespace strata::ds4
