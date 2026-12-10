#pragma once

#include <cstdint>

namespace FORWARD {

// SV8 endpoint colours of each visible primitive; midpoint mode writes one colour to rgb_a.
void evalVisibleSVoronoiReference8(
    int P,
    const uint32_t* tiles_touched,
    const int64_t* source_segments,
    const float* sites,
    const float* colors,
    const float* log_tau,
    const float* segment_points,
    bool midpoint,
    const float* campos,
    float* rgb_a,
    float* rgb_b);

}  // namespace FORWARD
