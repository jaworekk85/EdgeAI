#pragma once
#include <cstddef>
#include <cstdint>

struct ResizeAxis {
    const uint16_t *starts;
    const uint16_t *counts;
    const int32_t *weights;
    int stride;
};
struct ResizePlan {
    int x, y, width, height;
    const uint8_t *mask;
    ResizeAxis horizontal, vertical;
};

// Scratch is crop_height*96*3 bytes; source and scratch never alias.
bool resize_rgb565(const uint16_t *frame, int width, int height, const ResizePlan &plan,
                   uint8_t *scratch, size_t scratch_bytes,
                   const int16_t normalization[3][256], int16_t *output);
