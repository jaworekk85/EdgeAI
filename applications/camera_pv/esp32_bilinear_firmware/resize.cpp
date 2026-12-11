// Application-local separable bilinear96 implementation. Positive22-bit weights
// and8-bit rounding between passes match the frozen Pillow11.3 CPU preparation.
#include "resize.hpp"

bool resize_rgb565(const uint16_t *frame, int width, int height, const ResizePlan &p,
                   uint8_t *scratch, size_t scratch_bytes,
                   const int16_t normalization[3][256], int16_t *output) {
    if (!frame || !scratch || !output || !p.mask || p.x<0 || p.y<0 || p.width<1 || p.height<1
        || p.x+p.width>width || p.y+p.height>height
        || scratch_bytes<size_t(p.height)*96*3) return false;
    constexpr int HALF=1<<21;
    for (int y=0;y<p.height;y++) for (int x=0;x<96;x++) {
        int32_t sum[3]={HALF,HALF,HALF};
        int first=p.horizontal.starts[x], count=p.horizontal.counts[x];
        if (first+count>p.width) return false;
        for (int k=0;k<count;k++) {
            if (!p.mask[y*p.width+first+k]) continue;
            uint16_t packed=frame[(p.y+y)*width+p.x+first+k];
            int r=packed>>11,g=(packed>>5)&63,b=packed&31;
            int rgb[3]={(r<<3)|(r>>2),(g<<2)|(g>>4),(b<<3)|(b>>2)};
            int32_t weight=p.horizontal.weights[x*p.horizontal.stride+k];
            for (int c=0;c<3;c++) sum[c]+=rgb[c]*weight;
        }
        for (int c=0;c<3;c++) scratch[(y*96+x)*3+c]=uint8_t(sum[c]>>22);
    }
    for (int y=0;y<96;y++) for (int x=0;x<96;x++) {
        int32_t sum[3]={HALF,HALF,HALF};
        int first=p.vertical.starts[y], count=p.vertical.counts[y];
        if (first+count>p.height) return false;
        for (int k=0;k<count;k++) {
            int32_t weight=p.vertical.weights[y*p.vertical.stride+k];
            for (int c=0;c<3;c++) sum[c]+=scratch[((first+k)*96+x)*3+c]*weight;
        }
        for (int c=0;c<3;c++) output[(y*96+x)*3+c]=normalization[c][sum[c]>>22];
    }
    return true;
}
