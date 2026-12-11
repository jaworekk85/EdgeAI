#pragma once
#include <cstdint>
#include <cstdio>

#pragma pack(push,1)
struct RecordHeader {
    char magic[8];
    uint32_t sequence, width, height, jpeg_bytes;
    int32_t free_logit, occupied_logit;
    uint32_t decision, jpeg_crc, model_crc;
};
#pragma pack(pop)
static_assert(sizeof(RecordHeader)==44);
void queue_init();
uint32_t queue_next();
bool queue_accept(RecordHeader header,const uint8_t *jpeg);
void queue_flush(uint32_t capture);
int queue_pending();
void queue_reset_before_send(uint32_t sequence);
void queue_finish();
