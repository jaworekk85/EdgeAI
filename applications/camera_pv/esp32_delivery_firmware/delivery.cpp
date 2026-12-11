// Native flash persistence and receipt-checked delivery. Host is only the receiver.
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <strings.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include "delivery.hpp"
#include "esp_heap_caps.h"
#include "esp_http_client.h"
#include "esp_partition.h"
#include "esp_rom_crc.h"
#include "esp_spiffs.h"
#include "esp_system.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "nvs.h"

static nvs_handle_t state;
static uint32_t next_id=0, faults=0;
static void check(bool valid,const char *reason) {
    if(!valid) {printf("SYS_FAIL %s\n",reason);fflush(stdout);abort();}
}
static void filename(char *path,uint32_t id,const char *suffix="rec") {
    snprintf(path,64,"/queue/r%08u.%s",unsigned(id),suffix);
}
static std::vector<uint32_t> pending() {
    std::vector<uint32_t> ids;
    DIR *dir=opendir("/queue");check(dir,"queue_directory");
    while(auto item=readdir(dir)) {
        unsigned id; int end=0;
        if(sscanf(item->d_name,"r%u.rec%n",&id,&end)==1 && end==int(strlen(item->d_name))) ids.push_back(id);
    }
    closedir(dir);std::sort(ids.begin(),ids.end());return ids;
}
static uint32_t file_crc(FILE *file) {
    uint8_t bytes[1024];uint32_t crc=0;size_t n;
    rewind(file);while((n=fread(bytes,1,sizeof(bytes),file))>0) crc=esp_rom_crc32_le(crc,bytes,n);
    rewind(file);return crc;
}
static void reserve_id(uint32_t id) {
    check(id==next_id && next_id<UINT32_MAX,"nonmonotonic_id"); next_id++;
    ESP_ERROR_CHECK(nvs_set_u32(state,"next",next_id));ESP_ERROR_CHECK(nvs_commit(state));
}
void queue_init() {
    ESP_ERROR_CHECK(nvs_open("delivery",NVS_READWRITE,&state));
    esp_err_t err=nvs_get_u32(state,"next",&next_id);check(err==ESP_OK||err==ESP_ERR_NVS_NOT_FOUND,"counter_read");
    err=nvs_get_u32(state,"faults",&faults);check(err==ESP_OK||err==ESP_ERR_NVS_NOT_FOUND,"fault_read");
    auto part=esp_partition_find_first(ESP_PARTITION_TYPE_DATA,ESP_PARTITION_SUBTYPE_DATA_SPIFFS,"queue");
    check(part,"queue_partition");uint8_t initial[4096];bool blank=true;
    for(size_t offset=0;offset<part->size && blank;offset+=sizeof(initial)) {
        size_t n=std::min(sizeof(initial),size_t(part->size-offset));
        ESP_ERROR_CHECK(esp_partition_read(part,offset,initial,n));
        for(size_t i=0;i<n;i++) blank=blank&&initial[i]==0xff;
    }
    esp_vfs_spiffs_conf_t cfg={};cfg.base_path="/queue";cfg.partition_label="queue";
    cfg.max_files=4;cfg.format_if_mount_failed=blank;ESP_ERROR_CHECK(esp_vfs_spiffs_register(&cfg));
    // A temp file is not an accepted image. Keep interrupted writes for review;
    // never format an existing filesystem merely because mounting failed.
    DIR *dir=opendir("/queue");check(dir,"queue_directory");
    while(auto item=readdir(dir)) if(strstr(item->d_name,".tmp")) printf("Q_INCOMPLETE %s\n",item->d_name);
    closedir(dir);
    printf("Q_BOOT %u %u %u\n",unsigned(next_id),unsigned(faults),unsigned(pending().size()));fflush(stdout);
}
uint32_t queue_next() {return next_id;}
int queue_pending() {return pending().size();}
bool queue_accept(RecordHeader header,const uint8_t *jpeg) {
    auto ids=pending();size_t used=0;
    for(auto id:ids) {char path[64];filename(path,id);struct stat st;check(stat(path,&st)==0,"queue_stat");used+=st.st_size;}
    reserve_id(header.sequence);
    size_t fs_total,fs_used;ESP_ERROR_CHECK(esp_spiffs_info("queue",&fs_total,&fs_used));
    if(ids.size()>=16 || used+sizeof(header)+header.jpeg_bytes>2097152 || fs_used+header.jpeg_bytes+8192>fs_total) {
        printf("Q_BACKPRESSURE %u %u\n",unsigned(header.sequence),unsigned(used));return false;
    }
    char path[64],temp[64];filename(path,header.sequence);filename(temp,header.sequence,"tmp");
    struct stat st;check(stat(path,&st)!=0,"existing_record");FILE *file=fopen(temp,"wb");check(file,"queue_open");
    // Bound each SPIFFS write below the default GC reclaim budget. A single
    // large fwrite can fail after repeated create/delete cycles despite free space.
    check(setvbuf(file,nullptr,_IONBF,0)==0,"queue_buffer_mode");
    check(fwrite(&header,1,sizeof(header),file)==sizeof(header),"queue_header");
    for(size_t offset=0;offset<header.jpeg_bytes;) {
        size_t n=std::min(size_t(2048),size_t(header.jpeg_bytes-offset));
        check(fwrite(jpeg+offset,1,n,file)==n,"queue_image");offset+=n;
    }
    check(fflush(file)==0 && fsync(fileno(file))==0,"queue_sync");check(fclose(file)==0,"queue_close");
    check(rename(temp,path)==0,"queue_commit");
    printf("Q_ACCEPT %u %u %u\n",unsigned(header.sequence),unsigned(header.jpeg_bytes),unsigned(header.jpeg_crc));fflush(stdout);
    return true;
}
struct Ack {uint32_t id=0,crc=0;bool got_id=false,got_crc=false;};
static esp_err_t http_event(esp_http_client_event_t *event) {
    if(event->event_id==HTTP_EVENT_ON_HEADER) {
        auto ack=static_cast<Ack *>(event->user_data);
        if(strcasecmp(event->header_key,"X-Record-Id")==0) {ack->id=strtoul(event->header_value,nullptr,10);ack->got_id=true;}
        if(strcasecmp(event->header_key,"X-Record-CRC")==0) {ack->crc=strtoul(event->header_value,nullptr,10);ack->got_crc=true;}
    }
    return ESP_OK;
}
static void reset_once(unsigned bit,const char *where,uint32_t id) {
    if(!(faults&bit)) {
        faults|=bit;ESP_ERROR_CHECK(nvs_set_u32(state,"faults",faults));ESP_ERROR_CHECK(nvs_commit(state));
        printf("Q_RESET %s %u\n",where,unsigned(id));fflush(stdout);esp_restart();
    }
}
void queue_reset_before_send(uint32_t sequence) {if(sequence==0) reset_once(1,"before_send",sequence);}
void queue_flush(uint32_t capture) {
    for(uint32_t id:pending()) {
        char path[64];filename(path,id);FILE *file=fopen(path,"rb");check(file,"pending_open");
        struct stat st;check(stat(path,&st)==0,"pending_stat");
        RecordHeader header;check(fread(&header,1,sizeof(header),file)==sizeof(header),"pending_header");
        check(memcmp(header.magic,"EAIQ0001",8)==0 && header.sequence==id
              && st.st_size==int(sizeof(header)+header.jpeg_bytes),"pending_layout");
        uint32_t crc=file_crc(file);bool delivered=false;
        for(int attempt=0;attempt<3;attempt++) {
            rewind(file);char url[128];snprintf(url,sizeof(url),"http://192.168.4.1:8070/records/node-demo/%u",unsigned(id));
            Ack ack;esp_http_client_config_t cfg={};cfg.url=url;cfg.method=HTTP_METHOD_POST;cfg.timeout_ms=3000;
            cfg.buffer_size=1024;cfg.buffer_size_tx=1024;cfg.event_handler=http_event;cfg.user_data=&ack;
            auto client=esp_http_client_init(&cfg);check(client,"http_client");
            char value[32];snprintf(value,sizeof(value),"%u",unsigned(crc));esp_http_client_set_header(client,"X-Record-CRC",value);
            snprintf(value,sizeof(value),"%u",unsigned(capture));esp_http_client_set_header(client,"X-Capture-Id",value);
            esp_http_client_set_header(client,"Content-Type","application/octet-stream");
            int sent=0,code=-1;uint8_t bytes[2048];size_t n;
            if(esp_http_client_open(client,st.st_size)==ESP_OK) {
                while((n=fread(bytes,1,sizeof(bytes),file))>0) {
                    size_t offset=0;
                    while(offset<n) {int count=esp_http_client_write(client,reinterpret_cast<char *>(bytes)+offset,n-offset);
                        if(count<=0) break;
                        offset+=count;sent+=count;}
                    if(offset<n) break;
                }
                if(sent==st.st_size && esp_http_client_fetch_headers(client)>=0) code=esp_http_client_get_status_code(client);
            }
            delivered=(code==200||code==201)&&ack.got_id&&ack.got_crc&&ack.id==id&&ack.crc==crc;
            esp_http_client_close(client);esp_http_client_cleanup(client);
            printf("Q_POST %u %u %d %d %u %d\n",unsigned(id),unsigned(capture),attempt,code,unsigned(crc),int(delivered));fflush(stdout);
            if(delivered) break;
            vTaskDelay(pdMS_TO_TICKS(50));
        }
        fclose(file);
        if(!delivered) {printf("Q_RETAIN %u\n",unsigned(id));break;}
        if(id==1) reset_once(2,"after_ack",id);
        check(unlink(path)==0,"queue_delete");printf("Q_ACK %u\n",unsigned(id));fflush(stdout);
    }
    size_t total,used;ESP_ERROR_CHECK(esp_spiffs_info("queue",&total,&used));
    printf("Q_PENDING %u %u\n",unsigned(pending().size()),unsigned(used));fflush(stdout);
}
void queue_finish() {nvs_close(state);ESP_ERROR_CHECK(esp_vfs_spiffs_unregister("queue"));}
