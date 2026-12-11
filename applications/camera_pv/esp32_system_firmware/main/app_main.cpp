// Application-local integration probe. Camera register sequence adapted from
// Espressif ESP-EMU1.4.0 test_apps/camera_part (Apache-2.0).
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include "driver/i2c_master.h"
#include "dl_model_base.hpp"
#include "esp_cam_ctlr.h"
#include "esp_cam_ctlr_dvp.h"
#include "esp_event.h"
#include "esp_heap_caps.h"
#include "esp_http_client.h"
#include "esp_jpeg_enc.h"
#include "esp_netif.h"
#include "esp_psram.h"
#include "esp_rom_crc.h"
#include "esp_wifi.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
#include "nvs_flash.h"
#include "system_cases.h"

extern const uint8_t model_data[] asm("_binary_model_espdl_start");
extern const uint8_t masks[] asm("_binary_masks_bin_start");
constexpr int WIDTH=640, HEIGHT=360, FRAME_BYTES=WIDTH*HEIGHT*2;
static QueueHandle_t frames;
static SemaphoreHandle_t got_ip;
static void *frame_buffer;
static size_t frame_capacity;

static void memory(const char *stage) {
    for (unsigned cap : {unsigned(MALLOC_CAP_INTERNAL|MALLOC_CAP_8BIT), unsigned(MALLOC_CAP_SPIRAM)})
        printf("SYS_MEMORY %s %u %u %u %u %u\n", stage, cap,
               unsigned(heap_caps_get_total_size(cap)), unsigned(heap_caps_get_free_size(cap)),
               unsigned(heap_caps_get_minimum_free_size(cap)), unsigned(heap_caps_get_largest_free_block(cap)));
    fflush(stdout);
}
static bool get_frame(esp_cam_ctlr_handle_t, esp_cam_ctlr_trans_t *trans, void *) {
    trans->buffer=frame_buffer; trans->buflen=frame_capacity; return false;
}
static bool finish_frame(esp_cam_ctlr_handle_t, esp_cam_ctlr_trans_t *trans, void *) {
    BaseType_t woken=pdFALSE; size_t length=trans->received_size;
    xQueueSendFromISR(frames,&length,&woken); return woken==pdTRUE;
}
static void wifi_event(void *, esp_event_base_t base, int32_t event, void *) {
    if(base==IP_EVENT && event==IP_EVENT_STA_GOT_IP) xSemaphoreGive(got_ip);
    if(base==WIFI_EVENT && (event==WIFI_EVENT_STA_START || event==WIFI_EVENT_STA_DISCONNECTED)) esp_wifi_connect();
}
static void network() {
    ESP_ERROR_CHECK(nvs_flash_init()); ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default()); esp_netif_create_default_wifi_sta();
    got_ip=xSemaphoreCreateBinary();
    ESP_ERROR_CHECK(esp_event_handler_register(WIFI_EVENT,ESP_EVENT_ANY_ID,wifi_event,nullptr));
    ESP_ERROR_CHECK(esp_event_handler_register(IP_EVENT,IP_EVENT_STA_GOT_IP,wifi_event,nullptr));
    wifi_init_config_t config=WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&config)); wifi_config_t sta={};
    strcpy(reinterpret_cast<char *>(sta.sta.ssid),"myssid");
    strcpy(reinterpret_cast<char *>(sta.sta.password),"mypassword");
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA,&sta)); ESP_ERROR_CHECK(esp_wifi_start());
    if(xSemaphoreTake(got_ip,pdMS_TO_TICKS(30000))!=pdTRUE) {printf("SYS_FAIL wifi_timeout\n"); abort();}
    printf("SYS_WIFI ready\n"); fflush(stdout);
}
static bool post(const char *kind,int index,const void *data,int length) {
    char url[128]; snprintf(url,sizeof(url),"http://192.168.4.1:8070/%s/%d",kind,index);
    for(int attempt=0;attempt<3;attempt++) {
        esp_http_client_config_t config={}; config.url=url; config.timeout_ms=10000;
        config.method=HTTP_METHOD_POST; config.buffer_size=1024; config.buffer_size_tx=1024;
        auto client=esp_http_client_init(&config);
        esp_http_client_set_header(client,"Content-Type",strcmp(kind,"image")==0?"image/jpeg":"application/json");
        int sent=0, status=-1;
        if(esp_http_client_open(client,length)==ESP_OK) {
            while(sent<length) {
                int n=esp_http_client_write(client,static_cast<const char *>(data)+sent,std::min(4096,length-sent));
                if(n<=0) break;
                sent+=n;
            }
            if(sent==length && esp_http_client_fetch_headers(client)>=0) status=esp_http_client_get_status_code(client);
        }
        esp_http_client_close(client); esp_http_client_cleanup(client);
        printf("SYS_POST %s %d %d %d %d\n",kind,index,attempt,sent,status); fflush(stdout);
        if(status==201) return true;
        vTaskDelay(pdMS_TO_TICKS(250));
    }
    return false;
}
extern "C" void app_main() {
    ESP_ERROR_CHECK(heap_caps_monitor_local_minimum_free_size_start());
    printf("SYS_START psram=%u\n",unsigned(esp_psram_get_size())); memory("start");
    if(esp_psram_get_size()!=8388608) {printf("SYS_FAIL psram\n");return;}
    network(); memory("wifi");
    auto model=new dl::Model(reinterpret_cast<const char *>(model_data), fbs::MODEL_LOCATION_IN_FLASH_RODATA);
    printf("SYS_SELF_TEST %d\n",model->test()); memory("model");
    auto input=model->get_input(); auto output=model->get_output();
    if(input->dtype!=dl::DATA_TYPE_INT16 || output->dtype!=dl::DATA_TYPE_INT16 || input->get_size()!=27648
       || output->get_size()!=2 || input->get_exponent()!=INPUT_EXP || output->get_exponent()!=-10) {
        printf("SYS_FAIL model_layout\n"); return;
    }
    i2c_master_bus_config_t bus_config={}; bus_config.i2c_port=-1;
    bus_config.sda_io_num=GPIO_NUM_17; bus_config.scl_io_num=GPIO_NUM_16;
    bus_config.clk_source=I2C_CLK_SRC_DEFAULT; bus_config.glitch_ignore_cnt=7;
    bus_config.flags.enable_internal_pullup=true;
    i2c_master_bus_handle_t bus; ESP_ERROR_CHECK(i2c_new_master_bus(&bus_config,&bus));
    i2c_device_config_t dev_config={}; dev_config.dev_addr_length=I2C_ADDR_BIT_LEN_7;
    dev_config.device_address=0x30; dev_config.scl_speed_hz=100000;
    i2c_master_dev_handle_t dev; ESP_ERROR_CHECK(i2c_master_bus_add_device(bus,&dev_config,&dev));
    const uint8_t settings[][2]={{0xff,1},{0xff,0},{0xe0,4},{0xda,9},{0x5a,WIDTH/4},{0x5b,HEIGHT/4},{0x5c,0},{0xe0,0}};
    for(const auto &pair:settings) ESP_ERROR_CHECK(i2c_master_transmit(dev,pair,2,100));
    esp_cam_ctlr_dvp_pin_config_t pins={}; pins.data_width=CAM_CTLR_DATA_WIDTH_8;
    for(int i=0;i<8;i++) pins.data_io[i]=gpio_num_t(i+4);
    pins.vsync_io=GPIO_NUM_13; pins.de_io=GPIO_NUM_14; pins.pclk_io=GPIO_NUM_12; pins.xclk_io=GPIO_NUM_15;
    esp_cam_ctlr_dvp_config_t cfg={}; cfg.clk_src=CAM_CLK_SRC_DEFAULT; cfg.h_res=WIDTH; cfg.v_res=HEIGHT;
    cfg.input_data_color_type=CAM_CTLR_COLOR_RGB565; cfg.bk_buffer_dis=1; cfg.dma_burst_size=64;
    cfg.xclk_freq=20000000; cfg.pin=&pins;
    esp_cam_ctlr_handle_t camera; ESP_ERROR_CHECK(esp_cam_new_dvp_ctlr(&cfg,&camera));
    ESP_ERROR_CHECK(esp_cam_ctlr_get_frame_buffer_len(camera,&frame_capacity));
    frame_buffer=esp_cam_ctlr_alloc_buffer(camera,frame_capacity,MALLOC_CAP_DMA|MALLOC_CAP_SPIRAM);
    if(!frame_buffer) {printf("SYS_FAIL camera_memory\n");return;}
    frames=xQueueCreate(8,sizeof(size_t)); esp_cam_ctlr_evt_cbs_t callbacks={};
    callbacks.on_get_new_trans=get_frame; callbacks.on_trans_finished=finish_frame;
    ESP_ERROR_CHECK(esp_cam_ctlr_register_event_callbacks(camera,&callbacks,nullptr));
    memory("camera");
    int failures=0;
    for(int index=0;index<2;index++) {
        printf("SYS_READY %d\n",index); fflush(stdout);
        int ch; do {ch=getchar(); if(ch!='g') vTaskDelay(pdMS_TO_TICKS(10));} while(ch!='g');
        // Enable starts the sensor stream in this driver. Feed the virtual
        // sensor first; re-enable each cycle because stop also stops streaming.
        xQueueReset(frames); ESP_ERROR_CHECK(esp_cam_ctlr_enable(camera));
        ESP_ERROR_CHECK(esp_cam_ctlr_start(camera));
        size_t length=0;
        if(xQueueReceive(frames,&length,pdMS_TO_TICKS(10000))!=pdTRUE) {printf("SYS_FAIL capture_timeout\n");return;}
        ESP_ERROR_CHECK(esp_cam_ctlr_stop(camera));
        ESP_ERROR_CHECK(esp_cam_ctlr_disable(camera));
        if(length!=FRAME_BYTES) {printf("SYS_FAIL frame_length_%u\n",unsigned(length));return;}
        auto pixels=static_cast<uint16_t *>(frame_buffer);
        auto codes=input->get_element_ptr<int16_t>(); const auto box=BOXES[index];
        for(int y=0;y<96;y++) for(int x=0;x<96;x++) {
            int sx=box[0]+(2*x+1)*(box[2]-box[0])/192;
            int sy=box[1]+(2*y+1)*(box[3]-box[1])/192;
            uint16_t p=pixels[sy*WIDTH+sx]; int r=p>>11,g=(p>>5)&63,b=p&31;
            int rgb[3]={(r<<3)|(r>>2),(g<<2)|(g>>4),(b<<3)|(b>>2)};
            for(int c=0;c<3;c++) codes[(y*96+x)*3+c]=NORMALIZE[c][masks[index*9216+y*96+x]?rgb[c]:0];
        }
        printf("SYS_INPUT %d %u %u\n",index,unsigned(esp_rom_crc32_le(0,static_cast<uint8_t *>(frame_buffer),length)),
               unsigned(esp_rom_crc32_le(0,reinterpret_cast<uint8_t *>(codes),27648*2)));
        model->run(dl::RUNTIME_MODE_SINGLE_CORE); auto logits=output->get_element_ptr<int16_t>();
        int decision=(int(logits[0])-int(logits[1]))*OUTPUT_STEP>=CUT_MARGIN;
        printf("SYS_RESULT %d %d %d %d\n",index,int(logits[0]),int(logits[1]),decision);
        memory("inference");
        auto jpeg=static_cast<uint8_t *>(heap_caps_aligned_alloc(16,262144,MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT));
        if(!jpeg) {printf("SYS_FAIL jpeg_memory\n");return;}
        jpeg_enc_config_t enc=DEFAULT_JPEG_ENC_CONFIG(); enc.width=WIDTH; enc.height=HEIGHT;
        enc.src_type=JPEG_PIXEL_FORMAT_RGB565_LE; enc.subsampling=JPEG_SUBSAMPLE_420; enc.quality=70;
        jpeg_enc_handle_t encoder=nullptr; int jpeg_length=0;
        if(jpeg_enc_open(&enc,&encoder)!=JPEG_ERR_OK) {printf("SYS_FAIL jpeg_open\n");return;}
        if(jpeg_enc_process(encoder,static_cast<const uint8_t *>(frame_buffer),length,jpeg,262144,&jpeg_length)!=JPEG_ERR_OK) {
            printf("SYS_FAIL jpeg_encode\n");return;
        }
        memory("jpeg"); jpeg_enc_close(encoder);
        uint32_t crc=esp_rom_crc32_le(0,jpeg,jpeg_length);
        printf("SYS_JPEG %d %d %u\n",index,jpeg_length,unsigned(crc)); fflush(stdout);
        char status[256]; snprintf(status,sizeof(status),"{\"sequence\":%d,\"free\":%d,\"logits\":[%d,%d],\"jpeg_bytes\":%d,\"jpeg_crc\":%u}",
                                  index,decision,int(logits[0]),int(logits[1]),jpeg_length,unsigned(crc));
        failures+=!post("status",index,status,strlen(status));
        failures+=!post("image",index,jpeg,jpeg_length); memory("upload"); heap_caps_free(jpeg);
        memory("cycle_end");
    }
    ESP_ERROR_CHECK(esp_cam_ctlr_del(camera));
    heap_caps_free(frame_buffer); vQueueDelete(frames); delete model;
    ESP_ERROR_CHECK(i2c_master_bus_rm_device(dev)); ESP_ERROR_CHECK(i2c_del_master_bus(bus));
    ESP_ERROR_CHECK(esp_wifi_stop()); memory("released");
    printf("SYS_DONE 2 %d\n",failures); fflush(stdout);
}
