#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "dl_model_base.hpp"
#include "esp_heap_caps.h"
#include "esp_psram.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "probe_cases.h"

extern const uint8_t model_espdl[] asm("_binary_model_espdl_start");
extern const uint8_t inputs_bin[] asm("_binary_inputs_bin_start");

static void memory(const char *stage)
{
    for (const auto cap : {MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT, MALLOC_CAP_SPIRAM}) {
        printf("EDGEAI_MEMORY %s %u %u %u %u %u\n", stage, unsigned(cap),
               unsigned(heap_caps_get_total_size(cap)), unsigned(heap_caps_get_free_size(cap)),
               unsigned(heap_caps_get_minimum_free_size(cap)),
               unsigned(heap_caps_get_largest_free_block(cap)));
    }
    fflush(stdout);
}

extern "C" void app_main(void)
{
    printf("EDGEAI_START probes=%d\n", PROBE_COUNT);
    printf("EDGEAI_PSRAM %u\n", unsigned(esp_psram_get_size()));
    if (esp_psram_get_size() != 8 * 1024 * 1024) {
        printf("EDGEAI_FAIL wrong_psram_size\n");
        return;
    }
    ESP_ERROR_CHECK(heap_caps_monitor_local_minimum_free_size_start());
    memory("before_model");
    auto *model = new dl::Model(reinterpret_cast<const char *>(model_espdl),
                                fbs::MODEL_LOCATION_IN_FLASH_RODATA);
    memory("model_loaded");
    const int self_test = model->test();
    printf("EDGEAI_SELF_TEST %d\n", self_test);
    auto *input = model->get_input();
    auto *output = model->get_output();
    if (!input || !output || input->get_size() != PROBE_ELEMENTS || output->get_size() != 2 ||
        input->dtype != dl::DATA_TYPE_INT16 || output->dtype != dl::DATA_TYPE_INT16 ||
        input->get_exponent() != PROBE_INPUT_EXPONENT || output->get_exponent() != PROBE_OUTPUT_EXPONENT) {
        printf("EDGEAI_FAIL incompatible_tensors\n");
        delete model;
        return;
    }
    int failures = self_test != ESP_OK;
    for (int i = 0; i < PROBE_COUNT; ++i) {
        memcpy(input->get_element_ptr<int16_t>(), inputs_bin + i * PROBE_ELEMENTS * sizeof(int16_t),
               PROBE_ELEMENTS * sizeof(int16_t));
        model->run(dl::RUNTIME_MODE_SINGLE_CORE);
        const auto *q = output->get_element_ptr<int16_t>();
        const int error = std::max(std::abs(int(q[0]) - int(PROBE_EXPECTED[i][0])),
                                   std::abs(int(q[1]) - int(PROBE_EXPECTED[i][1])));
        const int decision = (int(q[0]) - int(q[1])) * std::ldexp(1.0, PROBE_OUTPUT_EXPONENT) >= PROBE_THRESHOLD_MARGIN;
        const int argmax = q[1] > q[0];
        const int valid = error <= 1 && decision == PROBE_FREE_DECISION[i] && argmax == PROBE_ARGMAX[i];
        failures += !valid;
        printf("EDGEAI_RESULT %d %d %d %d %d %d %d\n", i, int(q[0]), int(q[1]), error, argmax, decision, valid);
        fflush(stdout);
        vTaskDelay(1);
    }
    memory("after_probes");
    delete model;
    memory("after_release");
    ESP_ERROR_CHECK(heap_caps_monitor_local_minimum_free_size_stop());
    printf("EDGEAI_DONE %d %d\n", PROBE_COUNT, failures);
    fflush(stdout);
}
