#pragma once

// The OTA receiver is separate from the short command parser. Only printable
// base64 is sent over the shared UART, so a reset mid-transfer cannot interpret
// binary image contents as motor commands.
#include <Arduino.h>
#include <esp_ota_ops.h>
#include <mbedtls/base64.h>
#include <mbedtls/sha256.h>

#ifndef CONFIG_BOOTLOADER_APP_ROLLBACK_ENABLE
#error "UART update requires ESP-IDF bootloader rollback"
#endif

// Defer Arduino's default unconditional approval until the Jetson has read
// back the running image and seen fresh telemetry on the new firmware.
extern "C" bool verifyRollbackLater() { return true; }

class UartUpdate {
  static constexpr size_t block = 384;
  const esp_partition_t *running = nullptr, *target = nullptr;
  esp_ota_handle_t handle = 0;
  bool receiving = false, trial = false, discard = false;
  uint32_t started = 0, last = 0;
  size_t total = 0, offset = 0, used = 0;
  char frame[560], expected[65] = {}, verified[65] = {};
  uint8_t bytes[block];

  static bool hash(const esp_partition_t *part, size_t length, char out[65]) {
    if (!part || length < 1024 || length > part->size) return false;
    mbedtls_sha256_context ctx;
    mbedtls_sha256_init(&ctx);
    bool ok = mbedtls_sha256_starts_ret(&ctx, 0) == 0;
    uint8_t buf[512], digest[32];
    for (size_t i = 0; ok && i < length; i += sizeof(buf)) {
      size_t n = min(sizeof(buf), length-i);
      ok = esp_partition_read(part, i, buf, n) == ESP_OK &&
           mbedtls_sha256_update_ret(&ctx, buf, n) == 0;
    }
    ok = ok && mbedtls_sha256_finish_ret(&ctx, digest) == 0;
    mbedtls_sha256_free(&ctx);
    if (ok) for (size_t i = 0; i < 32; ++i) sprintf(out+i*2, "%02x", digest[i]);
    return ok;
  }

  void error(const char *reason) {
    if (receiving) esp_ota_abort(handle);
    receiving = false;
    used = 0;
    discard = false;
    Serial2.printf("OTA ERR %s\n", reason);
  }

  void finish() {
    if (offset != total) return error("INCOMPLETE");
    receiving = false;  // esp_ota_end consumes the handle on success or failure.
    if (esp_ota_end(handle) != ESP_OK) return error("IMAGE");
    char actual[65];
    if (!hash(target,total,actual) || strcmp(actual,expected)) return error("SHA256");
    if (esp_ota_set_boot_partition(target) != ESP_OK) return error("BOOT");
    Serial2.printf("OTA BOOT %s\n", target->label);
    Serial2.flush();
    ESP.restart();
  }

  void packet() {
    if (!strcmp(frame,"OTA END")) return finish();
    if (!strcmp(frame,"OTA ABORT")) return error("ABORTED");
    unsigned int pos, crc;
    int header = 0;
    if (sscanf(frame,"OTA DATA %8u %8x %n",&pos,&crc,&header)==2 &&
        header && pos==offset && pos<total) {
      size_t n = 0;
      auto payload = reinterpret_cast<const unsigned char *>(frame+header);
      if (mbedtls_base64_decode(bytes,block,&n,payload,strlen(frame+header))==0 &&
          n == min(block,total-offset) && otaCrc(bytes,n)==crc) {
        if (esp_ota_write(handle,bytes,n)!=ESP_OK) return error("WRITE");
        offset += n;
        last = millis();
      }
    }
    // A duplicate or corrupt packet simply gets the current committed offset.
    Serial2.printf("OTA ACK %u\n",unsigned(offset));
  }

 public:
  static uint32_t otaCrc(const uint8_t *p,size_t n) {
    uint32_t crc=0xffffffff;
    while (n--) {
      crc ^= *p++;
      for (int i=0;i<8;i++) crc=(crc>>1)^((crc&1)?0xedb88320U:0U);
    }
    return ~crc;
  }

  void begin() {
    running = esp_ota_get_running_partition();
    esp_ota_img_states_t state;
    trial = esp_ota_get_state_partition(running,&state)==ESP_OK &&
            state==ESP_OTA_IMG_PENDING_VERIFY;
    started=millis();
  }

  bool busy() const { return receiving; }
  bool locked() const { return trial || receiving; }
  const char *slot() const { return running->label; }

  void tick() {
    if (trial && uint32_t(millis()-started)>25000) {
      Serial2.println("OTA ERR UNCONFIRMED");
      Serial2.flush();
      esp_ota_mark_app_invalid_rollback_and_reboot();
      ESP.restart();
    }
    if (receiving && uint32_t(millis()-last)>8000) error("TIMEOUT");
  }

  void push(char c) {
    if (c=='\n') {
      frame[used]=0;
      if (!discard) packet();
      used=0;
      discard=false;
    } else if (c<32 || c>126 || used>=sizeof(frame)-1) {
      discard=true;
    } else if (!discard) frame[used++]=c;
  }

  void command(const char *line, bool idle) {
    unsigned int size;
    char extra;
    if (!strcmp(line,"OTA INFO")) {
      Serial2.printf("OTA SLOT %s %s\n",slot(),trial?"TRIAL":"READY");
    } else if (sscanf(line,"OTA HASH %8u%c",&size,&extra)==1 && idle) {
      verified[0]=0;
      if (!hash(running,size,verified)) return error("READ");
      Serial2.printf("OTA SHA256 %s\n",verified);
    } else if (!strncmp(line,"OTA CONFIRM ",12) && trial && verified[0] &&
               !strcmp(line+12,verified)) {
      if (esp_ota_mark_app_valid_cancel_rollback()!=ESP_OK) return error("CONFIRM");
      trial=false;
      Serial2.printf("OTA VALID %s\n",slot());
    } else if (sscanf(line,"OTA BEGIN %8u %64[0-9a-f]%c",&size,expected,&extra)==2 &&
               strlen(expected)==64 && idle && !trial) {
      target=esp_ota_get_next_update_partition(nullptr);
      if (!target || target==running || size<1024 || size>target->size) return error("SIZE");
      if (esp_ota_begin(target,size,&handle)!=ESP_OK) return error("BEGIN");
      total=size;
      offset=used=0;
      discard=false;
      receiving=true;
      last=millis();
      Serial2.printf("OTA READY %s\n",target->label);
    } else error("STATE");
  }
};
