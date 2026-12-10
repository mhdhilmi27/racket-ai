#include "fl_ble.h"
#include <ArduinoBLE.h>
#include <string.h>

static const char* SERVICE_UUID       = "19B10000-E8F2-537E-4F6C-D104768A1214";
static const char* CTRL_CHAR_UUID     = "19B10001-E8F2-537E-4F6C-D104768A1214";
static const char* UPLOAD_CHAR_UUID   = "19B10002-E8F2-537E-4F6C-D104768A1214";
static const char* DOWNLOAD_CHAR_UUID = "19B10003-E8F2-537E-4F6C-D104768A1214";

static constexpr size_t CHUNK_DATA_BYTES = 192; // 48 floats per packet
static constexpr size_t PACKET_MAX_BYTES = 4 + CHUNK_DATA_BYTES; // 196 bytes

// Commands (PC -> Arduino)
enum FlCommand : uint8_t {
  CMD_REQUEST_CHUNK   = 0x02,
  CMD_BEGIN_DOWNLOAD  = 0x03,
  CMD_COMMIT_DOWNLOAD = 0x04
};

// Status codes (Arduino -> PC)
enum FlStatus : uint8_t {
  STATUS_IDLE           = 0x00,
  STATUS_EPOCH_READY    = 0x01,
  STATUS_DOWNLOAD_READY = 0x02,
  STATUS_COMMITTED      = 0x03,
  STATUS_CRC_ERROR      = 0xFF
};

static BLEService flService(SERVICE_UUID);
static BLECharacteristic ctrlChar(CTRL_CHAR_UUID, BLERead | BLEWrite | BLENotify, 16);
static BLECharacteristic uploadChar(UPLOAD_CHAR_UUID, BLENotify, PACKET_MAX_BYTES);
static BLECharacteristic downloadChar(DOWNLOAD_CHAR_UUID, BLEWrite, PACKET_MAX_BYTES);

static float*   g_weights      = nullptr;
static size_t   g_total_bytes  = 0;
static bool     g_busy         = false;
static bool     g_new_weights  = false;
static uint32_t g_expected_crc = 0;

// IEEE 802.3 CRC-32 (matches Python zlib.crc32)
static uint32_t compute_crc32(const uint8_t* data, size_t len) {
  uint32_t crc = 0xFFFFFFFF;
  for (size_t i = 0; i < len; i++) {
    crc ^= data[i];
    for (int b = 0; b < 8; b++) {
      crc = (crc >> 1) ^ (0xEDB88320 & -(crc & 1));
    }
  }
  return ~crc;
}

static void send_status_packet(uint8_t status, uint32_t val1, uint32_t val2) {
  uint8_t pkt[16] = {0};
  uint16_t total_chunks = (g_total_bytes + CHUNK_DATA_BYTES - 1) / CHUNK_DATA_BYTES;
  pkt[0] = status;
  memcpy(&pkt[2], &total_chunks, sizeof(uint16_t));
  memcpy(&pkt[4], &val1,         sizeof(uint32_t));
  memcpy(&pkt[8], &val2,         sizeof(uint32_t));
  ctrlChar.writeValue(pkt, sizeof(pkt));
}

static void send_weight_chunk(uint16_t chunk_idx) {
  size_t offset = static_cast<size_t>(chunk_idx) * CHUNK_DATA_BYTES;
  if (offset >= g_total_bytes) return;

  uint16_t len = static_cast<uint16_t>(min(CHUNK_DATA_BYTES, g_total_bytes - offset));
  uint8_t pkt[PACKET_MAX_BYTES] = {0};
  memcpy(&pkt[0], &chunk_idx, sizeof(uint16_t));
  memcpy(&pkt[2], &len,       sizeof(uint16_t));
  memcpy(&pkt[4], reinterpret_cast<const uint8_t*>(g_weights) + offset, len);

  uploadChar.writeValue(pkt, 4 + len);
}

static void on_ctrl_written(BLEDevice central, BLECharacteristic characteristic) {
  const uint8_t* buf = characteristic.value();
  int len = characteristic.valueLength();
  if (len < 1) return;

  uint8_t cmd = buf[0];
  if (cmd == CMD_REQUEST_CHUNK && len >= 3) {
    uint16_t chunk_idx = 0;
    memcpy(&chunk_idx, &buf[1], sizeof(uint16_t));
    send_weight_chunk(chunk_idx);
  }
  else if (cmd == CMD_BEGIN_DOWNLOAD && len >= 9) {
    uint32_t incoming_bytes = 0;
    memcpy(&incoming_bytes, &buf[1], sizeof(uint32_t));
    memcpy(&g_expected_crc, &buf[5], sizeof(uint32_t));
    if (incoming_bytes == g_total_bytes) {
      send_status_packet(STATUS_DOWNLOAD_READY, static_cast<uint32_t>(g_total_bytes), g_expected_crc);
    } else {
      send_status_packet(STATUS_CRC_ERROR, incoming_bytes, static_cast<uint32_t>(g_total_bytes));
    }
  }
  else if (cmd == CMD_COMMIT_DOWNLOAD) {
    uint32_t actual_crc = compute_crc32(reinterpret_cast<const uint8_t*>(g_weights), g_total_bytes);
    if (actual_crc == g_expected_crc) {
      g_new_weights = true;
      g_busy = false; // Unblock training for the next epoch
      send_status_packet(STATUS_COMMITTED, actual_crc, 0);
    } else {
      send_status_packet(STATUS_CRC_ERROR, actual_crc, g_expected_crc);
    }
  }
}

static void on_download_written(BLEDevice central, BLECharacteristic characteristic) {
  const uint8_t* buf = characteristic.value();
  int pkt_len = characteristic.valueLength();
  // Serial.print("DL write pkt_len = ");
  // Serial.println(pkt_len);
  if (pkt_len < 4) return;

  uint16_t chunk_idx = 0, data_len = 0;
  memcpy(&chunk_idx, &buf[0], sizeof(uint16_t));
  memcpy(&data_len,  &buf[2], sizeof(uint16_t));

  size_t offset = static_cast<size_t>(chunk_idx) * CHUNK_DATA_BYTES;
  if (offset + data_len <= g_total_bytes && (4 + data_len) <= static_cast<size_t>(pkt_len)) {
    memcpy(reinterpret_cast<uint8_t*>(g_weights) + offset, &buf[4], data_len);
  }
}

void fl_ble_init(const char* device_name, float* weights_buf, size_t num_weights) {
  g_weights     = weights_buf;
  g_total_bytes = num_weights * sizeof(float);

  if (!BLE.begin()) {
    Serial.println("ERROR: Failed to initialize BLE!");
    while (1);
  }

  BLE.setLocalName(device_name);
  BLE.setAdvertisedService(flService);

  flService.addCharacteristic(ctrlChar);
  flService.addCharacteristic(uploadChar);
  flService.addCharacteristic(downloadChar);
  BLE.addService(flService);

  ctrlChar.setEventHandler(BLEWritten, on_ctrl_written);
  downloadChar.setEventHandler(BLEWritten, on_download_written);

  send_status_packet(STATUS_IDLE, 0, 0);
  BLE.advertise();
}

void fl_ble_poll() {
  BLE.poll();
}

void fl_ble_notify_epoch_ready(uint32_t samples_in_epoch) {
  g_busy = true;
  uint32_t crc = compute_crc32(reinterpret_cast<const uint8_t*>(g_weights), g_total_bytes);
  send_status_packet(STATUS_EPOCH_READY, samples_in_epoch, crc);
}

bool fl_ble_is_busy() {
  return g_busy;
}

bool fl_ble_has_new_global_weights() {
  if (g_new_weights) {
    g_new_weights = false;
    return true;
  }
  return false;
}