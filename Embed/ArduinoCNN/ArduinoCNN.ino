#include <Arduino.h>
#include <ArduinoBLE.h>
#include <CppCNN.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "fl_ble.h"

// ============================================================
// 1. Board & Protocol Configuration
// ============================================================

// Change to "RacketFL_02" when flashing the second Arduino
constexpr const char* DEVICE_NAME = "RacketFL_02";

constexpr int MAX_BATCH_SIZE = BATCH_SIZE;
constexpr float NORM_EPSILON = 1e-8f;

constexpr uint32_t MAGIC_NUMBER = 0x52414943;
constexpr uint32_t SERIAL_TIMEOUT_MS = 10000;

constexpr size_t CHUNK_SIZE = 512;
constexpr size_t TX_CHUNK_SIZE = 32;
constexpr uint8_t CHUNK_ACK = 0x06;
constexpr int HEADER_SIZE = 19;

enum SerialCommand : uint8_t
{
    INIT_MODEL  = 0x01,
    TRAIN_BATCH = 0x02,
    EVAL_BATCH  = 0x03,
    GET_WEIGHTS = 0x04,
    END_EPOCH   = 0x05,
    PREDICT     = 0x06   // Like EVAL_BATCH, but also returns per-sample probabilities
};

struct PacketHeader
{
    uint32_t magic;
    uint8_t  command;
    uint32_t batch_id;
    uint16_t batch_size;
    uint32_t payload_length;
    uint32_t expected_crc;
};

static_assert(sizeof(float) == 4, "Protocol requires 32-bit float");

// ============================================================
// 2. Static SRAM Working Buffers & State
// ============================================================

// Contiguous weight buffer shared directly with fl_ble (1,148 floats = 4,592 B)
static float model_weights[NUM_PARAMS];

static float norm_mean[INPUT_CHANNELS];
static float norm_variance[INPUT_CHANNELS];
static float norm_inv_std[INPUT_CHANNELS];

// Mini-batch buffer in SRAM: (8, 1200) = 38,400 bytes
static float batch_data[MAX_BATCH_SIZE * INPUT_SIZE];
static uint8_t batch_labels[MAX_BATCH_SIZE];
// Softmax output per sample for PREDICT: (8, 4) = 128 bytes
static float batch_probabilities[MAX_BATCH_SIZE * NUM_CLASSES];

static bool model_initialized = false;
static uint32_t last_batch_id = 0;
static uint32_t epoch_sample_count = 0;

// ============================================================
// 3. Low-Level Serial, CRC-32 & BLE Keep-Alive Helpers
// ============================================================

uint32_t crc32_update(uint32_t crc, const uint8_t* data, size_t len)
{
    for (size_t i = 0; i < len; i++)
    {
        crc ^= data[i];
        for (int b = 0; b < 8; b++)
        {
            crc = (crc >> 1) ^ (0xEDB88320UL & -(crc & 1UL));
        }
    }
    return crc;
}

uint16_t read_uint16(const uint8_t* buf)
{
    return static_cast<uint16_t>(buf[0]) |
           (static_cast<uint16_t>(buf[1]) << 8);
}

uint32_t read_uint32(const uint8_t* buf)
{
    return static_cast<uint32_t>(buf[0]) |
           (static_cast<uint32_t>(buf[1]) << 8) |
           (static_cast<uint32_t>(buf[2]) << 16) |
           (static_cast<uint32_t>(buf[3]) << 24);
}

bool read_exact(uint8_t* destination, size_t num_bytes)
{
    size_t received = 0;
    uint32_t start_ms = millis();

    while (received < num_bytes)
    {
        // Keep BLE radio serviced during multi-kilobyte USB Serial transfers
        fl_ble_poll();

        while (Serial.available() > 0 && received < num_bytes)
        {
            int byte_val = Serial.read();
            if (byte_val >= 0)
            {
                destination[received++] = static_cast<uint8_t>(byte_val);
                start_ms = millis();
            }
        }

        if ((millis() - start_ms) > SERIAL_TIMEOUT_MS)
        {
            return false;
        }
    }
    return true;
}

bool write_exact(const uint8_t* source, size_t num_bytes)
{
    size_t sent = 0;
    uint32_t start_ms = millis();

    while (sent < num_bytes)
    {
        fl_ble_poll();

        size_t to_send = num_bytes - sent;
        if (to_send > 64)
        {
            to_send = 64;
        }

        size_t written = Serial.write(source + sent, to_send);
        if (written > 0)
        {
            sent += written;
            start_ms = millis();
        }
        else if ((millis() - start_ms) > SERIAL_TIMEOUT_MS)
        {
            return false;
        }
    }
    return true;
}

bool wait_for_ack()
{
    uint8_t ack = 0;
    if (!read_exact(&ack, 1))
    {
        return false;
    }
    return ack == CHUNK_ACK;
}

bool receive_header(PacketHeader& header)
{
    uint8_t raw[HEADER_SIZE];
    if (!read_exact(raw, HEADER_SIZE))
    {
        Serial.println("ERROR_HEADER_TIMEOUT");
        return false;
    }

    header.magic          = read_uint32(&raw[0]);
    header.command        = raw[4];
    header.batch_id       = read_uint32(&raw[5]);
    header.batch_size     = read_uint16(&raw[9]);
    header.payload_length = read_uint32(&raw[11]);
    header.expected_crc   = read_uint32(&raw[15]);

    if (header.magic != MAGIC_NUMBER)
    {
        Serial.println("ERROR_MAGIC");
        return false;
    }

    Serial.write(CHUNK_ACK);
    return true;
}

bool receive_payload(uint8_t* destination, size_t total_bytes, uint32_t& crc)
{
    size_t offset = 0;
    while (offset < total_bytes)
    {
        size_t chunk_len = total_bytes - offset;
        if (chunk_len > CHUNK_SIZE)
        {
            chunk_len = CHUNK_SIZE;
        }

        if (!read_exact(destination + offset, chunk_len))
        {
            Serial.print("ERROR_RX_TIMEOUT,");
            Serial.print(offset);
            Serial.print(",");
            Serial.println(total_bytes);
            return false;
        }

        crc = crc32_update(crc, destination + offset, chunk_len);
        offset += chunk_len;
        Serial.write(CHUNK_ACK);
    }
    return true;
}

// ============================================================
// 4. On-Device Z-Normalization
// ============================================================

bool initialize_normalization()
{
    for (int c = 0; c < INPUT_CHANNELS; c++)
    {
        if (!isfinite(norm_mean[c]) ||
            !isfinite(norm_variance[c]) ||
            norm_variance[c] < 0.0f)
        {
            return false;
        }

        float std_value = sqrtf(norm_variance[c]);
        if (std_value < NORM_EPSILON)
        {
            std_value = NORM_EPSILON;
        }
        norm_inv_std[c] = 1.0f / std_value;
    }
    return true;
}

bool normalize_batch(uint16_t B)
{
    for (int n = 0; n < B; n++)
    {
        for (int t = 0; t < WINDOW_SIZE; t++)
        {
            for (int c = 0; c < INPUT_CHANNELS; c++)
            {
                int idx = n * INPUT_SIZE + t * INPUT_CHANNELS + c;
                batch_data[idx] =
                    (batch_data[idx] - norm_mean[c]) * norm_inv_std[c];

                if (!isfinite(batch_data[idx]))
                {
                    return false;
                }
            }
        }
    }
    return true;
}

// ============================================================
// 5. Serial Command Handlers (Training + BLE FL Hooks)
// ============================================================

bool handle_initialization(const PacketHeader& header)
{
    if (fl_ble_is_busy())
    {
        Serial.println("ERROR_BLE_BUSY");
        return false;
    }

    constexpr size_t weights_bytes  = NUM_PARAMS * sizeof(float);
    constexpr size_t stats_bytes    = INPUT_CHANNELS * sizeof(float);
    constexpr size_t expected_bytes = weights_bytes + 2 * stats_bytes;

    if (header.batch_id != 0 ||
        header.batch_size != 0 ||
        header.payload_length != expected_bytes)
    {
        Serial.println("ERROR_INIT_HEADER");
        return false;
    }

    uint32_t crc = 0xFFFFFFFFUL;
    if (!receive_payload(reinterpret_cast<uint8_t*>(model_weights), weights_bytes, crc) ||
        !receive_payload(reinterpret_cast<uint8_t*>(norm_mean), stats_bytes, crc) ||
        !receive_payload(reinterpret_cast<uint8_t*>(norm_variance), stats_bytes, crc))
    {
        return false;
    }

    crc = ~crc;
    if (crc != header.expected_crc)
    {
        Serial.println("ERROR_CRC_MISMATCH");
        return false;
    }

    for (int i = 0; i < NUM_PARAMS; i++)
    {
        if (!isfinite(model_weights[i]))
        {
            Serial.println("ERROR_NONFINITE_WEIGHTS");
            return false;
        }
    }

    if (!initialize_normalization())
    {
        Serial.println("ERROR_NORMALIZATION_INIT");
        return false;
    }

    if (!initialize_training(true, model_weights, NUM_PARAMS))
    {
        Serial.println("ERROR_CNN_INIT");
        return false;
    }

    model_initialized = true;
    last_batch_id = 0;
    epoch_sample_count = 0;

    Serial.print("INIT_OK,");
    Serial.println(crc);
    return true;
}

bool handle_batch(const PacketHeader& header)
{
    if (!model_initialized)
    {
        Serial.println("ERROR_NOT_INITIALIZED");
        return false;
    }

    // Block incoming batches while BLE is uploading/averaging/downloading weights
    if (fl_ble_is_busy())
    {
        Serial.println("ERROR_BLE_BUSY");
        return false;
    }

    uint16_t B = header.batch_size;
    if (B == 0 || B > MAX_BATCH_SIZE)
    {
        Serial.println("ERROR_BATCH_SIZE");
        return false;
    }

    // Support both continuous batch IDs across epochs and per-epoch resets to 1
    if (header.batch_id != last_batch_id + 1 && header.batch_id != 1)
    {
        Serial.println("ERROR_BATCH_ID");
        return false;
    }

    size_t data_bytes     = static_cast<size_t>(B) * INPUT_SIZE * sizeof(float);
    size_t label_bytes    = static_cast<size_t>(B) * sizeof(uint8_t);
    size_t expected_bytes = data_bytes + label_bytes;

    if (header.payload_length != expected_bytes)
    {
        Serial.println("ERROR_PAYLOAD_LENGTH");
        return false;
    }

    uint32_t rx_start = micros();
    uint32_t crc = 0xFFFFFFFFUL;
    if (!receive_payload(reinterpret_cast<uint8_t*>(batch_data), data_bytes, crc) ||
        !receive_payload(batch_labels, label_bytes, crc))
    {
        return false;
    }
    uint32_t receive_time_us = micros() - rx_start;

    crc = ~crc;
    if (crc != header.expected_crc)
    {
        Serial.println("ERROR_CRC_MISMATCH");
        return false;
    }

    for (uint16_t i = 0; i < B; i++)
    {
        if (batch_labels[i] >= NUM_CLASSES)
        {
            Serial.println("ERROR_INVALID_LABEL");
            return false;
        }
    }

    uint32_t norm_start = micros();
    if (!normalize_batch(B))
    {
        Serial.println("ERROR_NORMALIZATION");
        return false;
    }
    uint32_t norm_time_us = micros() - norm_start;

    uint32_t compute_start = micros();
    const bool is_predict = (header.command == PREDICT);
    auto result = (header.command == TRAIN_BATCH)
                      ? train_batch(batch_data, batch_labels, B)
                      : evaluate_batch(batch_data, batch_labels, B,
                                       is_predict ? batch_probabilities : nullptr);
    uint32_t compute_time_us = micros() - compute_start;

    fl_ble_poll();

    if (!result.success ||
        !isfinite(result.ce_loss) ||
        !isfinite(result.reg_loss) ||
        !isfinite(result.total_loss) ||
        !isfinite(result.accuracy))
    {
        Serial.println("ERROR_CNN_COMPUTE");
        return false;
    }

    last_batch_id = header.batch_id;
    if (header.command == TRAIN_BATCH)
    {
        epoch_sample_count += B;
    }

    Serial.print(is_predict ? "PREDICT_OK," : "BATCH_OK,");
    Serial.print(header.batch_id);
    Serial.print(",");
    Serial.print(B);
    Serial.print(",");
    Serial.print(crc);
    Serial.print(",");
    Serial.print(receive_time_us);
    Serial.print(",");
    Serial.print(norm_time_us);
    Serial.print(",");
    Serial.print(compute_time_us);
    Serial.print(",");
    Serial.print(result.ce_loss, 6);
    Serial.print(",");
    Serial.print(result.reg_loss, 6);
    Serial.print(",");
    Serial.print(result.total_loss, 6);
    Serial.print(",");
    Serial.print(result.accuracy, 6);
    Serial.print(",");
    Serial.print(get_optimizer_step());

    // PREDICT: append B x NUM_CLASSES probabilities, sample by sample
    if (is_predict)
    {
        for (int i = 0; i < B * NUM_CLASSES; i++)
        {
            Serial.print(",");
            Serial.print(batch_probabilities[i], 6);
        }
    }
    Serial.println();
    return true;
}

bool handle_get_weights(const PacketHeader& header)
{
    if (!model_initialized)
    {
        Serial.println("ERROR_NOT_INITIALIZED");
        return false;
    }

    if (header.payload_length != 0 || header.expected_crc != 0)
    {
        Serial.println("ERROR_GET_WEIGHTS_HEADER");
        return false;
    }

    get_model_weights(model_weights);

    size_t total_bytes = NUM_PARAMS * sizeof(float);
    const uint8_t* raw = reinterpret_cast<const uint8_t*>(model_weights);
    uint32_t crc = ~crc32_update(0xFFFFFFFFUL, raw, total_bytes);

    Serial.print("WEIGHTS_OK,");
    Serial.print(NUM_PARAMS);
    Serial.print(",");
    Serial.println(crc);

    // Wait for PC ready ACK before streaming 32-byte weight chunks
    if (!wait_for_ack())
    {
        return false;
    }

    size_t offset = 0;
    while (offset < total_bytes)
    {
        size_t chunk_len = total_bytes - offset;
        if (chunk_len > TX_CHUNK_SIZE)
        {
            chunk_len = TX_CHUNK_SIZE;
        }

        if (!write_exact(raw + offset, chunk_len))
        {
            return false;
        }
        if (!wait_for_ack())
        {
            return false;
        }
        offset += chunk_len;
    }
    return true;
}

bool handle_end_epoch(const PacketHeader& header)
{
    if (!model_initialized)
    {
        Serial.println("ERROR_NOT_INITIALIZED");
        return false;
    }

    if (fl_ble_is_busy())
    {
        Serial.println("ERROR_BLE_BUSY");
        return false;
    }

    if (header.payload_length != 0 || header.expected_crc != 0)
    {
        Serial.println("ERROR_END_EPOCH_HEADER");
        return false;
    }

    // Export updated parameters from CppCNN into contiguous BLE buffer
    get_model_weights(model_weights);

    uint32_t samples_trained =
        (header.batch_size > 0) ? header.batch_size : epoch_sample_count;
    epoch_sample_count = 0;

    // Non-blocking: locks weights, computes CRC-32, and stages STATUS_EPOCH_READY
    fl_ble_notify_epoch_ready(samples_trained);

    Serial.print("EPOCH_READY_BLE,");
    Serial.println(samples_trained);
    return true;
}

// ============================================================
// 6. Setup & Main Loop
// ============================================================

void setup()
{
    Serial.begin(115200);
    while (!Serial && millis() < 3000)
    {
        delay(10);
    }

    fl_ble_init(DEVICE_NAME, model_weights, NUM_PARAMS);
    Serial.println("ARDUINO_READY");
}

void loop()
{
    fl_ble_poll();

    // Load averaged global weights into CppCNN once BLE download commits
    if (fl_ble_has_new_global_weights())
    {
        if (!initialize_training(true, model_weights, NUM_PARAMS))
        {
            Serial.println("ERROR_APPLY_GLOBAL_WEIGHTS");
            return;
        }

        Serial.print("GLOBAL_WEIGHTS_APPLIED,");
        Serial.println(model_weights[0], 6);
        Serial.flush();
    }

    if (Serial.available() == 0)
    {
        return;
    }

    PacketHeader header;
    if (!receive_header(header))
    {
        return;
    }

    switch (header.command)
    {
        case INIT_MODEL:
            handle_initialization(header);
            break;

        case TRAIN_BATCH:
        case EVAL_BATCH:
        case PREDICT:
            handle_batch(header);
            break;

        case GET_WEIGHTS:
            handle_get_weights(header);
            break;

        case END_EPOCH:
            handle_end_epoch(header);
            break;

        default:
            Serial.println("ERROR_COMMAND");
            break;
    }
}