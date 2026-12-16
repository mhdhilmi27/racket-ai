#include <Arduino.h>
#include <ArduinoBLE.h>
#include <CppCNN.h>
#include <TinyMLShield.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "fl_ble.h"
#include "mode_manager.h"
#include "imu_buffer.h"
#include "live_inference.h"
#include "model_storage.h"
#include "data_collection_cl.h"
#include "continual_learning.h"


// ============================================================
// 1. Board and protocol configuration
// ============================================================

constexpr const char* DEVICE_NAME = "RacketFL_10";

constexpr int MAX_BATCH_SIZE = BATCH_SIZE;

constexpr float NORM_EPSILON = 1e-8f;

constexpr uint32_t MAGIC_NUMBER = 0x52414943;

constexpr uint32_t SERIAL_TIMEOUT_MS = 10000;
constexpr uint32_t SERIAL_STARTUP_TIMEOUT_MS = 3000;

constexpr size_t CHUNK_SIZE = 512;
constexpr size_t TX_CHUNK_SIZE = 32;

constexpr uint8_t CHUNK_ACK = 0x06;

constexpr int HEADER_SIZE = 19;


// ============================================================
// 2. Serial commands
// ============================================================

enum SerialCommand : uint8_t
{
    INIT_MODEL  = 0x01,
    TRAIN_BATCH = 0x02,
    EVAL_BATCH  = 0x03,
    GET_WEIGHTS = 0x04,

    END_EPOCH   = 0x05,
    PREDICT     = 0x06,
    SAVE_MODEL  = 0x07,

    ENABLE_FL   = 0x08,
    DISABLE_FL  = 0x09,
    ERASE_MODEL = 0x0A
};


// Serialized packet size: 19 bytes.
//
// Fields are decoded manually to avoid C++ structure padding.

struct PacketHeader
{
    uint32_t magic;
    uint8_t  command;
    uint32_t batch_id;
    uint16_t batch_size;
    uint32_t payload_length;
    uint32_t expected_crc;
};


static_assert(
    sizeof(float) == 4,
    "Protocol requires 32-bit float"
);


// ============================================================
// 3. Application state
// ============================================================

static bool model_initialized = false;

static bool model_dirty = false;

static bool ble_initialized = false;

static bool fl_enabled = false;

static bool fl_round_pending = false;

static bool live_inference_available = false;


static OperatingMode previous_mode =
    OperatingMode::ON_DEVICE_LEARNING;


static uint32_t last_batch_id = 0;

static uint32_t epoch_sample_count = 0;


// ============================================================
// 4. Static SRAM working buffers
// ============================================================

// USB and flash weight buffer.
//
// Shape: (1148,)
// Size: 4592 bytes

static float model_weights[NUM_PARAMS];


// Dedicated BLE weight exchange buffer.
//
// Shape: (1148,)
// Size: 4592 bytes

static float ble_model_weights[NUM_PARAMS];


// Normalization statistics.
//
// Shape: (6,)

static float norm_mean[INPUT_CHANNELS];

static float norm_variance[INPUT_CHANNELS];

static float norm_inv_std[INPUT_CHANNELS];


// Shared USB and continual learning batch buffer.
//
// Shape: (8, 200, 6)
// Flattened shape: (9600,)
// Size: 38400 bytes

static float batch_data[
    MAX_BATCH_SIZE * INPUT_SIZE
];


// Classification labels.
//
// Shape: (8,)

static uint8_t batch_labels[MAX_BATCH_SIZE];


// Prediction probabilities.
//
// Shape: (8, 4)

static float batch_probabilities[
    MAX_BATCH_SIZE * NUM_CLASSES
];


// ============================================================
// 5. BLE helper functions
// ============================================================

static void poll_ble()
{
    if (ble_initialized)
    {
        fl_ble_poll();
    }
}


static bool ble_is_busy()
{
    if (!ble_initialized)
    {
        return false;
    }

    return fl_ble_is_busy();
}


static bool fl_sync_pending()
{
    return fl_round_pending || ble_is_busy();
}


// Initialize BLE only when ENABLE_FL is received.

static void initialize_ble()
{
    if (ble_initialized)
    {
        return;
    }


    fl_ble_init(
        DEVICE_NAME,
        ble_model_weights,
        NUM_PARAMS
    );


    ble_initialized = true;
}


// ============================================================
// 6. CRC32
// ============================================================

// Initial CRC: 0xFFFFFFFF
// Final CRC:   bitwise complement

uint32_t crc32_update(
    uint32_t crc,
    const uint8_t* data,
    size_t len
)
{
    for (size_t i = 0; i < len; i++)
    {
        crc ^= data[i];

        for (int b = 0; b < 8; b++)
        {
            crc =
                (crc >> 1)
                ^
                (
                    0xEDB88320UL
                    & -(crc & 1UL)
                );
        }
    }

    return crc;
}


// ============================================================
// 7. Little-endian decoding
// ============================================================

uint16_t read_uint16(const uint8_t* buf)
{
    return
        static_cast<uint16_t>(buf[0])
        |
        (static_cast<uint16_t>(buf[1]) << 8);
}


uint32_t read_uint32(const uint8_t* buf)
{
    return
        static_cast<uint32_t>(buf[0])
        |
        (static_cast<uint32_t>(buf[1]) << 8)
        |
        (static_cast<uint32_t>(buf[2]) << 16)
        |
        (static_cast<uint32_t>(buf[3]) << 24);
}


// ============================================================
// 8. USB reception
// ============================================================

bool read_exact(
    uint8_t* destination,
    size_t num_bytes
)
{
    size_t received = 0;

    uint32_t last_receive_time = millis();


    while (received < num_bytes)
    {
        poll_ble();

        const size_t previous_received = received;


        while (
            Serial.available() > 0
            &&
            received < num_bytes
        )
        {
            int byte_val = Serial.read();

            if (byte_val < 0)
            {
                break;
            }


            destination[received++] =
                static_cast<uint8_t>(byte_val);

            last_receive_time = millis();
        }


        if (
            millis() - last_receive_time
            > SERIAL_TIMEOUT_MS
        )
        {
            return false;
        }


        if (received == previous_received)
        {
            delay(1);
        }
    }


    return true;
}


// ============================================================
// 9. USB transmission
// ============================================================

bool write_exact(
    const uint8_t* source,
    size_t num_bytes
)
{
    size_t sent = 0;

    uint32_t last_send_time = millis();


    while (sent < num_bytes)
    {
        poll_ble();


        size_t to_send = num_bytes - sent;


        if (to_send > 64)
        {
            to_send = 64;
        }


        size_t written = Serial.write(
            source + sent,
            to_send
        );


        if (written > 0)
        {
            sent += written;

            last_send_time = millis();
        }
        else
        {
            if (
                millis() - last_send_time
                > SERIAL_TIMEOUT_MS
            )
            {
                return false;
            }

            delay(1);
        }
    }


    return true;
}


// ============================================================
// 10. Wait for acknowledgement
// ============================================================

bool wait_for_ack()
{
    uint8_t ack = 0;


    if (!read_exact(&ack, 1))
    {
        return false;
    }


    return ack == CHUNK_ACK;
}


// ============================================================
// 11. Receive packet header
// ============================================================

// Command handlers acknowledge the header only
// after validating the command and application state.

bool receive_header(PacketHeader& header)
{
    uint8_t raw[HEADER_SIZE];


    if (!read_exact(raw, HEADER_SIZE))
    {
        Serial.println("ERROR_HEADER_TIMEOUT");

        return false;
    }


    header.magic =
        read_uint32(&raw[0]);

    header.command =
        raw[4];

    header.batch_id =
        read_uint32(&raw[5]);

    header.batch_size =
        read_uint16(&raw[9]);

    header.payload_length =
        read_uint32(&raw[11]);

    header.expected_crc =
        read_uint32(&raw[15]);


    if (header.magic != MAGIC_NUMBER)
    {
        Serial.println("ERROR_MAGIC");

        return false;
    }


    return true;
}


// ============================================================
// 12. Receive payload with incremental CRC32
// ============================================================

bool receive_payload(
    uint8_t* destination,
    size_t total_bytes,
    uint32_t& crc
)
{
    size_t offset = 0;


    while (offset < total_bytes)
    {
        size_t chunk_len =
            total_bytes - offset;


        if (chunk_len > CHUNK_SIZE)
        {
            chunk_len = CHUNK_SIZE;
        }


        if (!read_exact(
                destination + offset,
                chunk_len
            ))
        {
            Serial.print("ERROR_RX_TIMEOUT,");
            Serial.print(offset);
            Serial.print(",");
            Serial.println(total_bytes);

            return false;
        }


        crc = crc32_update(
            crc,
            destination + offset,
            chunk_len
        );


        offset += chunk_len;


        Serial.write(CHUNK_ACK);
    }


    return true;
}


// ============================================================
// 13. Validate empty command header
// ============================================================

static bool validate_empty_header(
    const PacketHeader& header
)
{
    return
        header.batch_id == 0
        &&
        header.batch_size == 0
        &&
        header.payload_length == 0
        &&
        header.expected_crc == 0;
}


// ============================================================
// 14. Initialize normalization
// ============================================================

// inv_std[c] = 1 / max(sqrt(variance[c]), epsilon)

bool initialize_normalization()
{
    for (int c = 0; c < INPUT_CHANNELS; c++)
    {
        if (
            !isfinite(norm_mean[c])
            ||
            !isfinite(norm_variance[c])
            ||
            norm_variance[c] < 0.0f
        )
        {
            return false;
        }


        float std_value =
            sqrtf(norm_variance[c]);


        if (std_value < NORM_EPSILON)
        {
            std_value = NORM_EPSILON;
        }


        norm_inv_std[c] =
            1.0f / std_value;
    }


    return true;
}


// ============================================================
// 15. In-place batch normalization
// ============================================================

// Input:  (B, 200, 6)
// Output: (B, 200, 6)

bool normalize_batch(uint16_t B)
{
    for (int n = 0; n < B; n++)
    {
        for (int t = 0; t < WINDOW_SIZE; t++)
        {
            for (int c = 0; c < INPUT_CHANNELS; c++)
            {
                int idx =
                    n * INPUT_SIZE
                    + t * INPUT_CHANNELS
                    + c;


                batch_data[idx] =
                    (
                        batch_data[idx]
                        - norm_mean[c]
                    )
                    * norm_inv_std[c];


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
// 16. Enable federated learning
// ============================================================

static bool handle_enable_fl(
    const PacketHeader& header
)
{
    if (!validate_empty_header(header))
    {
        Serial.println("ERROR_ENABLE_FL_HEADER");

        return false;
    }


    if (fl_sync_pending())
    {
        Serial.println("ERROR_BLE_BUSY");

        return false;
    }


    Serial.write(CHUNK_ACK);


    initialize_ble();


    if (!fl_enabled)
    {
        epoch_sample_count = 0;

        fl_enabled = true;
    }


    Serial.print("FL_ENABLED,");
    Serial.println(DEVICE_NAME);


    return true;
}


// ============================================================
// 17. Disable federated learning
// ============================================================

// Logical FL deactivation.
//
// BLE remains initialized.

static bool handle_disable_fl(
    const PacketHeader& header
)
{
    if (!validate_empty_header(header))
    {
        Serial.println("ERROR_DISABLE_FL_HEADER");

        return false;
    }


    if (fl_sync_pending())
    {
        Serial.println("ERROR_BLE_BUSY");

        return false;
    }


    Serial.write(CHUNK_ACK);


    fl_enabled = false;

    epoch_sample_count = 0;


    Serial.println("FL_DISABLED");


    return true;
}


// ============================================================
// 18. Initialize CNN
// ============================================================

// Payload:
//
// Weights:  1148 float32 = 4592 bytes
// Mean:        6 float32 =   24 bytes
// Variance:    6 float32 =   24 bytes
//
// Total: 4640 bytes

bool handle_initialization(
    const PacketHeader& header
)
{
    if (fl_sync_pending())
    {
        Serial.println("ERROR_BLE_BUSY");

        return false;
    }


    constexpr size_t weights_bytes =
        NUM_PARAMS * sizeof(float);

    constexpr size_t stats_bytes =
        INPUT_CHANNELS * sizeof(float);

    constexpr size_t expected_bytes =
        weights_bytes + 2 * stats_bytes;


    if (
        header.batch_id != 0
        ||
        header.batch_size != 0
        ||
        header.payload_length != expected_bytes
    )
    {
        Serial.println("ERROR_INIT_HEADER");

        return false;
    }


    // Accept header.
    model_initialized = false;

    Serial.write(CHUNK_ACK);


    // Receive weights and normalization statistics.
    uint32_t crc = 0xFFFFFFFFUL;


    if (!receive_payload(
            reinterpret_cast<uint8_t*>(model_weights),
            weights_bytes,
            crc
        ))
    {
        return false;
    }


    if (!receive_payload(
            reinterpret_cast<uint8_t*>(norm_mean),
            stats_bytes,
            crc
        ))
    {
        return false;
    }


    if (!receive_payload(
            reinterpret_cast<uint8_t*>(norm_variance),
            stats_bytes,
            crc
        ))
    {
        return false;
    }


    // Verify CRC.
    crc = ~crc;


    if (crc != header.expected_crc)
    {
        Serial.println("ERROR_CRC_MISMATCH");

        return false;
    }


    // Validate weights.
    for (int i = 0; i < NUM_PARAMS; i++)
    {
        if (!isfinite(model_weights[i]))
        {
            Serial.println("ERROR_NONFINITE_WEIGHTS");

            return false;
        }
    }


    // Initialize normalization.
    if (!initialize_normalization())
    {
        Serial.println("ERROR_NORMALIZATION_INIT");

        return false;
    }


    // Check BLE state again before replacing the CNN.
    if (fl_sync_pending())
    {
        Serial.println("ERROR_BLE_BUSY");

        return false;
    }


    // Initialize model and Adam optimizer.
    if (!initialize_training(
            true,
            model_weights,
            NUM_PARAMS
        ))
    {
        Serial.println("ERROR_CNN_INIT");

        return false;
    }


    model_initialized = true;

    model_dirty = true;

    last_batch_id = 0;

    epoch_sample_count = 0;


    Serial.print("INIT_OK,");
    Serial.println(crc);


    return true;
}


// ============================================================
// 19. Receive and process one batch
// ============================================================

// Supported commands:
//
// TRAIN_BATCH
// EVAL_BATCH
// PREDICT
//
// X: (B, 200, 6), float32
// y: (B,), uint8

bool handle_batch(const PacketHeader& header)
{
    // --------------------------------------------------------
    // 19.1 Validate application state
    // --------------------------------------------------------

    if (!model_initialized)
    {
        Serial.println("ERROR_NOT_INITIALIZED");

        return false;
    }


    if (fl_sync_pending())
    {
        Serial.println("ERROR_BLE_BUSY");

        return false;
    }


    // --------------------------------------------------------
    // 19.2 Validate batch size
    // --------------------------------------------------------

    const uint16_t B = header.batch_size;


    if (B == 0 || B > MAX_BATCH_SIZE)
    {
        Serial.println("ERROR_BATCH_SIZE");

        return false;
    }


    // --------------------------------------------------------
    // 19.3 Validate batch ID
    // --------------------------------------------------------

    bool valid_batch_id =
        header.batch_id == last_batch_id + 1;


    if (fl_enabled && header.batch_id == 1)
    {
        valid_batch_id = true;
    }


    if (!valid_batch_id)
    {
        Serial.println("ERROR_BATCH_ID");

        return false;
    }


    // --------------------------------------------------------
    // 19.4 Validate payload size
    // --------------------------------------------------------

    const size_t data_bytes =
        static_cast<size_t>(B)
        * INPUT_SIZE
        * sizeof(float);


    const size_t label_bytes =
        static_cast<size_t>(B)
        * sizeof(uint8_t);


    const size_t expected_bytes =
        data_bytes + label_bytes;


    if (header.payload_length != expected_bytes)
    {
        Serial.println("ERROR_PAYLOAD_LENGTH");

        return false;
    }


    Serial.write(CHUNK_ACK);


    // --------------------------------------------------------
    // 19.5 Receive payload
    // --------------------------------------------------------

    uint32_t rx_start = micros();

    uint32_t crc = 0xFFFFFFFFUL;


    if (!receive_payload(
            reinterpret_cast<uint8_t*>(batch_data),
            data_bytes,
            crc
        ))
    {
        return false;
    }


    if (!receive_payload(
            batch_labels,
            label_bytes,
            crc
        ))
    {
        return false;
    }


    uint32_t receive_time_us =
        micros() - rx_start;


    // --------------------------------------------------------
    // 19.6 Verify CRC
    // --------------------------------------------------------

    crc = ~crc;


    if (crc != header.expected_crc)
    {
        Serial.println("ERROR_CRC_MISMATCH");

        return false;
    }


    // --------------------------------------------------------
    // 19.7 Validate classification labels
    // --------------------------------------------------------

    for (uint16_t i = 0; i < B; i++)
    {
        if (batch_labels[i] >= NUM_CLASSES)
        {
            Serial.println("ERROR_INVALID_LABEL");

            return false;
        }
    }


    // --------------------------------------------------------
    // 19.8 Validate raw IMU data
    // --------------------------------------------------------

    for (
        size_t i = 0;
        i < static_cast<size_t>(B) * INPUT_SIZE;
        i++
    )
    {
        if (!isfinite(batch_data[i]))
        {
            Serial.println("ERROR_NONFINITE");

            return false;
        }
    }


    // --------------------------------------------------------
    // 19.9 Normalize input
    // --------------------------------------------------------

    uint32_t norm_start = micros();


    if (!normalize_batch(B))
    {
        Serial.println("ERROR_NORMALIZATION");

        return false;
    }


    uint32_t norm_time_us =
        micros() - norm_start;


    if (fl_sync_pending())
    {
        Serial.println("ERROR_BLE_BUSY");

        return false;
    }


    // --------------------------------------------------------
    // 19.10 Execute CNN computation
    // --------------------------------------------------------

    uint32_t compute_start = micros();


    const bool is_training =
        header.command == TRAIN_BATCH;

    const bool is_predict =
        header.command == PREDICT;


    TrainingResult result;


    if (is_training)
    {
        result = train_batch(
            batch_data,
            batch_labels,
            B
        );
    }
    else
    {
        result = evaluate_batch(
            batch_data,
            batch_labels,
            B,
            is_predict
                ? batch_probabilities
                : nullptr
        );
    }


    uint32_t compute_time_us =
        micros() - compute_start;


    poll_ble();


    // --------------------------------------------------------
    // 19.11 Validate computation result
    // --------------------------------------------------------

    if (
        !result.success
        ||
        !isfinite(result.ce_loss)
        ||
        !isfinite(result.reg_loss)
        ||
        !isfinite(result.total_loss)
        ||
        !isfinite(result.accuracy)
    )
    {
        model_initialized = false;

        Serial.println("ERROR_CNN_COMPUTE");

        return false;
    }


    // --------------------------------------------------------
    // 19.12 Validate prediction probabilities
    // --------------------------------------------------------

    if (is_predict)
    {
        for (int i = 0; i < B * NUM_CLASSES; i++)
        {
            if (
                !isfinite(batch_probabilities[i])
                ||
                batch_probabilities[i] < 0.0f
                ||
                batch_probabilities[i] > 1.0f
            )
            {
                Serial.println(
                    "ERROR_INVALID_PROBABILITY"
                );

                return false;
            }
        }
    }


    // --------------------------------------------------------
    // 19.13 Update application state
    // --------------------------------------------------------

    last_batch_id = header.batch_id;


    if (is_training)
    {
        model_dirty = true;


        if (fl_enabled)
        {
            epoch_sample_count += B;
        }
    }


    // --------------------------------------------------------
    // 19.14 Return batch metrics
    // --------------------------------------------------------

    Serial.print(
        is_predict
            ? "PREDICT_OK,"
            : "BATCH_OK,"
    );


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


    // --------------------------------------------------------
    // 19.15 Append prediction probabilities
    // --------------------------------------------------------

    if (is_predict)
    {
        for (int i = 0; i < B * NUM_CLASSES; i++)
        {
            Serial.print(",");

            Serial.print(
                batch_probabilities[i],
                6
            );
        }
    }


    Serial.println();


    return true;
}


// ============================================================
// 20. Export model weights through USB
// ============================================================

bool handle_get_weights(
    const PacketHeader& header
)
{
    if (!model_initialized)
    {
        Serial.println("ERROR_NOT_INITIALIZED");

        return false;
    }


    if (fl_sync_pending())
    {
        Serial.println("ERROR_BLE_BUSY");

        return false;
    }


    if (
        header.payload_length != 0
        ||
        header.expected_crc != 0
        ||
        header.batch_size != 0
    )
    {
        Serial.println("ERROR_GET_WEIGHTS_HEADER");

        return false;
    }


    Serial.write(CHUNK_ACK);


    get_model_weights(model_weights);


    const size_t total_bytes =
        NUM_PARAMS * sizeof(float);


    const uint8_t* raw =
        reinterpret_cast<const uint8_t*>(
            model_weights
        );


    uint32_t crc = ~crc32_update(
        0xFFFFFFFFUL,
        raw,
        total_bytes
    );


    Serial.print("WEIGHTS_OK,");

    Serial.print(NUM_PARAMS);
    Serial.print(",");

    Serial.println(crc);


    // Wait for PC readiness.
    if (!wait_for_ack())
    {
        return false;
    }


    // Transmit acknowledged chunks.
    size_t offset = 0;


    while (offset < total_bytes)
    {
        size_t chunk_len =
            total_bytes - offset;


        if (chunk_len > TX_CHUNK_SIZE)
        {
            chunk_len = TX_CHUNK_SIZE;
        }


        if (!write_exact(
                raw + offset,
                chunk_len
            ))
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


// ============================================================
// 21. End local epoch and trigger federated synchronization
// ============================================================

bool handle_end_epoch(
    const PacketHeader& header
)
{
    if (!model_initialized)
    {
        Serial.println("ERROR_NOT_INITIALIZED");

        return false;
    }


    if (!fl_enabled || !ble_initialized)
    {
        Serial.println("ERROR_FL_DISABLED");

        return false;
    }


    if (fl_sync_pending())
    {
        Serial.println("ERROR_BLE_BUSY");

        return false;
    }


    if (
        header.payload_length != 0
        ||
        header.expected_crc != 0
    )
    {
        Serial.println("ERROR_END_EPOCH_HEADER");

        return false;
    }


    uint32_t samples_trained =
        header.batch_size > 0
            ? header.batch_size
            : epoch_sample_count;


    if (samples_trained == 0)
    {
        Serial.println("ERROR_NO_TRAINING_SAMPLES");

        return false;
    }


    Serial.write(CHUNK_ACK);


    // Export local model to dedicated BLE buffer.
    get_model_weights(ble_model_weights);


    // Start nonblocking BLE synchronization.
    fl_round_pending = true;


    fl_ble_notify_epoch_ready(samples_trained);


    epoch_sample_count = 0;


    Serial.print("EPOCH_READY_BLE,");
    Serial.println(samples_trained);


    return true;
}


// ============================================================
// 22. Apply global weights received from BLE
// ============================================================

static void process_global_weights()
{
    if (!ble_initialized)
    {
        return;
    }


    if (!fl_ble_has_new_global_weights())
    {
        return;
    }


    // Validate synchronization state.
    if (
        !fl_enabled
        ||
        !fl_round_pending
        ||
        get_mode() != OperatingMode::ON_DEVICE_LEARNING
    )
    {
        if (Serial)
        {
            Serial.println(
                "GLOBAL_WEIGHTS_IGNORED"
            );
        }

        return;
    }


    if (!model_initialized)
    {
        fl_round_pending = false;


        if (Serial)
        {
            Serial.println("ERROR_NOT_INITIALIZED");
        }

        return;
    }


    // Validate received global weights.
    for (int i = 0; i < NUM_PARAMS; i++)
    {
        if (!isfinite(ble_model_weights[i]))
        {
            fl_round_pending = false;


            if (Serial)
            {
                Serial.println(
                    "ERROR_INVALID_GLOBAL_WEIGHTS"
                );
            }

            return;
        }
    }


    uint32_t saved_batch_id = last_batch_id;


    // Existing FL behavior:
    // Importing global weights also resets Adam.
    if (!initialize_training(
            true,
            ble_model_weights,
            NUM_PARAMS
        ))
    {
        model_initialized = false;

        fl_round_pending = false;


        if (Serial)
        {
            Serial.println(
                "ERROR_APPLY_GLOBAL_WEIGHTS"
            );
        }

        return;
    }


    model_initialized = true;

    last_batch_id = saved_batch_id;

    model_dirty = true;

    fl_round_pending = false;


    if (Serial)
    {
        Serial.print("GLOBAL_WEIGHTS_APPLIED,");

        Serial.println(
            ble_model_weights[0],
            6
        );

        Serial.flush();
    }
}


// ============================================================
// 23. Save current model to flash
// ============================================================

static bool save_current_model()
{
    if (!model_initialized)
    {
        return false;
    }


    if (fl_sync_pending())
    {
        return false;
    }


    // Avoid unnecessary flash write cycles.
    if (!model_dirty)
    {
        return true;
    }


    get_model_weights(model_weights);


    if (!save_model(
            model_weights,
            norm_mean,
            norm_variance
        ))
    {
        return false;
    }


    model_dirty = false;


    return true;
}


// ============================================================
// 24. Restore saved model from flash
// ============================================================

static bool restore_saved_model()
{
    model_initialized = false;


    if (!load_model(
            model_weights,
            norm_mean,
            norm_variance
        ))
    {
        return false;
    }


    if (!initialize_normalization())
    {
        return false;
    }


    if (!initialize_training(
            true,
            model_weights,
            NUM_PARAMS
        ))
    {
        return false;
    }


    model_initialized = true;

    model_dirty = false;

    last_batch_id = 0;

    epoch_sample_count = 0;


    return true;
}


// ============================================================
// 25. Handle explicit SAVE_MODEL command
// ============================================================

static bool handle_save_model(
    const PacketHeader& header
)
{
    if (!model_initialized)
    {
        Serial.println("ERROR_NOT_INITIALIZED");

        return false;
    }


    if (fl_sync_pending())
    {
        Serial.println("ERROR_BLE_BUSY");

        return false;
    }


    if (!validate_empty_header(header))
    {
        Serial.println("ERROR_SAVE_MODEL_HEADER");

        return false;
    }


    Serial.write(CHUNK_ACK);


    if (!save_current_model())
    {
        Serial.println("ERROR_SAVE_MODEL");

        return false;
    }


    Serial.println("SAVE_MODEL_OK");


    return true;
}

// ============================================================
// 25A. Handle explicit ERASE_MODEL command
// ============================================================

// Delete the saved model from dedicated flash.
//
// Also invalidate the active model in RAM.
//
// No payload is required.
//
// The command is allowed even if no model
// is currently initialized.

static bool handle_erase_model(
    const PacketHeader& header
)
{
    // --------------------------------------------------------
    // 25A.1 Validate command header
    // --------------------------------------------------------

    if (!validate_empty_header(header))
    {
        Serial.println(
            "ERROR_ERASE_MODEL_HEADER"
        );

        return false;
    }


    // --------------------------------------------------------
    // 25A.2 Check FL synchronization state
    // --------------------------------------------------------

    if (fl_sync_pending())
    {
        Serial.println(
            "ERROR_BLE_BUSY"
        );

        return false;
    }


    // Federated learning must be disabled before
    // deleting the current model.

    if (fl_enabled)
    {
        Serial.println(
            "ERROR_DISABLE_FL_FIRST"
        );

        return false;
    }


    // --------------------------------------------------------
    // 25A.3 Acknowledge command header
    // --------------------------------------------------------

    Serial.write(CHUNK_ACK);


    // --------------------------------------------------------
    // 25A.4 Delete stored model from flash
    // --------------------------------------------------------

    if (!erase_model())
    {
        Serial.println(
            "ERROR_ERASE_MODEL"
        );

        return false;
    }


    // --------------------------------------------------------
    // 25A.5 Invalidate current CNN model
    // --------------------------------------------------------

    // Prevent training, inference and model saving
    // until a new model is initialized.

    model_initialized = false;

    model_dirty = false;


    // --------------------------------------------------------
    // 25A.6 Reset communication state
    // --------------------------------------------------------

    last_batch_id = 0;

    epoch_sample_count = 0;


    // --------------------------------------------------------
    // 25A.7 Reset Adam optimizer
    // --------------------------------------------------------

    reset_optimizer();


    // --------------------------------------------------------
    // 25A.8 Clear temporary model buffers
    // --------------------------------------------------------

    memset(
        model_weights,
        0,
        sizeof(model_weights)
    );


    memset(
        ble_model_weights,
        0,
        sizeof(ble_model_weights)
    );


    // --------------------------------------------------------
    // 25A.9 Clear normalization parameters
    // --------------------------------------------------------

    memset(
        norm_mean,
        0,
        sizeof(norm_mean)
    );


    memset(
        norm_variance,
        0,
        sizeof(norm_variance)
    );


    memset(
        norm_inv_std,
        0,
        sizeof(norm_inv_std)
    );


    // --------------------------------------------------------
    // 25A.10 Release any remaining CL dataset
    // --------------------------------------------------------

    // Normally the collection buffer has already
    // been released when entering learning mode.
    //
    // This call is safe even if no dataset exists.

    release_collection_buffer();


    // --------------------------------------------------------
    // 25A.11 Report successful deletion
    // --------------------------------------------------------

    Serial.println(
        "ERASE_MODEL_OK"
    );


    return true;
}

// ============================================================
// 26. Arduino setup
// ============================================================

void setup()
{
    Serial.begin(115200);


    uint32_t serial_start = millis();


    // Allow startup without connected PC.
    while (
        !Serial
        &&
        millis() - serial_start
            < SERIAL_STARTUP_TIMEOUT_MS
    )
    {
        delay(10);
    }


    // Initialize button and RGB LEDs.
    initialize_mode_manager();


    // Default mode: USB/on-device learning.
    // Purple LED.
    set_mode(
        OperatingMode::ON_DEVICE_LEARNING
    );


    previous_mode = get_mode();


    // Restore CNN model.
    model_initialized =
        restore_saved_model();


    // BLE starts only when ENABLE_FL is received.
    ble_initialized = false;

    fl_enabled = false;

    fl_round_pending = false;


    // NEW:
    //
    // No collection dataset is allocated during setup.
    //
    // Allocation occurs when entering DATA_COLLECTION.


    if (Serial)
    {
        if (model_initialized)
        {
            Serial.println("MODEL_RESTORED");
        }
        else
        {
            Serial.println("NO_SAVED_MODEL");
        }


        Serial.println("ARDUINO_READY");
    }
}


// ============================================================
// 27. Validate operating mode transitions
// ============================================================

static bool allow_mode_transition(
    OperatingMode old_mode,
    OperatingMode new_mode
)
{
    if (old_mode == new_mode)
    {
        return true;
    }


    // Protect active FL synchronization.
    if (fl_sync_pending())
    {
        if (Serial)
        {
            Serial.println(
                "MODE_SWITCH_REJECTED,BLE_BUSY"
            );
        }

        return false;
    }


    // Require FL deactivation before leaving learning.
    if (
        old_mode == OperatingMode::ON_DEVICE_LEARNING
        &&
        fl_enabled
    )
    {
        if (Serial)
        {
            Serial.println(
                "MODE_SWITCH_REJECTED,DISABLE_FL_FIRST"
            );
        }

        return false;
    }


    // Live inference requires a valid CNN.
    if (
        new_mode == OperatingMode::LIVE_INFERENCE
        &&
        !model_initialized
    )
    {
        if (Serial)
        {
            Serial.println(
                "LIVE_ERROR,MODEL_NOT_INITIALIZED"
            );
        }

        return false;
    }


    return true;
}


// ============================================================
// 28. Handle operating mode transitions
// ============================================================

static bool handle_mode_transition(
    OperatingMode old_mode,
    OperatingMode new_mode
)
{
    // --------------------------------------------------------
    // 28.1 Stop previous live inference
    // --------------------------------------------------------

    if (old_mode == OperatingMode::LIVE_INFERENCE)
    {
        if (live_inference_available)
        {
            stop_live_inference();
        }
    }


    // --------------------------------------------------------
    // 28.2 Stop previous data collection
    // --------------------------------------------------------

    if (old_mode == OperatingMode::DATA_COLLECTION)
    {
        if (is_data_collection_active())
        {
            stop_data_collection();
        }


        // IMPORTANT:
        //
        // Do not release dataset yet.
        //
        // If the destination mode fails to initialize,
        // the previous collection mode must be restored.
    }


    // --------------------------------------------------------
    // 28.3 Enter data collection
    // --------------------------------------------------------

    if (new_mode == OperatingMode::DATA_COLLECTION)
    {
        // NEW:
        //
        // start_data_collection() allocates the dataset.
        //
        // Allocation failure rejects this mode transition.

        bool started =
            start_data_collection();


        if (started)
        {
            live_inference_available = true;
        }


        return started;
    }


    // --------------------------------------------------------
    // 28.4 Other non-inference modes
    // --------------------------------------------------------

    if (new_mode != OperatingMode::LIVE_INFERENCE)
    {
        return true;
    }


    // --------------------------------------------------------
    // 28.5 Validate CNN
    // --------------------------------------------------------

    if (!model_initialized)
    {
        if (Serial)
        {
            Serial.println(
                "LIVE_ERROR,MODEL_NOT_INITIALIZED"
            );
        }

        return false;
    }


    // --------------------------------------------------------
    // 28.6 Automatically save model
    // --------------------------------------------------------

    if (
        old_mode == OperatingMode::ON_DEVICE_LEARNING
        &&
        model_dirty
    )
    {
        if (save_current_model())
        {
            if (Serial)
            {
                Serial.println("MODEL_SAVED");
            }
        }
        else
        {
            if (Serial)
            {
                Serial.println("FLASH_SAVE_FAILED");
            }


            // Continue using the current RAM model.
        }
    }
    else
    {
        if (Serial)
        {
            Serial.println("MODEL_SAVE_SKIPPED");
        }
    }


    // --------------------------------------------------------
    // 28.7 Initialize IMU on first entry
    // --------------------------------------------------------

    if (!live_inference_available)
    {
        live_inference_available =
            initialize_imu_buffer();
    }


    if (!live_inference_available)
    {
        if (Serial)
        {
            Serial.println(
                "LIVE_ERROR,IMU_INIT_FAILED"
            );
        }

        return false;
    }


    // --------------------------------------------------------
    // 28.8 Start live inference
    // --------------------------------------------------------

    start_live_inference();


    if (Serial)
    {
        Serial.println("LIVE_STARTED");
    }


    return true;
}


// ============================================================
// 29. On-device learning command dispatcher
// ============================================================

// ============================================================
// 29. On-device learning command dispatcher
// ============================================================

void process_on_device_learning()
{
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


        case SAVE_MODEL:

            handle_save_model(header);

            break;


        case ENABLE_FL:

            handle_enable_fl(header);

            break;


        case DISABLE_FL:

            handle_disable_fl(header);

            break;


        // NEW: Delete saved model.
        case ERASE_MODEL:

            handle_erase_model(header);

            break;


        default:

            Serial.println("ERROR_COMMAND");

            break;
    }
}

// ============================================================
// 29A. Standalone continual learning
// ============================================================

static void process_continual_learning()
{
    // --------------------------------------------------------
    // 29A.1 Check FL state
    // --------------------------------------------------------

    if (fl_enabled || fl_sync_pending())
    {
        if (Serial)
        {
            Serial.println(
                "CONTINUAL_ERROR,FL_ACTIVE"
            );
        }

        return;
    }


    // --------------------------------------------------------
    // 29A.2 Check existing model
    // --------------------------------------------------------

    if (!model_initialized)
    {
        if (Serial)
        {
            Serial.println(
                "CONTINUAL_ERROR,MODEL_NOT_INITIALIZED"
            );
        }

        return;
    }


    // --------------------------------------------------------
    // 29A.3 Check dataset
    // --------------------------------------------------------

    if (!collection_ready_for_training())
    {
        if (Serial)
        {
            Serial.println(
                "CONTINUAL_ERROR,DATASET_NOT_READY"
            );
        }

        return;
    }


    // --------------------------------------------------------
    // 29A.4 Stop data collection
    // --------------------------------------------------------

    // Stop IMU sampling but keep the dynamically
    // allocated dataset available for training.

    stop_data_collection();


    // --------------------------------------------------------
    // 29A.5 Display learning mode LED
    // --------------------------------------------------------

    // Purple LED.
    //
    // Standalone training is synchronous.
    // USB commands are not dispatched during training.

    set_mode(
        OperatingMode::ON_DEVICE_LEARNING
    );


    // --------------------------------------------------------
    // 29A.6 Run continual learning
    // --------------------------------------------------------

    model_dirty = true;


    bool training_success =
        run_continual_learning(
            norm_mean,
            norm_inv_std,
            batch_data,
            batch_labels
        );


    // --------------------------------------------------------
    // 29A.7 Handle training failure
    // --------------------------------------------------------

    if (!training_success)
    {
        model_initialized = false;


        if (Serial)
        {
            Serial.println(
                "CONTINUAL_ERROR,TRAINING_FAILED"
            );
        }


        // Preserve allocated dataset.
        //
        // Do not release collected samples.

        set_mode(
            OperatingMode::DATA_COLLECTION
        );


        start_data_collection();


        return;
    }


    // --------------------------------------------------------
    // 29A.8 Save updated model to flash
    // --------------------------------------------------------

    if (!save_current_model())
    {
        if (Serial)
        {
            Serial.println(
                "CONTINUAL_ERROR,FLASH_SAVE_FAILED"
            );
        }


        // Preserve updated RAM model and dataset.
        //
        // No memory release on saving failure.

        set_mode(
            OperatingMode::DATA_COLLECTION
        );


        start_data_collection();


        return;
    }


    // --------------------------------------------------------
    // 29A.9 NEW: Release dataset after successful training
    // --------------------------------------------------------

    // Training succeeded.
    // Flash saving succeeded.
    //
    // Dataset is no longer needed.
    //
    // Release 38400 bytes of SRAM.
    //
    // This function also resets all sample counters.

    release_collection_buffer();


    if (Serial)
    {
        Serial.println(
            "CONTINUAL_MODEL_SAVED"
        );
    }


    // --------------------------------------------------------
    // 29A.10 Automatically enter live inference
    // --------------------------------------------------------

    set_mode(
        OperatingMode::LIVE_INFERENCE
    );
}


// ============================================================
// 29B. Data collection command dispatcher
// ============================================================

static void process_collection_mode()
{
    // Collect idle windows and handle preparation.
    process_data_collection();


    ButtonEvent event =
        get_button_event();


    if (event == ButtonEvent::SINGLE_CLICK)
    {
        handle_collection_click();
    }
    else if (event == ButtonEvent::DOUBLE_CLICK)
    {
        process_continual_learning();
    }


    // Triple-click is handled by update_mode_manager().
}


// ============================================================
// 30. Main application loop
// ============================================================

void loop()
{
    // --------------------------------------------------------
    // 30.1 Service BLE events
    // --------------------------------------------------------

    poll_ble();


    // --------------------------------------------------------
    // 30.2 Apply pending global model updates
    // --------------------------------------------------------

    process_global_weights();


    // --------------------------------------------------------
    // 30.3 Detect button input
    // --------------------------------------------------------

    update_mode_manager();


    OperatingMode current_mode =
        get_mode();


    // --------------------------------------------------------
    // 30.4 Handle operating mode transitions
    // --------------------------------------------------------

    if (current_mode != previous_mode)
    {
        if (!allow_mode_transition(
                previous_mode,
                current_mode
            ))
        {
            // Restore previous mode.
            set_mode(previous_mode);

            current_mode = previous_mode;


            if (
                previous_mode ==
                    OperatingMode::DATA_COLLECTION
                &&
                !is_data_collection_active()
            )
            {
                start_data_collection();
            }
        }
        else
        {
            bool transition_success =
                handle_mode_transition(
                    previous_mode,
                    current_mode
                );


            if (transition_success)
            {
                // ============================================
                // NEW: Release dataset after leaving collection
                // ============================================
                //
                // Release only after the destination mode
                // has initialized successfully.
                //
                // A manual mode switch discards the dataset.
                //
                // During standalone continual learning,
                // the dataset is released separately after
                // training and flash saving succeed.

                if (
                    previous_mode ==
                        OperatingMode::DATA_COLLECTION
                    &&
                    current_mode !=
                        OperatingMode::DATA_COLLECTION
                )
                {
                    release_collection_buffer();
                }


                previous_mode = current_mode;
            }
            else
            {
                // Restore previous mode if transition failed.
                set_mode(previous_mode);

                current_mode = previous_mode;


                if (
                    previous_mode ==
                        OperatingMode::DATA_COLLECTION
                )
                {
                    // Existing dataset is preserved.
                    start_data_collection();
                }

                else if (
                    previous_mode ==
                        OperatingMode::LIVE_INFERENCE
                    &&
                    model_initialized
                    &&
                    live_inference_available
                )
                {
                    start_live_inference();
                }
            }
        }
    }


    // --------------------------------------------------------
    // 30.5 Execute current operating mode
    // --------------------------------------------------------

    switch (current_mode)
    {
        // ====================================================
        // Mode 1: Data collection
        // ====================================================

        case OperatingMode::DATA_COLLECTION:

            process_collection_mode();

            delay(1);

            break;


        // ====================================================
        // Mode 2: On-device learning
        // ====================================================

        case OperatingMode::ON_DEVICE_LEARNING:

            process_on_device_learning();

            break;


        // ====================================================
        // Mode 3: Live inference
        // ====================================================

        case OperatingMode::LIVE_INFERENCE:

            if (
                model_initialized
                &&
                live_inference_available
            )
            {
                process_live_inference(
                    norm_mean,
                    norm_inv_std
                );
            }


            delay(1);

            break;
    }
}