
#include <Arduino.h>
#include <ArduinoBLE.h>
#include <CppCNN.h>
#include <TinyMLShield.h>

#include <stdint.h>
#include <math.h>

#include "fl_ble.h"
#include "mode_manager.h"
#include "imu_buffer.h"
#include "live_inference.h"
#include "model_storage.h"


// ============================================================
// 1. Configuration
// ============================================================

// Change this to "RacketFL_02" for the second Arduino.
constexpr const char* DEVICE_NAME = "RacketFL_01";

constexpr int MAX_BATCH_SIZE = BATCH_SIZE;

constexpr float NORM_EPSILON = 1e-8f;

constexpr uint32_t MAGIC_NUMBER = 0x52414943;

constexpr uint32_t SERIAL_TIMEOUT_MS = 10000;

// Maximum waiting time for the BLE central to connect.
constexpr uint32_t BLE_CONNECTION_TIMEOUT_MS = 15000;

// Allow standalone startup without a USB connection.
constexpr uint32_t SERIAL_STARTUP_TIMEOUT_MS = 2000;

constexpr size_t CHUNK_SIZE = 512;
constexpr size_t TX_CHUNK_SIZE = 32;

constexpr uint8_t CHUNK_ACK = 0x06;

constexpr int HEADER_SIZE = 19;


// ============================================================
// 2. Communication commands
// ============================================================

constexpr uint8_t INIT_MODEL    = 0x01;
constexpr uint8_t TRAIN_BATCH   = 0x02;
constexpr uint8_t EVAL_BATCH    = 0x03;
constexpr uint8_t GET_WEIGHTS   = 0x04;

constexpr uint8_t END_EPOCH     = 0x05;
constexpr uint8_t PREDICT_BATCH = 0x06;
constexpr uint8_t SAVE_MODEL    = 0x07;

constexpr uint8_t ENABLE_FL     = 0x08;
constexpr uint8_t DISABLE_FL    = 0x09;


static_assert(
    sizeof(float) == 4,
    "Protocol requires float32"
);


// ============================================================
// 3. Application state
// ============================================================

// Whether the IMU sampling module has been initialized.
static bool live_inference_available = false;

// Whether the BLE subsystem has been initialized.
static bool ble_initialized = false;

// Whether federated learning is currently enabled.
static bool fl_enabled = false;

// Whether the CNN contains valid model parameters.
static bool model_initialized = false;

// Whether the model has changed since the last flash save.
static bool model_dirty = false;

// Previous operating mode.
static OperatingMode previous_mode =
    OperatingMode::ON_DEVICE_LEARNING;

// Last successfully processed USB batch.
static uint32_t last_batch_id = 0;

// Number of samples successfully trained
// since the previous federated synchronization.
static uint32_t epoch_sample_count = 0;


// ============================================================
// 4. Static memory buffers
// ============================================================

// Temporary weight buffer for USB and flash storage.
//
// Shape: (1148,)
// Size: 4592 bytes
static float model_weights[NUM_PARAMS];


// Separate weight buffer for BLE communication.
//
// Shape: (1148,)
// Size: 4592 bytes
//
// Using a separate buffer prevents USB and flash operations
// from overwriting the BLE weight exchange buffer.
static float ble_model_weights[NUM_PARAMS];


// Normalization statistics.
//
// Shape: (6,)
static float norm_mean[INPUT_CHANNELS];

static float norm_variance[INPUT_CHANNELS];

static float norm_inv_std[INPUT_CHANNELS];


// Input batch.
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


// Output probabilities for batch prediction.
//
// Shape: (8, 4)
// Size: 128 bytes
static float batch_probabilities[
    MAX_BATCH_SIZE * NUM_CLASSES
];


// ============================================================
// 5. USB packet header
// ============================================================
//
// Serialized size: 19 bytes
//
// magic:           4 bytes
// command:         1 byte
// batch_id:        4 bytes
// batch_size:      2 bytes
// payload_length:  4 bytes
// expected_crc:    4 bytes
//
// Decode manually to avoid C++ structure padding.
// ============================================================

struct PacketHeader
{
    uint32_t magic;

    uint8_t command;

    uint32_t batch_id;

    uint16_t batch_size;

    uint32_t payload_length;

    uint32_t expected_crc;
};


// ============================================================
// 6. BLE helper functions
// ============================================================

// Service BLE events only after initialization.
static void poll_ble()
{
    if (ble_initialized)
    {
        fl_ble_poll();
    }
}


// Check whether federated weight synchronization
// currently owns the BLE weight buffer.
static bool ble_is_busy()
{
    if (!ble_initialized)
    {
        return false;
    }

    return fl_ble_is_busy();
}


// Initialize the BLE subsystem on demand.
//
// This function is called by ENABLE_FL rather than setup().
static bool initialize_ble()
{
    if (ble_initialized)
    {
        return true;
    }

    // Bind BLE to its dedicated weight exchange buffer.
    fl_ble_init(
        DEVICE_NAME,
        ble_model_weights,
        NUM_PARAMS
    );

    // The existing fl_ble_init interface is used here
    // without assuming that it returns a status code.
    ble_initialized = true;

    return true;
}


// ============================================================
// 7. Little-endian decoding
// ============================================================

uint16_t read_uint16(const uint8_t* data)
{
    return
        static_cast<uint16_t>(data[0])
        |
        (static_cast<uint16_t>(data[1]) << 8);
}


uint32_t read_uint32(const uint8_t* data)
{
    return
        static_cast<uint32_t>(data[0])
        |
        (static_cast<uint32_t>(data[1]) << 8)
        |
        (static_cast<uint32_t>(data[2]) << 16)
        |
        (static_cast<uint32_t>(data[3]) << 24);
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
        // Keep BLE communication alive while receiving
        // large USB packets.
        poll_ble();

        if (Serial.available() > 0)
        {
            int value = Serial.read();

            if (value >= 0)
            {
                destination[received++] =
                    static_cast<uint8_t>(value);

                last_receive_time = millis();
            }
        }
        else
        {
            delay(1);
        }

        // Timeout if no data has arrived recently.
        if (
            millis() - last_receive_time
            > SERIAL_TIMEOUT_MS
        )
        {
            Serial.print("ERROR_RX_TIMEOUT,");
            Serial.print(received);
            Serial.print(",");
            Serial.println(num_bytes);

            return false;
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
        // Keep BLE communication alive during USB transmission.
        poll_ble();

        size_t remaining = num_bytes - sent;

        // Limit individual USB writes to 64 bytes.
        size_t write_size =
            remaining < 64 ? remaining : 64;

        size_t written = Serial.write(
            source + sent,
            write_size
        );

        if (written > 0)
        {
            sent += written;

            last_send_time = millis();
        }
        else
        {
            delay(1);
        }

        if (
            millis() - last_send_time
            > SERIAL_TIMEOUT_MS
        )
        {
            return false;
        }
    }

    return true;
}


// ============================================================
// 10. Receive acknowledged chunks
// ============================================================

bool receive_payload(
    uint8_t* destination,
    size_t total_bytes
)
{
    size_t received = 0;

    while (received < total_bytes)
    {
        size_t remaining =
            total_bytes - received;

        size_t chunk_size =
            remaining < CHUNK_SIZE
            ? remaining
            : CHUNK_SIZE;

        if (!read_exact(
                destination + received,
                chunk_size
            ))
        {
            return false;
        }

        received += chunk_size;

        // PC waits for this acknowledgement
        // before transmitting the next chunk.
        Serial.write(CHUNK_ACK);
    }

    return true;
}


// ============================================================
// 11. Receive packet header
// ============================================================

bool receive_header(PacketHeader& header)
{
    uint8_t buffer[HEADER_SIZE];

    if (!read_exact(buffer, HEADER_SIZE))
    {
        return false;
    }

    header.magic =
        read_uint32(buffer);

    header.command =
        buffer[4];

    header.batch_id =
        read_uint32(buffer + 5);

    header.batch_size =
        read_uint16(buffer + 9);

    header.payload_length =
        read_uint32(buffer + 11);

    header.expected_crc =
        read_uint32(buffer + 15);

    if (header.magic != MAGIC_NUMBER)
    {
        Serial.println("ERROR_MAGIC");

        return false;
    }

    return true;
}


// ============================================================
// 12. CRC32
// ============================================================

uint32_t crc32_update(
    uint32_t crc,
    const uint8_t* data,
    size_t length
)
{
    for (size_t i = 0; i < length; i++)
    {
        crc ^= data[i];

        for (int bit = 0; bit < 8; bit++)
        {
            if (crc & 1)
            {
                crc =
                    (crc >> 1)
                    ^ 0xEDB88320UL;
            }
            else
            {
                crc >>= 1;
            }
        }
    }

    return crc;
}


// ============================================================
// 13. Validate empty command header
// ============================================================
//
// Used by commands that do not contain a binary payload.
// ============================================================

static bool validate_empty_header(
    const PacketHeader& header
)
{
    return
        header.payload_length == 0
        &&
        header.batch_size == 0
        &&
        header.batch_id == 0
        &&
        header.expected_crc == 0;
}


// ============================================================
// 14. Normalization initialization
// ============================================================
//
// inv_std[c] = 1 / max(sqrt(variance[c]), epsilon)
//
// Mean:     (6,)
// Variance: (6,)
// Inv std:  (6,)
// ============================================================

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
//
// Input:
//     batch_data: (B, 200, 6)
//
// Output:
//     normalized batch_data: (B, 200, 6)
// ============================================================

bool normalize_batch(uint16_t B)
{
    for (int n = 0; n < B; n++)
    {
        for (int t = 0; t < WINDOW_SIZE; t++)
        {
            for (int c = 0; c < INPUT_CHANNELS; c++)
            {
                int index =
                    n * INPUT_SIZE
                    + t * INPUT_CHANNELS
                    + c;

                batch_data[index] =
                    (
                        batch_data[index]
                        - norm_mean[c]
                    )
                    * norm_inv_std[c];

                if (!isfinite(batch_data[index]))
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
//
// Command: ENABLE_FL (0x08)
//
// No binary payload.
//
// Response:
//     ACK
//     FL_ENABLED,RacketFL_01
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

    if (ble_is_busy())
    {
        Serial.println("ERROR_BLE_BUSY");

        return false;
    }

    Serial.write(CHUNK_ACK);

    // Initialize Bluetooth only when requested.
    if (!initialize_ble())
    {
        Serial.println("ERROR_BLE_INIT");

        return false;
    }

    // Do not reset the sample counter if FL is already enabled.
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
//
// Command: DISABLE_FL (0x09)
//
// No binary payload.
//
// Response:
//     ACK
//     FL_DISABLED
//
// Bluetooth remains initialized so that existing fl_ble
// communication resources are not incorrectly destroyed.
// ============================================================

static bool handle_disable_fl(
    const PacketHeader& header
)
{
    if (!validate_empty_header(header))
    {
        Serial.println("ERROR_DISABLE_FL_HEADER");

        return false;
    }

    // Do not interrupt an active weight exchange.
    if (ble_is_busy())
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
//
// Expected binary payload:
//
// weights:  1148 * 4 = 4592 bytes
// mean:        6 * 4 =   24 bytes
// variance:    6 * 4 =   24 bytes
//
// Total: 4640 bytes
// ============================================================

bool handle_initialization(
    const PacketHeader& header
)
{
    // Do not initialize a new model during federated
    // synchronization.
    if (ble_is_busy())
    {
        Serial.println("ERROR_BLE_BUSY");

        return false;
    }

    const size_t expected_bytes =
        sizeof(model_weights)
        + sizeof(norm_mean)
        + sizeof(norm_variance);

    if (
        header.payload_length != expected_bytes
        ||
        header.batch_size != 0
        ||
        header.batch_id != 0
    )
    {
        Serial.println("ERROR_INIT_LENGTH");

        return false;
    }

    model_initialized = false;

    Serial.write(CHUNK_ACK);


    // --------------------------------------------------------
    // 18.1 Receive initial weights
    // --------------------------------------------------------

    if (!receive_payload(
            reinterpret_cast<uint8_t*>(model_weights),
            sizeof(model_weights)
        ))
    {
        return false;
    }


    // --------------------------------------------------------
    // 18.2 Receive normalization statistics
    // --------------------------------------------------------

    if (!receive_payload(
            reinterpret_cast<uint8_t*>(norm_mean),
            sizeof(norm_mean)
        ))
    {
        return false;
    }

    if (!receive_payload(
            reinterpret_cast<uint8_t*>(norm_variance),
            sizeof(norm_variance)
        ))
    {
        return false;
    }


    // --------------------------------------------------------
    // 18.3 Verify CRC32
    // --------------------------------------------------------

    uint32_t crc = 0xFFFFFFFFUL;

    crc = crc32_update(
        crc,
        reinterpret_cast<const uint8_t*>(model_weights),
        sizeof(model_weights)
    );

    crc = crc32_update(
        crc,
        reinterpret_cast<const uint8_t*>(norm_mean),
        sizeof(norm_mean)
    );

    crc = crc32_update(
        crc,
        reinterpret_cast<const uint8_t*>(norm_variance),
        sizeof(norm_variance)
    );

    crc ^= 0xFFFFFFFFUL;

    if (crc != header.expected_crc)
    {
        Serial.println("ERROR_CRC_MISMATCH");

        return false;
    }


    // --------------------------------------------------------
    // 18.4 Validate received weights
    // --------------------------------------------------------

    for (int i = 0; i < NUM_PARAMS; i++)
    {
        if (!isfinite(model_weights[i]))
        {
            Serial.println("ERROR_INVALID_WEIGHT");

            return false;
        }
    }


    // --------------------------------------------------------
    // 18.5 Initialize normalization and CNN
    // --------------------------------------------------------

    if (!initialize_normalization())
    {
        Serial.println("ERROR_NORMALIZATION_INIT");

        return false;
    }

    if (ble_is_busy())
    {
        Serial.println("ERROR_BLE_BUSY");

        return false;
    }

    if (!initialize_training(
            true,
            model_weights,
            NUM_PARAMS
        ))
    {
        Serial.println("ERROR_CNN_INIT");

        return false;
    }


    // --------------------------------------------------------
    // 18.6 Update application state
    // --------------------------------------------------------

    model_initialized = true;

    // New model has not been saved to flash.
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
//
// Supported commands:
//
// TRAIN_BATCH
// EVAL_BATCH
// PREDICT_BATCH
// ============================================================

bool handle_batch(
    const PacketHeader& header
)
{
    // --------------------------------------------------------
    // 19.1 Validate model and BLE state
    // --------------------------------------------------------

    if (!model_initialized)
    {
        Serial.println("ERROR_NOT_INITIALIZED");

        return false;
    }

    if (ble_is_busy())
    {
        Serial.println("ERROR_BLE_BUSY");

        return false;
    }


    // --------------------------------------------------------
    // 19.2 Validate batch ID
    // --------------------------------------------------------

    // Ordinary learning requires sequential batch IDs.
    //
    // Federated learning retains compatibility with the
    // original FL client, which may restart IDs at 1
    // at the beginning of each epoch.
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
    // 19.3 Validate batch dimensions
    // --------------------------------------------------------

    const uint16_t B = header.batch_size;

    if (B == 0 || B > MAX_BATCH_SIZE)
    {
        Serial.println("ERROR_BATCH_SIZE");

        return false;
    }

    // Input: (B, 200, 6), float32
    const size_t input_bytes =
        B * INPUT_SIZE * sizeof(float);

    // Labels: (B,), uint8
    const size_t label_bytes =
        B * sizeof(uint8_t);

    if (
        header.payload_length
        != input_bytes + label_bytes
    )
    {
        Serial.println("ERROR_PAYLOAD_LENGTH");

        return false;
    }

    Serial.write(CHUNK_ACK);


    // --------------------------------------------------------
    // 19.4 Receive raw input and labels
    // --------------------------------------------------------

    uint32_t receive_start = micros();

    if (!receive_payload(
            reinterpret_cast<uint8_t*>(batch_data),
            input_bytes
        ))
    {
        return false;
    }

    if (!receive_payload(
            batch_labels,
            label_bytes
        ))
    {
        return false;
    }

    uint32_t receive_time =
        micros() - receive_start;


    // --------------------------------------------------------
    // 19.5 Verify CRC32
    // --------------------------------------------------------

    uint32_t crc = 0xFFFFFFFFUL;

    crc = crc32_update(
        crc,
        reinterpret_cast<const uint8_t*>(batch_data),
        input_bytes
    );

    crc = crc32_update(
        crc,
        batch_labels,
        label_bytes
    );

    crc ^= 0xFFFFFFFFUL;

    if (crc != header.expected_crc)
    {
        Serial.println("ERROR_CRC_MISMATCH");

        return false;
    }


    // --------------------------------------------------------
    // 19.6 Validate received labels
    // --------------------------------------------------------

    for (int n = 0; n < B; n++)
    {
        if (batch_labels[n] >= NUM_CLASSES)
        {
            Serial.println("ERROR_LABEL");

            return false;
        }
    }


    // --------------------------------------------------------
    // 19.7 Validate received input
    // --------------------------------------------------------

    for (int i = 0; i < B * INPUT_SIZE; i++)
    {
        if (!isfinite(batch_data[i]))
        {
            Serial.println("ERROR_NONFINITE");

            return false;
        }
    }


    // --------------------------------------------------------
    // 19.8 Normalize input
    // --------------------------------------------------------

    uint32_t norm_start = micros();

    if (!normalize_batch(B))
    {
        Serial.println("ERROR_NORMALIZATION");

        return false;
    }

    uint32_t norm_time =
        micros() - norm_start;


    // Check synchronization state again because BLE events
    // were serviced during USB reception.
    if (ble_is_busy())
    {
        Serial.println("ERROR_BLE_BUSY");

        return false;
    }


    // --------------------------------------------------------
    // 19.9 Execute CNN computation
    // --------------------------------------------------------

    uint32_t compute_start = micros();

    TrainingResult result;

    if (header.command == TRAIN_BATCH)
    {
        // Forward propagation
        // Backward propagation
        // Gradient accumulation
        // Adam parameter update
        result = train_batch(
            batch_data,
            batch_labels,
            B
        );
    }
    else
    {
        // Forward propagation only.
        //
        // For PREDICT_BATCH, also export the
        // per-sample class probabilities.
        result = evaluate_batch(
            batch_data,
            batch_labels,
            B,
            header.command == PREDICT_BATCH
                ? batch_probabilities
                : nullptr
        );
    }

    uint32_t compute_time =
        micros() - compute_start;


    // --------------------------------------------------------
    // 19.10 Validate computation results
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
    // 19.11 Update application state
    // --------------------------------------------------------

    last_batch_id = header.batch_id;

    if (header.command == TRAIN_BATCH)
    {
        // Training has modified the model parameters.
        model_dirty = true;

        // Only count training samples for FedAvg.
        if (fl_enabled)
        {
            epoch_sample_count += B;
        }
    }


    // --------------------------------------------------------
    // 19.12 Return standard batch metrics
    // --------------------------------------------------------
    //
    // BATCH_OK,
    // batch_id,
    // batch_size,
    // crc,
    // receive_time_us,
    // normalization_time_us,
    // compute_time_us,
    // ce_loss,
    // reg_loss,
    // total_loss,
    // accuracy,
    // optimizer_step
    // --------------------------------------------------------

    Serial.print("BATCH_OK,");

    Serial.print(header.batch_id);
    Serial.print(",");

    Serial.print(B);
    Serial.print(",");

    Serial.print(crc);
    Serial.print(",");

    Serial.print(receive_time);
    Serial.print(",");

    Serial.print(norm_time);
    Serial.print(",");

    Serial.print(compute_time);
    Serial.print(",");

    Serial.print(result.ce_loss, 8);
    Serial.print(",");

    Serial.print(result.reg_loss, 8);
    Serial.print(",");

    Serial.print(result.total_loss, 8);
    Serial.print(",");

    Serial.print(result.accuracy, 8);
    Serial.print(",");

    Serial.println(get_optimizer_step());


    // --------------------------------------------------------
    // 19.13 Return per-sample predictions
    // --------------------------------------------------------
    //
    // PREDICTION,
    // batch_id,
    // sample_index,
    // true_label,
    // predicted_label,
    // p0,p1,p2,p3
    // --------------------------------------------------------

    if (header.command == PREDICT_BATCH)
    {
        for (uint16_t n = 0; n < B; n++)
        {
            // Probabilities of sample n: (4,)
            const float* probabilities =
                batch_probabilities
                + n * NUM_CLASSES;

            uint8_t prediction = 0;

            for (int c = 1; c < NUM_CLASSES; c++)
            {
                if (
                    probabilities[c]
                    > probabilities[prediction]
                )
                {
                    prediction = c;
                }
            }

            Serial.print("PREDICTION,");

            Serial.print(header.batch_id);
            Serial.print(",");

            Serial.print(n);
            Serial.print(",");

            Serial.print(batch_labels[n]);
            Serial.print(",");

            Serial.print(prediction);

            for (int c = 0; c < NUM_CLASSES; c++)
            {
                Serial.print(",");
                Serial.print(probabilities[c], 8);
            }

            Serial.println();
        }
    }

    return true;
}


// ============================================================
// 20. End local epoch and trigger FedAvg synchronization
// ============================================================
//
// Command: END_EPOCH (0x05)
//
// The original FL protocol uses:
//
//     header.batch_size:
//         Optional number of training samples.
//
//     payload_length: 0
//     expected_crc:   0
//
// Response:
//     EPOCH_READY_BLE,samples_trained
//
// IMPORTANT:
// Preserve the original END_EPOCH response behavior.
// This command does not return the normal header ACK.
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

    if (ble_is_busy())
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


    // --------------------------------------------------------
    // 20.1 Wait for BLE connection
    // --------------------------------------------------------

    uint32_t connection_start = millis();

    while (!BLE.connected())
    {
        poll_ble();

        if (
            millis() - connection_start
            >= BLE_CONNECTION_TIMEOUT_MS
        )
        {
            Serial.println("ERROR_BLE_CONNECTION_TIMEOUT");

            return false;
        }

        delay(5);
    }

    if (ble_is_busy())
    {
        Serial.println("ERROR_BLE_BUSY");

        return false;
    }


    // --------------------------------------------------------
    // 20.2 Determine number of training samples
    // --------------------------------------------------------

    uint32_t samples_trained =
        header.batch_size > 0
        ? header.batch_size
        : epoch_sample_count;

    if (samples_trained == 0)
    {
        Serial.println("ERROR_NO_TRAINING_SAMPLES");

        return false;
    }


    // --------------------------------------------------------
    // 20.3 Export current CNN weights to BLE buffer
    // --------------------------------------------------------
    //
    // Actual CNN parameters are stored inside CppCNN.
    //
    // Copy them into the dedicated BLE exchange buffer.
    // --------------------------------------------------------

    get_model_weights(ble_model_weights);


    // --------------------------------------------------------
    // 20.4 Notify federated learning coordinator
    // --------------------------------------------------------

    fl_ble_notify_epoch_ready(samples_trained);

    epoch_sample_count = 0;

    Serial.print("EPOCH_READY_BLE,");
    Serial.println(samples_trained);

    return true;
}


// ============================================================
// 21. Apply global weights received through BLE
// ============================================================
//
// This function must only be executed by the main application
// thread, not by the IMU sampling thread.
//
// Global weights are stored in ble_model_weights.
// ============================================================

static void process_global_weights()
{
    if (!ble_initialized)
    {
        return;
    }

    // Preserve the original fl_ble notification interface.
    if (!fl_ble_has_new_global_weights())
    {
        return;
    }


    // --------------------------------------------------------
    // 21.1 Check whether global updates are permitted
    // --------------------------------------------------------

    if (
        !fl_enabled
        ||
        get_mode() != OperatingMode::ON_DEVICE_LEARNING
    )
    {
        if (Serial)
        {
            Serial.println("GLOBAL_WEIGHTS_IGNORED");
        }

        return;
    }

    if (!model_initialized)
    {
        if (Serial)
        {
            Serial.println("ERROR_NOT_INITIALIZED");
        }

        return;
    }


    // --------------------------------------------------------
    // 21.2 Validate received global weights
    // --------------------------------------------------------

    for (int i = 0; i < NUM_PARAMS; i++)
    {
        if (!isfinite(ble_model_weights[i]))
        {
            if (Serial)
            {
                Serial.println(
                    "ERROR_INVALID_GLOBAL_WEIGHTS"
                );
            }

            return;
        }
    }


    // --------------------------------------------------------
    // 21.3 Apply global model
    // --------------------------------------------------------

    // Preserve the USB batch ID across FL synchronization.
    uint32_t saved_batch_id = last_batch_id;

    // Preserve the original federated learning behavior:
    // initialize_training() imports the global weights
    // and resets the Adam optimizer.
    if (!initialize_training(
            true,
            ble_model_weights,
            NUM_PARAMS
        ))
    {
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

    // IMPORTANT:
    // The global model has changed and must be saved
    // before standalone inference.
    model_dirty = true;


    // --------------------------------------------------------
    // 21.4 Report successful global update
    // --------------------------------------------------------

    if (Serial)
    {
        Serial.print("GLOBAL_WEIGHTS_APPLIED,");

        Serial.println(ble_model_weights[0], 6);
    }
}


// ============================================================
// 22. Export trained model weights through USB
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

    if (ble_is_busy())
    {
        Serial.println("ERROR_BLE_BUSY");

        return false;
    }

    // Preserve the original GET_WEIGHTS header validation.
    if (
        header.payload_length != 0
        ||
        header.batch_size != 0
        ||
        header.expected_crc != 0
    )
    {
        Serial.println("ERROR_GET_WEIGHTS_HEADER");

        return false;
    }

    Serial.write(CHUNK_ACK);


    // --------------------------------------------------------
    // 22.1 Copy current CNN weights
    // --------------------------------------------------------

    get_model_weights(model_weights);

    const uint8_t* data =
        reinterpret_cast<const uint8_t*>(
            model_weights
        );


    // --------------------------------------------------------
    // 22.2 Calculate CRC32
    // --------------------------------------------------------

    uint32_t crc = crc32_update(
        0xFFFFFFFFUL,
        data,
        sizeof(model_weights)
    );

    crc ^= 0xFFFFFFFFUL;


    // --------------------------------------------------------
    // 22.3 Send response metadata
    // --------------------------------------------------------

    Serial.print("WEIGHTS_OK,");

    Serial.print(NUM_PARAMS);
    Serial.print(",");

    Serial.println(crc);


    // --------------------------------------------------------
    // 22.4 Wait for PC readiness
    // --------------------------------------------------------

    uint8_t ack;

    if (!read_exact(&ack, 1))
    {
        return false;
    }

    if (ack != CHUNK_ACK)
    {
        return false;
    }


    // --------------------------------------------------------
    // 22.5 Transmit weights
    // --------------------------------------------------------

    size_t sent = 0;

    while (sent < sizeof(model_weights))
    {
        size_t remaining =
            sizeof(model_weights) - sent;

        size_t chunk_size =
            remaining < TX_CHUNK_SIZE
            ? remaining
            : TX_CHUNK_SIZE;

        if (!write_exact(
                data + sent,
                chunk_size
            ))
        {
            return false;
        }

        if (!read_exact(&ack, 1))
        {
            return false;
        }

        if (ack != CHUNK_ACK)
        {
            return false;
        }

        sent += chunk_size;
    }

    return true;
}


// ============================================================
// 23. Save current CNN model to flash
// ============================================================
//
// Storage implementation:
//     model_storage.cpp
//
// Stored parameters:
//     CNN weights
//     Normalization mean
//     Normalization variance
//     Metadata and CRC32
// ============================================================

static bool save_current_model()
{
    if (!model_initialized)
    {
        return false;
    }

    // Do not save an intermediate local model while
    // federated synchronization is still in progress.
    if (ble_is_busy())
    {
        return false;
    }

    // Avoid unnecessary flash erase/write cycles.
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
        // Keep model_dirty true so that the save
        // operation can be attempted again.
        return false;
    }

    model_dirty = false;

    return true;
}


// ============================================================
// 24. Restore saved CNN model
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

    // The restored model is already stored in flash.
    model_dirty = false;

    last_batch_id = 0;

    epoch_sample_count = 0;

    return true;
}


// ============================================================
// 25. Handle explicit SAVE_MODEL command
// ============================================================
//
// Command: SAVE_MODEL (0x07)
//
// Response:
//     ACK
//     Optional flash diagnostic messages
//     SAVE_MODEL_OK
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

    if (ble_is_busy())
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
// 26. Arduino setup
// ============================================================

void setup()
{
    // --------------------------------------------------------
    // 26.1 Initialize USB Serial
    // --------------------------------------------------------

    Serial.begin(115200);

    // Bounded wait for USB Serial.
    //
    // Unlike while (!Serial), this allows the board to
    // continue startup when powered by a battery.
    uint32_t serial_start = millis();

    while (
        !Serial
        &&
        millis() - serial_start
            < SERIAL_STARTUP_TIMEOUT_MS
    )
    {
        delay(10);
    }


    // --------------------------------------------------------
    // 26.2 Initialize button and RGB LEDs
    // --------------------------------------------------------

    initialize_mode_manager();

    set_mode(
        OperatingMode::ON_DEVICE_LEARNING
    );

    previous_mode = get_mode();


    // --------------------------------------------------------
    // 26.3 Restore model from flash
    // --------------------------------------------------------

    model_initialized =
        restore_saved_model();


    // --------------------------------------------------------
    // 26.4 Bluetooth initialization policy
    // --------------------------------------------------------

    // Do NOT initialize Bluetooth automatically.
    //
    // Bluetooth is initialized when the PC sends
    // ENABLE_FL (0x08).
    ble_initialized = false;

    fl_enabled = false;


    // --------------------------------------------------------
    // 26.5 Report startup information
    // --------------------------------------------------------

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

        // Preserve the original standalone startup message.
        Serial.println("ARDUINO_READY");
    }
}


// ============================================================
// 27. Handle operating mode transitions
// ============================================================

static void handle_mode_transition(
    OperatingMode old_mode,
    OperatingMode new_mode
)
{
    // --------------------------------------------------------
    // 27.1 Stop live inference when leaving inference mode
    // --------------------------------------------------------

    if (old_mode == OperatingMode::LIVE_INFERENCE)
    {
        if (live_inference_available)
        {
            stop_live_inference();
        }
    }


    // --------------------------------------------------------
    // 27.2 Only continue when entering live inference
    // --------------------------------------------------------

    if (new_mode != OperatingMode::LIVE_INFERENCE)
    {
        return;
    }


    // --------------------------------------------------------
    // 27.3 Validate CNN model
    // --------------------------------------------------------

    if (!model_initialized)
    {
        if (Serial)
        {
            Serial.println(
                "LIVE_ERROR,MODEL_NOT_INITIALIZED"
            );
        }

        return;
    }


    // --------------------------------------------------------
    // 27.4 Automatically save modified CNN model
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

            // Continue using the model in RAM.
            // model_dirty remains true.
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
    // 27.5 Initialize IMU on first entry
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

        return;
    }


    // --------------------------------------------------------
    // 27.6 Start peak-centered live inference
    // --------------------------------------------------------
    //
    // The background IMU sampling thread:
    //
    // 1. Maintains pre-trigger IMU history.
    // 2. Detects gyroscope threshold crossing.
    // 3. Captures post-trigger samples.
    // 4. Finds maximum gyroscope peak.
    // 5. Extracts a centered 200-sample CNN window.
    //
    // Implementation:
    //     imu_buffer.cpp
    //     live_inference.cpp
    // --------------------------------------------------------

    start_live_inference();

    if (Serial)
    {
        Serial.println("LIVE_STARTED");
    }
}


// ============================================================
// 28. Check whether mode switching is permitted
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

    // Never leave learning mode while a federated
    // synchronization is in progress.
    if (ble_is_busy())
    {
        if (Serial)
        {
            Serial.println(
                "MODE_SWITCH_REJECTED,BLE_BUSY"
            );
        }

        return false;
    }

    // Require explicit FL completion before switching
    // from learning to standalone inference.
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
        // ----------------------------------------------------
        // Initialize CNN
        // ----------------------------------------------------

        case INIT_MODEL:

            handle_initialization(header);

            break;


        // ----------------------------------------------------
        // Train, evaluate or predict one batch
        // ----------------------------------------------------

        case TRAIN_BATCH:
        case EVAL_BATCH:
        case PREDICT_BATCH:

            handle_batch(header);

            break;


        // ----------------------------------------------------
        // Export model through USB
        // ----------------------------------------------------

        case GET_WEIGHTS:

            handle_get_weights(header);

            break;


        // ----------------------------------------------------
        // Federated epoch synchronization
        // ----------------------------------------------------

        case END_EPOCH:

            handle_end_epoch(header);

            break;


        // ----------------------------------------------------
        // Save model to flash
        // ----------------------------------------------------

        case SAVE_MODEL:

            handle_save_model(header);

            break;


        // ----------------------------------------------------
        // Enable federated learning
        // ----------------------------------------------------

        case ENABLE_FL:

            handle_enable_fl(header);

            break;


        // ----------------------------------------------------
        // Disable federated learning
        // ----------------------------------------------------

        case DISABLE_FL:

            handle_disable_fl(header);

            break;


        // ----------------------------------------------------
        // Unknown command
        // ----------------------------------------------------

        default:

            Serial.println("ERROR_COMMAND");

            break;
    }
}


// ============================================================
// 30. Main application loop
// ============================================================

void loop()
{
    // --------------------------------------------------------
    // 30.1 Service BLE radio events
    // --------------------------------------------------------

    // BLE polling continues after initialization, even
    // when FL is logically disabled.
    poll_ble();


    // --------------------------------------------------------
    // 30.2 Apply pending global model updates
    // --------------------------------------------------------

    // Process global updates before USB commands and
    // operating mode transitions.
    process_global_weights();


    // --------------------------------------------------------
    // 30.3 Detect triple-click button input
    // --------------------------------------------------------

    update_mode_manager();

    OperatingMode current_mode =
        get_mode();


    // --------------------------------------------------------
    // 30.4 Handle operating mode changes
    // --------------------------------------------------------

    if (current_mode != previous_mode)
    {
        if (!allow_mode_transition(
                previous_mode,
                current_mode
            ))
        {
            // Restore previous mode and LED state.
            set_mode(previous_mode);

            current_mode = previous_mode;
        }
        else
        {
            handle_mode_transition(
                previous_mode,
                current_mode
            );

            previous_mode = current_mode;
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

            // Reserved for future implementation.

            delay(1);

            break;


        // ====================================================
        // Mode 2: On-device learning
        // ====================================================

        case OperatingMode::ON_DEVICE_LEARNING:

            // Ordinary USB learning or optional
            // BLE federated learning.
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
