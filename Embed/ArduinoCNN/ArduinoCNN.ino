#include <Arduino.h>
#include <CppCNN.h>
#include <stdint.h>
#include <math.h>
#include <TinyMLShield.h>

#include "mode_manager.h"
#include "imu_buffer.h"
#include "live_inference.h"
#include "model_storage.h"


// ============================================================
// 1. Configuration
// ============================================================

constexpr int MAX_BATCH_SIZE = BATCH_SIZE;

constexpr float NORM_EPSILON = 1e-8f;

constexpr uint32_t MAGIC_NUMBER = 0x52414943;

constexpr uint32_t SERIAL_TIMEOUT_MS = 10000;

constexpr size_t CHUNK_SIZE = 512;
constexpr size_t TX_CHUNK_SIZE = 32;

constexpr uint8_t CHUNK_ACK = 0x06;

constexpr int HEADER_SIZE = 19;


// USB commands
constexpr uint8_t INIT_MODEL  = 0x01;
constexpr uint8_t TRAIN_BATCH = 0x02;
constexpr uint8_t EVAL_BATCH  = 0x03;
constexpr uint8_t GET_WEIGHTS = 0x04;
constexpr uint8_t SAVE_MODEL  = 0x05;
constexpr uint8_t PREDICT_BATCH = 0x06;


static_assert(
    sizeof(float) == 4,
    "Protocol requires float32"
);


// ============================================================
// 2. Application state
// ============================================================

// IMU initialization state
static bool live_inference_available = false;


// Previous operating mode
static OperatingMode previous_mode =
    OperatingMode::ON_DEVICE_LEARNING;


// Indicates whether CNN is initialized
static bool model_initialized = false;


// Indicates whether CNN parameters have changed
// since the last successful flash save
static bool model_dirty = false;


// Last successfully processed batch ID
static uint32_t last_batch_id = 0;


// ============================================================
// 3. Static memory buffers
// ============================================================

// Temporary buffer for receiving and exporting weights
//
// Shape: (1148,)
static float model_weights[NUM_PARAMS];


// Normalization statistics
//
// Shape: (6,)
static float norm_mean[INPUT_CHANNELS];

static float norm_variance[INPUT_CHANNELS];

static float norm_inv_std[INPUT_CHANNELS];


// Input batch
//
// Shape: (8, 200, 6)
//
// Flattened shape: (9600,)
static float batch_data[
    MAX_BATCH_SIZE * INPUT_SIZE
];


// Labels
//
// Shape: (8,)
static uint8_t batch_labels[MAX_BATCH_SIZE];
static float batch_probabilities[MAX_BATCH_SIZE * NUM_CLASSES];

static bool model_initialized = false;

static uint32_t last_batch_id = 0;


// ============================================================
// 4. Packet header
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
// 5. Little-endian decoding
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
// 6. USB reception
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


        // Check reception timeout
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
// 7. USB transmission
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
        size_t remaining =
            num_bytes - sent;


        // Limit individual USB writes to 64 bytes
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


        // Check transmission timeout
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
// 8. Receive acknowledged chunks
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


        // PC waits for this ACK before sending more data
        Serial.write(CHUNK_ACK);
    }

    return true;
}


// ============================================================
// 9. Receive packet header
// ============================================================

bool receive_header(PacketHeader& header)
{
    uint8_t buffer[HEADER_SIZE];


    if (!read_exact(
            buffer,
            HEADER_SIZE
        ))
    {
        return false;
    }


    // Decode packet header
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


    // Verify packet magic
    if (header.magic != MAGIC_NUMBER)
    {
        Serial.println("ERROR_MAGIC");

        return false;
    }

    return true;
}


// ============================================================
// 10. CRC32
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
                    (crc >> 1) ^
                    0xEDB88320UL;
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
// 11. Normalization initialization
// ============================================================

// Calculate:
//
// inv_std[c] = 1 / max(sqrt(variance[c]), epsilon)
//
// Normalization parameters have shape (6,).

bool initialize_normalization()
{
    for (int c = 0; c < INPUT_CHANNELS; c++)
    {
        // Validate normalization parameters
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


        // Prevent division by zero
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
// 12. In-place batch normalization
// ============================================================

// Input:
//
// batch_data: (B, 200, 6)
//
// mean:       (6,)
// inv_std:    (6,)
//
// Output:
//
// Normalized batch_data with unchanged dimensions.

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
// 13. Initialize CNN
// ============================================================

bool handle_initialization(
    const PacketHeader& header
)
{
    // Expected payload:
    //
    // weights:  1148 * 4 = 4592 bytes
    // mean:        6 * 4 =   24 bytes
    // variance:    6 * 4 =   24 bytes
    //
    // Total: 4640 bytes

    const size_t expected_bytes =
        sizeof(model_weights)
        + sizeof(norm_mean)
        + sizeof(norm_variance);


    // --------------------------------------------------------
    // 13.1 Validate packet header
    // --------------------------------------------------------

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


    // Header accepted
    Serial.write(CHUNK_ACK);


    // --------------------------------------------------------
    // 13.2 Receive initial weights
    // --------------------------------------------------------

    if (!receive_payload(
            reinterpret_cast<uint8_t*>(model_weights),
            sizeof(model_weights)
        ))
    {
        return false;
    }


    // --------------------------------------------------------
    // 13.3 Receive normalization mean
    // --------------------------------------------------------

    if (!receive_payload(
            reinterpret_cast<uint8_t*>(norm_mean),
            sizeof(norm_mean)
        ))
    {
        return false;
    }


    // --------------------------------------------------------
    // 13.4 Receive normalization variance
    // --------------------------------------------------------

    if (!receive_payload(
            reinterpret_cast<uint8_t*>(norm_variance),
            sizeof(norm_variance)
        ))
    {
        return false;
    }


    // --------------------------------------------------------
    // 13.5 Verify CRC32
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
    // 13.6 Validate received weights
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
    // 13.7 Initialize normalization
    // --------------------------------------------------------

    if (!initialize_normalization())
    {
        Serial.println("ERROR_NORMALIZATION_INIT");

        return false;
    }


    // --------------------------------------------------------
    // 13.8 Initialize actual CNN
    // --------------------------------------------------------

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
    // 13.9 Update model state
    // --------------------------------------------------------

    model_initialized = true;


    // Model was received from PC and has not yet
    // been saved to flash.
    model_dirty = true;


    last_batch_id = 0;


    // --------------------------------------------------------
    // 13.10 Return initialization result
    // --------------------------------------------------------

    Serial.print("INIT_OK,");

    Serial.println(crc);

    return true;
}


// ============================================================
// 14. Receive and process one batch
// ============================================================

bool handle_batch(
    const PacketHeader& header
)
{
    // --------------------------------------------------------
    // 14.1 Verify model initialization
    // --------------------------------------------------------

    if (!model_initialized)
    {
        Serial.println("ERROR_NOT_INITIALIZED");

        return false;
    }


    // Reject duplicate or out-of-order batches
    if (header.batch_id != last_batch_id + 1)
    {
        Serial.println("ERROR_BATCH_ID");

        return false;
    }


    // --------------------------------------------------------
    // 14.2 Verify batch size
    // --------------------------------------------------------

    const uint16_t B = header.batch_size;


    if (B == 0 || B > MAX_BATCH_SIZE)
    {
        Serial.println("ERROR_BATCH_SIZE");

        return false;
    }


    // Input batch:
    //
    // (B, 200, 6), float32
    //
    // Labels:
    //
    // (B,), uint8

    const size_t input_bytes =
        B * INPUT_SIZE * sizeof(float);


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


    // Header accepted
    Serial.write(CHUNK_ACK);


    // --------------------------------------------------------
    // 14.3 Receive raw input
    // --------------------------------------------------------

    uint32_t receive_start = micros();


    if (!receive_payload(
            reinterpret_cast<uint8_t*>(batch_data),
            input_bytes
        ))
    {
        return false;
    }


    // --------------------------------------------------------
    // 14.4 Receive labels
    // --------------------------------------------------------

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
    // 14.5 Verify CRC32
    // --------------------------------------------------------

    // Verify CRC before normalization or model update.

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
    // 14.6 Validate received labels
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
    // 14.7 Validate received input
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
    // 14.8 Normalize input on Arduino
    // --------------------------------------------------------

    uint32_t norm_start = micros();


    if (!normalize_batch(B))
    {
        Serial.println("ERROR_NORMALIZATION");

        return false;
    }


    uint32_t norm_time =
        micros() - norm_start;


    // --------------------------------------------------------
    // 14.9 Execute CNN computation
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
        // Forward propagation only

        result = evaluate_batch(
            batch_data,
            batch_labels,
            B,
            header.command == PREDICT_BATCH ? batch_probabilities : nullptr
        );
    }


    uint32_t compute_time =
        micros() - compute_start;


    // --------------------------------------------------------
    // 14.10 Validate CNN results
    // --------------------------------------------------------

    if (
        !result.success
        ||
        !isfinite(result.total_loss)
        ||
        !isfinite(result.accuracy)
    )
    {
        // Model state may no longer be valid
        model_initialized = false;

        Serial.println("ERROR_CNN_COMPUTE");

        return false;
    }


    // --------------------------------------------------------
    // 14.11 Update batch state
    // --------------------------------------------------------

    last_batch_id = header.batch_id;


    // --------------------------------------------------------
    // 14.12 Return batch metrics
    // --------------------------------------------------------

    // Response format:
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


    // Training modifies the model.
    // Evaluation does not modify the model.
    if (header.command == TRAIN_BATCH)
    {
        model_dirty = true;
    }

    // Only the explicit prediction command adds per-sample records.
    // Existing training and evaluation responses remain unchanged.
    if (header.command == PREDICT_BATCH)
    {
        for (uint16_t n = 0; n < B; n++)
        {
            const float* probabilities = batch_probabilities + n * NUM_CLASSES;
            uint8_t prediction = 0;
            for (int c = 1; c < NUM_CLASSES; c++)
            {
                if (probabilities[c] > probabilities[prediction])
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
// 15. Export trained model weights
// ============================================================

bool handle_get_weights(
    const PacketHeader& header
)
{
    // --------------------------------------------------------
    // 15.1 Check model initialization
    // --------------------------------------------------------

    if (!model_initialized)
    {
        Serial.println("ERROR_NOT_INITIALIZED");

        return false;
    }


    // --------------------------------------------------------
    // 15.2 Validate request header
    // --------------------------------------------------------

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


    // Acknowledge command header
    Serial.write(CHUNK_ACK);


    // --------------------------------------------------------
    // 15.3 Retrieve current CNN weights
    // --------------------------------------------------------

    get_model_weights(model_weights);


    const uint8_t* data =
        reinterpret_cast<const uint8_t*>(
            model_weights
        );


    // --------------------------------------------------------
    // 15.4 Calculate CRC32
    // --------------------------------------------------------

    uint32_t crc = crc32_update(
        0xFFFFFFFFUL,
        data,
        sizeof(model_weights)
    );


    crc ^= 0xFFFFFFFFUL;


    // --------------------------------------------------------
    // 15.5 Send response metadata
    // --------------------------------------------------------

    Serial.print("WEIGHTS_OK,");

    Serial.print(NUM_PARAMS);

    Serial.print(",");

    Serial.println(crc);


    // --------------------------------------------------------
    // 15.6 Wait for PC readiness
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
    // 15.7 Send weights in acknowledged chunks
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


        // Transmit one chunk
        if (!write_exact(
                data + sent,
                chunk_size
            ))
        {
            return false;
        }


        // Wait for PC acknowledgement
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
// 16. Save current CNN model to flash
// ============================================================

// The dedicated storage implementation is located in:
//
// model_storage.cpp
//
// This function does not need to know the flash address,
// partition size or underlying storage implementation.

static bool save_current_model()
{
    // --------------------------------------------------------
    // 16.1 Check model initialization
    // --------------------------------------------------------

    if (!model_initialized)
    {
        return false;
    }


    // --------------------------------------------------------
    // 16.2 Avoid unnecessary flash writes
    // --------------------------------------------------------

    // Flash has a limited number of erase/write cycles.
    // Do not save if model parameters have not changed.

    if (!model_dirty)
    {
        return true;
    }


    // --------------------------------------------------------
    // 16.3 Extract latest CNN weights
    // --------------------------------------------------------

    get_model_weights(model_weights);


    // --------------------------------------------------------
    // 16.4 Save weights and normalization parameters
    // --------------------------------------------------------

    if (!save_model(
            model_weights,
            norm_mean,
            norm_variance
        ))
    {
        // Keep model_dirty true so that saving can
        // be attempted again later.

        return false;
    }


    // --------------------------------------------------------
    // 16.5 Mark model as successfully saved
    // --------------------------------------------------------

    model_dirty = false;

    return true;
}


// ============================================================
// 17. Restore CNN model from flash
// ============================================================

static bool restore_saved_model()
{
    model_initialized = false;


    // --------------------------------------------------------
    // 17.1 Load stored parameters
    // --------------------------------------------------------

    // Restore:
    //
    // CNN weights: (1148,)
    // Mean:        (6,)
    // Variance:    (6,)

    if (!load_model(
            model_weights,
            norm_mean,
            norm_variance
        ))
    {
        return false;
    }


    // --------------------------------------------------------
    // 17.2 Reconstruct inverse standard deviation
    // --------------------------------------------------------

    if (!initialize_normalization())
    {
        return false;
    }


    // --------------------------------------------------------
    // 17.3 Initialize CNN with restored weights
    // --------------------------------------------------------

    if (!initialize_training(
            true,
            model_weights,
            NUM_PARAMS
        ))
    {
        return false;
    }


    // --------------------------------------------------------
    // 17.4 Update model state
    // --------------------------------------------------------

    model_initialized = true;


    // The restored model already exists in flash.
    model_dirty = false;


    last_batch_id = 0;

    return true;
}


// ============================================================
// 18. Handle SAVE_MODEL command from PC
// ============================================================

static bool handle_save_model(
    const PacketHeader& header
)
{
    // --------------------------------------------------------
    // 18.1 Check model initialization
    // --------------------------------------------------------

    if (!model_initialized)
    {
        Serial.println("ERROR_NOT_INITIALIZED");

        return false;
    }


    // --------------------------------------------------------
    // 18.2 Validate command header
    // --------------------------------------------------------

    // SAVE_MODEL does not contain a binary payload.

    if (
        header.payload_length != 0
        ||
        header.batch_size != 0
        ||
        header.batch_id != 0
        ||
        header.expected_crc != 0
    )
    {
        Serial.println("ERROR_SAVE_MODEL_HEADER");

        return false;
    }


    // Acknowledge the received command
    Serial.write(CHUNK_ACK);


    // --------------------------------------------------------
    // 18.3 Save model
    // --------------------------------------------------------

    if (!save_current_model())
    {
        Serial.println("ERROR_SAVE_MODEL");

        return false;
    }


    // --------------------------------------------------------
    // 18.4 Return success response
    // --------------------------------------------------------

    Serial.println("SAVE_MODEL_OK");

    return true;
}


// ============================================================
// 19. Arduino setup
// ============================================================

void setup()
{
    // --------------------------------------------------------
    // 19.1 Initialize USB Serial
    // --------------------------------------------------------

    Serial.begin(115200);


    // Temporary debugging only.
    //
    // Wait for Serial Monitor so that we can see
    // the flash initialization and restoration messages.
    //
    // IMPORTANT:
    // Remove this loop after flash persistence
    // has been successfully verified.

    while (!Serial)
    {
        delay(10);
    }


    // --------------------------------------------------------
    // 19.2 Initialize button and RGB LEDs
    // --------------------------------------------------------

    initialize_mode_manager();


    // --------------------------------------------------------
    // 19.3 Set default operating mode
    // --------------------------------------------------------

    // Default mode: on-device learning
    //
    // RGB LED: Purple

    set_mode(
        OperatingMode::ON_DEVICE_LEARNING
    );


    previous_mode = get_mode();


    // --------------------------------------------------------
    // 19.4 Restore model from dedicated flash
    // --------------------------------------------------------

    model_initialized =
        restore_saved_model();


    // --------------------------------------------------------
    // 19.5 Report startup information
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


        Serial.println("ARDUINO_READY");
    }
}


// ============================================================
// 20. Handle mode transitions
// ============================================================

static void handle_mode_transition(
    OperatingMode old_mode,
    OperatingMode new_mode
)
{
    // --------------------------------------------------------
    // 20.1 Stop IMU sampling when leaving live inference
    // --------------------------------------------------------

    if (old_mode == OperatingMode::LIVE_INFERENCE)
    {
        if (live_inference_available)
        {
            stop_live_inference();
        }
    }


    // --------------------------------------------------------
    // 20.2 Check whether entering live inference
    // --------------------------------------------------------

    if (new_mode != OperatingMode::LIVE_INFERENCE)
    {
        return;
    }


    // --------------------------------------------------------
    // 20.3 Verify model initialization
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
    // 20.4 Automatically save modified model
    // --------------------------------------------------------

    // Save only when switching from learning mode
    // and when model parameters have changed.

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

            // Continue live inference using the RAM model.
            //
            // model_dirty remains true, so a later
            // save operation can be attempted again.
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
    // 20.5 Initialize IMU on first entry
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
    // 20.6 Start peak-centered live inference
    // --------------------------------------------------------

    // The IMU sampling thread will:
    //
    // 1. Maintain 100-sample pre-trigger history.
    // 2. Detect gyroscope threshold crossing.
    // 3. Capture 300 samples from the trigger.
    // 4. Find the maximum gyroscope peak.
    // 5. Extract the centered 200-sample CNN window.
    //
    // The implementation is located in imu_buffer.cpp.

    start_live_inference();


    if (Serial)
    {
        Serial.println("LIVE_STARTED");
    }
}


// ============================================================
// 21. On-device learning mode
// ============================================================

void process_on_device_learning()
{
    // No incoming USB command
    if (Serial.available() == 0)
    {
        return;
    }


    // --------------------------------------------------------
    // 21.1 Receive packet header
    // --------------------------------------------------------

    PacketHeader header;


    if (!receive_header(header))
    {
        return;
    }


    // --------------------------------------------------------
    // 21.2 Process command
    // --------------------------------------------------------

    switch (header.command)
    {
        // Initialize CNN with externally supplied
        // weights and normalization parameters.

        case INIT_MODEL:

            handle_initialization(header);

            break;


        // Train or evaluate one batch.

        case TRAIN_BATCH:
        case EVAL_BATCH:

        case PREDICT_BATCH:

            handle_batch(header);

            break;


        // Export current CNN weights to PC.

        case GET_WEIGHTS:

            handle_get_weights(header);

            break;


        // Save current CNN model to flash.

        case SAVE_MODEL:

            handle_save_model(header);

            break;


        // Unknown command.

        default:

            Serial.println("ERROR_COMMAND");

            break;
    }
}


// ============================================================
// 22. Main application loop
// ============================================================

void loop()
{
    // --------------------------------------------------------
    // 22.1 Detect triple press
    // --------------------------------------------------------

    update_mode_manager();


    // Read current operating mode
    OperatingMode current_mode =
        get_mode();


    // --------------------------------------------------------
    // 22.2 Handle operating mode changes
    // --------------------------------------------------------

    if (current_mode != previous_mode)
    {
        handle_mode_transition(
            previous_mode,
            current_mode
        );


        previous_mode = current_mode;
    }


    // --------------------------------------------------------
    // 22.3 Execute current operating mode
    // --------------------------------------------------------

    switch (current_mode)
    {
        // ====================================================
        // Mode 1: Data collection
        // ====================================================

        case OperatingMode::DATA_COLLECTION:

            // Leave blank for now.

            delay(1);

            break;


        // ====================================================
        // Mode 2: On-device learning
        // ====================================================

        case OperatingMode::ON_DEVICE_LEARNING:

            // USB training, evaluation, weight export,
            // model initialization and flash saving.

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
                // Inference is performed only when
                // a complete peak-centered stroke
                // window becomes available.
                //
                // The function also updates the
                // nonblocking LED hold timer.

                process_live_inference(
                    norm_mean,
                    norm_inv_std
                );
            }


            delay(1);

            break;
    }
}
