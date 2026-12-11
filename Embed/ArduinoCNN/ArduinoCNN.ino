#include <Arduino.h>
#include <CppCNN.h>

#include <stdint.h>
#include <math.h>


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


// Commands
constexpr uint8_t INIT_MODEL  = 0x01;
constexpr uint8_t TRAIN_BATCH = 0x02;
constexpr uint8_t EVAL_BATCH  = 0x03;
constexpr uint8_t GET_WEIGHTS = 0x04;
constexpr uint8_t PREDICT_BATCH = 0x06;

static_assert(sizeof(float) == 4,
              "Protocol requires float32");


// ============================================================
// 2. Static memory buffers
// ============================================================

// Temporary buffer for receiving and exporting weights
static float model_weights[NUM_PARAMS];

// Normalization statistics: (6,)
static float norm_mean[INPUT_CHANNELS];

static float norm_variance[INPUT_CHANNELS];

static float norm_inv_std[INPUT_CHANNELS];

// Input batch: (8, 200, 6)
static float batch_data[
    MAX_BATCH_SIZE * INPUT_SIZE
];

// Labels: (8,)
static uint8_t batch_labels[MAX_BATCH_SIZE];
static float batch_probabilities[MAX_BATCH_SIZE * NUM_CLASSES];

static bool model_initialized = false;

static uint32_t last_batch_id = 0;


// ============================================================
// 3. Packet header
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
// 4. Little-endian decoding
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
// 5. USB reception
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
// Send an exact number of bytes through USB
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
        size_t remaining = num_bytes - sent;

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
// 6. Receive acknowledged chunks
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
// 7. Receive packet header
// ============================================================

bool receive_header(PacketHeader& header)
{
    uint8_t buffer[HEADER_SIZE];

    if (!read_exact(buffer, HEADER_SIZE))
    {
        return false;
    }

    header.magic = read_uint32(buffer);

    header.command = buffer[4];

    header.batch_id = read_uint32(buffer + 5);

    header.batch_size = read_uint16(buffer + 9);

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
// 8. CRC32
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
                    (crc >> 1) ^ 0xEDB88320UL;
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
// 9. Normalization initialization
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
// 10. In-place batch normalization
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
// 11. Initialize CNN
// ============================================================

bool handle_initialization(
    const PacketHeader& header
)
{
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

    // Header accepted
    Serial.write(CHUNK_ACK);


    // --------------------------------------------------------
    // 11.1 Receive initial weights
    // --------------------------------------------------------

    if (!receive_payload(
            reinterpret_cast<uint8_t*>(model_weights),
            sizeof(model_weights)
        ))
    {
        return false;
    }


    // --------------------------------------------------------
    // 11.2 Receive mean
    // --------------------------------------------------------

    if (!receive_payload(
            reinterpret_cast<uint8_t*>(norm_mean),
            sizeof(norm_mean)
        ))
    {
        return false;
    }


    // --------------------------------------------------------
    // 11.3 Receive variance
    // --------------------------------------------------------

    if (!receive_payload(
            reinterpret_cast<uint8_t*>(norm_variance),
            sizeof(norm_variance)
        ))
    {
        return false;
    }


    // --------------------------------------------------------
    // 11.4 Verify CRC32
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
    // 11.5 Validate weights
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
    // 11.6 Initialize normalization
    // --------------------------------------------------------

    if (!initialize_normalization())
    {
        Serial.println("ERROR_NORMALIZATION_INIT");
        return false;
    }


    // --------------------------------------------------------
    // 11.7 Initialize actual CNN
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

    model_initialized = true;

    last_batch_id = 0;


    // --------------------------------------------------------
    // 11.8 Return initialization result
    // --------------------------------------------------------

    Serial.print("INIT_OK,");
    Serial.println(crc);

    return true;
}


// ============================================================
// 12. Receive and process one batch
// ============================================================

bool handle_batch(
    const PacketHeader& header
)
{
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

    const uint16_t B = header.batch_size;

    if (B == 0 || B > MAX_BATCH_SIZE)
    {
        Serial.println("ERROR_BATCH_SIZE");
        return false;
    }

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
    // 12.1 Receive raw input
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
    // 12.2 Receive labels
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
    // 12.3 Verify CRC32 BEFORE modifying the model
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
    // 12.4 Validate received data
    // --------------------------------------------------------

    for (int n = 0; n < B; n++)
    {
        if (batch_labels[n] >= NUM_CLASSES)
        {
            Serial.println("ERROR_LABEL");
            return false;
        }
    }

    for (int i = 0; i < B * INPUT_SIZE; i++)
    {
        if (!isfinite(batch_data[i]))
        {
            Serial.println("ERROR_NONFINITE");
            return false;
        }
    }


    // --------------------------------------------------------
    // 12.5 Normalize input on Arduino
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
    // 12.6 Execute actual CNN computation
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

    // Mark this batch as successfully processed
    last_batch_id = header.batch_id;


    // --------------------------------------------------------
    // 12.7 Return batch metrics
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
// 13. Export trained model weights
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

    // Retrieve current model weights
    get_model_weights(model_weights);

    const uint8_t* data =
        reinterpret_cast<const uint8_t*>(
            model_weights
        );

    // Calculate CRC32
    uint32_t crc = crc32_update(
        0xFFFFFFFFUL,
        data,
        sizeof(model_weights)
    );

    crc ^= 0xFFFFFFFFUL;

    // Send response metadata
    Serial.print("WEIGHTS_OK,");
    Serial.print(NUM_PARAMS);
    Serial.print(",");
    Serial.println(crc);

    // NEW: Wait until PC has received the metadata
    uint8_t ack;

    if (!read_exact(&ack, 1))
    {
        return false;
    }

    if (ack != CHUNK_ACK)
    {
        return false;
    }

    // Send model weights in small acknowledged chunks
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
// 14. Arduino setup
// ============================================================

void setup()
{
    Serial.begin(115200);

    while (!Serial)
    {
        delay(10);
    }

    Serial.println("ARDUINO_READY");
}


// ============================================================
// 15. Main communication loop
// ============================================================

void loop()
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

        case PREDICT_BATCH:

            handle_batch(header);
            break;


        case GET_WEIGHTS:

            handle_get_weights(header);
            break;


        default:

            Serial.println("ERROR_COMMAND");
            break;
    }
}
