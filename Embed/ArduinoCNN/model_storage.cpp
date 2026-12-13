#include "model_storage.h"

#include <CppCNN.h>

#include "FlashIAP.h"
#include "FlashIAPBlockDevice.h"
#include "TDBStore.h"
#include "kv_config.h"
#include "mbed_error.h"

#include <cmath>
#include <cstring>
#include <cstddef>
#include <cstdint>


// ============================================================
// 1. Dedicated flash configuration
// ============================================================

// Reserved flash region:
// Start: 0xF6000
// End:   0xFE000 (exclusive)
// Size:  32768 bytes

static constexpr uint32_t MODEL_FLASH_ADDRESS =
    0x000F6000UL;

static constexpr uint32_t MODEL_FLASH_SIZE =
    32UL * 1024UL;

static constexpr uint32_t MODEL_FLASH_END =
    MODEL_FLASH_ADDRESS + MODEL_FLASH_SIZE;


// Symbols defined in the modified linker_script.ld

extern "C"
{
    extern uint8_t __racket_model_flash_start;
    extern uint8_t __racket_model_flash_end;
}


// ============================================================
// 2. Model metadata
// ============================================================

static constexpr char MODEL_KEY[] =
    "racket_model";

static constexpr uint32_t MODEL_MAGIC =
    0x52414943UL;

static constexpr uint32_t MODEL_VERSION = 1;


// ============================================================
// 3. Dedicated storage device
// ============================================================

// Flash block device covering the reserved 32 KiB region.
//
// IMPORTANT:
// FlashIAPBlockDevice belongs to the global namespace,
// NOT the mbed namespace.

static FlashIAPBlockDevice model_block_device(
    MODEL_FLASH_ADDRESS,
    MODEL_FLASH_SIZE
);


// TDBStore belongs to the mbed namespace.

static mbed::TDBStore model_store(
    &model_block_device
);


static bool storage_initialized = false;


// ============================================================
// 4. Persistent model structure
// ============================================================

struct StoredModel
{
    // Model metadata
    uint32_t magic;

    uint32_t version;

    uint32_t num_params;


    // CNN parameters: (1148,)
    float weights[NUM_PARAMS];


    // Normalization parameters: (6,)
    float mean[INPUT_CHANNELS];

    float variance[INPUT_CHANNELS];


    // CRC32 checksum
    uint32_t crc;
};


// Temporary RAM buffer for flash operations
static StoredModel stored_model;


// Ensure that the structure has the expected size.
//
// Metadata:       12 bytes
// CNN weights:  4592 bytes
// Mean:           24 bytes
// Variance:       24 bytes
// CRC32:           4 bytes
//
// Total:        4656 bytes

static_assert(
    sizeof(StoredModel) ==
    4 * (NUM_PARAMS + 2 * INPUT_CHANNELS + 4),
    "Unexpected StoredModel size"
);


// ============================================================
// 5. Debugging helpers
// ============================================================

static void print_message(const char* message)
{
    if (Serial)
    {
        Serial.println(message);
    }
}


static void print_result(
    const char* message,
    int result
)
{
    if (Serial)
    {
        Serial.print(message);

        Serial.print(",");

        Serial.println(result);
    }
}


// ============================================================
// 6. Validate dedicated flash region
// ============================================================

static bool validate_flash_region()
{
    // --------------------------------------------------------
    // 6.1 Verify linker reservation
    // --------------------------------------------------------

    uintptr_t linker_start =
        reinterpret_cast<uintptr_t>(
            &__racket_model_flash_start
        );


    uintptr_t linker_end =
        reinterpret_cast<uintptr_t>(
            &__racket_model_flash_end
        );


    if (
        linker_start != MODEL_FLASH_ADDRESS ||
        linker_end != MODEL_FLASH_END
    )
    {
        print_message(
            "FLASH_ERROR,LINKER_REGION_MISMATCH"
        );

        return false;
    }


    // --------------------------------------------------------
    // 6.2 Check physical flash boundaries
    // --------------------------------------------------------

    mbed::FlashIAP flash;


    int result = flash.init();


    if (result != 0)
    {
        print_result(
            "FLASH_INIT_ERROR",
            result
        );

        return false;
    }


    uint64_t flash_start =
        flash.get_flash_start();


    uint64_t flash_end =
        flash_start + flash.get_flash_size();


    bool valid_region =
        MODEL_FLASH_ADDRESS >= flash_start &&
        MODEL_FLASH_END <= flash_end;


    // --------------------------------------------------------
    // 6.3 Check erase-sector alignment
    // --------------------------------------------------------

    if (valid_region)
    {
        uint32_t address =
            MODEL_FLASH_ADDRESS;


        while (address < MODEL_FLASH_END)
        {
            uint32_t sector_size =
                flash.get_sector_size(address);


            if (
                sector_size == 0 ||
                sector_size == 0xFFFFFFFFUL ||
                address % sector_size != 0 ||
                sector_size > MODEL_FLASH_END - address
            )
            {
                valid_region = false;

                break;
            }


            address += sector_size;
        }
    }


    flash.deinit();


    if (!valid_region)
    {
        print_message(
            "FLASH_ERROR,INVALID_FLASH_REGION"
        );

        return false;
    }


    // --------------------------------------------------------
    // 6.4 Check default KVStore overlap
    // --------------------------------------------------------

    mbed::bd_addr_t kv_address = 0;

    mbed::bd_size_t kv_size = 0;


    result = kv_get_default_flash_addresses(
        &kv_address,
        &kv_size
    );


    if (result != 0)
    {
        print_result(
            "FLASH_ERROR,KV_CONFIG",
            result
        );

        return false;
    }


    uint64_t kv_end =
        static_cast<uint64_t>(kv_address) + kv_size;


    bool overlap =
        MODEL_FLASH_ADDRESS < kv_end &&
        MODEL_FLASH_END > kv_address;


    if (overlap)
    {
        print_message(
            "FLASH_ERROR,KVSTORE_OVERLAP"
        );

        return false;
    }


    print_message("FLASH_REGION_VALIDATED");

    return true;
}


// ============================================================
// 7. Initialize dedicated TDBStore
// ============================================================

static bool initialize_model_storage()
{
    // Initialize storage only once
    if (storage_initialized)
    {
        return true;
    }


    print_message(
        "MODEL_STORAGE_INIT_STARTED"
    );


    // Validate before accessing the dedicated flash region
    if (!validate_flash_region())
    {
        return false;
    }


    // Initialize dedicated TDBStore
    int result = model_store.init();


    print_result(
        "MODEL_STORAGE_INIT_RESULT",
        result
    );


    if (result != 0)
    {
        return false;
    }


    storage_initialized = true;


    // Print storage configuration
    if (Serial)
    {
        Serial.print("MODEL_FLASH_ADDRESS,0x");

        Serial.println(
            MODEL_FLASH_ADDRESS,
            HEX
        );


        Serial.print("MODEL_FLASH_END,0x");

        Serial.println(
            MODEL_FLASH_END,
            HEX
        );


        Serial.print("MODEL_FLASH_SIZE,");

        Serial.println(
            MODEL_FLASH_SIZE
        );


        Serial.print("MODEL_RECORD_SIZE,");

        Serial.println(
            sizeof(stored_model)
        );
    }


    print_message(
        "MODEL_STORAGE_INIT_SUCCESS"
    );

    return true;
}


// ============================================================
// 8. CRC32 calculation
// ============================================================

static uint32_t calculate_crc32(
    const uint8_t* data,
    size_t length
)
{
    uint32_t crc = 0xFFFFFFFFUL;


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


    return crc ^ 0xFFFFFFFFUL;
}


static uint32_t calculate_model_crc()
{
    // Include all record fields except CRC itself.
    //
    // CRC covers:
    // magic
    // version
    // num_params
    // weights
    // mean
    // variance

    return calculate_crc32(
        reinterpret_cast<const uint8_t*>(
            &stored_model
        ),

        offsetof(StoredModel, crc)
    );
}


// ============================================================
// 9. Validate model parameters
// ============================================================

static bool validate_parameters(
    const float* weights,
    const float* mean,
    const float* variance
)
{
    // --------------------------------------------------------
    // 9.1 Check pointers
    // --------------------------------------------------------

    if (
        weights == nullptr ||
        mean == nullptr ||
        variance == nullptr
    )
    {
        print_message(
            "FLASH_ERROR,NULL_POINTER"
        );

        return false;
    }


    // --------------------------------------------------------
    // 9.2 Validate CNN weights
    // --------------------------------------------------------

    for (int i = 0; i < NUM_PARAMS; i++)
    {
        if (!std::isfinite(weights[i]))
        {
            print_result(
                "FLASH_ERROR,INVALID_WEIGHT",
                i
            );

            return false;
        }
    }


    // --------------------------------------------------------
    // 9.3 Validate normalization parameters
    // --------------------------------------------------------

    for (int c = 0; c < INPUT_CHANNELS; c++)
    {
        if (
            !std::isfinite(mean[c]) ||
            !std::isfinite(variance[c]) ||
            variance[c] < 0.0f
        )
        {
            print_result(
                "FLASH_ERROR,INVALID_NORMALIZATION",
                c
            );

            return false;
        }
    }


    return true;
}


// ============================================================
// 10. Validate stored model record
// ============================================================

static bool validate_stored_model(
    size_t actual_size
)
{
    // --------------------------------------------------------
    // 10.1 Validate record size
    // --------------------------------------------------------

    if (actual_size != sizeof(stored_model))
    {
        print_message(
            "FLASH_ERROR,SIZE_MISMATCH"
        );

        return false;
    }


    // --------------------------------------------------------
    // 10.2 Validate model metadata
    // --------------------------------------------------------

    if (stored_model.magic != MODEL_MAGIC)
    {
        print_message(
            "FLASH_ERROR,INVALID_MAGIC"
        );

        return false;
    }


    if (stored_model.version != MODEL_VERSION)
    {
        print_message(
            "FLASH_ERROR,VERSION_MISMATCH"
        );

        return false;
    }


    if (stored_model.num_params != NUM_PARAMS)
    {
        print_message(
            "FLASH_ERROR,PARAMETER_COUNT_MISMATCH"
        );

        return false;
    }


    // --------------------------------------------------------
    // 10.3 Validate checksum
    // --------------------------------------------------------

    uint32_t actual_crc =
        calculate_model_crc();


    if (stored_model.crc != actual_crc)
    {
        print_message(
            "FLASH_ERROR,CRC_MISMATCH"
        );


        if (Serial)
        {
            Serial.print("FLASH_EXPECTED_CRC,");

            Serial.println(
                stored_model.crc,
                HEX
            );


            Serial.print("FLASH_ACTUAL_CRC,");

            Serial.println(
                actual_crc,
                HEX
            );
        }

        return false;
    }


    // --------------------------------------------------------
    // 10.4 Validate actual parameter values
    // --------------------------------------------------------

    return validate_parameters(
        stored_model.weights,
        stored_model.mean,
        stored_model.variance
    );
}


// ============================================================
// 11. Save model to dedicated flash
// ============================================================

bool save_model(
    const float* weights,
    const float* mean,
    const float* variance
)
{
    print_message("FLASH_SAVE_STARTED");


    // --------------------------------------------------------
    // 11.1 Validate parameters
    // --------------------------------------------------------

    if (!validate_parameters(
            weights,
            mean,
            variance
        ))
    {
        return false;
    }


    // --------------------------------------------------------
    // 11.2 Initialize dedicated storage
    // --------------------------------------------------------

    if (!initialize_model_storage())
    {
        print_message(
            "FLASH_SAVE_INIT_FAILED"
        );

        return false;
    }


    // --------------------------------------------------------
    // 11.3 Prepare complete model record
    // --------------------------------------------------------

    std::memset(
        &stored_model,
        0,
        sizeof(stored_model)
    );


    stored_model.magic = MODEL_MAGIC;

    stored_model.version = MODEL_VERSION;

    stored_model.num_params = NUM_PARAMS;


    // --------------------------------------------------------
    // 11.4 Copy CNN weights
    // --------------------------------------------------------

    std::memcpy(
        stored_model.weights,
        weights,
        sizeof(stored_model.weights)
    );


    // --------------------------------------------------------
    // 11.5 Copy normalization mean
    // --------------------------------------------------------

    std::memcpy(
        stored_model.mean,
        mean,
        sizeof(stored_model.mean)
    );


    // --------------------------------------------------------
    // 11.6 Copy normalization variance
    // --------------------------------------------------------

    std::memcpy(
        stored_model.variance,
        variance,
        sizeof(stored_model.variance)
    );


    // --------------------------------------------------------
    // 11.7 Calculate checksum
    // --------------------------------------------------------

    stored_model.crc =
        calculate_model_crc();


    uint32_t expected_crc =
        stored_model.crc;


    if (Serial)
    {
        Serial.print("FLASH_SAVE_BYTES,");

        Serial.println(
            sizeof(stored_model)
        );


        Serial.print("FLASH_SAVE_CRC,");

        Serial.println(
            expected_crc,
            HEX
        );


        Serial.print("FLASH_WEIGHT_0,");

        Serial.println(
            weights[0],
            8
        );
    }


    // --------------------------------------------------------
    // 11.8 Write model to dedicated TDBStore
    // --------------------------------------------------------

    uint32_t start = millis();


    int result = model_store.set(
        MODEL_KEY,
        &stored_model,
        sizeof(stored_model),
        0
    );


    uint32_t elapsed =
        millis() - start;


    print_result(
        "FLASH_SAVE_RESULT",
        result
    );


    if (Serial)
    {
        Serial.print("FLASH_SAVE_TIME_MS,");

        Serial.println(elapsed);
    }


    if (result != 0)
    {
        print_message("FLASH_SAVE_FAILED");

        return false;
    }


    // --------------------------------------------------------
    // 11.9 Read-back verification
    // --------------------------------------------------------

    print_message("FLASH_VERIFY_STARTED");


    // Clear temporary buffer before reading from flash.
    //
    // This ensures verification does not accidentally
    // use the original RAM contents.

    std::memset(
        &stored_model,
        0,
        sizeof(stored_model)
    );


    size_t actual_size = 0;


    result = model_store.get(
        MODEL_KEY,
        &stored_model,
        sizeof(stored_model),
        &actual_size
    );


    print_result(
        "FLASH_VERIFY_RESULT",
        result
    );


    if (Serial)
    {
        Serial.print("FLASH_VERIFY_SIZE,");

        Serial.println(actual_size);
    }


    if (result != 0)
    {
        print_message(
            "FLASH_VERIFY_READ_FAILED"
        );

        return false;
    }


    // --------------------------------------------------------
    // 11.10 Validate retrieved record
    // --------------------------------------------------------

    if (!validate_stored_model(actual_size))
    {
        print_message(
            "FLASH_VERIFY_INVALID_RECORD"
        );

        return false;
    }


    // --------------------------------------------------------
    // 11.11 Compare checksum with original model
    // --------------------------------------------------------

    if (stored_model.crc != expected_crc)
    {
        print_message(
            "FLASH_VERIFY_WRONG_MODEL"
        );

        return false;
    }


    // --------------------------------------------------------
    // 11.12 Compare weights bit by bit
    // --------------------------------------------------------

    if (
        std::memcmp(
            stored_model.weights,
            weights,
            sizeof(stored_model.weights)
        ) != 0
    )
    {
        print_message(
            "FLASH_VERIFY_WEIGHT_MISMATCH"
        );

        return false;
    }


    // --------------------------------------------------------
    // 11.13 Compare normalization mean
    // --------------------------------------------------------

    if (
        std::memcmp(
            stored_model.mean,
            mean,
            sizeof(stored_model.mean)
        ) != 0
    )
    {
        print_message(
            "FLASH_VERIFY_MEAN_MISMATCH"
        );

        return false;
    }


    // --------------------------------------------------------
    // 11.14 Compare normalization variance
    // --------------------------------------------------------

    if (
        std::memcmp(
            stored_model.variance,
            variance,
            sizeof(stored_model.variance)
        ) != 0
    )
    {
        print_message(
            "FLASH_VERIFY_VARIANCE_MISMATCH"
        );

        return false;
    }


    // --------------------------------------------------------
    // 11.15 Save completed
    // --------------------------------------------------------

    print_message("FLASH_VERIFY_SUCCESS");

    print_message("FLASH_SAVE_SUCCESS");

    return true;
}


// ============================================================
// 12. Restore model from dedicated flash
// ============================================================

bool load_model(
    float* weights,
    float* mean,
    float* variance
)
{
    print_message("FLASH_LOAD_STARTED");


    // --------------------------------------------------------
    // 12.1 Validate output pointers
    // --------------------------------------------------------

    if (
        weights == nullptr ||
        mean == nullptr ||
        variance == nullptr
    )
    {
        print_message(
            "FLASH_LOAD_ERROR,NULL_POINTER"
        );

        return false;
    }


    // --------------------------------------------------------
    // 12.2 Initialize dedicated storage
    // --------------------------------------------------------

    if (!initialize_model_storage())
    {
        print_message(
            "FLASH_LOAD_INIT_FAILED"
        );

        return false;
    }


    // --------------------------------------------------------
    // 12.3 Clear temporary RAM buffer
    // --------------------------------------------------------

    std::memset(
        &stored_model,
        0,
        sizeof(stored_model)
    );


    // --------------------------------------------------------
    // 12.4 Read stored model
    // --------------------------------------------------------

    size_t actual_size = 0;


    uint32_t start = millis();


    int result = model_store.get(
        MODEL_KEY,
        &stored_model,
        sizeof(stored_model),
        &actual_size
    );


    uint32_t elapsed =
        millis() - start;


    print_result(
        "FLASH_LOAD_RESULT",
        result
    );


    if (Serial)
    {
        Serial.print("FLASH_LOAD_TIME_MS,");

        Serial.println(elapsed);


        Serial.print("FLASH_LOAD_SIZE,");

        Serial.println(actual_size);
    }


    if (result != 0)
    {
        print_message("FLASH_LOAD_FAILED");

        return false;
    }


    // --------------------------------------------------------
    // 12.5 Validate model record
    // --------------------------------------------------------

    if (!validate_stored_model(actual_size))
    {
        print_message(
            "FLASH_LOAD_INVALID_RECORD"
        );

        return false;
    }


    // --------------------------------------------------------
    // 12.6 Restore CNN weights
    // --------------------------------------------------------

    std::memcpy(
        weights,
        stored_model.weights,
        sizeof(stored_model.weights)
    );


    // --------------------------------------------------------
    // 12.7 Restore normalization mean
    // --------------------------------------------------------

    std::memcpy(
        mean,
        stored_model.mean,
        sizeof(stored_model.mean)
    );


    // --------------------------------------------------------
    // 12.8 Restore normalization variance
    // --------------------------------------------------------

    std::memcpy(
        variance,
        stored_model.variance,
        sizeof(stored_model.variance)
    );


    // --------------------------------------------------------
    // 12.9 Report restored model
    // --------------------------------------------------------

    if (Serial)
    {
        Serial.print("FLASH_LOAD_CRC,");

        Serial.println(
            stored_model.crc,
            HEX
        );


        Serial.print("FLASH_WEIGHT_0,");

        Serial.println(
            weights[0],
            8
        );
    }


    print_message("FLASH_LOAD_SUCCESS");

    return true;
}


// ============================================================
// 13. Delete model from dedicated flash
// ============================================================

// Remove only the stored racket_model record.
//
// Do not erase the entire flash partition.
//
// Returns true if the model has been deleted
// or does not already exist.
//
// This function does not modify the active CNN
// weights or application state.

bool erase_model()
{
    print_message("FLASH_ERASE_STARTED");


    // --------------------------------------------------------
    // 13.1 Initialize dedicated storage
    // --------------------------------------------------------

    if (!initialize_model_storage())
    {
        print_message(
            "FLASH_ERASE_INIT_FAILED"
        );

        return false;
    }


    // --------------------------------------------------------
    // 13.2 Remove stored model record
    // --------------------------------------------------------

    uint32_t start = millis();


    int result =
        model_store.remove(MODEL_KEY);


    uint32_t elapsed =
        millis() - start;


    print_result(
        "FLASH_ERASE_RESULT",
        result
    );


    if (Serial)
    {
        Serial.print("FLASH_ERASE_TIME_MS,");

        Serial.println(elapsed);
    }


    // --------------------------------------------------------
    // 13.3 Validate deletion result
    // --------------------------------------------------------

    if (result == MBED_ERROR_ITEM_NOT_FOUND)
    {
        // The model was already absent.
        // This is not considered a failure.

        print_message(
            "FLASH_ERASE_ALREADY_EMPTY"
        );
    }
    else if (result != 0)
    {
        print_message(
            "FLASH_ERASE_FAILED"
        );

        return false;
    }


    // --------------------------------------------------------
    // 13.4 Verify that the record no longer exists
    // --------------------------------------------------------

    print_message(
        "FLASH_ERASE_VERIFY_STARTED"
    );


    mbed::KVStore::info_t info = {};


    result = model_store.get_info(
        MODEL_KEY,
        &info
    );


    print_result(
        "FLASH_ERASE_VERIFY_RESULT",
        result
    );


    // Only ITEM_NOT_FOUND confirms that the
    // model record is absent.
    //
    // Other errors are not considered successful
    // verification.

    if (result != MBED_ERROR_ITEM_NOT_FOUND)
    {
        print_message(
            "FLASH_ERASE_VERIFY_FAILED"
        );

        return false;
    }


    // --------------------------------------------------------
    // 13.5 Clear temporary RAM storage buffer
    // --------------------------------------------------------

    std::memset(
        &stored_model,
        0,
        sizeof(stored_model)
    );


    // --------------------------------------------------------
    // 13.6 Report successful model deletion
    // --------------------------------------------------------

    print_message(
        "FLASH_ERASE_VERIFY_SUCCESS"
    );

    print_message(
        "FLASH_ERASE_SUCCESS"
    );


    return true;
}