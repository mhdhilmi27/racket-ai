#include "data_collection_cl.h"
#include "imu_buffer.h"

#include <CppCNN.h>
#include <cstdlib>


// ============================================================
// 1. Configuration validation
// ============================================================

static_assert(
    WINDOW_SIZE == 200,
    "Expected 200-sample CNN input"
);

static_assert(
    INPUT_CHANNELS == 6,
    "Expected six IMU channels"
);

static_assert(
    NUM_CLASSES == 4,
    "Expected four output classes"
);


// ============================================================
// 2. Dynamically allocated training dataset
// ============================================================

// Shape of one class:
//
// (MAX_SAMPLES_PER_CLASS, WINDOW_SIZE, INPUT_CHANNELS)
//
// Current shape: (2, 200, 6)

using ClassSamples = float[
    MAX_SAMPLES_PER_CLASS
][
    WINDOW_SIZE
][
    INPUT_CHANNELS
];


// Dataset is allocated only when entering data collection.
//
// Complete dataset shape: (4, 2, 200, 6)
//
// Memory: 4 * 2 * 200 * 6 * 4 = 38400 bytes

static ClassSamples* collected_samples = nullptr;


static constexpr size_t COLLECTION_BUFFER_BYTES =
    NUM_CLASSES * sizeof(ClassSamples);


// Number of valid samples per class.
//
// Shape: (4,)
static uint8_t sample_counts[NUM_CLASSES] = {0};


// ============================================================
// 3. Data collection state
// ============================================================

static CollectionState collection_state =
    CollectionState::IDLE_COLLECTION;

static bool collection_active = false;


// ============================================================
// 4. Preparation timer
// ============================================================

static uint32_t preparation_start_time = 0;


// ============================================================
// 5. LED blinking state
// ============================================================

static uint32_t last_blink_time = 0;

static bool preparation_led_on = false;


// ============================================================
// 6. Class names
// ============================================================

static const char* const COLLECTION_CLASS_NAMES[
    NUM_CLASSES
] =
{
    "FOREHAND",
    "BACKHAND",
    "OVERHEAD",
    "IDLE"
};


// ============================================================
// 7. Allocate collection buffer
// ============================================================

static bool allocate_collection_buffer()
{
    // Preserve previously collected samples.
    //
    // This is important if continual learning
    // or flash saving previously failed.

    if (collected_samples != nullptr)
    {
        return true;
    }


    collected_samples =
        static_cast<ClassSamples*>(
            std::malloc(COLLECTION_BUFFER_BYTES)
        );


    // Check whether sufficient heap memory exists.
    if (collected_samples == nullptr)
    {
        if (Serial)
        {
            Serial.print(
                "COLLECTION_ERROR,ALLOCATION_FAILED,"
            );

            Serial.println(COLLECTION_BUFFER_BYTES);
        }

        return false;
    }


    // Newly allocated dataset contains no valid samples.
    for (uint8_t c = 0; c < NUM_CLASSES; c++)
    {
        sample_counts[c] = 0;
    }


    if (Serial)
    {
        Serial.print("COLLECTION_BUFFER_ALLOCATED,");

        Serial.println(COLLECTION_BUFFER_BYTES);
    }


    return true;
}


// ============================================================
// 8. Release collection buffer
// ============================================================

void release_collection_buffer()
{
    // Do not release memory during active collection.
    if (collection_active)
    {
        if (Serial)
        {
            Serial.println(
                "COLLECTION_ERROR,COLLECTION_ACTIVE"
            );
        }

        return;
    }


    // Safe to call multiple times.
    if (collected_samples == nullptr)
    {
        return;
    }


    std::free(collected_samples);

    collected_samples = nullptr;


    // All dataset entries are now invalid.
    for (uint8_t c = 0; c < NUM_CLASSES; c++)
    {
        sample_counts[c] = 0;
    }


    if (Serial)
    {
        Serial.print("COLLECTION_BUFFER_RELEASED,");

        Serial.println(COLLECTION_BUFFER_BYTES);
    }
}


// ============================================================
// 9. Turn off RGB LED
// ============================================================

static void turn_off_collection_led()
{
    digitalWrite(LEDR, HIGH);

    digitalWrite(LEDG, HIGH);

    digitalWrite(LEDB, HIGH);
}


// ============================================================
// 10. Display class-specific LED
// ============================================================

static void display_class_led(
    uint8_t class_id
)
{
    turn_off_collection_led();


    switch (class_id)
    {
        case static_cast<uint8_t>(
            CollectionClass::FOREHAND
        ):

            digitalWrite(LEDR, LOW);

            break;


        case static_cast<uint8_t>(
            CollectionClass::BACKHAND
        ):

            digitalWrite(LEDG, LOW);

            break;


        case static_cast<uint8_t>(
            CollectionClass::OVERHEAD
        ):

            digitalWrite(LEDB, LOW);

            break;


        case static_cast<uint8_t>(
            CollectionClass::IDLE
        ):

        default:

            break;
    }
}


// ============================================================
// 11. Get class corresponding to current state
// ============================================================

static uint8_t get_current_class()
{
    switch (collection_state)
    {
        case CollectionState::FOREHAND_PREPARATION:
        case CollectionState::FOREHAND_RECORDING:

            return static_cast<uint8_t>(
                CollectionClass::FOREHAND
            );


        case CollectionState::BACKHAND_PREPARATION:
        case CollectionState::BACKHAND_RECORDING:

            return static_cast<uint8_t>(
                CollectionClass::BACKHAND
            );


        case CollectionState::OVERHEAD_PREPARATION:
        case CollectionState::OVERHEAD_RECORDING:

            return static_cast<uint8_t>(
                CollectionClass::OVERHEAD
            );


        case CollectionState::IDLE_COLLECTION:
        default:

            return static_cast<uint8_t>(
                CollectionClass::IDLE
            );
    }
}


// ============================================================
// 12. Print collected sample counts
// ============================================================

static void print_sample_counts()
{
    if (!Serial)
    {
        return;
    }


    Serial.print("COLLECTION_COUNTS");


    for (
        uint8_t class_id = 0;
        class_id < NUM_CLASSES;
        class_id++
    )
    {
        Serial.print(",");

        Serial.print(sample_counts[class_id]);
    }


    Serial.print(",");

    Serial.println(
        get_total_collected_samples()
    );
}


// ============================================================
// 13. Report successful sample collection
// ============================================================

static void report_sample_collected(
    uint8_t class_id
)
{
    if (Serial)
    {
        Serial.print("SAMPLE_COLLECTED,");

        Serial.print(
            COLLECTION_CLASS_NAMES[class_id]
        );

        Serial.print(",");

        Serial.println(
            sample_counts[class_id]
        );
    }


    print_sample_counts();
}


// ============================================================
// 14. Enter idle collection state
// ============================================================

static bool enter_idle_collection()
{
    collection_state =
        CollectionState::IDLE_COLLECTION;


    preparation_start_time = 0;

    last_blink_time = 0;

    preparation_led_on = false;


    turn_off_collection_led();


    uint8_t idle_class =
        static_cast<uint8_t>(
            CollectionClass::IDLE
        );


    // Stop IMU sampling if idle storage is full.
    if (
        sample_counts[idle_class] >=
        MAX_SAMPLES_PER_CLASS
    )
    {
        stop_imu_sampling();


        if (Serial)
        {
            Serial.println(
                "IDLE_COLLECTION_FULL"
            );
        }


        return true;
    }


    // Start automatic idle collection.
    if (!start_idle_sampling())
    {
        stop_imu_sampling();

        collection_active = false;


        if (Serial)
        {
            Serial.println(
                "COLLECTION_ERROR,IDLE_START_FAILED"
            );
        }


        return false;
    }


    if (Serial)
    {
        Serial.println(
            "IDLE_COLLECTION_STARTED"
        );
    }


    return true;
}


// ============================================================
// 15. Process automatic idle collection
// ============================================================

static void process_idle_collection()
{
    // Check dataset allocation.
    if (collected_samples == nullptr)
    {
        return;
    }


    uint8_t class_id =
        static_cast<uint8_t>(
            CollectionClass::IDLE
        );


    if (
        sample_counts[class_id] >=
        MAX_SAMPLES_PER_CLASS
    )
    {
        return;
    }


    uint8_t sample_index =
        sample_counts[class_id];


    // Destination shape: (200, 6)
    //
    // Existing four-dimensional indexing is preserved.

    float* destination =
        &collected_samples
            [class_id]
            [sample_index]
            [0][0];


    // Retrieve one completed idle window.
    //
    // No motion threshold is applied by the corrected
    // IMU idle collection implementation.

    if (!get_idle_window(destination))
    {
        return;
    }


    sample_counts[class_id]++;


    report_sample_collected(class_id);


    // Stop sampling after reaching maximum capacity.
    if (
        sample_counts[class_id] >=
        MAX_SAMPLES_PER_CLASS
    )
    {
        stop_imu_sampling();


        if (Serial)
        {
            Serial.println(
                "IDLE_COLLECTION_FULL"
            );
        }
    }
}


// ============================================================
// 16. Enter stroke preparation state
// ============================================================

static bool enter_preparation(
    uint8_t class_id
)
{
    if (collected_samples == nullptr)
    {
        return false;
    }


    if (
        class_id >=
        static_cast<uint8_t>(
            CollectionClass::IDLE
        )
    )
    {
        return false;
    }


    if (
        sample_counts[class_id] >=
        MAX_SAMPLES_PER_CLASS
    )
    {
        return false;
    }


    if (!prepare_manual_recording())
    {
        if (Serial)
        {
            Serial.println(
                "COLLECTION_ERROR,PREPARATION_FAILED"
            );
        }

        return false;
    }


    switch (class_id)
    {
        case static_cast<uint8_t>(
            CollectionClass::FOREHAND
        ):

            collection_state =
                CollectionState::FOREHAND_PREPARATION;

            break;


        case static_cast<uint8_t>(
            CollectionClass::BACKHAND
        ):

            collection_state =
                CollectionState::BACKHAND_PREPARATION;

            break;


        case static_cast<uint8_t>(
            CollectionClass::OVERHEAD
        ):

            collection_state =
                CollectionState::OVERHEAD_PREPARATION;

            break;


        default:

            return false;
    }


    // Initialize preparation timer.
    preparation_start_time = millis();

    last_blink_time = preparation_start_time;

    preparation_led_on = true;


    display_class_led(class_id);


    if (Serial)
    {
        Serial.print("PREPARATION_STARTED,");

        Serial.println(
            COLLECTION_CLASS_NAMES[class_id]
        );
    }


    return true;
}


// ============================================================
// 17. Start stroke recording
// ============================================================

static bool enter_recording(
    uint8_t class_id
)
{
    // Start actual recording.
    //
    // Preparation samples are excluded.

    if (!start_manual_recording())
    {
        if (Serial)
        {
            Serial.println(
                "COLLECTION_ERROR,RECORDING_START_FAILED"
            );
        }

        return false;
    }


    switch (class_id)
    {
        case static_cast<uint8_t>(
            CollectionClass::FOREHAND
        ):

            collection_state =
                CollectionState::FOREHAND_RECORDING;

            break;


        case static_cast<uint8_t>(
            CollectionClass::BACKHAND
        ):

            collection_state =
                CollectionState::BACKHAND_RECORDING;

            break;


        case static_cast<uint8_t>(
            CollectionClass::OVERHEAD
        ):

            collection_state =
                CollectionState::OVERHEAD_RECORDING;

            break;


        default:

            return false;
    }


    // Display solid class LED.
    display_class_led(class_id);


    if (Serial)
    {
        Serial.print("RECORDING_STARTED,");

        Serial.println(
            COLLECTION_CLASS_NAMES[class_id]
        );
    }


    return true;
}


// ============================================================
// 18. Process preparation timer
// ============================================================

static void process_preparation()
{
    uint32_t now = millis();

    uint8_t class_id = get_current_class();


    // Check whether preparation is complete.
    if (
        now - preparation_start_time >=
        PREPARATION_TIME_MS
    )
    {
        if (!enter_recording(class_id))
        {
            enter_idle_collection();
        }

        return;
    }


    // Blink preparation LED.
    if (
        now - last_blink_time >=
        PREPARATION_BLINK_MS
    )
    {
        last_blink_time = now;

        preparation_led_on =
            !preparation_led_on;


        if (preparation_led_on)
        {
            display_class_led(class_id);
        }
        else
        {
            turn_off_collection_led();
        }
    }
}


// ============================================================
// 19. Start next available stroke preparation
// ============================================================

// Forehand -> Backhand -> Overhead -> Idle
//
// Skip full classes.

static void start_next_preparation(
    uint8_t first_class
)
{
    uint8_t idle_class =
        static_cast<uint8_t>(
            CollectionClass::IDLE
        );


    for (
        uint8_t class_id = first_class;
        class_id < idle_class;
        class_id++
    )
    {
        if (
            sample_counts[class_id] >=
            MAX_SAMPLES_PER_CLASS
        )
        {
            if (Serial)
            {
                Serial.print(
                    "COLLECTION_CLASS_FULL,"
                );

                Serial.println(
                    COLLECTION_CLASS_NAMES[class_id]
                );
            }

            continue;
        }


        if (enter_preparation(class_id))
        {
            return;
        }


        enter_idle_collection();

        return;
    }


    enter_idle_collection();
}


// ============================================================
// 20. Finish manual stroke recording
// ============================================================

static void finish_current_recording()
{
    if (collected_samples == nullptr)
    {
        return;
    }


    uint8_t class_id = get_current_class();


    if (
        sample_counts[class_id] >=
        MAX_SAMPLES_PER_CLASS
    )
    {
        stop_imu_sampling();

        start_next_preparation(
            class_id + 1
        );

        return;
    }


    uint8_t sample_index =
        sample_counts[class_id];


    // Destination shape: (200, 6)
    float* destination =
        &collected_samples
            [class_id]
            [sample_index]
            [0][0];


    // IMU buffer handles:
    //
    // - At least 200 valid samples
    // - Maximum gyroscope peak selection
    // - Pre-peak and post-peak padding
    //
    // No motion threshold is applied here.

    bool success =
        finish_manual_recording(
            destination
        );


    if (success)
    {
        sample_counts[class_id]++;

        report_sample_collected(class_id);
    }
    else
    {
        if (Serial)
        {
            Serial.print("RECORDING_REJECTED,");

            Serial.println(
                COLLECTION_CLASS_NAMES[class_id]
            );
        }
    }


    // Advance even if the recording was rejected.
    start_next_preparation(
        class_id + 1
    );
}


// ============================================================
// 21. Start data collection
// ============================================================

bool start_data_collection()
{
    // Remember whether this is a newly allocated dataset.
    //
    // Existing samples should be retained if restarting
    // collection after a failed training or saving attempt.

    bool newly_allocated =
        collected_samples == nullptr;


    // Allocate 38400 bytes with current configuration.
    if (!allocate_collection_buffer())
    {
        collection_active = false;

        return false;
    }


    // Initialize shared IMU buffer.
    if (!initialize_imu_buffer())
    {
        collection_active = false;


        // Release new allocation if initialization fails.
        if (newly_allocated)
        {
            release_collection_buffer();
        }


        if (Serial)
        {
            Serial.println(
                "COLLECTION_ERROR,IMU_INIT_FAILED"
            );
        }


        return false;
    }


    collection_active = true;


    if (Serial)
    {
        Serial.println(
            "DATA_COLLECTION_STARTED"
        );
    }


    print_sample_counts();


    // Start automatic idle collection.
    if (!enter_idle_collection())
    {
        collection_active = false;


        if (newly_allocated)
        {
            release_collection_buffer();
        }


        return false;
    }


    return true;
}


// ============================================================
// 22. Stop data collection
// ============================================================

void stop_data_collection()
{
    stop_imu_sampling();


    collection_active = false;

    collection_state =
        CollectionState::IDLE_COLLECTION;


    preparation_start_time = 0;

    last_blink_time = 0;

    preparation_led_on = false;


    // IMPORTANT:
    //
    // Do NOT release dataset memory here.
    //
    // Continual learning still requires the samples.
    //
    // Do not modify the RGB LED here.


    if (Serial)
    {
        Serial.println(
            "DATA_COLLECTION_STOPPED"
        );
    }


    print_sample_counts();
}


// ============================================================
// 23. Process data collection
// ============================================================

void process_data_collection()
{
    if (
        !collection_active ||
        collected_samples == nullptr
    )
    {
        return;
    }


    switch (collection_state)
    {
        case CollectionState::IDLE_COLLECTION:

            process_idle_collection();

            break;


        case CollectionState::FOREHAND_PREPARATION:
        case CollectionState::BACKHAND_PREPARATION:
        case CollectionState::OVERHEAD_PREPARATION:

            process_preparation();

            break;


        case CollectionState::FOREHAND_RECORDING:
        case CollectionState::BACKHAND_RECORDING:
        case CollectionState::OVERHEAD_RECORDING:

            // Recording is handled by the IMU thread.
            break;
    }
}


// ============================================================
// 24. Handle single-click event
// ============================================================

void handle_collection_click()
{
    if (
        !collection_active ||
        collected_samples == nullptr
    )
    {
        return;
    }


    switch (collection_state)
    {
        case CollectionState::IDLE_COLLECTION:

            process_idle_collection();

            start_next_preparation(
                static_cast<uint8_t>(
                    CollectionClass::FOREHAND
                )
            );

            break;


        case CollectionState::FOREHAND_PREPARATION:
        case CollectionState::BACKHAND_PREPARATION:
        case CollectionState::OVERHEAD_PREPARATION:

            // Ignore clicks during preparation.
            break;


        case CollectionState::FOREHAND_RECORDING:
        case CollectionState::BACKHAND_RECORDING:
        case CollectionState::OVERHEAD_RECORDING:

            finish_current_recording();

            break;
    }
}


// ============================================================
// 25. Get current collection state
// ============================================================

CollectionState get_collection_state()
{
    return collection_state;
}


// ============================================================
// 26. Check whether collection is active
// ============================================================

bool is_data_collection_active()
{
    return collection_active;
}


// ============================================================
// 27. Get number of collected samples for one class
// ============================================================

uint8_t get_collected_sample_count(
    uint8_t class_id
)
{
    if (
        collected_samples == nullptr ||
        class_id >= NUM_CLASSES
    )
    {
        return 0;
    }


    return sample_counts[class_id];
}


// ============================================================
// 28. Get total number of collected samples
// ============================================================

uint16_t get_total_collected_samples()
{
    if (collected_samples == nullptr)
    {
        return 0;
    }


    uint16_t total = 0;


    for (
        uint8_t class_id = 0;
        class_id < NUM_CLASSES;
        class_id++
    )
    {
        total += sample_counts[class_id];
    }


    return total;
}


// ============================================================
// 29. Get one collected training sample
// ============================================================

// Output shape: (200, 6)
// Flattened shape: (1200,)

const float* get_collected_sample(
    uint8_t class_id,
    uint8_t sample_index
)
{
    // Dataset may not be allocated.
    if (collected_samples == nullptr)
    {
        return nullptr;
    }


    if (class_id >= NUM_CLASSES)
    {
        return nullptr;
    }


    if (
        sample_index >=
        sample_counts[class_id]
    )
    {
        return nullptr;
    }


    return
        &collected_samples
            [class_id]
            [sample_index]
            [0][0];
}


// ============================================================
// 30. Check whether dataset is ready for training
// ============================================================

bool collection_ready_for_training()
{
    if (
        !collection_active ||
        collected_samples == nullptr
    )
    {
        return false;
    }


    if (
        collection_state !=
        CollectionState::IDLE_COLLECTION
    )
    {
        return false;
    }


    for (
        uint8_t class_id = 0;
        class_id < NUM_CLASSES;
        class_id++
    )
    {
        if (sample_counts[class_id] == 0)
        {
            return false;
        }
    }


    return true;
}


// ============================================================
// 31. Clear collected samples
// ============================================================

// Reset counters without releasing allocated memory.

void clear_collected_samples()
{
    if (collection_active)
    {
        if (Serial)
        {
            Serial.println(
                "COLLECTION_ERROR,COLLECTION_ACTIVE"
            );
        }

        return;
    }


    for (
        uint8_t class_id = 0;
        class_id < NUM_CLASSES;
        class_id++
    )
    {
        sample_counts[class_id] = 0;
    }


    if (Serial)
    {
        Serial.println(
            "COLLECTED_SAMPLES_CLEARED"
        );
    }
}