#include "continual_learning.h"

#include "data_collection_cl.h"

#include <CppCNN.h>

#include <cmath>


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


static_assert(
    BATCH_SIZE == 8,
    "Expected batch size of eight"
);


// ============================================================
// 2. Maximum dataset size
// ============================================================

// Four classes and four samples per class.
//
// Maximum number of collected samples: 16.

static constexpr uint16_t MAX_CONTINUAL_SAMPLES =
    NUM_CLASSES * MAX_SAMPLES_PER_CLASS;


// ============================================================
// 3. Sample reference
// ============================================================

// Reference to a sample stored in data_collection.cpp.
//
// No actual IMU data is stored here.

struct SampleReference
{
    uint8_t class_id;

    uint8_t sample_index;
};


// ============================================================
// 4. Epoch statistics
// ============================================================

// Accumulate sample-weighted training metrics.

struct EpochStatistics
{
    float ce_loss_sum;

    float reg_loss_sum;

    float total_loss_sum;

    float accuracy_sum;

    uint16_t num_samples;

    uint16_t num_batches;
};


// ============================================================
// 5. Random number generator state
// ============================================================

// Independent random state used for shuffling.
//
// This does not modify the random state of
// the existing CNN implementation.

static uint32_t shuffle_random_state = 42;


// ============================================================
// 6. Generate random number
// ============================================================

// Simple xorshift32 generator.

static uint32_t next_random()
{
    shuffle_random_state ^=
        shuffle_random_state << 13;


    shuffle_random_state ^=
        shuffle_random_state >> 17;


    shuffle_random_state ^=
        shuffle_random_state << 5;


    return shuffle_random_state;
}


// ============================================================
// 7. Validate normalization parameters
// ============================================================

// Shape of both arrays: (INPUT_CHANNELS,)
//                      (6,)

static bool validate_normalization(
    const float* norm_mean,
    const float* norm_inv_std
)
{
    if (
        norm_mean == nullptr
        ||
        norm_inv_std == nullptr
    )
    {
        return false;
    }


    for (
        uint8_t channel = 0;
        channel < INPUT_CHANNELS;
        channel++
    )
    {
        if (
            !std::isfinite(
                norm_mean[channel]
            )
        )
        {
            return false;
        }


        if (
            !std::isfinite(
                norm_inv_std[channel]
            )
            ||
            norm_inv_std[channel] <= 0.0f
        )
        {
            return false;
        }
    }


    return true;
}


// ============================================================
// 8. Build sample reference array
// ============================================================

// Retrieve references to every valid collected sample.
//
// Example:
//
// Forehand: 2 samples
// Backhand: 2 samples
// Overhead: 1 sample
// Idle:     4 samples
//
// Total: 9 samples
//
// References:
//
// (0, 0)
// (0, 1)
// (1, 0)
// (1, 1)
// (2, 0)
// (3, 0)
// (3, 1)
// (3, 2)
// (3, 3)

static uint16_t build_sample_references(
    SampleReference* references
)
{
    uint16_t total_samples = 0;


    for (
        uint8_t class_id = 0;
        class_id < NUM_CLASSES;
        class_id++
    )
    {
        uint8_t class_sample_count =
            get_collected_sample_count(
                class_id
            );


        // Require at least one sample for each class.
        if (
            class_sample_count == 0
            ||
            class_sample_count >
                MAX_SAMPLES_PER_CLASS
        )
        {
            return 0;
        }


        for (
            uint8_t sample_index = 0;
            sample_index < class_sample_count;
            sample_index++
        )
        {
            // Prevent writing beyond reference capacity.
            if (
                total_samples >=
                MAX_CONTINUAL_SAMPLES
            )
            {
                return 0;
            }


            // Validate that the collected sample exists.
            if (
                get_collected_sample(
                    class_id,
                    sample_index
                ) == nullptr
            )
            {
                return 0;
            }


            references[total_samples].class_id =
                class_id;


            references[total_samples].sample_index =
                sample_index;


            total_samples++;
        }
    }


    return total_samples;
}


// ============================================================
// 9. Shuffle sample references
// ============================================================

// Fisher-Yates shuffle.
//
// Only the small sample reference array is shuffled.
//
// The raw IMU dataset remains unchanged.

static void shuffle_samples(
    SampleReference* references,
    uint16_t num_samples
)
{
    if (num_samples < 2)
    {
        return;
    }


    for (
        uint16_t i = num_samples - 1;
        i > 0;
        i--
    )
    {
        uint16_t j =
            static_cast<uint16_t>(
                next_random() % (i + 1)
            );


        SampleReference temporary =
            references[i];


        references[i] =
            references[j];


        references[j] =
            temporary;
    }
}


// ============================================================
// 10. Normalize one collected sample
// ============================================================

// Input:
//
// raw_sample: (200, 6)
//
// Output:
//
// normalized_sample: (200, 6)
//
// Normalization:
//
// normalized[t][c] =
//     (raw[t][c] - mean[c]) * inv_std[c]
//
// Existing model normalization statistics are reused.

static bool normalize_sample(
    const float* raw_sample,
    float* normalized_sample,
    const float* norm_mean,
    const float* norm_inv_std
)
{
    if (
        raw_sample == nullptr
        ||
        normalized_sample == nullptr
    )
    {
        return false;
    }


    for (
        uint16_t time_index = 0;
        time_index < WINDOW_SIZE;
        time_index++
    )
    {
        for (
            uint8_t channel = 0;
            channel < INPUT_CHANNELS;
            channel++
        )
        {
            // Flattened index into (200, 6).
            uint32_t index =
                time_index *
                INPUT_CHANNELS +
                channel;


            float normalized_value =
                (
                    raw_sample[index] -
                    norm_mean[channel]
                )
                *
                norm_inv_std[channel];


            if (
                !std::isfinite(
                    normalized_value
                )
            )
            {
                return false;
            }


            normalized_sample[index] =
                normalized_value;
        }
    }


    return true;
}


// ============================================================
// 11. Construct one training batch
// ============================================================

// Input:
//
// references: (num_samples,)
//
// Output:
//
// batch_data:   (actual_batch_size, 200, 6)
// batch_labels: (actual_batch_size,)
//
// The final batch may contain fewer than BATCH_SIZE
// samples.
//
// No additional batch buffer is allocated.

static bool prepare_training_batch(
    const SampleReference* references,
    uint16_t batch_start,
    uint16_t actual_batch_size,
    const float* norm_mean,
    const float* norm_inv_std,
    float* batch_data,
    uint8_t* batch_labels
)
{
    for (
        uint16_t batch_index = 0;
        batch_index < actual_batch_size;
        batch_index++
    )
    {
        // Retrieve reference for this batch position.
        const SampleReference& reference =
            references[
                batch_start + batch_index
            ];


        // Retrieve raw IMU data.
        //
        // Shape: (200, 6)
        const float* raw_sample =
            get_collected_sample(
                reference.class_id,
                reference.sample_index
            );


        if (raw_sample == nullptr)
        {
            return false;
        }


        // Destination inside existing batch buffer.
        //
        // Shape: (200, 6)
        float* destination =
            batch_data +
            batch_index * INPUT_SIZE;


        // Normalize directly into the batch buffer.
        if (
            !normalize_sample(
                raw_sample,
                destination,
                norm_mean,
                norm_inv_std
            )
        )
        {
            return false;
        }


        // The class ID is the training label.
        batch_labels[batch_index] =
            reference.class_id;
    }


    return true;
}


// ============================================================
// 12. Validate training result
// ============================================================

static bool validate_training_result(
    const TrainingResult& result
)
{
    if (!result.success)
    {
        return false;
    }


    if (
        !std::isfinite(result.ce_loss)
        ||
        !std::isfinite(result.reg_loss)
        ||
        !std::isfinite(result.total_loss)
        ||
        !std::isfinite(result.accuracy)
    )
    {
        return false;
    }


    return true;
}


// ============================================================
// 13. Accumulate batch statistics
// ============================================================

// The CNN returns average metrics for one batch.
//
// Weight each batch by its actual sample count.
//
// This is important when the final batch is smaller
// than BATCH_SIZE.

static void accumulate_batch_statistics(
    EpochStatistics& statistics,
    const TrainingResult& result,
    uint16_t actual_batch_size
)
{
    statistics.ce_loss_sum +=
        result.ce_loss *
        actual_batch_size;


    statistics.reg_loss_sum +=
        result.reg_loss *
        actual_batch_size;


    statistics.total_loss_sum +=
        result.total_loss *
        actual_batch_size;


    statistics.accuracy_sum +=
        result.accuracy *
        actual_batch_size;


    statistics.num_samples +=
        actual_batch_size;


    statistics.num_batches++;
}


// ============================================================
// 14. Print epoch statistics
// ============================================================

static void print_epoch_statistics(
    uint16_t epoch,
    const EpochStatistics& statistics,
    uint32_t epoch_time_ms
)
{
    if (
        !Serial
        ||
        statistics.num_samples == 0
    )
    {
        return;
    }


    float inverse_num_samples =
        1.0f /
        static_cast<float>(
            statistics.num_samples
        );


    float mean_ce_loss =
        statistics.ce_loss_sum *
        inverse_num_samples;


    float mean_reg_loss =
        statistics.reg_loss_sum *
        inverse_num_samples;


    float mean_total_loss =
        statistics.total_loss_sum *
        inverse_num_samples;


    float mean_accuracy =
        statistics.accuracy_sum *
        inverse_num_samples;


    Serial.print("CONTINUAL_EPOCH,");


    // Epoch index
    Serial.print(epoch);

    Serial.print(",");


    // Cross-entropy loss
    Serial.print(mean_ce_loss, 6);

    Serial.print(",");


    // Regularization loss
    Serial.print(mean_reg_loss, 6);

    Serial.print(",");


    // Total loss
    Serial.print(mean_total_loss, 6);

    Serial.print(",");


    // Training accuracy
    Serial.print(mean_accuracy, 6);

    Serial.print(",");


    // Number of trained samples
    Serial.print(statistics.num_samples);

    Serial.print(",");


    // Number of training batches
    Serial.print(statistics.num_batches);

    Serial.print(",");


    // Current Adam optimizer step
    Serial.print(get_optimizer_step());

    Serial.print(",");


    // Epoch execution time
    Serial.println(epoch_time_ms);
}


// ============================================================
// 15. Train one continual learning epoch
// ============================================================

static bool train_one_epoch(
    uint16_t epoch,
    SampleReference* references,
    uint16_t num_samples,
    const float* norm_mean,
    const float* norm_inv_std,
    float* batch_data,
    uint8_t* batch_labels
)
{
    uint32_t epoch_start_time =
        millis();


    // --------------------------------------------------------
    // 15.1 Shuffle samples
    // --------------------------------------------------------

    shuffle_samples(
        references,
        num_samples
    );


    // Initialize epoch statistics.
    EpochStatistics statistics = {};


    // --------------------------------------------------------
    // 15.2 Iterate over training batches
    // --------------------------------------------------------

    for (
        uint16_t batch_start = 0;
        batch_start < num_samples;
        batch_start += BATCH_SIZE
    )
    {
        // Number of remaining samples.
        uint16_t remaining_samples =
            num_samples - batch_start;


        // Use the actual number of available samples.
        //
        // Example:
        //
        // num_samples = 10
        //
        // Batch 1: 8 samples
        // Batch 2: 2 samples

        uint16_t actual_batch_size =
            remaining_samples;


        if (actual_batch_size > BATCH_SIZE)
        {
            actual_batch_size =
                BATCH_SIZE;
        }


        // ----------------------------------------------------
        // 15.3 Construct normalized training batch
        // ----------------------------------------------------

        if (
            !prepare_training_batch(
                references,
                batch_start,
                actual_batch_size,
                norm_mean,
                norm_inv_std,
                batch_data,
                batch_labels
            )
        )
        {
            if (Serial)
            {
                Serial.println(
                    "CONTINUAL_ERROR,BATCH_PREPARATION"
                );
            }


            return false;
        }


        // ----------------------------------------------------
        // 15.4 Perform one training update
        // ----------------------------------------------------
        //
        // Existing CNN weights are used.
        //
        // Existing Adam optimizer state is used.
        //
        // No initialize_training() call.
        //
        // No reset_optimizer() call.

        TrainingResult result =
            train_batch(
                batch_data,
                batch_labels,
                actual_batch_size
            );


        // ----------------------------------------------------
        // 15.5 Validate training result
        // ----------------------------------------------------

        if (!validate_training_result(result))
        {
            if (Serial)
            {
                Serial.print(
                    "CONTINUAL_ERROR,TRAIN_BATCH,"
                );

                Serial.print(epoch);

                Serial.print(",");

                Serial.println(
                    batch_start / BATCH_SIZE
                );
            }


            return false;
        }


        // ----------------------------------------------------
        // 15.6 Accumulate training statistics
        // ----------------------------------------------------

        accumulate_batch_statistics(
            statistics,
            result,
            actual_batch_size
        );
    }


    // --------------------------------------------------------
    // 15.7 Report epoch results
    // --------------------------------------------------------

    uint32_t epoch_time_ms =
        millis() - epoch_start_time;


    print_epoch_statistics(
        epoch,
        statistics,
        epoch_time_ms
    );


    return true;
}


// ============================================================
// 16. Print continual learning configuration
// ============================================================

static void print_training_configuration(
    uint16_t num_samples
)
{
    if (!Serial)
    {
        return;
    }


    Serial.println(
        "CONTINUAL_LEARNING_STARTED"
    );


    Serial.print(
        "CONTINUAL_NUM_SAMPLES,"
    );

    Serial.println(num_samples);


    Serial.print(
        "CONTINUAL_CLASS_COUNTS"
    );


    for (
        uint8_t class_id = 0;
        class_id < NUM_CLASSES;
        class_id++
    )
    {
        Serial.print(",");


        Serial.print(
            get_collected_sample_count(
                class_id
            )
        );
    }


    Serial.println();


    Serial.print(
        "CONTINUAL_EPOCHS,"
    );

    Serial.println(CONTINUAL_EPOCHS);


    Serial.print(
        "CONTINUAL_BATCH_SIZE,"
    );

    Serial.println(BATCH_SIZE);


    Serial.print(
        "CONTINUAL_INITIAL_OPTIMIZER_STEP,"
    );

    Serial.println(
        get_optimizer_step()
    );
}


// ============================================================
// 17. Run continual learning
// ============================================================

// Main interface called from ArduinoCNN.ino.

bool run_continual_learning(
    const float* norm_mean,
    const float* norm_inv_std,
    float* batch_data,
    uint8_t* batch_labels
)
{
    // --------------------------------------------------------
    // 17.1 Validate input buffers
    // --------------------------------------------------------

    if (
        batch_data == nullptr
        ||
        batch_labels == nullptr
    )
    {
        if (Serial)
        {
            Serial.println(
                "CONTINUAL_ERROR,INVALID_BUFFER"
            );
        }


        return false;
    }


    // --------------------------------------------------------
    // 17.2 Ensure data collection has stopped
    // --------------------------------------------------------
    //
    // Prevent collected samples from changing
    // during the training process.

    if (is_data_collection_active())
    {
        if (Serial)
        {
            Serial.println(
                "CONTINUAL_ERROR,COLLECTION_ACTIVE"
            );
        }


        return false;
    }


    // --------------------------------------------------------
    // 17.3 Validate existing normalization parameters
    // --------------------------------------------------------

    if (
        !validate_normalization(
            norm_mean,
            norm_inv_std
        )
    )
    {
        if (Serial)
        {
            Serial.println(
                "CONTINUAL_ERROR,NORMALIZATION"
            );
        }


        return false;
    }


    // --------------------------------------------------------
    // 17.4 Build dataset reference array
    // --------------------------------------------------------
    //
    // Maximum shape: (16,)
    //
    // Memory: 16 * 2 bytes = 32 bytes.

    SampleReference references[
        MAX_CONTINUAL_SAMPLES
    ];


    uint16_t num_samples =
        build_sample_references(
            references
        );


    if (num_samples == 0)
    {
        if (Serial)
        {
            Serial.println(
                "CONTINUAL_ERROR,INVALID_DATASET"
            );
        }


        return false;
    }


    // --------------------------------------------------------
    // 17.5 Report training configuration
    // --------------------------------------------------------

    print_training_configuration(
        num_samples
    );


    uint32_t training_start_time =
        millis();


    uint32_t initial_optimizer_step =
        get_optimizer_step();


    // --------------------------------------------------------
    // 17.6 Train existing model
    // --------------------------------------------------------

    for (
        uint16_t epoch = 1;
        epoch <= CONTINUAL_EPOCHS;
        epoch++
    )
    {
        bool success =
            train_one_epoch(
                epoch,
                references,
                num_samples,
                norm_mean,
                norm_inv_std,
                batch_data,
                batch_labels
            );


        if (!success)
        {
            if (Serial)
            {
                Serial.print(
                    "CONTINUAL_LEARNING_FAILED,"
                );

                Serial.println(epoch);
            }


            // Do not clear collected samples.
            //
            // Previous successful training updates
            // are not automatically rolled back.

            return false;
        }
    }


    // --------------------------------------------------------
    // 17.7 Calculate training statistics
    // --------------------------------------------------------

    uint32_t training_time_ms =
        millis() - training_start_time;


    uint32_t final_optimizer_step =
        get_optimizer_step();


    uint32_t optimizer_updates =
        final_optimizer_step -
        initial_optimizer_step;


    // --------------------------------------------------------
    // 17.8 Report successful completion
    // --------------------------------------------------------

    if (Serial)
    {
        Serial.println(
            "CONTINUAL_LEARNING_COMPLETED"
        );


        Serial.print(
            "CONTINUAL_OPTIMIZER_UPDATES,"
        );

        Serial.println(
            optimizer_updates
        );


        Serial.print(
            "CONTINUAL_FINAL_OPTIMIZER_STEP,"
        );

        Serial.println(
            final_optimizer_step
        );


        Serial.print(
            "CONTINUAL_TRAINING_TIME_MS,"
        );

        Serial.println(
            training_time_ms
        );
    }


    // --------------------------------------------------------
    // 17.9 Return training status
    // --------------------------------------------------------
    //
    // Updated weights remain in the CNN.
    //
    // Updated Adam state remains in the CNN.
    //
    // ArduinoCNN.ino is responsible for:
    //
    // - Marking the model as modified.
    // - Saving the model to flash.
    // - Clearing collected samples.
    // - Switching to live inference.

    return true;
}