#ifndef DATA_COLLECTION_CL_H
#define DATA_COLLECTION_CL_H

#include <Arduino.h>


// ============================================================
// 1. Data collection configuration
// ============================================================

// Maximum number of training windows per class.
constexpr uint8_t MAX_SAMPLES_PER_CLASS = 2;

// Preparation time before recording each stroke.
constexpr uint32_t PREPARATION_TIME_MS = 2000;

// LED blinking interval during preparation.
constexpr uint32_t PREPARATION_BLINK_MS = 250;


// ============================================================
// 2. Class labels
// ============================================================

enum class CollectionClass : uint8_t
{
    FOREHAND = 0,
    BACKHAND = 1,
    OVERHEAD = 2,
    IDLE = 3
};


// ============================================================
// 3. Data collection state
// ============================================================

enum class CollectionState : uint8_t
{
    IDLE_COLLECTION,

    FOREHAND_PREPARATION,
    FOREHAND_RECORDING,

    BACKHAND_PREPARATION,
    BACKHAND_RECORDING,

    OVERHEAD_PREPARATION,
    OVERHEAD_RECORDING
};


// ============================================================
// 4. Data collection control
// ============================================================

// Allocate dataset memory and start data collection.
//
// Previously collected samples are preserved if
// the dataset is already allocated.
bool start_data_collection();


// Stop IMU sampling.
//
// Dataset memory and collected samples are preserved
// for subsequent continual learning.
void stop_data_collection();


// Release allocated dataset memory.
//
// Collection must be stopped before calling.
// All collected samples are discarded.
void release_collection_buffer();


// Process preparation timers, LED blinking
// and automatic idle collection.
void process_data_collection();


// Process one single-click event.
void handle_collection_click();


// Get current collection state.
CollectionState get_collection_state();


// Check whether data collection is active.
bool is_data_collection_active();


// ============================================================
// 5. Dataset access
// ============================================================

// Number of collected samples belonging to one class.
uint8_t get_collected_sample_count(
    uint8_t class_id
);


// Total number of collected samples.
uint16_t get_total_collected_samples();


// Return a pointer to one raw training sample.
//
// Shape: (200, 6)
// Flattened shape: (1200,)
//
// Returns nullptr if the dataset is not allocated
// or the requested index is invalid.
const float* get_collected_sample(
    uint8_t class_id,
    uint8_t sample_index
);


// Check whether at least one sample exists
// for every class.
bool collection_ready_for_training();


// Clear sample counters without releasing memory.
void clear_collected_samples();


#endif