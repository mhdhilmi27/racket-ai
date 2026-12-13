#ifndef IMU_BUFFER_H
#define IMU_BUFFER_H

#include <Arduino.h>


// ============================================================
// 1. IMU sampling configuration
// ============================================================

// Sampling frequency: 100 Hz
constexpr uint32_t IMU_SAMPLING_RATE = 100;

// Sampling interval: 10000 us
constexpr uint32_t IMU_SAMPLE_INTERVAL_US =
    1000000UL / IMU_SAMPLING_RATE;


// ============================================================
// 2. Stroke detection configuration
// ============================================================

// Raw gyroscope threshold, in degrees/second.
//
// Initial experimental value.
// Adjust according to actual stroke measurements.
constexpr float PEAK_THRESHOLD = 80.0f;


// Lower threshold for rearming the detector
constexpr float REARM_THRESHOLD = 40.0f;


// Require 20 consecutive quiet samples before
// allowing another stroke capture.
//
// At 100 Hz: 200 ms
constexpr uint32_t REARM_SAMPLES = 20;


// ============================================================
// 3. Gyroscope peak metric
// ============================================================

enum class GyroPeakMetric : uint8_t
{
    MAX_ABS,
    SUM_ABS,
    MAGNITUDE
};


// IMPORTANT:
// Select the same metric used by process_data.py.
constexpr GyroPeakMetric PEAK_METRIC =
    GyroPeakMetric::MAX_ABS;


// ============================================================
// 4. Capture configuration
// ============================================================

// Historical samples before threshold crossing
constexpr uint32_t PRE_TRIGGER_SAMPLES = 100;

// Samples beginning at threshold crossing
constexpr uint32_t POST_TRIGGER_SAMPLES = 300;

// Nominal capture length: 400 samples
constexpr uint32_t CAPTURE_SIZE =
    PRE_TRIGGER_SAMPLES + POST_TRIGGER_SAMPLES;


// ============================================================
// 5. CNN window configuration
// ============================================================

// Number of samples before maximum peak
constexpr uint32_t PRE_PEAK_SAMPLES = 100;

// Number of samples starting at maximum peak
constexpr uint32_t POST_PEAK_SAMPLES = 100;


// Circular history buffer:
//
// Shape: (500, 6)
constexpr uint32_t IMU_BUFFER_SIZE =
    CAPTURE_SIZE + POST_PEAK_SAMPLES;


// ============================================================
// 6. Stroke event information
// ============================================================

struct StrokeEventInfo
{
    uint32_t event_id;

    uint32_t trigger_sample;

    uint32_t peak_sample;

    float peak_value;

    uint32_t capture_samples;
};


// ============================================================
// 7. Existing public interfaces
// ============================================================

bool initialize_imu_buffer();

void start_imu_sampling();

void stop_imu_sampling();

bool imu_buffer_ready();

uint32_t get_total_imu_samples();

uint32_t get_missed_imu_samples();


// Returns a completed peak-centered window.
//
// Output shape: (200, 6)
//
// Each detected event is returned only once.
bool get_inference_window(float* output);


// Optional interface for retrieving event information
bool get_inference_window(
    float* output,
    StrokeEventInfo* event_info
);



// ============================================================
// 9. NEW: Data collection interfaces
// ============================================================

// Start collecting consecutive idle windows.
bool start_idle_sampling();


// Retrieve one completed idle window.
//
// Output shape: (200, 6)
bool get_idle_window(float* output);


// Start collecting history during preparation.
//
// No stroke peak is selected during preparation.
bool prepare_manual_recording();


// Start manual stroke recording.
//
// Preserve the IMU history collected during preparation.
bool start_manual_recording();


// Stop manual recording and retrieve the window
// centered around the maximum recorded gyroscope peak.
//
// Returns false if the recording is invalid.
//
// Output shape: (200, 6)
bool finish_manual_recording(float* output);


#endif