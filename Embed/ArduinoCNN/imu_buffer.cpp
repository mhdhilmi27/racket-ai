#include "imu_buffer.h"

#include <CppCNN.h>
#include <Arduino_LSM9DS1.h>
#include <mbed.h>

#include <cmath>
#include <cstring>
#include <chrono>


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
    PRE_PEAK_SAMPLES + POST_PEAK_SAMPLES == WINDOW_SIZE,
    "Peak window size must match CNN input"
);

static_assert(
    PRE_TRIGGER_SAMPLES >= PRE_PEAK_SAMPLES,
    "Insufficient pre-trigger history"
);

static_assert(
    POST_TRIGGER_SAMPLES > 0,
    "Invalid capture duration"
);

static_assert(
    REARM_THRESHOLD < PEAK_THRESHOLD,
    "Invalid threshold hysteresis"
);

static_assert(
    IMU_BUFFER_SIZE >= CAPTURE_SIZE + POST_PEAK_SAMPLES,
    "Insufficient history buffer capacity"
);


// ============================================================
// 2. Capture state
// ============================================================

enum class CaptureState : uint8_t
{
    WAITING,
    CAPTURING,
    WAIT_POST_PEAK,
    REARMING
};

static CaptureState capture_state =
    CaptureState::WAITING;


// ============================================================
// 3. Circular IMU history buffer
// ============================================================

// Raw IMU history.
//
// Shape: (500, 6)
//
// Channel order:
// ax, ay, az, gx, gy, gz

static float imu_buffer[
    IMU_BUFFER_SIZE
][INPUT_CHANNELS];


// Next position to write.
static uint32_t write_index = 0;


// Number of valid samples currently retained.
static uint32_t sample_count = 0;


// ============================================================
// 4. Completed window
// ============================================================

// Shape: (200, 6)
//
// Shared by automatic stroke detection,
// idle collection and manual recording.

static float completed_window[
    WINDOW_SIZE
][INPUT_CHANNELS];


// Indicates whether a completed window is available.
static bool window_pending = false;


// Information corresponding to the completed stroke.
static StrokeEventInfo completed_event;


// ============================================================
// 5. Sampling statistics
// ============================================================

static uint32_t total_samples = 0;

static uint32_t missed_samples = 0;

static uint32_t stroke_event_count = 0;


// ============================================================
// 6. Automatic stroke capture information
// ============================================================

// Absolute sample index of threshold crossing.
static uint32_t trigger_sample_index = 0;


// Absolute sample index of maximum gyroscope peak.
static uint32_t peak_sample_index = 0;


// Maximum gyroscope metric observed during capture.
static float maximum_peak = 0.0f;


// Number of samples collected starting at trigger.
static uint32_t captured_samples = 0;


// Consecutive samples below rearm threshold.
static uint32_t quiet_samples = 0;


// ============================================================
// 7. Sampling thread state
// ============================================================

static bool sampling_enabled = false;

static bool buffer_initialized = false;


// Used to invalidate samples from old sampling sessions.
static uint32_t sampling_generation = 0;


// Independent IMU acquisition thread.
static rtos::Thread sampling_thread(
    osPriorityAboveNormal,
    4096
);


// Protect shared state and completed windows.
static rtos::Mutex buffer_mutex;


// ============================================================
// 8. Acquisition mode
// ============================================================

// Internal acquisition modes.
//
// Independent of OperatingMode in mode_manager.h.

enum class AcquisitionMode : uint8_t
{
    AUTOMATIC_STROKE,
    IDLE_COLLECTION,
    MANUAL_PREPARATION,
    MANUAL_RECORDING
};

static AcquisitionMode acquisition_mode =
    AcquisitionMode::AUTOMATIC_STROKE;


// ============================================================
// 9. Idle collection state
// ============================================================

static uint32_t idle_sample_count = 0;


// ============================================================
// 10. Manual recording state
// ============================================================

// Maximum gyroscope peak observed during recording.
static float manual_maximum_peak = 0.0f;


// Absolute index of the selected peak.
static uint32_t manual_peak_index = 0;


// Number of valid samples acquired during
// actual manual recording.
//
// Preparation samples are excluded.
static uint32_t manual_recorded_samples = 0;


// Whether at least one peak has been selected.
//
// Required because the first sample may have
// a gyroscope metric equal to zero.
static bool manual_peak_found = false;


// Number of rows currently stored in completed_window.
//
// Includes pre-peak padding.
static uint32_t manual_window_rows = 0;


// ============================================================
// 11. Calculate gyroscope peak metric
// ============================================================

// Input shape: (6,)
//
// sample[0] = ax
// sample[1] = ay
// sample[2] = az
// sample[3] = gx
// sample[4] = gy
// sample[5] = gz
//
// Calculated before normalization.

static float get_gyro_peak(
    const float* sample
)
{
    float gx = std::fabs(sample[3]);

    float gy = std::fabs(sample[4]);

    float gz = std::fabs(sample[5]);


    switch (PEAK_METRIC)
    {
        case GyroPeakMetric::SUM_ABS:

            return gx + gy + gz;


        case GyroPeakMetric::MAGNITUDE:

            return std::sqrt(
                gx * gx +
                gy * gy +
                gz * gz
            );


        case GyroPeakMetric::MAX_ABS:

        default:

            return std::fmax(
                gx,
                std::fmax(gy, gz)
            );
    }
}


// ============================================================
// 12. Reset automatic stroke detector
// ============================================================

// Caller must hold buffer_mutex.

static void reset_capture_state()
{
    capture_state = CaptureState::WAITING;

    trigger_sample_index = 0;

    peak_sample_index = 0;

    maximum_peak = 0.0f;

    captured_samples = 0;

    quiet_samples = 0;
}


// ============================================================
// 13. Reset data collection state
// ============================================================

// Caller must hold buffer_mutex.

static void reset_collection_state()
{
    idle_sample_count = 0;

    manual_maximum_peak = 0.0f;

    manual_peak_index = 0;

    manual_recorded_samples = 0;

    manual_peak_found = false;

    manual_window_rows = 0;
}


// ============================================================
// 14. Insert sample into circular buffer
// ============================================================

// Caller must hold buffer_mutex.
//
// Return value:
// Absolute sample index of inserted sample.

static uint32_t push_sample(
    const float* sample
)
{
    uint32_t current_sample_index =
        total_samples;


    // Copy six channels.
    std::memcpy(
        imu_buffer[write_index],
        sample,
        INPUT_CHANNELS * sizeof(float)
    );


    // Move circular write pointer.
    write_index++;

    if (write_index >= IMU_BUFFER_SIZE)
    {
        write_index = 0;
    }


    // Increase retained sample count.
    if (sample_count < IMU_BUFFER_SIZE)
    {
        sample_count++;
    }


    // Increase absolute sample counter.
    total_samples++;


    return current_sample_index;
}


// ============================================================
// 15. Convert absolute sample index to buffer index
// ============================================================

// Caller must hold buffer_mutex.

static uint32_t get_buffer_index(
    uint32_t absolute_index
)
{
    uint32_t age =
        total_samples - absolute_index;


    return (
        write_index +
        IMU_BUFFER_SIZE -
        age
    ) % IMU_BUFFER_SIZE;
}


// ============================================================
// 16. Extract automatic peak-centered CNN window
// ============================================================

// Caller must hold buffer_mutex.
//
// Desired window:
// [peak - 100, peak + 100)
//
// Maximum peak is placed at row 100.
//
// Output shape: (200, 6)

static bool extract_peak_centered_window()
{
    // Do not overwrite an unconsumed event.
    if (window_pending)
    {
        return false;
    }


    // Calculate required sample indices.
    uint32_t start_sample =
        peak_sample_index - PRE_PEAK_SAMPLES;

    uint32_t end_sample =
        peak_sample_index + POST_PEAK_SAMPLES - 1;


    // Check whether requested samples are available.
    uint32_t start_age =
        total_samples - start_sample;

    uint32_t end_age =
        total_samples - end_sample;


    if (start_age > sample_count)
    {
        return false;
    }


    if (
        end_age == 0 ||
        end_age > sample_count
    )
    {
        return false;
    }


    // Convert absolute index to circular index.
    uint32_t start_buffer_index =
        get_buffer_index(start_sample);


    // Determine contiguous segments.
    uint32_t first_rows =
        IMU_BUFFER_SIZE - start_buffer_index;


    if (first_rows > WINDOW_SIZE)
    {
        first_rows = WINDOW_SIZE;
    }


    uint32_t second_rows =
        WINDOW_SIZE - first_rows;


    // Copy first segment.
    std::memcpy(
        &completed_window[0][0],
        &imu_buffer[start_buffer_index][0],
        first_rows *
        INPUT_CHANNELS *
        sizeof(float)
    );


    // Copy wrapped segment.
    if (second_rows > 0)
    {
        std::memcpy(
            &completed_window[first_rows][0],
            &imu_buffer[0][0],
            second_rows *
            INPUT_CHANNELS *
            sizeof(float)
        );
    }


    // Store event information.
    stroke_event_count++;


    completed_event.event_id =
        stroke_event_count;

    completed_event.trigger_sample =
        trigger_sample_index;

    completed_event.peak_sample =
        peak_sample_index;

    completed_event.peak_value =
        maximum_peak;

    completed_event.capture_samples =
        total_samples - trigger_sample_index;


    // Publish completed window.
    window_pending = true;


    return true;
}


// ============================================================
// 17. Check post-peak sample availability
// ============================================================

// Caller must hold buffer_mutex.

static bool post_peak_samples_ready()
{
    // Includes the peak sample itself.
    uint32_t samples_from_peak =
        total_samples - peak_sample_index;


    return samples_from_peak >=
           POST_PEAK_SAMPLES;
}


// ============================================================
// 18. Complete automatic stroke capture
// ============================================================

static void complete_capture()
{
    extract_peak_centered_window();


    capture_state =
        CaptureState::REARMING;

    quiet_samples = 0;
}


// ============================================================
// 19. Process one sample for automatic stroke detection
// ============================================================

// Executed by the IMU sampling thread.
//
// Caller must hold buffer_mutex.

static void process_stroke_detection(
    const float* sample,
    uint32_t current_sample_index
)
{
    float gyro_peak =
        get_gyro_peak(sample);


    switch (capture_state)
    {
        // ====================================================
        // STATE 1: WAITING
        // ====================================================

        case CaptureState::WAITING:
        {
            if (
                sample_count <
                PRE_TRIGGER_SAMPLES + 1
            )
            {
                break;
            }


            if (window_pending)
            {
                break;
            }


            if (gyro_peak >= PEAK_THRESHOLD)
            {
                trigger_sample_index =
                    current_sample_index;

                peak_sample_index =
                    current_sample_index;

                maximum_peak =
                    gyro_peak;

                captured_samples = 1;

                capture_state =
                    CaptureState::CAPTURING;
            }

            break;
        }


        // ====================================================
        // STATE 2: CAPTURING
        // ====================================================

        case CaptureState::CAPTURING:
        {
            if (gyro_peak > maximum_peak)
            {
                maximum_peak =
                    gyro_peak;

                peak_sample_index =
                    current_sample_index;
            }


            captured_samples++;


            if (
                captured_samples >=
                POST_TRIGGER_SAMPLES
            )
            {
                if (post_peak_samples_ready())
                {
                    complete_capture();
                }
                else
                {
                    capture_state =
                        CaptureState::WAIT_POST_PEAK;
                }
            }

            break;
        }


        // ====================================================
        // STATE 3: WAIT_POST_PEAK
        // ====================================================

        case CaptureState::WAIT_POST_PEAK:
        {
            if (post_peak_samples_ready())
            {
                complete_capture();
            }

            break;
        }


        // ====================================================
        // STATE 4: REARMING
        // ====================================================

        case CaptureState::REARMING:
        {
            if (gyro_peak < REARM_THRESHOLD)
            {
                if (quiet_samples < REARM_SAMPLES)
                {
                    quiet_samples++;
                }
            }
            else
            {
                quiet_samples = 0;
            }


            if (
                quiet_samples >= REARM_SAMPLES &&
                !window_pending
            )
            {
                reset_capture_state();
            }

            break;
        }
    }
}


// ============================================================
// 20. Process one idle sample
// ============================================================

// Caller must hold buffer_mutex.
//
// Collect 200 valid IMU samples directly into
// completed_window.
//
// No gyroscope threshold.
//
// Missed readings do not reset idle_sample_count.
//
// The acquisition state determines the idle label.

static void process_idle_sample(
    const float* sample
)
{
    // Preserve completed window until consumed.
    if (window_pending)
    {
        return;
    }


    // Copy raw IMU sample: (6,)
    std::memcpy(
        completed_window[idle_sample_count],
        sample,
        INPUT_CHANNELS * sizeof(float)
    );


    idle_sample_count++;


    // Publish one complete idle window: (200, 6).
    if (idle_sample_count >= WINDOW_SIZE)
    {
        window_pending = true;

        idle_sample_count = 0;
    }
}


// ============================================================
// 21. Store manual peak history with pre-peak padding
// ============================================================

// Caller must hold buffer_mutex.
//
// Output:
//
// completed_window[0:100] = pre-peak samples
// completed_window[100]   = peak sample
//
// If fewer than 100 pre-peak samples exist,
// repeat the earliest recorded sample.
//
// Preparation samples are excluded.

static void store_manual_peak_history(
    uint32_t current_sample_index
)
{
    // Number of recorded samples before this peak.
    //
    // manual_recorded_samples already includes
    // the current peak sample.

    uint32_t available_pre_peak =
        manual_recorded_samples - 1;


    // At most 100 pre-peak samples are required.
    if (
        available_pre_peak >
        PRE_PEAK_SAMPLES
    )
    {
        available_pre_peak =
            PRE_PEAK_SAMPLES;
    }


    // Ensure requested samples are retained
    // inside the circular history buffer.

    uint32_t available_history =
        sample_count - 1;


    if (
        available_pre_peak >
        available_history
    )
    {
        available_pre_peak =
            available_history;
    }


    // Number of missing pre-peak samples.
    uint32_t padding_rows =
        PRE_PEAK_SAMPLES -
        available_pre_peak;


    // Absolute index of earliest available sample.
    uint32_t start_sample =
        current_sample_index -
        available_pre_peak;


    uint32_t first_buffer_index =
        get_buffer_index(start_sample);


    // --------------------------------------------------------
    // 21.1 Pad missing pre-peak samples
    // --------------------------------------------------------
    //
    // Repeat the earliest available sample.
    //
    // Shape of each row: (6,)

    for (
        uint32_t row = 0;
        row < padding_rows;
        row++
    )
    {
        std::memcpy(
            completed_window[row],
            imu_buffer[first_buffer_index],
            INPUT_CHANNELS * sizeof(float)
        );
    }


    // --------------------------------------------------------
    // 21.2 Copy available pre-peak samples and peak
    // --------------------------------------------------------

    for (
        uint32_t row = 0;
        row <= available_pre_peak;
        row++
    )
    {
        uint32_t absolute_index =
            start_sample + row;


        uint32_t buffer_index =
            get_buffer_index(
                absolute_index
            );


        uint32_t output_row =
            padding_rows + row;


        std::memcpy(
            completed_window[output_row],
            imu_buffer[buffer_index],
            INPUT_CHANNELS * sizeof(float)
        );
    }


    // The peak is always at row 100.
    //
    // Rows 0 through 100 have been filled.
    //
    // Includes pre-peak padding.

    manual_window_rows =
        PRE_PEAK_SAMPLES + 1;
}


// ============================================================
// 22. Process one manual recording sample
// ============================================================

// Caller must hold buffer_mutex.
//
// No minimum peak threshold.
//
// Continue searching for the largest gyroscope
// peak until the user stops recording.
//
// Every time a larger peak is observed, replace
// the previous candidate window.

static void process_manual_recording(
    const float* sample,
    uint32_t current_sample_index
)
{
    // Count actual recorded samples.
    //
    // Preparation samples never reach this function.

    manual_recorded_samples++;


    float gyro_peak =
        get_gyro_peak(sample);


    // --------------------------------------------------------
    // 22.1 Detect the first or a new maximum peak
    // --------------------------------------------------------

    if (
        !manual_peak_found ||
        gyro_peak > manual_maximum_peak
    )
    {
        manual_peak_found = true;

        manual_maximum_peak =
            gyro_peak;

        manual_peak_index =
            current_sample_index;


        // Copy available pre-peak samples.
        //
        // Pad missing pre-peak rows.
        //
        // Store peak at row 100.

        store_manual_peak_history(
            current_sample_index
        );


        return;
    }


    // --------------------------------------------------------
    // 22.2 Collect post-peak samples
    // --------------------------------------------------------

    if (manual_window_rows < WINDOW_SIZE)
    {
        std::memcpy(
            completed_window[manual_window_rows],
            sample,
            INPUT_CHANNELS * sizeof(float)
        );


        manual_window_rows++;
    }


    // Once manual_window_rows == WINDOW_SIZE,
    // the complete candidate window is retained.
    //
    // Continue monitoring for larger peaks.
    //
    // A larger peak replaces the previous window.
}


// ============================================================
// 23. Read one raw IMU sample
// ============================================================

static bool read_imu_sample(
    float* sample
)
{
    // Require accelerometer and gyroscope data.
    if (
        !IMU.accelerationAvailable() ||
        !IMU.gyroscopeAvailable()
    )
    {
        return false;
    }


    int accel_ok =
        IMU.readAcceleration(
            sample[0],
            sample[1],
            sample[2]
        );


    int gyro_ok =
        IMU.readGyroscope(
            sample[3],
            sample[4],
            sample[5]
        );


    if (
        accel_ok != 1 ||
        gyro_ok != 1
    )
    {
        return false;
    }


    // Validate numerical values.
    for (
        int c = 0;
        c < INPUT_CHANNELS;
        c++
    )
    {
        if (!std::isfinite(sample[c]))
        {
            return false;
        }
    }


    return true;
}


// ============================================================
// 24. Independent IMU sampling thread
// ============================================================

static void imu_sampling_task()
{
    uint32_t last_sample_time =
        micros();


    uint32_t local_generation = 0;


    // Temporary IMU sample: (6,)
    float sample[INPUT_CHANNELS];


    while (true)
    {
        // ----------------------------------------------------
        // 24.1 Read sampling state
        // ----------------------------------------------------

        buffer_mutex.lock();


        bool enabled =
            sampling_enabled;


        uint32_t generation =
            sampling_generation;


        buffer_mutex.unlock();


        // ----------------------------------------------------
        // 24.2 Sampling disabled
        // ----------------------------------------------------

        if (!enabled)
        {
            last_sample_time =
                micros();


            rtos::ThisThread::sleep_for(
                std::chrono::milliseconds(2)
            );


            continue;
        }


        // ----------------------------------------------------
        // 24.3 Detect new sampling session
        // ----------------------------------------------------

        if (generation != local_generation)
        {
            local_generation =
                generation;


            last_sample_time =
                micros();
        }


        // ----------------------------------------------------
        // 24.4 Check sampling interval
        // ----------------------------------------------------

        uint32_t now =
            micros();


        uint32_t elapsed =
            now - last_sample_time;


        if (elapsed < IMU_SAMPLE_INTERVAL_US)
        {
            rtos::ThisThread::sleep_for(
                std::chrono::milliseconds(1)
            );


            continue;
        }


        // ----------------------------------------------------
        // 24.5 Maintain nominal sampling timeline
        // ----------------------------------------------------

        uint32_t periods =
            elapsed / IMU_SAMPLE_INTERVAL_US;


        last_sample_time +=
            periods *
            IMU_SAMPLE_INTERVAL_US;


        // ----------------------------------------------------
        // 24.6 Read raw IMU measurements
        // ----------------------------------------------------

        bool valid_sample =
            read_imu_sample(sample);


        // ----------------------------------------------------
        // 24.7 Update circular buffer
        // ----------------------------------------------------

        buffer_mutex.lock();


        if (
            sampling_enabled &&
            sampling_generation == generation
        )
        {
            // Account for delayed sampling.
            //
            // MODIFIED:
            // Only update missed-sample statistics.
            // Do not reset idle_sample_count.

            if (periods > 1)
            {
                missed_samples +=
                    periods - 1;
            }


            if (valid_sample)
            {
                // Insert valid sample into circular history.

                uint32_t sample_index =
                    push_sample(sample);


                switch (acquisition_mode)
                {
                    // Automatic stroke detection.
                    case AcquisitionMode::AUTOMATIC_STROKE:

                        process_stroke_detection(
                            sample,
                            sample_index
                        );

                        break;


                    // Idle data collection.
                    case AcquisitionMode::IDLE_COLLECTION:

                        process_idle_sample(
                            sample
                        );

                        break;


                    // Preparation samples do not participate
                    // in manual recording.
                    case AcquisitionMode::MANUAL_PREPARATION:

                        break;


                    // Manual stroke recording.
                    case AcquisitionMode::MANUAL_RECORDING:

                        process_manual_recording(
                            sample,
                            sample_index
                        );

                        break;
                }
            }
            else
            {
                // MODIFIED:
                // Record the missed sample without
                // discarding previously collected idle data.

                missed_samples++;
            }
        }


        buffer_mutex.unlock();


        // ----------------------------------------------------
        // 24.8 Allow other threads to execute
        // ----------------------------------------------------

        rtos::ThisThread::sleep_for(
            std::chrono::milliseconds(1)
        );
    }
}


// ============================================================
// 25. Initialize IMU buffer
// ============================================================

bool initialize_imu_buffer()
{
    if (buffer_initialized)
    {
        return true;
    }


    // Initialize IMU hardware.
    if (!IMU.begin())
    {
        return false;
    }


    // Start acquisition thread.
    osStatus status =
        sampling_thread.start(
            imu_sampling_task
        );


    if (status != osOK)
    {
        return false;
    }


    buffer_initialized = true;


    return true;
}


// ============================================================
// 26. Start an acquisition session
// ============================================================

// Caller must hold buffer_mutex.

static void start_sampling_session(
    AcquisitionMode mode
)
{
    // Reset circular history.
    write_index = 0;

    sample_count = 0;


    // Reset statistics.
    total_samples = 0;

    missed_samples = 0;

    stroke_event_count = 0;


    // Reset completed event.
    window_pending = false;


    std::memset(
        &completed_event,
        0,
        sizeof(completed_event)
    );


    // Reset automatic detector.
    reset_capture_state();


    // Reset data collection state.
    reset_collection_state();


    // Select acquisition behavior.
    acquisition_mode = mode;


    // Start new acquisition session.
    sampling_generation++;

    sampling_enabled = true;
}


// ============================================================
// 27. Start automatic IMU sampling
// ============================================================

void start_imu_sampling()
{
    if (!buffer_initialized)
    {
        return;
    }


    buffer_mutex.lock();


    start_sampling_session(
        AcquisitionMode::AUTOMATIC_STROKE
    );


    buffer_mutex.unlock();
}


// ============================================================
// 28. Stop IMU sampling
// ============================================================

void stop_imu_sampling()
{
    buffer_mutex.lock();


    sampling_enabled = false;


    // Invalidate pending sample acquisitions.
    sampling_generation++;


    // Discard pending window.
    window_pending = false;


    reset_capture_state();

    reset_collection_state();


    buffer_mutex.unlock();
}


// ============================================================
// 29. Check completed inference window availability
// ============================================================

bool imu_buffer_ready()
{
    buffer_mutex.lock();


    bool ready =
        sampling_enabled
        &&
        acquisition_mode ==
            AcquisitionMode::AUTOMATIC_STROKE
        &&
        window_pending;


    buffer_mutex.unlock();


    return ready;
}


// ============================================================
// 30. Get total acquired samples
// ============================================================

uint32_t get_total_imu_samples()
{
    buffer_mutex.lock();


    uint32_t result =
        total_samples;


    buffer_mutex.unlock();


    return result;
}


// ============================================================
// 31. Get total missed samples
// ============================================================

uint32_t get_missed_imu_samples()
{
    buffer_mutex.lock();


    uint32_t result =
        missed_samples;


    buffer_mutex.unlock();


    return result;
}


// ============================================================
// 32. Retrieve completed automatic stroke window
// ============================================================

// Output shape: (200, 6)
//
// Flattened shape: (1200,)

bool get_inference_window(
    float* output,
    StrokeEventInfo* event_info
)
{
    if (output == nullptr)
    {
        return false;
    }


    buffer_mutex.lock();


    if (
        !sampling_enabled
        ||
        acquisition_mode !=
            AcquisitionMode::AUTOMATIC_STROKE
        ||
        !window_pending
    )
    {
        buffer_mutex.unlock();

        return false;
    }


    // Copy completed window.
    std::memcpy(
        output,
        &completed_window[0][0],
        WINDOW_SIZE *
        INPUT_CHANNELS *
        sizeof(float)
    );


    // Optional event diagnostics.
    if (event_info != nullptr)
    {
        *event_info =
            completed_event;
    }


    // Mark event as consumed.
    window_pending = false;


    buffer_mutex.unlock();


    return true;
}


// ============================================================
// 33. Preserve original public interface
// ============================================================

bool get_inference_window(
    float* output
)
{
    return get_inference_window(
        output,
        nullptr
    );
}


// ============================================================
// 34. Start idle sampling
// ============================================================

bool start_idle_sampling()
{
    if (!buffer_initialized)
    {
        return false;
    }


    buffer_mutex.lock();


    start_sampling_session(
        AcquisitionMode::IDLE_COLLECTION
    );


    buffer_mutex.unlock();


    return true;
}


// ============================================================
// 35. Retrieve one completed idle window
// ============================================================

// Output shape: (200, 6)

bool get_idle_window(
    float* output
)
{
    if (output == nullptr)
    {
        return false;
    }


    buffer_mutex.lock();


    if (
        !sampling_enabled
        ||
        acquisition_mode !=
            AcquisitionMode::IDLE_COLLECTION
        ||
        !window_pending
    )
    {
        buffer_mutex.unlock();

        return false;
    }


    std::memcpy(
        output,
        &completed_window[0][0],
        WINDOW_SIZE *
        INPUT_CHANNELS *
        sizeof(float)
    );


    // Allow collection of next idle window.
    window_pending = false;


    buffer_mutex.unlock();


    return true;
}


// ============================================================
// 36. Prepare manual stroke recording
// ============================================================

// Called at the beginning of the two-second
// preparation period.
//
// Preparation samples are not used in the
// manually recorded CNN window.

bool prepare_manual_recording()
{
    if (!buffer_initialized)
    {
        return false;
    }


    buffer_mutex.lock();


    start_sampling_session(
        AcquisitionMode::MANUAL_PREPARATION
    );


    buffer_mutex.unlock();


    return true;
}


// ============================================================
// 37. Start manual stroke recording
// ============================================================

// Called after the two-second preparation period.
//
// Reset the history so that preparation samples
// cannot enter the manually recorded window.

bool start_manual_recording()
{
    buffer_mutex.lock();


    if (
        !sampling_enabled
        ||
        acquisition_mode !=
            AcquisitionMode::MANUAL_PREPARATION
    )
    {
        buffer_mutex.unlock();

        return false;
    }


    // Start a new sampling session.
    //
    // Reset:
    // - circular history
    // - recording sample count
    // - maximum peak
    // - candidate window state
    //
    // Also invalidates any in-flight
    // preparation sample.

    start_sampling_session(
        AcquisitionMode::MANUAL_RECORDING
    );


    buffer_mutex.unlock();


    return true;
}


// ============================================================
// 38. Finish manual stroke recording
// ============================================================

// Called when the user presses the recording button.
//
// Output shape: (200, 6)
//
// Data acceptance requirement:
//
// At least WINDOW_SIZE valid recorded samples.
//
// No minimum peak threshold.
//
// Missing pre-peak samples have already been padded
// by store_manual_peak_history().
//
// Missing post-peak samples are padded here.

bool finish_manual_recording(
    float* output
)
{
    buffer_mutex.lock();


    // Check whether manual recording is active.
    if (
        !sampling_enabled
        ||
        acquisition_mode !=
            AcquisitionMode::MANUAL_RECORDING
    )
    {
        buffer_mutex.unlock();

        return false;
    }


    // Stop sampling.
    sampling_enabled = false;

    sampling_generation++;


    // --------------------------------------------------------
    // 38.1 Check recording length
    // --------------------------------------------------------
    //
    // No motion or peak threshold validation.
    //
    // manual_peak_found is guaranteed after receiving
    // the first valid sample. The check is defensive.

    bool valid_recording =
        output != nullptr
        &&
        manual_recorded_samples >= WINDOW_SIZE
        &&
        manual_peak_found;


    if (valid_recording)
    {
        // ----------------------------------------------------
        // 38.2 Pad missing post-peak samples
        // ----------------------------------------------------
        //
        // Repeat the last available sample until
        // the candidate window contains 200 rows.
        //
        // The peak position remains at index 100.

        if (manual_window_rows < WINDOW_SIZE)
        {
            uint32_t last_valid_row =
                manual_window_rows - 1;


            for (
                uint32_t row = manual_window_rows;
                row < WINDOW_SIZE;
                row++
            )
            {
                std::memcpy(
                    completed_window[row],
                    completed_window[last_valid_row],
                    INPUT_CHANNELS * sizeof(float)
                );
            }


            manual_window_rows =
                WINDOW_SIZE;
        }


        // ----------------------------------------------------
        // 38.3 Copy completed CNN input window
        // ----------------------------------------------------
        //
        // Output shape: (200, 6)
        //
        // The samples remain RAW.
        // Normalization is performed before training.

        std::memcpy(
            output,
            &completed_window[0][0],
            WINDOW_SIZE *
            INPUT_CHANNELS *
            sizeof(float)
        );
    }


    // --------------------------------------------------------
    // 38.4 Reset recording state
    // --------------------------------------------------------

    window_pending = false;

    reset_capture_state();

    reset_collection_state();


    buffer_mutex.unlock();


    return valid_recording;
}