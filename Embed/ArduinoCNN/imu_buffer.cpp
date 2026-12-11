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
    PRE_PEAK_SAMPLES + POST_PEAK_SAMPLES
        == WINDOW_SIZE,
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
    IMU_BUFFER_SIZE >=
        CAPTURE_SIZE + POST_PEAK_SAMPLES,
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
//
// Each row contains one raw IMU sample.

static float imu_buffer[
    IMU_BUFFER_SIZE
][INPUT_CHANNELS];


// Next position to write
static uint32_t write_index = 0;


// Number of valid samples currently retained
static uint32_t sample_count = 0;


// ============================================================
// 4. Completed stroke window
// ============================================================

// Completed peak-centered window.
//
// Shape: (200, 6)
//
// This buffer is independent of the history buffer.
// Once a stroke is completed, its samples cannot be
// overwritten by subsequent IMU measurements.

static float completed_window[
    WINDOW_SIZE
][INPUT_CHANNELS];


// Indicates whether a completed stroke is available
static bool window_pending = false;


// Information corresponding to the completed window
static StrokeEventInfo completed_event;


// ============================================================
// 5. Sampling statistics
// ============================================================

// Number of valid acquired samples
static uint32_t total_samples = 0;


// Number of missed sampling opportunities
static uint32_t missed_samples = 0;


// Number of successfully completed stroke captures
static uint32_t stroke_event_count = 0;


// ============================================================
// 6. Current stroke capture information
// ============================================================

// Absolute sample index of threshold crossing
static uint32_t trigger_sample_index = 0;


// Absolute sample index of maximum gyroscope peak
static uint32_t peak_sample_index = 0;


// Maximum gyroscope metric observed during capture
static float maximum_peak = 0.0f;


// Number of samples collected starting at trigger
static uint32_t captured_samples = 0;


// Consecutive samples below rearm threshold
static uint32_t quiet_samples = 0;


// ============================================================
// 7. Sampling thread state
// ============================================================

static bool sampling_enabled = false;

static bool buffer_initialized = false;


// Used to invalidate samples from old sampling sessions
static uint32_t sampling_generation = 0;


// Independent IMU acquisition thread
static rtos::Thread sampling_thread(
    osPriorityAboveNormal,
    4096
);


// Protect shared state and completed windows
static rtos::Mutex buffer_mutex;


// ============================================================
// 8. Calculate gyroscope peak metric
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
// Must be calculated from RAW IMU measurements,
// before Z-normalization.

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
// 9. Reset stroke detector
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
// 10. Insert sample into circular buffer
// ============================================================

// Caller must hold buffer_mutex.
//
// Return value:
// Absolute sample index of inserted sample.
//
// Sample indices start at zero.

static uint32_t push_sample(
    const float* sample
)
{
    uint32_t current_sample_index =
        total_samples;


    // Copy six channels
    std::memcpy(
        imu_buffer[write_index],
        sample,
        INPUT_CHANNELS * sizeof(float)
    );


    // Move circular write pointer
    write_index++;

    if (write_index >= IMU_BUFFER_SIZE)
    {
        write_index = 0;
    }


    // Increase retained sample count
    if (sample_count < IMU_BUFFER_SIZE)
    {
        sample_count++;
    }


    // Increase absolute sample counter
    total_samples++;


    return current_sample_index;
}


// ============================================================
// 11. Convert absolute sample index to buffer index
// ============================================================

// Caller must hold buffer_mutex.
//
// The newest acquired sample has index:
//
// total_samples - 1
//
// The circular write_index points to the NEXT
// position that will be written.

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
// 12. Extract peak-centered CNN window
// ============================================================

// Caller must hold buffer_mutex.
//
// Desired window:
//
// [peak - 100, peak + 100)
//
// The maximum peak is placed at row 100.
//
// Output shape: (200, 6)

static bool extract_peak_centered_window()
{
    // Do not overwrite an event that the main
    // thread has not consumed yet.
    if (window_pending)
    {
        return false;
    }


    // --------------------------------------------------------
    // 12.1 Calculate required sample indices
    // --------------------------------------------------------

    uint32_t start_sample =
        peak_sample_index - PRE_PEAK_SAMPLES;


    // Last required sample, inclusive
    uint32_t end_sample =
        peak_sample_index + POST_PEAK_SAMPLES - 1;


    // --------------------------------------------------------
    // 12.2 Check requested samples are available
    // --------------------------------------------------------

    uint32_t start_age =
        total_samples - start_sample;

    uint32_t end_age =
        total_samples - end_sample;


    // The first sample must still exist in history.
    if (start_age > sample_count)
    {
        return false;
    }


    // The last sample must already have been acquired.
    if (end_age == 0 ||
        end_age > sample_count)
    {
        return false;
    }


    // --------------------------------------------------------
    // 12.3 Convert absolute index to circular index
    // --------------------------------------------------------

    uint32_t start_buffer_index =
        get_buffer_index(start_sample);


    // --------------------------------------------------------
    // 12.4 Determine contiguous segments
    // --------------------------------------------------------

    uint32_t first_rows =
        IMU_BUFFER_SIZE - start_buffer_index;


    if (first_rows > WINDOW_SIZE)
    {
        first_rows = WINDOW_SIZE;
    }


    uint32_t second_rows =
        WINDOW_SIZE - first_rows;


    // --------------------------------------------------------
    // 12.5 Copy first segment
    // --------------------------------------------------------

    std::memcpy(
        &completed_window[0][0],

        &imu_buffer[start_buffer_index][0],

        first_rows *
        INPUT_CHANNELS *
        sizeof(float)
    );


    // --------------------------------------------------------
    // 12.6 Copy wrapped segment, if necessary
    // --------------------------------------------------------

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


    // --------------------------------------------------------
    // 12.7 Store completed stroke information
    // --------------------------------------------------------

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
        total_samples -
        trigger_sample_index;


    // Publish completed window
    window_pending = true;


    return true;
}


// ============================================================
// 13. Check post-peak sample availability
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
// 14. Complete stroke capture
// ============================================================

// Caller must hold buffer_mutex.

static void complete_capture()
{
    // Store the peak-centered window.
    extract_peak_centered_window();


    // Do not immediately allow another trigger.
    //
    // The detector must observe quiet motion
    // before being armed again.
    capture_state = CaptureState::REARMING;

    quiet_samples = 0;
}


// ============================================================
// 15. Process one sample for stroke detection
// ============================================================

// Executed by the IMU sampling thread.
//
// Caller must hold buffer_mutex.

static void process_stroke_detection(
    const float* sample,
    uint32_t current_sample_index
)
{
    // Raw gyroscope metric
    float gyro_peak =
        get_gyro_peak(sample);


    switch (capture_state)
    {
        // ====================================================
        // STATE 1: WAITING
        // ====================================================

        case CaptureState::WAITING:
        {
            // Require enough historical samples.
            //
            // The current sample has already been inserted,
            // so we need PRE_TRIGGER_SAMPLES + 1.

            if (sample_count <
                PRE_TRIGGER_SAMPLES + 1)
            {
                break;
            }


            // Do not start a new capture while an old
            // completed window is waiting for inference.

            if (window_pending)
            {
                break;
            }


            // Threshold-triggered acquisition
            if (gyro_peak >= PEAK_THRESHOLD)
            {
                trigger_sample_index =
                    current_sample_index;


                peak_sample_index =
                    current_sample_index;


                maximum_peak =
                    gyro_peak;


                // The trigger sample is counted as the
                // first post-trigger sample.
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
            // Record the largest gyroscope peak observed
            // during the post-trigger capture interval.

            if (gyro_peak > maximum_peak)
            {
                maximum_peak =
                    gyro_peak;


                peak_sample_index =
                    current_sample_index;
            }


            captured_samples++;


            // Continue acquiring until 300 samples
            // beginning at the trigger are available.

            if (captured_samples >=
                POST_TRIGGER_SAMPLES)
            {
                // Capture is complete.
                //
                // The maximum peak is now frozen.

                if (post_peak_samples_ready())
                {
                    complete_capture();
                }
                else
                {
                    // Maximum peak occurred too close
                    // to the end of the capture.
                    //
                    // Acquire additional samples only
                    // to complete the CNN window.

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
            // Do not update peak_sample_index here.
            //
            // The maximum peak was selected using the
            // original 300-sample search interval.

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
            // Require consecutive quiet samples before
            // accepting another threshold crossing.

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
// 16. Read one raw IMU sample
// ============================================================

static bool read_imu_sample(
    float* sample
)
{
    // Require both accelerometer and gyroscope data
    if (!IMU.accelerationAvailable() ||
        !IMU.gyroscopeAvailable())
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


    if (accel_ok != 1 ||
        gyro_ok != 1)
    {
        return false;
    }


    // Validate numerical values
    for (int c = 0;
         c < INPUT_CHANNELS;
         c++)
    {
        if (!std::isfinite(sample[c]))
        {
            return false;
        }
    }


    return true;
}


// ============================================================
// 17. Independent IMU sampling thread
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
        // 17.1 Read sampling state
        // ----------------------------------------------------

        buffer_mutex.lock();


        bool enabled =
            sampling_enabled;


        uint32_t generation =
            sampling_generation;


        buffer_mutex.unlock();


        // ----------------------------------------------------
        // 17.2 Sampling disabled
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
        // 17.3 Detect new sampling session
        // ----------------------------------------------------

        if (generation != local_generation)
        {
            local_generation =
                generation;


            last_sample_time =
                micros();
        }


        // ----------------------------------------------------
        // 17.4 Check sampling interval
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
        // 17.5 Maintain nominal sampling timeline
        // ----------------------------------------------------

        uint32_t periods =
            elapsed / IMU_SAMPLE_INTERVAL_US;


        last_sample_time +=
            periods *
            IMU_SAMPLE_INTERVAL_US;


        // ----------------------------------------------------
        // 17.6 Read raw IMU measurements
        // ----------------------------------------------------

        bool valid_sample =
            read_imu_sample(sample);


        // ----------------------------------------------------
        // 17.7 Update circular buffer and stroke detector
        // ----------------------------------------------------

        buffer_mutex.lock();


        if (
            sampling_enabled &&
            sampling_generation == generation
        )
        {
            // Account for delayed sampling
            if (periods > 1)
            {
                missed_samples +=
                    periods - 1;
            }


            if (valid_sample)
            {
                // Insert sample into circular history
                uint32_t sample_index =
                    push_sample(sample);


                // Run stroke detection for every valid sample
                process_stroke_detection(
                    sample,
                    sample_index
                );
            }
            else
            {
                missed_samples++;
            }
        }


        buffer_mutex.unlock();


        // ----------------------------------------------------
        // 17.8 Allow other threads to execute
        // ----------------------------------------------------

        rtos::ThisThread::sleep_for(
            std::chrono::milliseconds(1)
        );
    }
}


// ============================================================
// 18. Initialize IMU buffer
// ============================================================

bool initialize_imu_buffer()
{
    if (buffer_initialized)
    {
        return true;
    }


    // Initialize IMU hardware
    if (!IMU.begin())
    {
        return false;
    }


    // Start acquisition thread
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
// 19. Start IMU sampling
// ============================================================

void start_imu_sampling()
{
    if (!buffer_initialized)
    {
        return;
    }


    buffer_mutex.lock();


    // Reset circular history
    write_index = 0;

    sample_count = 0;


    // Reset statistics
    total_samples = 0;

    missed_samples = 0;

    stroke_event_count = 0;


    // Reset completed event
    window_pending = false;


    std::memset(
        &completed_event,
        0,
        sizeof(completed_event)
    );


    // Reset stroke detector
    reset_capture_state();


    // Start new acquisition session
    sampling_generation++;

    sampling_enabled = true;


    buffer_mutex.unlock();
}


// ============================================================
// 20. Stop IMU sampling
// ============================================================

void stop_imu_sampling()
{
    buffer_mutex.lock();


    sampling_enabled = false;


    // Invalidate pending sample acquisitions
    sampling_generation++;


    // Discard pending stroke
    window_pending = false;


    reset_capture_state();


    buffer_mutex.unlock();


    // The acquisition thread remains alive.
    // It becomes inactive until restarted.
}


// ============================================================
// 21. Check completed window availability
// ============================================================

bool imu_buffer_ready()
{
    buffer_mutex.lock();


    bool ready =
        sampling_enabled &&
        window_pending;


    buffer_mutex.unlock();


    return ready;
}


// ============================================================
// 22. Get total acquired samples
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
// 23. Get total missed samples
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
// 24. Retrieve completed stroke window
// ============================================================

// Output shape: (200, 6)
//
// Flattened shape: (1200,)
//
// The window is returned only once.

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


    // Check whether a completed stroke is available
    if (!sampling_enabled ||
        !window_pending)
    {
        buffer_mutex.unlock();

        return false;
    }


    // Copy completed window to CNN input
    std::memcpy(
        output,

        &completed_window[0][0],

        WINDOW_SIZE *
        INPUT_CHANNELS *
        sizeof(float)
    );


    // Optional event diagnostics
    if (event_info != nullptr)
    {
        *event_info =
            completed_event;
    }


    // Mark event as consumed.
    //
    // Prevent repeated inference of the same stroke.
    window_pending = false;


    buffer_mutex.unlock();


    return true;
}


// ============================================================
// 25. Preserve original public interface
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