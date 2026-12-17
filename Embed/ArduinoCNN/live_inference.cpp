#include "live_inference.h"
#include "imu_buffer.h"

#include <CppCNN.h>

#include <cmath>


// ============================================================
// 1. Configuration validation
// ============================================================

static_assert(
    NUM_CLASSES == 4,
    "Expected four stroke classes"
);

static_assert(
    WINDOW_SIZE == 200,
    "Expected 200-sample CNN input"
);

static_assert(
    INPUT_CHANNELS == 6,
    "Expected six IMU channels"
);


// ============================================================
// 2. CNN inference buffers
// ============================================================

// CNN input:
//
// Shape: (200, 6)
// Flattened: (1200,)
//
// Raw IMU measurements are copied here,
// then normalized in place.

static float inference_input[INPUT_SIZE];


// Output class probabilities:
//
// Shape: (4,)

static float probabilities[NUM_CLASSES];


// ============================================================
// 3. Class names
// ============================================================

static const char* const CLASS_NAMES[
    NUM_CLASSES
] =
{
    "forehand",
    "backhand",
    "overhead",
    "idle"
};


// ============================================================
// 4. Inference statistics
// ============================================================

static uint32_t inference_count = 0;

static uint32_t previous_inference_time = 0;


// ============================================================
// 5. LED indication state
// ============================================================

static int led_class = IDLE_CLASS;


static bool led_hold_active = false;


static uint32_t led_hold_start = 0;


// ============================================================
// 6. Update physical RGB LED
// ============================================================

// Nano 33 BLE Sense RGB LEDs are active LOW.

static void update_prediction_led(
    int prediction
)
{
    // Disable all RGB channels
    digitalWrite(LEDR, HIGH);

    digitalWrite(LEDG, HIGH);

    digitalWrite(LEDB, HIGH);


    switch (prediction)
    {
        // Forehand: Red
        case 0:

            digitalWrite(LEDR, LOW);

            break;


        // Backhand: Green
        case 1:

            digitalWrite(LEDG, LOW);

            break;


        // Overhead: Blue
        case 2:

            digitalWrite(LEDB, LOW);

            break;


        // Idle: White
        case IDLE_CLASS:

        default:

            digitalWrite(LEDR, LOW);

            digitalWrite(LEDG, LOW);

            digitalWrite(LEDB, LOW);

            break;
    }
}


// ============================================================
// 7. Update LED hold timer
// ============================================================

// Nonblocking.
//
// Must be executed regularly, even when no
// completed stroke is available.

static void update_led_timer()
{
    if (!led_hold_active)
    {
        return;
    }


    uint32_t now =
        millis();


    if (
        now - led_hold_start <
        LED_HOLD_TIME_MS
    )
    {
        return;
    }


    // Hold period completed
    led_hold_active = false;


    led_class = IDLE_CLASS;


    // Return to white
    update_prediction_led(
        IDLE_CLASS
    );
}


// ============================================================
// 8. Process stroke LED indication
// ============================================================

static void process_prediction_led(
    int prediction
)
{
    // Only the three stroke classes can change LED
    if (prediction < 0 ||
        prediction >= IDLE_CLASS)
    {
        return;
    }


    // Preserve the current three-second hold
    if (led_hold_active)
    {
        return;
    }


    // Record predicted stroke
    led_class = prediction;


    // Start LED hold timer
    led_hold_start = millis();

    led_hold_active = true;


    // Update physical RGB LED
    update_prediction_led(
        led_class
    );
}


// ============================================================
// 9. Normalize input window
// ============================================================

// Input:
// inference_input: (200, 6)
//
// mean:    (6,)
// inv_std: (6,)
//
// Output:
// Normalized inference_input, same dimensions.

static bool normalize_window(
    const float* mean,
    const float* inv_std
)
{
    if (mean == nullptr ||
        inv_std == nullptr)
    {
        return false;
    }


    for (int t = 0;
         t < WINDOW_SIZE;
         t++)
    {
        for (int c = 0;
             c < INPUT_CHANNELS;
             c++)
        {
            int index =
                t * INPUT_CHANNELS + c;


            inference_input[index] =
                (
                    inference_input[index]
                    - mean[c]
                ) * inv_std[c];


            if (!std::isfinite(
                    inference_input[index]
                ))
            {
                return false;
            }
        }
    }


    return true;
}


// ============================================================
// 10. Find maximum probability class
// ============================================================

static int get_predicted_class()
{
    int prediction = 0;


    for (int c = 1;
         c < NUM_CLASSES;
         c++)
    {
        if (
            probabilities[c] >
            probabilities[prediction]
        )
        {
            prediction = c;
        }
    }


    return prediction;
}


// ============================================================
// 11. Start live inference mode
// ============================================================

void start_live_inference()
{
    // Reset inference statistics
    inference_count = 0;

    previous_inference_time = 0;


    // Reset LED state
    led_class = IDLE_CLASS;

    led_hold_active = false;

    led_hold_start = 0;


    // White LED while waiting for a stroke
    update_prediction_led(
        IDLE_CLASS
    );


    // Start continuous acquisition
    start_imu_sampling();


    if (Serial)
    {
        Serial.println(
            "STROKE_DETECTION_STARTED"
        );


        Serial.print("PEAK_THRESHOLD,");

        Serial.println(
            PEAK_THRESHOLD
        );


        Serial.print("REARM_THRESHOLD,");

        Serial.println(
            REARM_THRESHOLD
        );


        Serial.print("CAPTURE_SIZE,");

        Serial.println(
            CAPTURE_SIZE
        );


        Serial.print("IMU_BUFFER_SIZE,");

        Serial.println(
            IMU_BUFFER_SIZE
        );
    }
}


// ============================================================
// 12. Stop live inference mode
// ============================================================

void stop_live_inference()
{
    stop_imu_sampling();


    led_hold_active = false;

    led_class = IDLE_CLASS;

    led_hold_start = 0;


    // Do not modify the physical LED.
    //
    // The mode manager already sets the color
    // corresponding to the new operating mode.
}


// ============================================================
// 13. Output stroke event information
// ============================================================

static void output_stroke_event(
    const StrokeEventInfo& event
)
{
    if (!PRINT_STROKE_EVENT ||
        !Serial)
    {
        return;
    }


    // Distance between trigger and maximum peak
    uint32_t peak_offset =
        event.peak_sample -
        event.trigger_sample;


    // Nominal time from trigger to peak
    float peak_delay_ms =
        peak_offset *
        (1000.0f / IMU_SAMPLING_RATE);


    Serial.print("STROKE,");

    Serial.print(event.event_id);

    Serial.print(",");

    Serial.print(event.trigger_sample);

    Serial.print(",");

    Serial.print(event.peak_sample);

    Serial.print(",");

    Serial.print(event.peak_value, 3);

    Serial.print(",");

    Serial.print(peak_offset);

    Serial.print(",");

    Serial.print(peak_delay_ms, 2);

    Serial.print(",");

    Serial.println(
        event.capture_samples
    );
}


// ============================================================
// 14. Output CNN prediction
// ============================================================

// Retain the original LIVE output format:
//
// LIVE,
// inference_id,
// timestamp_ms,
// predicted_class,
// confidence,
// p_forehand,
// p_backhand,
// p_overhead,
// p_idle,
// normalization_us,
// prediction_us,
// inference_interval_us,
// total_samples,
// missed_samples

static void output_prediction(
    int prediction,

    float confidence,

    uint32_t normalization_time,

    uint32_t prediction_time,

    uint32_t inference_interval
)
{
    if (!Serial)
    {
        return;
    }


    // --------------------------------------------------------
    // 14.1 Original CSV output
    // --------------------------------------------------------

    Serial.print("LIVE,");


    Serial.print(inference_count);

    Serial.print(",");


    Serial.print(millis());

    Serial.print(",");


    Serial.print(
        CLASS_NAMES[prediction]
    );

    Serial.print(",");


    Serial.print(confidence, 6);


    // Output all four probabilities
    for (int c = 0;
         c < NUM_CLASSES;
         c++)
    {
        Serial.print(",");

        Serial.print(
            probabilities[c],
            6
        );
    }


    // Normalization latency
    Serial.print(",");

    Serial.print(normalization_time);


    // CNN prediction latency
    Serial.print(",");

    Serial.print(prediction_time);


    // Time between consecutive stroke inferences
    Serial.print(",");

    Serial.print(inference_interval);


    // Acquisition statistics
    Serial.print(",");

    Serial.print(
        get_total_imu_samples()
    );


    Serial.print(",");

    Serial.println(
        get_missed_imu_samples()
    );


    // --------------------------------------------------------
    // 14.2 NEW: Human-readable prediction output
    // --------------------------------------------------------
    //
    // probabilities: (4,)
    //
    // probabilities[0] = forehand
    // probabilities[1] = backhand
    // probabilities[2] = overhead
    // probabilities[3] = idle
    //
    // Convert probabilities to percentages for display.
    //
    // Print every successful CNN prediction, including
    // idle predictions and low-confidence predictions.

    Serial.print("Stroke: ");

    Serial.print(
        CLASS_NAMES[prediction]
    );


    Serial.print(" | Forehand: ");

    Serial.print(
        probabilities[0] * 100.0f,
        2
    );

    Serial.print("%");


    Serial.print(" | Backhand: ");

    Serial.print(
        probabilities[1] * 100.0f,
        2
    );

    Serial.print("%");


    Serial.print(" | Overhead: ");

    Serial.print(
        probabilities[2] * 100.0f,
        2
    );

    Serial.print("%");


    Serial.print(" | Idle: ");

    Serial.print(
        probabilities[3] * 100.0f,
        2
    );

    Serial.println("%");

    Serial.flush();
}


// ============================================================
// 15. Process live inference
// ============================================================

void process_live_inference(
    const float* mean,
    const float* inv_std
)
{
    // --------------------------------------------------------
    // 15.1 Update LED timer
    // --------------------------------------------------------

    // Always update the timer, even when no stroke
    // is currently available.

    update_led_timer();


    // --------------------------------------------------------
    // 15.2 Retrieve completed peak-centered stroke
    // --------------------------------------------------------

    StrokeEventInfo event;


    // Unlike the previous implementation, this function
    // returns true ONLY after a complete stroke capture.

    if (!get_inference_window(
            inference_input,
            &event
        ))
    {
        return;
    }


    // --------------------------------------------------------
    // 15.3 Record inference timing
    // --------------------------------------------------------

    uint32_t inference_start =
        micros();


    uint32_t inference_interval = 0;


    if (inference_count > 0)
    {
        inference_interval =
            inference_start -
            previous_inference_time;
    }


    previous_inference_time =
        inference_start;


    inference_count++;


    // --------------------------------------------------------
    // 15.4 Normalize IMU window
    // --------------------------------------------------------

    uint32_t norm_start =
        micros();


    if (!normalize_window(
            mean,
            inv_std
        ))
    {
        if (Serial)
        {
            Serial.println(
                "LIVE_ERROR,NORMALIZATION_FAILED"
            );
        }

        return;
    }


    uint32_t normalization_time =
        micros() - norm_start;


    // --------------------------------------------------------
    // 15.5 Execute CNN inference
    // --------------------------------------------------------

    uint32_t prediction_start =
        micros();


    if (!predict_sample(
            inference_input,
            probabilities
        ))
    {
        if (Serial)
        {
            Serial.println(
                "LIVE_ERROR,PREDICTION_FAILED"
            );
        }

        return;
    }


    uint32_t prediction_time =
        micros() - prediction_start;


    // --------------------------------------------------------
    // 15.6 Determine predicted class
    // --------------------------------------------------------

    int prediction =
        get_predicted_class();


    float confidence =
        probabilities[prediction];


    // --------------------------------------------------------
    // 15.7 Update LED for confident stroke classes only
    // --------------------------------------------------------

    if (
        prediction != IDLE_CLASS &&
        confidence >= CONFIDENCE_THRESHOLD
    )
    {
        process_prediction_led(
            prediction
        );
    }


    // No unconditional LED update here.
    //
    // Idle and low-confidence stroke predictions
    // cannot trigger the LED.


    // --------------------------------------------------------
    // 15.8 Output stroke event diagnostics
    // --------------------------------------------------------

    output_stroke_event(
        event
    );


    // --------------------------------------------------------
    // 15.9 Output CNN probabilities
    // --------------------------------------------------------

    output_prediction(
        prediction,

        confidence,

        normalization_time,

        prediction_time,

        inference_interval
    );
}