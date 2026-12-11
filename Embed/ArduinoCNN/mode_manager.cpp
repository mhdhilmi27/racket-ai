#include "mode_manager.h"

// Functions implemented in ArduinoCNN.ino
// through TinyMLShield.h
extern void initializeShield();
extern bool readShieldButton();

// ============================================================
// 1. Configuration
// ============================================================

// Maximum interval between consecutive clicks
static constexpr uint32_t CLICK_TIMEOUT_MS = 500;

// Number of clicks required to switch mode
static constexpr uint8_t MODE_SWITCH_CLICKS = 3;


// ============================================================
// 2. Operating mode state
// ============================================================

static OperatingMode current_mode =
    OperatingMode::ON_DEVICE_LEARNING;


// ============================================================
// 3. Button state
// ============================================================

static uint8_t click_count = 0;

static uint32_t last_click_time = 0;


// ============================================================
// 4. Update operating mode LED
// ============================================================

static void update_mode_led()
{
    // Turn off all RGB channels
    digitalWrite(LEDR, HIGH);
    digitalWrite(LEDG, HIGH);
    digitalWrite(LEDB, HIGH);

    switch (current_mode)
    {
        case OperatingMode::DATA_COLLECTION:

            // All LEDs off
            break;


        case OperatingMode::ON_DEVICE_LEARNING:

            // Purple: red + blue
            digitalWrite(LEDR, LOW);
            digitalWrite(LEDB, LOW);

            break;


        case OperatingMode::LIVE_INFERENCE:

            // White: red + green + blue
            digitalWrite(LEDR, LOW);
            digitalWrite(LEDG, LOW);
            digitalWrite(LEDB, LOW);

            break;
    }
}


// ============================================================
// 5. Initialize mode manager
// ============================================================

void initialize_mode_manager()
{
    // Initialize TinyML Shield button
    // Same interface as the data collection firmware
    initializeShield();

    // Initialize RGB LED
    pinMode(LEDR, OUTPUT);
    pinMode(LEDG, OUTPUT);
    pinMode(LEDB, OUTPUT);

    // Default operating mode
    current_mode =
        OperatingMode::ON_DEVICE_LEARNING;

    // Reset click detection
    click_count = 0;

    last_click_time = 0;

    // Display initial operating mode
    update_mode_led();
}


// ============================================================
// 6. Get current operating mode
// ============================================================

OperatingMode get_mode()
{
    return current_mode;
}


// ============================================================
// 7. Set operating mode
// ============================================================

void set_mode(OperatingMode mode)
{
    current_mode = mode;

    // Reset click sequence
    click_count = 0;

    last_click_time = 0;

    // Update LED only when changing mode
    update_mode_led();
}


// ============================================================
// 8. Switch to next operating mode
// ============================================================

void switch_mode()
{
    switch (current_mode)
    {
        case OperatingMode::DATA_COLLECTION:

            set_mode(
                OperatingMode::ON_DEVICE_LEARNING
            );

            break;


        case OperatingMode::ON_DEVICE_LEARNING:

            set_mode(
                OperatingMode::LIVE_INFERENCE
            );

            break;


        case OperatingMode::LIVE_INFERENCE:

            set_mode(
                OperatingMode::DATA_COLLECTION
            );

            break;
    }
}


// ============================================================
// 9. Detect triple click
// ============================================================

void update_mode_manager()
{
    uint32_t now = millis();

    // --------------------------------------------------------
    // 9.1 Reset expired click sequence
    // --------------------------------------------------------

    if (click_count > 0 &&
        now - last_click_time >= CLICK_TIMEOUT_MS)
    {
        click_count = 0;
    }


    // --------------------------------------------------------
    // 9.2 Detect button click
    // --------------------------------------------------------

    // Reuse the working TinyML Shield interface
    if (readShieldButton())
    {
        click_count++;

        last_click_time = millis();



        // ----------------------------------------------------
        // 9.3 Switch mode after three clicks
        // ----------------------------------------------------

        if (click_count >= MODE_SWITCH_CLICKS)
        {
            switch_mode();


        }
    }
}