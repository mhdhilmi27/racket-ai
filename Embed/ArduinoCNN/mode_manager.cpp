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

// NEW: Store single-click or double-click event
static ButtonEvent pending_event = ButtonEvent::NONE;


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

    // NEW: Reset pending button event
    pending_event = ButtonEvent::NONE;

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

    // NEW: Clear events from the previous mode
    pending_event = ButtonEvent::NONE;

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
// 9. Detect single, double and triple clicks
// ============================================================

void update_mode_manager()
{
    uint32_t now = millis();

    // --------------------------------------------------------
    // 9.1 Process completed click sequence
    // --------------------------------------------------------
    //
    // Wait until no additional click is detected
    // within CLICK_TIMEOUT_MS.
    //
    // 1 click:  Data collection action
    // 2 clicks: Continual learning action
    // 3 clicks: Switch operating mode
    // --------------------------------------------------------

    if (click_count > 0 &&
        now - last_click_time >= CLICK_TIMEOUT_MS)
    {
        // Preserve the completed click count
        uint8_t completed_clicks = click_count;

        // Reset click sequence
        click_count = 0;

        last_click_time = 0;


        // ----------------------------------------------------
        // Single click
        // ----------------------------------------------------

        if (completed_clicks == 1)
        {
            if (current_mode ==
                OperatingMode::DATA_COLLECTION)
            {
                pending_event =
                    ButtonEvent::SINGLE_CLICK;
            }
        }


        // ----------------------------------------------------
        // Double click
        // ----------------------------------------------------

        else if (completed_clicks == 2)
        {
            if (current_mode ==
                OperatingMode::DATA_COLLECTION)
            {
                pending_event =
                    ButtonEvent::DOUBLE_CLICK;
            }
        }


        // ----------------------------------------------------
        // Triple click
        // ----------------------------------------------------

        else if (completed_clicks == MODE_SWITCH_CLICKS)
        {
            switch_mode();
        }

        // More than three clicks: ignore sequence.
    }


    // --------------------------------------------------------
    // 9.2 Detect button click
    // --------------------------------------------------------

    // Reuse the working TinyML Shield interface
    if (readShieldButton())
    {
        // Count up to four clicks.
        // Four indicates an unsupported click sequence.
        if (click_count < 4)
        {
            click_count++;
        }

        last_click_time = millis();
    }
}


// ============================================================
// 10. Retrieve pending button event
// ============================================================
//
// Return the event once and then clear it.
//
// This prevents the same event from being processed
// repeatedly inside ArduinoCNN.ino.
// ============================================================

ButtonEvent get_button_event()
{
    ButtonEvent event = pending_event;

    pending_event = ButtonEvent::NONE;

    return event;
}