#ifndef MODE_MANAGER_H
#define MODE_MANAGER_H

#include <Arduino.h>

enum class OperatingMode : uint8_t
{
    DATA_COLLECTION = 0,
    ON_DEVICE_LEARNING = 1,
    LIVE_INFERENCE = 2
};


// ============================================================
// NEW: Button events
// ============================================================

enum class ButtonEvent : uint8_t
{
    NONE = 0,
    SINGLE_CLICK = 1,
    DOUBLE_CLICK = 2
};


void initialize_mode_manager();

void update_mode_manager();

OperatingMode get_mode();

void set_mode(OperatingMode mode);

void switch_mode();


// NEW: Retrieve and clear the pending button event.
ButtonEvent get_button_event();


#endif