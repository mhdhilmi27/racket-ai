#ifndef MODE_MANAGER_H
#define MODE_MANAGER_H

#include <Arduino.h>

enum class OperatingMode : uint8_t
{
    DATA_COLLECTION = 0,
    ON_DEVICE_LEARNING = 1,
    LIVE_INFERENCE = 2
};

void initialize_mode_manager();

void update_mode_manager();

OperatingMode get_mode();

void set_mode(OperatingMode mode);

void switch_mode();

#endif