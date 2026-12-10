#ifndef FL_BLE_H
#define FL_BLE_H

#include <ArduinoBLE.h>
#include <stddef.h>
#include <stdint.h>

// Initialize BLE peripheral and bind to the model's flat float weight array
void fl_ble_init(const char* device_name,
                 float* weights_buf,
                 size_t num_weights);

// Call continuously in loop() to service BLE radio events
void fl_ble_poll();

// Called by training code at the end of an epoch:
// Locks weights, computes CRC-32, and notifies the PC that this board is ready
void fl_ble_notify_epoch_ready(uint32_t samples_in_epoch);

// Returns true while waiting for the PC to pull weights and return the global average
bool fl_ble_is_busy();

// Returns true once new global weights from the PC have been verified and committed
bool fl_ble_has_new_global_weights();

#endif