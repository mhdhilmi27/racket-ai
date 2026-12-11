#ifndef LIVE_INFERENCE_H
#define LIVE_INFERENCE_H

#include <Arduino.h>


// ============================================================
// 1. Classification configuration
// ============================================================

// Minimum confidence required for stroke indication
constexpr float CONFIDENCE_THRESHOLD = 0.85f;


// Class arrangement:
//
// 0: Forehand
// 1: Backhand
// 2: Overhead
// 3: Idle

constexpr int IDLE_CLASS = 3;


// ============================================================
// 2. LED configuration
// ============================================================

// Hold detected stroke color for 3 seconds
constexpr uint32_t LED_HOLD_TIME_MS = 3000;


// ============================================================
// 3. Debugging configuration
// ============================================================

// Print completed stroke information over USB
constexpr bool PRINT_STROKE_EVENT = true;


// ============================================================
// 4. Public interfaces
// ============================================================

void start_live_inference();

void stop_live_inference();

void process_live_inference(
    const float* mean,
    const float* inv_std
);


#endif