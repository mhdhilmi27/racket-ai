
#include <TinyMLShield.h>
#include <Arduino_LSM9DS1.h>

// ========================================
// CONFIGURATION
// ========================================

const unsigned long CLICK_TIMEOUT = 500;
const unsigned long PREPARATION_TIME = 2000;

// Sampling configuration
const unsigned int SAMPLING_RATE = 100; // Hz
const unsigned long SAMPLING_INTERVAL =
    1000000UL / SAMPLING_RATE; // microseconds

const int NUM_CLASSES = 4;

const char* classes[] = {
    "forehand",
    "backhand",
    "overhead",
    "idle"
};

// ========================================
// GLOBAL VARIABLES
// ========================================

// Class selection
int currentClass = 0;

// Button detection
int clickCount = 0;
unsigned long lastClickTime = 0;

// Recording status
bool recording = false;
bool preparing = false;

unsigned long preparationStartTime = 0;
unsigned long recordingStartTime = 0;

// Sampling control
unsigned long lastSampleTime = 0;
unsigned long sampleCount = 0;

// ========================================
// SETUP
// ========================================

void setup() {

    Serial.begin(115200);

    // Initialize TinyML Shield
    initializeShield();

    // Initialize RGB LED
    pinMode(LEDR, OUTPUT);
    pinMode(LEDG, OUTPUT);
    pinMode(LEDB, OUTPUT);

    updateLED();

    // Initialize IMU
    if (!IMU.begin()) {
        Serial.println("ERROR: IMU initialization failed");

        while (1);
    }

    Serial.println("================================");
    Serial.println("RacketAI Data Collection");
    Serial.println("================================");

    Serial.print("Accelerometer rate (Hz): ");
    Serial.println(IMU.accelerationSampleRate());

    Serial.print("Gyroscope rate (Hz): ");
    Serial.println(IMU.gyroscopeSampleRate());

    Serial.print("Target sampling rate (Hz): ");
    Serial.println(SAMPLING_RATE);

    Serial.print("Sampling interval (us): ");
    Serial.println(SAMPLING_INTERVAL);

    printStatus();
}

// ========================================
// MAIN LOOP
// ========================================

void loop() {

    handleButton();
    handlePreparation();
    handleIMU();
}

// ========================================
// BUTTON HANDLER
// ========================================

void handleButton() {

    if (readShieldButton()) {

        if (recording) {

            stopRecording();
            clickCount = 0;
            return;

        } else if (preparing) {

            cancelRecording();
            clickCount = 0;
            return;

        } else {

            clickCount++;
            lastClickTime = millis();
        }
    }

    // Wait until the click window expires
    if (!recording && !preparing &&
        clickCount > 0 &&
        millis() - lastClickTime >= CLICK_TIMEOUT) {

        if (clickCount == 1) {

            // Single click: start recording
            prepareRecording();

        } else if (clickCount == 2) {

            // Double click: change class
            changeClass();

        }

        clickCount = 0;
    }
}

// ========================================
// CLASS SELECTION
// ========================================

void changeClass() {

    currentClass = (currentClass + 1) % NUM_CLASSES;

    updateLED();

    Serial.println("CLASS CHANGED");

    printStatus();
}

// ========================================
// PREPARE RECORDING
// ========================================

void prepareRecording() {

    preparing = true;
    preparationStartTime = millis();

    updateLED();

    Serial.println("PREPARING");

    Serial.print("Current class: ");
    Serial.println(classes[currentClass]);

    Serial.print("Recording starts in ");
    Serial.print(PREPARATION_TIME / 1000.0);
    Serial.println(" seconds");
}

// ========================================
// PREPARATION HANDLER
// ========================================

void handlePreparation() {

    if (preparing &&
        millis() - preparationStartTime >= PREPARATION_TIME) {

        startRecording();
    }
}

// ========================================
// START RECORDING
// ========================================

void startRecording() {

    preparing = false;
    recording = true;

    sampleCount = 0;

    updateLED();

    Serial.println("START RECORDING");

    printStatus();

    Serial.println(
        "timestamp_ms,ax,ay,az,gx,gy,gz,label"
    );

    // Reset recording and sampling timers
    recordingStartTime = millis();
    lastSampleTime = micros();
}

// ========================================
// STOP RECORDING
// ========================================

void stopRecording() {

    recording = false;

    unsigned long duration =
        millis() - recordingStartTime;

    float actualSamplingRate = 0.0f;

    // Calculate actual sampling rate
    if (duration > 0) {

        actualSamplingRate =
            sampleCount * 1000.0f / duration;
    }

    updateLED();

    Serial.println("STOP RECORDING");

    Serial.print("Total samples: ");
    Serial.println(sampleCount);

    Serial.print("Duration (ms): ");
    Serial.println(duration);

    Serial.print("Target sampling rate (Hz): ");
    Serial.println(SAMPLING_RATE);

    Serial.print("Actual sampling rate (Hz): ");
    Serial.println(actualSamplingRate, 2);

    printStatus();
}

// ========================================
// CANCEL RECORDING
// ========================================

void cancelRecording() {

    preparing = false;

    updateLED();

    Serial.println("RECORDING CANCELLED");

    printStatus();
}

// ========================================
// IMU DATA ACQUISITION
// ========================================

void handleIMU() {

    unsigned long currentTime = micros();

    // Check sampling interval
    if (currentTime - lastSampleTime < SAMPLING_INTERVAL) {

        return;
    }

    float ax, ay, az;
    float gx, gy, gz;

    // Check if new sensor data is available
    if (IMU.accelerationAvailable() &&
        IMU.gyroscopeAvailable()) {

        // Update sampling timestamp
        lastSampleTime = currentTime;

        IMU.readAcceleration(ax, ay, az);
        IMU.readGyroscope(gx, gy, gz);

        // Only transmit during recording
        if (!recording) {

            return;
        }

        unsigned long timestamp =
            millis() - recordingStartTime;

        Serial.print(timestamp);
        Serial.print(",");

        Serial.print(ax, 6);
        Serial.print(",");
        Serial.print(ay, 6);
        Serial.print(",");
        Serial.print(az, 6);
        Serial.print(",");

        Serial.print(gx, 6);
        Serial.print(",");
        Serial.print(gy, 6);
        Serial.print(",");
        Serial.print(gz, 6);
        Serial.print(",");

        Serial.println(currentClass);

        sampleCount++;
    }
}

// ========================================
// RGB LED CONTROL
// ========================================

void updateLED() {

    // Turn off all LEDs
    digitalWrite(LEDR, HIGH);
    digitalWrite(LEDG, HIGH);
    digitalWrite(LEDB, HIGH);

    if (recording) {

        // Yellow: recording
        digitalWrite(LEDR, LOW);
        digitalWrite(LEDG, LOW);

    } else if (preparing) {

        // Purple: preparation
        digitalWrite(LEDR, LOW);
        digitalWrite(LEDB, LOW);

    } else {

        switch (currentClass) {

            case 0:
                // Red: forehand
                digitalWrite(LEDR, LOW);
                break;

            case 1:
                // Green: backhand
                digitalWrite(LEDG, LOW);
                break;

            case 2:
                // Blue: overhead
                digitalWrite(LEDB, LOW);
                break;
            case 3:
            // White: idle
            digitalWrite(LEDR, LOW);
            digitalWrite(LEDG, LOW);
            digitalWrite(LEDB, LOW);
            break;
        }
    }
}

// ========================================
// PRINT STATUS
// ========================================

void printStatus() {

    Serial.print("Current class: ");
    Serial.println(classes[currentClass]);

    Serial.print("Class ID: ");
    Serial.println(currentClass);

    Serial.print("Status: ");

    if (recording) {
        Serial.println("RECORDING");
    } else if (preparing) {
        Serial.println("PREPARING");
    } else {
        Serial.println("STANDBY");
    }

    Serial.println("------------------------");
}
