#include "fl_ble.h"

#define NUM_PARAMS 100
float model_weights[NUM_PARAMS];

unsigned long epochStartTime = 0;
int currentEpoch = 1;
bool epochRunning = false;

void setup() {
  Serial.begin(115200);
  while (!Serial && millis() < 3000);

  // Initialize dummy weights (Board 1 starts at 1.0, Board 2 starts at 3.0)
  for (int i = 0; i < NUM_PARAMS; i++) {
    model_weights[i] = 1.0f; // Change to 3.0f on Board 2 to see FedAvg produce 2.0f!
  }

  // Change to "RacketFL_02" on the second Arduino
  fl_ble_init("RacketFL_01", model_weights, NUM_PARAMS);
  Serial.println("Advertising... Waiting for PC coordinator to connect.");
}

void loop() {
  fl_ble_poll();

  // Only train when BLE is connected and NOT waiting for global weight sync
  if (BLE.connected() && !fl_ble_is_busy()) {
    if (!epochRunning) {
      epochRunning = true;
      epochStartTime = millis();
      Serial.print("Epoch ");
      Serial.print(currentEpoch);
      Serial.println(": Training locally...");
    }

    //Add your local training code here (e.g., update model_weights based on local data)
    delay(3000);
    if (millis() - epochStartTime >= 3000) {
      epochRunning = false;
      uint32_t samples_trained = 20;

      Serial.print("Epoch ");
      Serial.print(currentEpoch);
      Serial.println(" finished -> Notifying PC!");

      // Trigger BLE upload & pause until global weights return
      fl_ble_notify_epoch_ready(samples_trained);
    }
  }

  // Triggered when PC finishes FedAvg across both devices and commits new weights
  if (fl_ble_has_new_global_weights()) {
    Serial.print("<- Global weights received for Epoch ");
    Serial.print(currentEpoch);
    Serial.print("! weight[0] = ");
    Serial.println(model_weights[0], 4);
    currentEpoch++;
  }
}