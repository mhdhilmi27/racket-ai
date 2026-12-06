#include <ArduinoBLE.h>
const char* localName = "Nano33_Device_1";

// Custom 128-bit UUIDs (Service + 2 Characteristics)
BLEService testService("19B10000-E8F2-537E-4F6C-D104768A1214");

// Characteristic 1: Arduino -> PC (4 floats = 16 bytes)
BLECharacteristic toPcChar("19B10001-E8F2-537E-4F6C-D104768A1214", BLERead | BLENotify, 16);

// Characteristic 2: PC -> Arduino (4 floats = 16 bytes)
BLECharacteristic fromPcChar("19B10002-E8F2-537E-4F6C-D104768A1214", BLEWrite, 16);

unsigned long lastSendTime = 0;

void setup() {
  Serial.begin(115200);
  while (!Serial && millis() < 4000); // Wait up to 4s for Serial Monitor

  if (!BLE.begin()) {
    Serial.println("Failed to initialize BLE!");
    while (1);
  }

  // Set advertised name and attach service + characteristics
  BLE.setLocalName(localName);
  BLE.setAdvertisedService(testService);
  testService.addCharacteristic(toPcChar);
  testService.addCharacteristic(fromPcChar);
  BLE.addService(testService);

  // Initialize with zeros and start advertising
  float initData[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  toPcChar.writeValue((uint8_t*)initData, sizeof(initData));

  BLE.advertise();
  Serial.println("Advertising as ");
  Serial.println(localName);
  Serial.println("... Waiting for PC to connect.");
}

void loop() {
  // Check if a Central (your PC) has connected
  BLEDevice central = BLE.central();

  if (central) {
    Serial.print("Connected to PC: ");
    Serial.println(central.address());

    while (central.connected()) {
      // 1. Check if the PC wrote 4 floats to 'fromPcChar'
      if (fromPcChar.written() && fromPcChar.valueLength() == 16) {
        float received[4];
        memcpy(received, fromPcChar.value(), sizeof(received));

        Serial.print("<- Received from PC: [");
        for (int i = 0; i < 4; i++) {
          Serial.print(received[i], 3);
          if (i < 3) Serial.print(", ");
        }
        Serial.println("]");
      }

      // 2. Every 2 seconds, generate 4 random floats and Notify the PC
      if (millis() - lastSendTime >= 2000) {
        lastSendTime = millis();

        float randomFloats[4];
        for (int i = 0; i < 4; i++) {
          randomFloats[i] = random(0, 1000) / 100.0f; // e.g., 0.00 to 9.99
        }

        // Writing to a BLENotify characteristic automatically pushes it to subscribed clients
        toPcChar.writeValue((uint8_t*)randomFloats, sizeof(randomFloats));

        Serial.print("-> Sent to PC:       [");
        for (int i = 0; i < 4; i++) {
          Serial.print(randomFloats[i], 3);
          if (i < 3) Serial.print(", ");
        }
        Serial.println("]");
      }
    }

    Serial.println("PC disconnected. Resuming advertising...");
  }
}