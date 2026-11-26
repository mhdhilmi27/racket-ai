import serial

PORT = "/dev/cu.usbmodem1101"
BAUD_RATE = 115200

print("Connecting to Arduino...", flush=True)

ser = serial.Serial(
    PORT,
    BAUD_RATE,
    timeout=1
)

print("Connected successfully!", flush=True)
print("Waiting for data...", flush=True)

try:
    while True:

        line = ser.readline().decode(
            "utf-8",
            errors="ignore"
        ).strip()

        if line:
            print(line, flush=True)

except KeyboardInterrupt:
    print("Disconnected")

finally:
    ser.close()