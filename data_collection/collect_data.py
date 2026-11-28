
import serial
import csv

from pathlib import Path
from datetime import datetime
import serial
import serial.tools.list_ports
# ========================================
# CONFIGURATION
# ========================================
def find_arduino_port():

    ports = serial.tools.list_ports.comports()

    for port in ports:

        if port.vid == 0x2341:
            return port.device

    raise RuntimeError("Arduino not found. Please connect your board.")

PORT = find_arduino_port()
BAUD_RATE = 115200

PLAYER_ID = "player01"

DEBUG = True

CLASSES = [
    "forehand",
    "backhand",
    "overhead",
    "idle"
]

HEADER = "timestamp_ms,ax,ay,az,gx,gy,gz,label"

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "raw"

# ========================================
# GLOBAL VARIABLES
# ========================================

recording = False
current_class = None

csv_file = None
csv_writer = None

sample_count = 0
invalid_samples = 0
filepath = None

# ========================================
# DATA DIRECTORY
# ========================================

for class_name in CLASSES:
    (DATA_DIR / class_name).mkdir(
        parents=True,
        exist_ok=True
    )

# ========================================
# SERIAL CONNECTION
# ========================================

print("================================")
print("RacketAI Data Collection")
print("================================")
print(f"Player: {PLAYER_ID}")
print(f"Data directory: {DATA_DIR}")
print(f"Connecting to: {PORT}", flush=True)

try:
    ser = serial.Serial(
        PORT,
        BAUD_RATE,
        timeout=1
    )

except serial.SerialException as error:
    print(f"Connection failed: {error}")
    raise SystemExit(1)

print("Connected successfully!", flush=True)
print("Waiting for Arduino...", flush=True)

# ========================================
# START RECORDING
# ========================================

def start_recording():

    global recording
    global csv_file, csv_writer
    global sample_count, filepath
    global invalid_samples

    if current_class not in CLASSES:
        print(f"ERROR: Invalid class: {current_class}")
        return

    if csv_file is not None:
        stop_recording()

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    filename = f"{PLAYER_ID}_{timestamp}.csv"

    filepath = DATA_DIR / current_class / filename

    csv_file = open(filepath, "w", newline="")
    csv_writer = csv.writer(csv_file)

    csv_writer.writerow(HEADER.split(","))
    csv_file.flush()

    sample_count = 0
    invalid_samples = 0
    recording = True

    print("\n================================")
    print(f"START RECORDING: {current_class}")
    print(f"Writing to: {filepath}")
    print("================================", flush=True)

# ========================================
# STOP RECORDING
# ========================================

def stop_recording():

    global recording
    global csv_file, csv_writer

    recording = False

    if csv_file is not None:

        csv_file.close()

        csv_file = None
        csv_writer = None

        print("\n================================")
        print("STOP RECORDING")
        print(f"Samples saved: {sample_count}")
        print(f"Invalid samples: {invalid_samples}")
        print(f"Saved to: {filepath}")
        print("================================", flush=True)

# ========================================
# SAVE IMU DATA
# ========================================

def save_sample(line):

    global sample_count
    global invalid_samples

    values = line.split(",")

    if len(values) != 8:

        invalid_samples += 1

        if DEBUG:
            print(f"Invalid format: {line}")

        return

    try:

        int(values[0])

        for value in values[1:7]:
            float(value)

        label = int(values[7])

    except ValueError:

        invalid_samples += 1

        if DEBUG:
            print(f"Invalid values: {line}")

        return

    # Verify class label
    if label != CLASSES.index(current_class):

        invalid_samples += 1

        if DEBUG:
            print(f"Incorrect label: {label}")

        return

    # Write sample to CSV
    csv_writer.writerow(values)

    sample_count += 1

    # Flush periodically
    if sample_count % 100 == 0:

        csv_file.flush()

        if DEBUG:
            print(f"Samples collected: {sample_count}",
                  flush=True)

# ========================================
# MAIN LOOP
# ========================================

try:

    while True:

        line = ser.readline().decode(
            "utf-8",
            errors="ignore"
        ).strip()

        if not line:
            continue

        # Detect selected class
        if line.startswith("Current class:"):

            selected = line.split(":", 1)[1].strip()

            if selected in CLASSES:

                if not recording:
                    current_class = selected

                print(f"Current class: {current_class}",
                      flush=True)

        # Start signal received
        elif line == "START RECORDING":

            if recording:
                stop_recording()

            print("Start signal received", flush=True)

        # CSV header indicates start of IMU data
        elif line == HEADER:

            print("CSV header received", flush=True)

            start_recording()

        # Stop signal received
        elif line == "STOP RECORDING":

            stop_recording()

        # Save IMU samples
        elif recording:

            save_sample(line)

        # Display Arduino status messages
        else:

            print(line, flush=True)

except KeyboardInterrupt:

    print("\nExiting RacketAI...")

except serial.SerialException as error:

    print(f"\nSerial connection error: {error}")

finally:

    if csv_file is not None:

        print("WARNING: Recording interrupted")
        stop_recording()

    ser.close()

    print("Serial connection closed.")
