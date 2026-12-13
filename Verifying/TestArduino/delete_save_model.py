import argparse
import struct
import time

import serial
from serial.tools import list_ports


# ============================================================
# 1. Protocol configuration
# ============================================================

BAUD_RATE = 115200

MAGIC_NUMBER = 0x52414943

ERASE_MODEL = 0x0A

CHUNK_ACK = b"\x06"

HEADER_FORMAT = "<IBIHII"

HEADER_SIZE = struct.calcsize(HEADER_FORMAT)

SERIAL_TIMEOUT = 30

STARTUP_DELAY = 3


# ============================================================
# 2. Automatically detect Arduino port
# ============================================================

def detect_arduino_port():

    candidates = []

    for port in list_ports.comports():

        description = (port.description or "").lower()

        manufacturer = (port.manufacturer or "").lower()

        if (
            "arduino" in description
            or "arduino" in manufacturer
            or port.vid in (0x2341, 0x2A03)
        ):
            candidates.append(port.device)

    if len(candidates) == 0:
        raise RuntimeError(
            "No Arduino detected. Specify --port manually."
        )

    if len(candidates) > 1:
        raise RuntimeError(
            f"Multiple Arduino devices detected: {candidates}. "
            "Specify --port manually."
        )

    return candidates[0]


# ============================================================
# 3. Build ERASE_MODEL command
# ============================================================

def build_erase_packet():

    # Header structure:
    #
    # magic          uint32   4 bytes
    # command        uint8    1 byte
    # batch_id       uint32   4 bytes
    # batch_size     uint16   2 bytes
    # payload_length uint32   4 bytes
    # crc            uint32   4 bytes
    #
    # Total: 19 bytes

    packet = struct.pack(
        HEADER_FORMAT,
        MAGIC_NUMBER,
        ERASE_MODEL,
        0,          # Batch ID
        0,          # Batch size
        0,          # Payload length
        0           # CRC
    )

    assert len(packet) == 19

    return packet


# ============================================================
# 4. Wait for command acknowledgement
# ============================================================

def wait_for_ack(device):

    response = device.read(1)

    if response == CHUNK_ACK:
        return

    if not response:
        raise TimeoutError(
            "No ACK received. Check that the Arduino "
            "is in on-device learning mode (purple LED)."
        )

    # Read error message returned by Arduino.
    message = (
        response + device.readline()
    ).decode(
        "utf-8",
        errors="replace"
    ).strip()

    raise RuntimeError(
        f"Arduino rejected command: {message}"
    )


# ============================================================
# 5. Delete stored model
# ============================================================

def erase_model(device):

    packet = build_erase_packet()

    print("Sending ERASE_MODEL command...")

    written = device.write(packet)

    device.flush()

    if written != len(packet):
        raise RuntimeError(
            "Incomplete command transmission."
        )

    wait_for_ack(device)

    print("Command acknowledged.")
    print()
    print("Arduino response:")
    print("-" * 50)

    deadline = time.monotonic() + SERIAL_TIMEOUT

    while time.monotonic() < deadline:

        response = device.readline()

        if not response:
            continue

        message = response.decode(
            "utf-8",
            errors="replace"
        ).strip()

        if not message:
            continue

        print(message)

        # Final application-level confirmation.
        if message == "ERASE_MODEL_OK":
            return

        # Explicit firmware error.
        if message.startswith("ERROR"):
            raise RuntimeError(message)

    raise TimeoutError(
        "No final ERASE_MODEL_OK response received. "
        "Model deletion status is uncertain."
    )


# ============================================================
# 6. Main program
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Delete the trained model from Arduino flash."
    )

    parser.add_argument(
        "--port",
        type=str,
        default=None,
        help="Arduino serial port, e.g. COM5"
    )

    args = parser.parse_args()

    port = args.port or detect_arduino_port()

    print("=" * 50)
    print("RacketAI - Delete Stored Model")
    print("=" * 50)
    print(f"Serial port: {port}")
    print(f"Baud rate:   {BAUD_RATE}")
    print()

    print("The saved model and normalization parameters")
    print("will be deleted from Arduino flash.")
    print("The firmware will remain unchanged.")
    print()

    confirmation = input(
        "Type DELETE to confirm: "
    ).strip()

    if confirmation != "DELETE":
        print("Operation cancelled.")
        return

    try:

        with serial.Serial(
            port=port,
            baudrate=BAUD_RATE,
            timeout=1,
            write_timeout=SERIAL_TIMEOUT
        ) as device:

            time.sleep(STARTUP_DELAY)

            device.reset_input_buffer()

            erase_model(device)

            print("-" * 50)
            print()
            print("Model deleted successfully.")
            print("Active CNN model has been invalidated.")
            print("A new model must be initialized before inference.")

    except (
        serial.SerialException,
        RuntimeError,
        TimeoutError
    ) as error:

        print()
        print(f"Deletion failed: {error}")

        raise SystemExit(1)


if __name__ == "__main__":
    main()