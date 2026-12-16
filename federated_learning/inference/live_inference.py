"""Display only readable stroke predictions from an Arduino running live inference."""

import argparse
import sys

import serial
from serial.tools import list_ports


def find_port():
    candidates = [
        port.device
        for port in list_ports.comports()
        if port.vid in (0x2341, 0x2A03)
        or "arduino" in " ".join(
            (port.description or "", port.manufacturer or "", port.product or "")
        ).lower()
    ]
    if len(candidates) != 1:
        raise ValueError(
            f"Expected one Arduino, found {candidates}. "
            "Connect your board or select its port with --port."
        )
    return candidates[0]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Show only Stroke: lines from live Arduino inference.",
        epilog=(
            "Close Serial Monitor and screen first. Enter live inference with "
            "three Shield button clicks (white LED). Press Ctrl+C to exit."
        ),
    )
    parser.add_argument(
        "--port", help="Serial port, e.g. /dev/cu.usbmodem1101 (default: auto-detect)"
    )
    args = parser.parse_args(argv)

    try:
        port_name = args.port or find_port()
        with serial.Serial(port_name, 115200, timeout=1) as port:
            pending = bytearray()
            while True:
                pending.extend(port.readline())
                if not pending.endswith(b"\n"):
                    continue
                line = pending.decode("utf-8", errors="replace").strip()
                pending.clear()
                if line.startswith("Stroke:"):
                    print(line, flush=True)
    except KeyboardInterrupt:
        return 0
    except (ValueError, serial.SerialException, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
