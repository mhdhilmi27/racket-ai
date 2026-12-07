import asyncio
import struct
from bleak import BleakClient, BleakScanner

DEVICE_NAME = "Nano33_Device_1"
TO_PC_UUID = "19B10001-E8F2-537E-4F6C-D104768A1214"
FROM_PC_UUID = "19B10002-E8F2-537E-4F6C-D104768A1214"


async def main():
  print(f"1. Scanning for '{DEVICE_NAME}'...")
  device = await BleakScanner.find_device_by_name(DEVICE_NAME, timeout=10.0,)
  if device is None:
    print("Device not found. Check that the Arduino is powered and advertising.")
    return

  print(f"2. Found {device.name} ({device.address}). Connecting...")
  async with BleakClient(device) as client:
    print("3. Connected! Subscribing to notifications...")

    # Queue to pass incoming BLE bytes from the callback into our async loop
    rx_queue = asyncio.Queue()

    def on_notify(sender, data: bytearray):
      rx_queue.put_nowait(bytes(data))

    await client.start_notify(TO_PC_UUID, on_notify)

    # Receive 3 notifications of 4 random floats from the Arduino
    latest_floats = None
    for packet_num in range(1, 4):
      raw_bytes = await asyncio.wait_for(rx_queue.get(), timeout=5.0)
      # '<4f' = little-endian, 4 IEEE-754 float32 values (16 bytes total)
      latest_floats = struct.unpack("<4f", raw_bytes)
      print(
          f"   <- Packet {packet_num} from Arduino:"
          f" {[round(x, 3) for x in latest_floats]}"
      )

    # Modify the numbers on the PC (simulating FedAvg aggregation) and send back
    modified_floats = [x * 10.0 for x in latest_floats]
    tx_bytes = struct.pack("<4f", *modified_floats)

    print(
        "4. Writing modified floats back to Arduino:"
        f" {[round(x, 3) for x in modified_floats]}"
    )
    await client.write_gatt_char(FROM_PC_UUID, tx_bytes, response=True)

    await client.stop_notify(TO_PC_UUID)
    print("5. Done! Disconnecting cleanly.")


if __name__ == "__main__":
  while(True):
    asyncio.run(main())
    delay = input("Press Enter to run again, or type 'exit' to quit: ")
    if delay.lower() == "exit":
      break