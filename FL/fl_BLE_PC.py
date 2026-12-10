import argparse
import asyncio
from contextlib import AsyncExitStack
import struct
import time
import zlib

from bleak import BleakClient, BleakScanner
import numpy as np


# ============================================================
# BLE GATT Configuration (matches fl_ble.cpp)
# ============================================================

DEVICE_PREFIX = "RacketFL_"
CHUNK_DATA_BYTES = 192  # 48 float32 weights per chunk (24 chunks for 1,148 params)

CTRL_UUID = "19B10001-E8F2-537E-4F6C-D104768A1214"
UPLOAD_UUID = "19B10002-E8F2-537E-4F6C-D104768A1214"
DOWNLOAD_UUID = "19B10003-E8F2-537E-4F6C-D104768A1214"

CMD_REQUEST_CHUNK = 0x02
CMD_BEGIN_DOWNLOAD = 0x03
CMD_COMMIT_DOWNLOAD = 0x04

STATUS_EPOCH_READY = 0x01
STATUS_DOWNLOAD_READY = 0x02
STATUS_COMMITTED = 0x03
STATUS_CRC_ERROR = 0xFF


class BoardSession:
    """Manages one persistent BLE connection and its dedicated notification queues."""

    def __init__(self, device):
        self.device = device
        self.name = device.name
        self.client = BleakClient(device)
        self.ctrl_q = asyncio.Queue()
        self.chunk_q = asyncio.Queue()

    def _on_ctrl_notify(self, _, data: bytearray):
        # Genuine Arduino status packets are always 16B; discard 1/3/9B Windows write-echoes
        if len(data) == 16:
            self.ctrl_q.put_nowait(bytes(data))

    async def start_notifications(self):
        await self.client.start_notify(CTRL_UUID, self._on_ctrl_notify)
        await self.client.start_notify(
            UPLOAD_UUID, lambda _, data: self.chunk_q.put_nowait(bytes(data))
        )

    async def _wait_for_status(self, expected_status: int, timeout: float = 30.0) -> bytes:
        deadline = asyncio.get_running_loop().time() + timeout
        while True:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise TimeoutError(
                    f"[{self.name}] Timed out waiting for status {expected_status:#x}"
                )
            pkt = await asyncio.wait_for(self.ctrl_q.get(), timeout=remaining)
            status = pkt[0]
            if status == expected_status:
                return pkt
            if status == STATUS_CRC_ERROR:
                _, _, _, val1, val2 = struct.unpack("<BBHII", pkt[:12])
                raise RuntimeError(
                    f"[{self.name}] Board reported CRC/size error: val1={val1:#x}, val2={val2:#x}"
                )

    async def wait_and_pull_epoch_weights(self, wait_timeout: float = 300.0):
        """Waits for STATUS_EPOCH_READY from this board, then pulls and verifies all chunks."""
        st_pkt = None
        while not self.ctrl_q.empty():
            pkt = self.ctrl_q.get_nowait()
            if pkt[0] == STATUS_EPOCH_READY:
                st_pkt = pkt
                break

        if st_pkt is None:
            current_ctrl = bytes(await self.client.read_gatt_char(CTRL_UUID))
            if len(current_ctrl) == 16 and current_ctrl[0] == STATUS_EPOCH_READY:
                st_pkt = current_ctrl

        if st_pkt is None:
            st_pkt = await self._wait_for_status(STATUS_EPOCH_READY, timeout=wait_timeout)

        _, _, total_chunks, n_samples, expected_crc = struct.unpack("<BBHII", st_pkt[:12])
        print(
            f"  [!] {self.name} notified Epoch Ready ({n_samples} samples). "
            f"Pulling {total_chunks} chunks..."
        )

        raw_buffer = bytearray()
        for idx in range(total_chunks):
            req = struct.pack("<BH", CMD_REQUEST_CHUNK, idx)
            await self.client.write_gatt_char(CTRL_UUID, req, response=True)
            pkt = await asyncio.wait_for(self.chunk_q.get(), timeout=5.0)

            rx_idx, data_len = struct.unpack("<HH", pkt[:4])
            if rx_idx != idx:
                raise RuntimeError(
                    f"[{self.name}] Chunk out of order: expected {idx}, got {rx_idx}"
                )
            raw_buffer.extend(pkt[4 : 4 + data_len])

        actual_crc = zlib.crc32(raw_buffer) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise RuntimeError(
                f"[{self.name}] Upload CRC mismatch: {actual_crc:#x} != {expected_crc:#x}"
            )

        weights = np.frombuffer(raw_buffer, dtype="<f4").copy()
        print(f"  <- [{self.name}] Upload verified (weight[0] = {weights[0]:.6f})")
        return n_samples, weights

    async def push_global_weights(self, global_weights: np.ndarray):
        """Writes averaged global weights back to this board and commits via CRC-32."""
        raw_bytes = global_weights.astype("<f4").tobytes()
        total_bytes = len(raw_bytes)
        crc = zlib.crc32(raw_bytes) & 0xFFFFFFFF

        begin_pkt = struct.pack("<BII", CMD_BEGIN_DOWNLOAD, total_bytes, crc)
        await self.client.write_gatt_char(CTRL_UUID, begin_pkt, response=True)
        await self._wait_for_status(STATUS_DOWNLOAD_READY, timeout=5.0)

        total_chunks = (total_bytes + CHUNK_DATA_BYTES - 1) // CHUNK_DATA_BYTES
        for idx in range(total_chunks):
            offset = idx * CHUNK_DATA_BYTES
            chunk = raw_bytes[offset : offset + CHUNK_DATA_BYTES]
            pkt = struct.pack("<HH", idx, len(chunk)) + chunk
            await self.client.write_gatt_char(DOWNLOAD_UUID, pkt, response=True)

        await self.client.write_gatt_char(
            CTRL_UUID, bytes([CMD_COMMIT_DOWNLOAD]), response=True
        )
        await self._wait_for_status(STATUS_COMMITTED, timeout=5.0)
        print(f"  -> [{self.name}] Global weights committed (weight[0] = {global_weights[0]:.6f})")


async def main(expected_devices: int, num_epochs: int, save_path: str | None):
    print(f"Scanning for {expected_devices} '{DEVICE_PREFIX}*' BLE peripherals...")
    found_devices = {}
    while len(found_devices) < expected_devices:
        discovered = await BleakScanner.discover(timeout=3.0)
        for d in discovered:
            if d.name and d.name.startswith(DEVICE_PREFIX) and d.address not in found_devices:
                found_devices[d.address] = d
                print(f"  Found: {d.name} ({d.address})")

    async with AsyncExitStack() as stack:
        sessions = []
        for dev in sorted(found_devices.values(), key=lambda x: x.name):
            session = BoardSession(dev)
            await stack.enter_async_context(session.client)
            await session.start_notifications()
            sessions.append(session)
            print(f"Connected & subscribed to {session.name}")

        global_weights = None
        for epoch in range(1, num_epochs + 1):
            print(f"\n=== BLE FedAvg Epoch {epoch}/{num_epochs}: Waiting for {len(sessions)} boards ===")
            t0 = time.perf_counter()

            # Barrier: wait for all boards to finish local Serial training and upload weights
            results = await asyncio.gather(
                *(s.wait_and_pull_epoch_weights() for s in sessions)
            )

            total_samples = sum(n for n, _ in results)
            global_weights = sum((n / total_samples) * w for n, w in results).astype(np.float32)
            print(
                f"  [*] FedAvg computed across {total_samples} total samples "
                f"(global weight[0] = {global_weights[0]:.6f})"
            )

            # Broadcast global weights back to all boards
            await asyncio.gather(
                *(s.push_global_weights(global_weights) for s in sessions)
            )

            dt = time.perf_counter() - t0
            print(f"  [*] Epoch {epoch} BLE sync finished in {dt:.2f}s")

            # Give Arduinos time to apply global weights and flush GLOBAL_WEIGHTS_APPLIED over Serial
            await asyncio.sleep(1.0)

        if save_path and global_weights is not None:
            np.save(save_path, global_weights)
            print(f"\nSaved final global weights to '{save_path}'.")

        print("All Federated Learning BLE rounds complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Standalone BLE FedAvg Coordinator")
    parser.add_argument("--devices", type=int, default=2, help="Number of RacketFL boards")
    parser.add_argument("--epochs", type=int, default=5, help="Number of FL epochs")
    parser.add_argument("--save", type=str, default="global_weights.npy", help="Output .npy path")
    args = parser.parse_args()
    asyncio.run(main(args.devices, args.epochs, args.save))