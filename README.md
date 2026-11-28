# RacketAI

## Project Description

RacketAI is a Machine Learning for IoT project focused on badminton stroke recognition using IMU data from an Arduino Nano 33 BLE Sense with the TinyML Shield. The system collects three-axis accelerometer and three-axis gyroscope measurements for machine learning. The project explores TinyML, federated learning, and, if feasible, continual learning.

The initial dataset consists of three stroke classes and one stand for idle(no stroke performing):

| Class ID | Stroke   |
|----------|----------|
| 0        | Forehand |
| 1        | Backhand |
| 2        | Overhead |
| 3        | Idle     |

## How to Collect Data

### 1. Set up the Python environment

Open a terminal in the repository root. Activate your existing ML IoT Python environment or create a new virtual environment:

```bash
python -m venv .venv
```

Activate the environment on macOS/Linux:

```bash
source .venv/bin/activate
```

On Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

### 2. Install the dependencies

```bash
python -m pip install -r requirements.txt
```

### 3. Upload the Arduino firmware

Open `data_collection/data_collector/data_collector.ino` in Arduino IDE. Select the correct board and serial port, compile the sketch, and upload it to the Arduino.

The firmware uses the `Harvard_TinyMLx` and `Arduino_LSM9DS1` libraries. Install them through Arduino Library Manager if needed. The latter is for the original Nano 33 BLE Sense; Rev2 requires the appropriate IMU library and firmware adjustment.

### 4. Configure the data collector

Open `data_collection/collect_data.py` and change `PLAYER_ID` to your name or unique participant ID:

```python
PLAYER_ID = "your_name"
```

This identifies the participant who collected each recording, which is important for federated learning. The stroke class is selected using the shield button.

Also check that `PORT` matches your Arduino's serial port (for example, `/dev/cu.usbmodem1101` on macOS or `COM3` on Windows).

### 5. Understand the LED indicators

| LED color | Meaning                        |
|-----------|--------------------------------|
| 🔴 Red    | Forehand selected              |
| 🟢 Green  | Backhand selected              |
| 🔵 Blue   | Overhead selected              |
| ⚪ White  | Idle selected                  |
| 🟣 Purple | Preparation period (2 seconds) |
| 🟡 Yellow | Recording in progress          |

### 6. Run the data collector

Close Arduino Serial Monitor and Serial Plotter before running the Python script. Only one application should read the serial port at a time.

From the repository root:

```bash
python -u data_collection/collect_data.py
```

Alternatively, from inside `data_collection/`:

```bash
python -u collect_data.py
```

The Arduino reads the IMU and transmits measurements over USB serial. Python receives the measurements and writes them to CSV files, offloading file storage and management from the Arduino.

### 7. Select the stroke class

Double-click the TinyML Shield button to cycle through Forehand, Backhand, Overhead, and Idle. Check the RGB LED and the Python terminal to confirm the selected class.

### 8. Start a recording

Single-click the button to start. The LED turns purple during the two-second preparation period. Hold the racket still and get ready.

### 9. Perform one stroke

Wait until the LED turns **yellow** before performing the stroke.

Start from a stationary position, perform **one stroke only**, and return to a stationary position. Keep the sensor mounting position and orientation consistent across recordings.

### 10. Stop the recording

Single-click the button again after completing the stroke. The LED returns to the selected class color, and Python closes the CSV file. Check the terminal for the number of samples saved and the file path.

Repeat the procedure for each stroke. Each CSV file should contain only one stroke, with a short stationary period before and after it.

### 11. Example of a good recording

The following example shows a forehand recording with a stationary period at the beginning, a clear stroke movement in the middle, and a return to a relatively stationary state at the end.

![Example forehand IMU recording](docs/images/forehand-example.png)

### 12. Visualize the recorded data

Open `IMU_data_visualization.ipynb` in VS Code or Jupyter Notebook and select the correct Python environment as the kernel. Run the setup and function-definition cells, then call:

```python
plot_imu("forehand", 0)
```

The first argument is the stroke class (`forehand`, `backhand`, or `overhead`). The second argument is the zero-based file index, with CSV files sorted by filename. Index `0` selects the first file, `1` the second, and so on.

The notebook plots the three accelerometer axes and three gyroscope axes against time, with the filename in the figure title. Use it to check that each recording contains one complete stroke and stationary periods before and after the movement.
