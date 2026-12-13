# RacketAI – Arduino Operating Modes

## 1. Overview

RacketAI supports three operating modes on the Arduino Nano 33 BLE Sense:

- Data Collection
- On-device Learning
- Live Inference

The firmware uses the custom CppCNN framework to perform CNN training and inference directly on the Arduino.

Users can train their own models, deploy existing pre-trained models, recognize badminton strokes in real time, and personalize their models through continual learning (CL).

Once a trained model has been saved in the Arduino's internal flash memory, live inference, data collection and continual learning can operate independently without a PC or Bluetooth connection.

For environment setup, Arduino library installation, linker script configuration and firmware installation, see the [main README](../../README.md).

---

## 2. Getting Started

Before using Live Inference or Continual Learning, a trained CNN model must be available on the Arduino.

RacketAI provides three approaches to obtaining an initial trained model.

| Approach | Required scripts | Description |
|---|---|---|
| Solo on-device training | `export_data.py`, `train_arduino.py` | Train a CNN independently on one Arduino |
| Federated learning | `export_data.py`, `train_arduino_fl.py`, `fl_BLE_PC.py` | Train a shared CNN using multiple Arduino boards |
| Load a pre-trained model | `load_trained_model.py` | Skip dataset preparation and initial training |

### 2.1 Export the Training Data

Before performing solo on-device training or federated learning, prepare and export the IMU dataset using:

```bash
python export_data.py
```

Run the command from the script's containing directory.

If you want to collect your own badminton stroke recordings, see [data_collector/README.md](../../data_collector/README.md).

The dataset export procedure prepares:

- IMU observation windows with dimensions (200, 6).
- Training, validation and test datasets.
- Corresponding class labels.
- Normalization mean and variance.
- Initial CNN weights.

For solo training, prepare the dataset for the selected player or players.

For federated learning, prepare the individual datasets for all participating players.

The Arduino receives raw IMU windows through USB and performs normalization internally using the exported normalization parameters.

Re-export the datasets whenever the original recordings or dataset configuration changes.

> If you only want to use an existing pre-trained model, skip this step and proceed directly to Section 2.4.

### 2.2 Solo On-device Training

If you want to train your own model using a single Arduino, first export the training data using `export_data.py`, then use:

```text
train_arduino.py
```

The PC transfers training samples to the Arduino through USB serial communication.

The Arduino performs:

- Data normalization.
- CNN forward propagation.
- Loss calculation.
- CNN backward propagation.
- Adam optimization.
- Model evaluation.

All CNN training computations are performed on the Arduino itself.

Bluetooth and a federated learning coordinator are not required for solo training.

### 2.3 Federated Learning

If you want to train a shared model using multiple Arduino boards, first export the training datasets using `export_data.py`.

Then use:

```text
train_arduino_fl.py
```

Together with the BLE coordinator:

```text
fl_BLE_PC.py
```

Each Arduino trains the CNN using its own player's training data.

After each epoch, the Arduino boards exchange model weights with the PC coordinator through Bluetooth Low Energy (BLE).

The coordinator performs federated averaging (FedAvg) and distributes the updated global model to the boards.

Each Arduino then continues training from the aggregated global model.

Only model weights are exchanged during federated aggregation, not the raw training datasets.

For detailed federated learning commands and instructions, see the [main README](../../README.md).

### 2.4 Load a Pre-trained Model (Skip Initial Training)

If you do not want to train a model on the Arduino yourself or perform federated learning, you can directly deploy an existing pre-trained model using:

```text
load_trained_model.py
```

This is the recommended approach for users who simply want to:

- Try real-time badminton stroke recognition.
- Use the Arduino independently without a PC.
- Personalize an existing model through continual learning.

When using a pre-trained model, the following steps are not required:

- Collecting the initial training dataset.
- Running `export_data.py`.
- Running `train_arduino.py`.
- Running `train_arduino_fl.py`.
- Running `fl_BLE_PC.py`.

A pre-trained model can directly serve as the starting point for Live Inference and Continual Learning.

### 2.5 Model Preparation Workflow

```text
                  Start
                    |
                    v
       Do you have a trained model?
              /            \
            Yes             No
             |               |
             |               v
             |      Prepare IMU dataset
             |               |
             |               v
             |        export_data.py
             |               |
             |        ┌──────┴──────┐
             |        |             |
             |       Solo          FL
             |        |             |
             v        v             v
load_trained_model.py |    train_arduino_fl.py
             |        |    fl_BLE_PC.py
             |   train_arduino.py   |
             |        |             |
             └────────┴─────────────┘
                      |
                      v
               Trained CNN model
                      |
                      v
              Save model into flash
                      |
                      v
               Live Inference
                      |
                      v
          Optional Continual Learning
```

---

## 3. Operating Modes

### 3.1 Mode Overview

The current operating mode is indicated by the RGB LED on the Arduino.

| Mode | Name | RGB LED | Purpose |
|---|---|---|---|
| 1 | Data Collection | Off when waiting | Collect personal training samples for continual learning |
| 2 | On-device Learning | Purple | USB training, federated learning and model management |
| 3 | Live Inference | White when waiting | Real-time badminton stroke recognition |

The default operating mode after powering on or resetting the Arduino is On-device Learning.

### 3.2 Switch Between Modes

Quickly press the button on the TinyML Shield three times to switch to the next operating mode.

```text
     ┌───────────────────────────────┐
     │                               │
     ▼                               │
Data Collection                      │
     │                               │
     │ Triple-click                  │
     ▼                               │
On-device Learning                   │
     │                               │
     │ Triple-click                  │
     ▼                               │
Live Inference                       │
     │                               │
     └──────── Triple-click ─────────┘
```

### 3.3 Button Operations

| Button operation | Operating mode | Function |
|---|---|---|
| Single-click | Data Collection | Control training sample collection |
| Double-click | Data Collection | Start continual learning |
| Triple-click | All modes | Switch operating mode |

Perform consecutive button presses quickly when switching modes or starting continual learning.

A trained model must be available before entering Live Inference or performing Continual Learning.

---

## 4. Mode 2 – On-device Learning

**RGB LED: Purple**

On-device Learning is the default operating mode when the Arduino starts.

In this mode, the Arduino communicates with the PC through USB serial communication.

The following operations are supported:

- Solo on-device training.
- Federated learning.
- Model evaluation.
- Model weight export.
- Loading trained models.
- Saving trained models.
- Deleting saved models.

### 4.1 PC-side Scripts

| Script | Purpose |
|---|---|
| `export_data.py` | Prepare and export training datasets |
| `train_arduino.py` | Train a CNN independently on one Arduino |
| `train_arduino_fl.py` | Perform on-device federated learning |
| `fl_BLE_PC.py` | Coordinate federated averaging over BLE |
| `load_trained_model.py` | Load an existing trained model |
| `delete_save_model.py` | Delete the model saved in flash memory |
| `evaluate_arduino.py` | Evaluate a model using an existing dataset |

### 4.2 Prepare the Arduino and Python Environment

Before running the Arduino communication scripts:

1. Connect the Arduino to the computer through USB.
2. Ensure the Arduino is in On-device Learning mode (purple LED).
3. Close Arduino Serial Monitor.
4. Activate the Python virtual environment.

Activate the virtual environment from the repository root.

**macOS:**

```bash
source .venv/bin/activate
```

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\Activate.ps1
```

Run each Python script from its containing directory or provide its repository-relative path.

### 4.3 Solo On-device Training

To train a model on one Arduino without federated learning:

1. Prepare the required IMU dataset.
2. Run `export_data.py`.
3. Connect the Arduino through USB.
4. Ensure the Arduino is in On-device Learning mode.
5. Run `train_arduino.py` with the required training arguments.

The PC is responsible for:

- Loading the exported IMU dataset.
- Sending training and evaluation batches.
- Receiving training metrics.
- Exporting trained model parameters.

The Arduino is responsible for:

- Normalizing received IMU samples.
- Executing CNN forward propagation.
- Calculating training loss.
- Executing CNN backward propagation.
- Updating the CNN parameters.
- Evaluating the trained model.

The model is trained locally on one Arduino without model aggregation or BLE communication.

### 4.4 Federated Learning

To train a global model using multiple Arduino boards:

1. Prepare the required player datasets.
2. Run `export_data.py`.
3. Connect the Arduino boards through USB.
4. Ensure every board is in On-device Learning mode.
5. Start `fl_BLE_PC.py`.
6. Start `train_arduino_fl.py` for each participating board.
7. Wait until the training sessions have completed.

Each board must have a unique BLE device name.

The boards perform local training independently and exchange model weights with the PC coordinator after each epoch.

For detailed commands and training instructions, see the [main README](../../README.md).

### 4.5 Load a Pre-trained Model

If you do not want to perform the initial model training yourself, use `load_trained_model.py` to directly deploy an existing trained model.

No dataset export or initial training is required.

The model-loading script expects three binary files:

```text
weights.bin
mean.bin
variance.bin
```

| File | Description |
|---|---|
| `weights.bin` | Trained CNN weights |
| `mean.bin` | Normalization mean of the six IMU channels |
| `variance.bin` | Normalization variance of the six IMU channels |

The expected filenames are defined in `load_trained_model.py`:

```python
WEIGHTS_FILE = "weights.bin"
MEAN_FILE = "mean.bin"
VARIANCE_FILE = "variance.bin"
```

If you want to deploy a global model obtained through federated learning, copy and rename `global_weights.bin` to `weights.bin`.

The model weights and normalization parameters must correspond to the same trained model.

#### Deployment Procedure

1. Prepare the three required model files.
2. Connect the Arduino to the computer through USB.
3. Enter On-device Learning mode (purple LED).
4. Close Arduino Serial Monitor.
5. Activate the Python virtual environment.
6. Run `load_trained_model.py`.
7. Verify that the model has been successfully loaded and saved.
8. Triple-click the TinyML Shield button to enter Live Inference mode.

Once the model has been saved in flash memory, the Arduino can operate independently.

The user can now perform live badminton stroke recognition and personalize the model through continual learning.

The same script can be used to restore the original model after continual learning.

### 4.6 Evaluate a Model

Use `evaluate_arduino.py` to evaluate a CNN model on the Arduino using an existing labeled dataset.

Unlike Live Inference, this procedure uses previously collected IMU samples to evaluate model performance.

### 4.7 Delete a Saved Model

Use `delete_save_model.py` to delete the model stored in the Arduino's internal flash memory.

1. Connect the Arduino to the computer through USB.
2. Enter On-device Learning mode (purple LED).
3. Close Arduino Serial Monitor.
4. Activate the Python virtual environment.
5. Run `delete_save_model.py`.
6. Restart the Arduino to verify that the saved model has been removed.

Deleting the saved model does not remove the Arduino firmware.

A new model must be loaded or trained before Live Inference or Continual Learning can be used.

---

## 5. Mode 3 – Live Inference

**RGB LED: White when waiting for a stroke**

Live Inference mode performs real-time badminton stroke recognition directly on the Arduino.

Once a valid model is available, no PC connection, USB data communication or BLE connection is required.

The Arduino only requires a suitable power supply.

### 5.1 Start Live Inference

1. Ensure that a trained model has been loaded or saved on the Arduino.
2. Power on the Arduino.
3. Wait until the purple LED appears.
4. Quickly press the TinyML Shield button three times.
5. Wait until the LED turns white.
6. Hold the racket with the Arduino attached and perform badminton strokes.

The Arduino automatically detects strokes, performs CNN inference and displays classification results using the RGB LED.

### 5.2 Supported Stroke Classes

The CNN classifies four different classes:

| Class ID | Class |
|---|---|
| 0 | Forehand |
| 1 | Backhand |
| 2 | Overhead |
| 3 | Idle |

After recognizing a stroke, the RGB LED temporarily displays the color associated with the predicted class.

The LED then returns to white, indicating that the Arduino is waiting for the next stroke.

The classification colors, confidence threshold and LED display duration are configured in `live_inference.cpp`.

### 5.3 IMU Configuration

| Parameter | Value |
|---|---|
| IMU | LSM9DS1 |
| Sampling frequency | 100 Hz |
| Accelerometer channels | 3 |
| Gyroscope channels | 3 |
| Total input channels | 6 |
| Window duration | 2 seconds |
| Samples per window | 200 |
| CNN input shape | (200, 6) |

Each IMU sample contains six channels:

```text
ax, ay, az, gx, gy, gz
```

### 5.4 Live Inference Pipeline

```text
Continuous IMU sampling
          |
          v
Gyroscope threshold detection
          |
          v
Capture pre-trigger and post-trigger samples
          |
          v
Find maximum gyroscope peak
          |
          v
Extract centered 200-sample window
          |
          v
Normalize IMU data
          |
          v
CNN forward propagation
          |
          v
Calculate class probabilities
          |
          v
Display predicted class using RGB LED
```

The Arduino continuously samples the accelerometer and gyroscope using a background IMU sampling thread.

When a stroke is detected, the Arduino captures the required IMU samples before and after the trigger.

The maximum gyroscope peak is used to align the 200-sample observation window with the stroke.

Before CNN inference, each IMU channel is normalized using the mean and variance associated with the currently loaded model.

The normalized observation window is passed through the CNN to calculate the probabilities of the four classes.

### 5.5 Stop Live Inference

Quickly press the TinyML Shield button three times.

The Arduino switches to Data Collection mode.

---

## 6. Mode 1 – Data Collection

**RGB LED: Off when waiting**

Data Collection mode collects new labeled IMU samples directly on the Arduino for standalone continual learning.

Unlike the original PC-based data collection procedure, the collected samples are stored locally in the Arduino's memory.

A PC or Bluetooth connection is not required.

### 6.1 Enter Data Collection Mode

Starting from Live Inference mode:

1. Quickly press the TinyML Shield button three times.
2. Check that the white LED turns off.
3. The Arduino is now in Data Collection mode.

### 6.2 Training Dataset

Each continual learning session collects two training samples from each of the four classes.

| Class ID | Class | Number of samples |
|---|---|---:|
| 0 | Forehand | 2 |
| 1 | Backhand | 2 |
| 2 | Overhead | 2 |
| 3 | Idle | 2 |
| | **Total** | **8** |

Each training sample contains a 2-second IMU observation window sampled at 100 Hz.

The complete local training dataset has the following dimensions:

```text
Training data:   (8, 200, 6)
Training labels: (8,)
```

Where:

- 8 is the number of training samples.
- 200 is the number of time steps per sample.
- 6 is the number of IMU channels.

The dataset contains an equal number of samples from each class to provide balanced local training data.

### 6.3 Collect Training Samples

Use single-click operations on the TinyML Shield button to control data collection.

Follow the class-selection and recording LED indications provided by the firmware.

Collect the following samples:

1. Two forehand samples.
2. Two backhand samples.
3. Two overhead samples.
4. Two idle samples.

For each stroke sample:

1. Prepare for the selected stroke.
2. Wait for the recording preparation period.
3. Perform the corresponding badminton stroke.
4. Allow the Arduino to complete sample acquisition.
5. Repeat until two valid samples have been collected for the class.

For idle samples, hold the racket still or perform representative non-stroke movements.

Maintain the same Arduino mounting orientation used during live inference.

### 6.4 Start Continual Learning

After collecting all eight training samples:

1. Wait until the current recording operation finishes.
2. Double-click the TinyML Shield button.
3. The RGB LED turns purple.
4. The Arduino starts continual learning.

The collected dataset remains in the Arduino's memory until training and model saving have completed successfully.

---

## 7. Continual Learning (CL)

### 7.1 Overview

Continual Learning allows a player to personalize an existing CNN using newly collected IMU data.

Different players may have different stroke patterns, movement speeds, techniques and racket orientations.

An existing trained model provides the starting point for personalization.

The initial model can be obtained through:

- Solo on-device training.
- Federated learning.
- Loading a pre-trained model.

Continual learning adapts the existing model to an individual player without requiring the original training dataset or a PC connection.

```text
Existing trained model
          |
          v
Save model into Arduino flash
          |
          v
Live Inference
          |
          | Triple-click
          v
Data Collection
          |
          | Collect 8 personal training samples
          |
          | Double-click
          v
Continual Learning
          |
          v
Save personalized model into flash
          |
          v
Live Inference with personalized model
```

### 7.2 Prerequisites

Before starting continual learning:

- A trained CNN model must already be available.
- The Arduino must be in Data Collection mode.
- Collect two samples from each of the four classes.
- Allow the current recording operation to finish.

Continual learning updates an existing trained model instead of initializing a new randomly generated model.

If you do not have a trained model, use `load_trained_model.py` to deploy a pre-trained model without performing initial training yourself.

### 7.3 Training Configuration

| Parameter | Value |
|---|---|
| Number of classes | 4 |
| Samples per class | 2 |
| Total training samples | 8 |
| Training dataset shape | (8, 200, 6) |
| Training label shape | (8,) |
| IMU sampling frequency | 100 Hz |
| Window duration | 2 seconds |
| Training epochs per CL session | Configured in `continual_learning.cpp` |
| Batch size | Defined by the firmware |
| Optimizer | Adam |
| Initial model weights | Existing model weights |
| Normalization | Existing model mean and variance |
| Training platform | Arduino Nano 33 BLE Sense |
| PC connection required | No |
| BLE connection required | No |
| Automatic model saving | Yes |

The complete training process is executed on the Arduino.

The number of training epochs is predefined in the continual learning implementation.

Users do not need to configure training epochs or other training parameters when starting a standalone CL session.

### 7.4 How to Perform Continual Learning

1. Ensure that a trained model is available.

2. If necessary, use `load_trained_model.py` to load an existing pre-trained model.

3. Power on the Arduino.

4. Triple-click the TinyML Shield button to enter Live Inference mode.

5. Test the existing model by performing several badminton strokes.

6. Triple-click again to enter Data Collection mode.

7. Collect eight labeled training samples:
   - Two forehand samples.
   - Two backhand samples.
   - Two overhead samples.
   - Two idle samples.

8. Wait until the current recording operation finishes.

9. Double-click the TinyML Shield button.

10. The Arduino temporarily enters On-device Learning mode and the RGB LED turns purple.

11. Wait until training and model saving have completed.

12. After successful training, the Arduino automatically enters Live Inference mode.

13. The RGB LED turns white.

14. Test the personalized model by performing badminton strokes again.

No Python script is required during standalone continual learning.

### 7.5 Continual Learning Pipeline

```text
Collect 8 labeled IMU samples
          |
          v
Validate local training dataset
          |
          v
Stop IMU data acquisition
          |
          v
Reuse the existing CNN model
          |
          v
Normalize collected training samples
          |
          v
┌─────────────────────────────┐
│ CNN forward propagation     │
│             |               │
│             v               │
│ Calculate training loss     │
│             |               │
│             v               │
│ CNN backward propagation    │
│             |               │
│             v               │
│ Update weights using Adam   │
└─────────────────────────────┘
          |
          | Repeat for configured epochs
          v
Save updated model into flash
          |
          v
Clear collected training samples
          |
          v
Start Live Inference
```

The existing model weights, current optimizer state and normalization parameters are reused during continual learning.

The normalization parameters are not recalculated from the eight newly collected training samples.

Instead, the local training data is normalized using the mean and variance associated with the existing model.

The CNN parameters are updated through forward propagation, backward propagation and Adam optimization.

After training, the updated model weights and existing normalization parameters are saved into internal flash memory.

The collected dataset is cleared only after both training and model saving have completed successfully.

### 7.6 Repeat Continual Learning

Continual learning can be performed multiple times.

After testing the personalized model:

1. Triple-click to return to Data Collection mode.
2. Collect another eight training samples.
3. Double-click to start another training session.
4. Wait for training and model saving to complete.
5. Test the updated model in Live Inference mode.

Each successful session continues training from the currently available personalized model.

```text
Initial trained model
          |
          v
CL Session 1
8 new training samples
          |
          v
Personalized model 1
          |
          v
CL Session 2
8 new training samples
          |
          v
Personalized model 2
          |
          v
         ...
```

### 7.7 Recommendations

- Collect all eight training samples for each session.
- Maintain a consistent Arduino mounting orientation.
- Collect representative examples of normal badminton strokes.
- Avoid incorrect class labels.
- Include representative idle movements.
- Test the personalized model after each session.
- Keep a copy of the original trained model on the PC.

Continual learning may improve recognition accuracy for an individual player.

However, excessive personalization using a small dataset may reduce the model's ability to recognize other players' strokes.

The original trained model can be restored using `load_trained_model.py`.

---

## 8. Persistent Model Storage

### 8.1 Overview

RacketAI stores trained CNN models in the Arduino's internal flash memory.

The stored model contains:

- CNN weights.
- Normalization mean.
- Normalization variance.
- Model metadata.
- CRC32 checksum.

A dedicated 32 KiB flash memory region is reserved for persistent model storage.

| Parameter | Value |
|---|---|
| Start address | `0xF6000` |
| End address (exclusive) | `0xFE000` |
| Reserved capacity | 32 KiB |

The Arduino linker script must be modified before compiling the firmware.

See the [main README](../../README.md) for the required linker script configuration.

### 8.2 Automatic Model Restoration

When the Arduino is powered on or reset, it attempts to restore the saved model from internal flash memory.

If a valid saved model is found, the Arduino restores the CNN weights and normalization parameters.

The Arduino starts in On-device Learning mode with a purple LED.

Triple-click the TinyML Shield button to enter Live Inference mode.

When USB serial communication is available, successful model restoration is indicated by:

```text
MODEL_RESTORED
```

If no saved model is available:

```text
NO_SAVED_MODEL
```

In this case, either train a new model or use `load_trained_model.py` to deploy an existing one.

### 8.3 Automatic Model Saving

The firmware automatically attempts to save the model in the following situations:

- When switching from On-device Learning to Live Inference after the model parameters have changed.
- After a successful continual learning session.

Successful model saving during a mode transition is indicated by:

```text
MODEL_SAVED
```

Successful model saving after continual learning is indicated by:

```text
CONTINUAL_MODEL_SAVED
```

Once successfully saved, the model remains available after disconnecting the power supply or resetting the Arduino.

Do not disconnect the power supply during training or flash memory operations.

### 8.4 Restore the Original Model

If the personalized model does not provide satisfactory recognition performance, the original trained model can be restored.

1. Connect the Arduino to the computer through USB.
2. Switch to On-device Learning mode (purple LED).
3. Close Arduino Serial Monitor.
4. Prepare the original model files:

   ```text
   weights.bin
   mean.bin
   variance.bin
   ```

5. Run `load_trained_model.py`.
6. Verify that the model has been successfully loaded and saved.
7. Triple-click to enter Live Inference mode.

### 8.5 Delete the Saved Model

Use `delete_save_model.py` to remove the model stored in the Arduino's internal flash memory.

After deleting the model, restart the Arduino to verify that no saved model is restored.

The Arduino firmware is not removed by this operation.

---

## 9. Quick Start

### 9.1 Train a Model on One Arduino

```text
Prepare IMU dataset
          |
          v
Run export_data.py
          |
          v
Connect Arduino through USB
          |
          v
Purple LED: On-device Learning
          |
          v
Run train_arduino.py
          |
          v
Complete training
          |
          | Triple-click
          v
White LED: Live Inference
```

### 9.2 Train a Model through Federated Learning

```text
Prepare player datasets
          |
          v
Run export_data.py
          |
          v
Connect Arduino boards
          |
          v
Purple LED: On-device Learning
          |
          v
Start fl_BLE_PC.py
          |
          v
Run train_arduino_fl.py for each board
          |
          v
Complete federated training
          |
          | Triple-click
          v
White LED: Live Inference
```

### 9.3 Use a Pre-trained Model

```text
Prepare weights.bin, mean.bin, variance.bin
          |
          v
Connect Arduino to computer
          |
          v
Purple LED: On-device Learning
          |
          v
Run load_trained_model.py
          |
          v
Load and save existing model
          |
          | Triple-click
          v
White LED: Live Inference
          |
          v
Perform badminton strokes
```

This approach skips dataset export, solo on-device training and federated learning.

### 9.4 Use an Already Saved Model

```text
Power on Arduino
          |
          v
Automatically restore saved model
          |
          v
Purple LED
          |
          | Triple-click
          v
White LED
          |
          v
Perform badminton strokes
```



### 9.5 Personalize a Model

```text
White LED: Live Inference
          |
          | Triple-click
          v
LED off: Data Collection 
Idle samples are collected automatically whenever the Arduino is waiting in Data Collection mode (LED off).
          |
          | Single-click collection cycle
          v
Collect 1 forehand samples
          |
          | Single-click collection cycle
          v
Collect 1 backhand samples
          |
          | Single-click collection cycle
          v
Collect 1 overhead samples
          |
          | Single-click collection cycle
          
LED off: Data Collection
          |
          | Single-click collection cycle
          v
Collect 1 forehand samples
          |
          | Single-click collection cycle
          v
Collect 1 backhand samples
          |
          | Single-click collection cycle
          v
Collect 1 overhead samples
          |
          | Single-click collection cycle
          |
          v
Dataset ready: 8 training samples
          |
          | Double-click
          v
Purple LED: Continual Learning
          |
          | Training and saving complete
          v
White LED: Live Inference
          |
          v
Test personalized model
```


Use single-click operations to progress through the
data collection cycle and collect two valid samples
for each class.

After collecting all eight samples, double-click
the TinyML Shield button to start continual learning.

The Arduino automatically saves the personalized
model and returns to Live Inference mode after
successful training and saving.

Repeat the entire procedure if further model
personalization is desired.

### 9.6 Return to PC-based Training

```text
White LED: Live Inference
          |
          | Triple-click
          v
LED off: Data Collection
          |
          | Triple-click
          v
Purple LED: On-device Learning
          |
          v
Connect to computer through USB
          |
          v
Run train_arduino.py
or train_arduino_fl.py
```

### 9.7 Remove a Saved Model

```text
Connect Arduino to computer
          |
          v
Purple LED: On-device Learning
          |
          v
Run delete_save_model.py
          |
          v
Remove saved model from flash
          |
          v
Restart Arduino
```

---

## 10. Firmware Structure

| File | Responsibility |
|---|---|
| `ArduinoCNN.ino` | Main firmware, mode transitions, USB protocol and FL integration |
| `mode_manager.h/.cpp` | Button operations and operating mode management |
| `imu_buffer.h/.cpp` | Background IMU sampling and stroke window extraction |
| `live_inference.h/.cpp` | Real-time CNN inference and classification LED control |
| `data_collection_cl.h/.cpp` | Local training sample collection |
| `continual_learning.h/.cpp` | Standalone continual learning |
| `model_storage.h/.cpp` | Persistent model saving, loading and deletion |
| `fl_ble.h/.cpp` | BLE communication and federated model synchronization |

The CNN implementation is provided by the custom CppCNN library located in:

```text
Embed/CppCNN/
```

The same CNN framework supports:

- Solo on-device training.
- Federated learning.
- Standalone continual learning.
- Live inference.

---

## 11. PC-side Script Summary

| Script | Purpose |
|---|---|
| `export_data.py` | Export datasets before initial training |
| `train_arduino.py` | Solo on-device training |
| `train_arduino_fl.py` | On-device federated learning |
| `fl_BLE_PC.py` | Federated learning coordinator |
| `load_trained_model.py` | Load a pre-trained model or restore an existing model |
| `delete_save_model.py` | Delete a model saved in Arduino flash memory |
| `evaluate_arduino.py` | Evaluate the CNN using an existing dataset |
| `run_inference.py` | Test a trained model using held-out data |

---

## 12. Standalone Operation Summary

| Operation | PC required | BLE required |
|---|---|---|
| Dataset export | Yes | No |
| Initial solo on-device training | Yes | No |
| Federated learning | Yes | Yes |
| Loading a pre-trained model | Yes | No |
| Deleting a saved model using the Python script | Yes | No |
| Live Inference | No | No |
| Local Data Collection | No | No |
| Continual Learning | No | No |
| Automatic model saving | No | No |
| Automatic model restoration | No | No |

Once the initial trained model has been deployed, the Arduino can independently collect training data, perform continual learning, save personalized models and recognize badminton strokes in real time.