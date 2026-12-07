# Embedded C++ CNN Framework

## 1. Introduction

This project implements a lightweight convolutional neural network (CNN) framework from scratch in C++ for embedded machine learning applications.

Unlike conventional embedded machine learning frameworks that primarily focus on inference, this implementation supports both forward and backward propagation, allowing neural network training to be performed directly on resource-constrained microcontrollers.

The framework is developed as part of the RacketAI project, which investigates badminton stroke recognition using inertial measurement unit (IMU) data, with an emphasis on on-device training, federated learning and continual learning.

The implementation does not depend on external machine learning or linear algebra libraries such as TensorFlow Lite, PyTorch or Eigen. All neural network operations, gradient calculations and parameter updates are explicitly implemented in C++.

### Design objectives

- Platform-independent implementation.
- Support for both training and inference.
- Static memory allocation.
- Low memory consumption.
- Modular neural network operations.
- Mini-batch gradient accumulation.
- External model parameter initialization.
- Efficient model parameter serialization.
- Compatibility with federated and continual learning.
- Deployment on Arduino Nano 33 BLE Sense.

## 2. Directory Structure

```text
CppCNN/
├── README.md
│
├── models/
│   ├── cnn.h
│   └── cnn.cpp
│
└── src/
    ├── model_config.h
    │
    ├── layers/
    │   ├── activation.h
    │   ├── activation.cpp
    │   ├── convolution.h
    │   ├── convolution.cpp
    │   ├── dense.h
    │   ├── dense.cpp
    │   ├── pooling.h
    │   └── pooling.cpp
    │
    ├── losses/
    │   ├── cross_entropy.h
    │   └── cross_entropy.cpp
    │
    ├── optimizers/
    │   ├── adam.h
    │   └── adam.cpp
    │
    └── training/
        ├── trainer.h
        └── trainer.cpp
```

The framework is divided into several functional modules:

| Module | Responsibility |
|---|---|
| `model_config.h` | Model dimensions, parameter offsets and hyperparameters |
| `models/` | CNN architecture, forward propagation and backward propagation |
| `layers/` | Individual neural network operations |
| `losses/` | Loss calculation and output gradients |
| `optimizers/` | Model parameter optimization |
| `training/` | External training and evaluation interfaces |

Dataset loading, experiment scheduling, communication and performance visualization are intentionally excluded from the CNN core.

## 3. Software Architecture

The framework follows a hierarchical and modular software architecture.

```text
Application
    │
    │  initialize_training()
    │  train_batch()
    │  evaluate_batch()
    │  get_model_weights()
    │  set_model_weights()
    │
    ▼
Training Interface
    │
    ├── CNN Model
    │     │
    │     ├── Convolution
    │     ├── Activation
    │     ├── Pooling
    │     └── Dense
    │
    ├── Cross-Entropy Loss
    │
    └── Adam Optimizer
```

The application interacts with the CNN through the public functions declared in `trainer.h`.

The trainer manages the training procedure, while the CNN model organizes the individual neural network layers. Each layer implements its own mathematical operations without knowledge of the complete network architecture or optimization algorithm.

This separation allows the same CNN implementation to be reused in different applications, including PC verification and embedded training.

## 4. Model Configuration

File:

```text
src/model_config.h
```

This file defines the model architecture, tensor dimensions, parameter offsets and training hyperparameters.

All major dimensions are defined using `constexpr`, allowing memory requirements and parameter positions to be determined at compile time.

Example configuration:

```cpp
constexpr int WINDOW_SIZE = 200;
constexpr int INPUT_CHANNELS = 6;
constexpr int NUM_CLASSES = 4;

constexpr int CONV_FILTERS = 16;
constexpr int CONV_KERNEL_SIZE = 10;
constexpr int CONV_STRIDE = 4;

constexpr int POOL_SIZE = 2;
constexpr int DENSE_UNITS = 8;

constexpr int BATCH_SIZE = 8;

constexpr float LEARNING_RATE = 0.001f;
constexpr float L2_REG = 0.001f;
```

Derived dimensions and parameter offsets are automatically calculated from these constants.

This approach avoids runtime memory allocation and reduces the possibility of inconsistent tensor dimensions.

The current implementation supports configurable dimensions within a fixed CNN layer sequence. Changing the network topology, such as introducing an additional convolutional layer, requires modifying the CNN model implementation.

## 5. CNN Model

Files:

```text
models/cnn.h
models/cnn.cpp
```

The `CNN` class connects the individual layer operations into a complete neural network.

### 5.1 Current network architecture

```text
Input (200, 6)
       │
       ▼
Conv1D (16 filters, kernel=10, stride=4)
       │
       ▼
ReLU (48, 16)
       │
       ▼
Average Pooling (24, 16)
       │
       ▼
Global Max Pooling (16,)
       │
       ▼
Dense (8,)
       │
       ▼
ReLU (8,)
       │
       ▼
Dense (4,)
       │
       ▼
Output Logits
```

The network produces four output logits corresponding to the following classes:

| Label | Class |
|---|---|
| 0 | Forehand |
| 1 | Backhand |
| 2 | Overhead |
| 3 | Idle |

Softmax is calculated separately for inference or combined with cross-entropy during training.

### 5.2 Model responsibilities

The CNN class is responsible for:

- Organizing the network architecture.
- Managing intermediate activation buffers.
- Managing intermediate gradient buffers.
- Forward propagation.
- Backward propagation.
- Local random weight initialization.
- Parameter gradient accumulation.
- Gradient scaling.
- L2 regularization.

The CNN class does not independently allocate trainable parameters or optimizer states. Instead, it receives pointers to externally allocated parameter and gradient buffers.

```cpp
CNN(
    float* weight_buffer,
    float* gradient_buffer
);
```

This allows the trainer to control parameter storage and optimizer operations.

## 6. Neural Network Layers

Files:

```text
src/layers/
```

Individual layers are implemented using independent C++ functions rather than heavyweight layer objects.

Each function receives pointers to its input, output, parameters and gradient buffers, together with the corresponding tensor dimensions.

The layer functions do not perform dynamic memory allocation.

### 6.1 Convolution Layer

Files:

```text
convolution.h
convolution.cpp
```

Implemented operations:

```cpp
conv1d_forward();
conv1d_backward();
```

The convolution layer performs one-dimensional temporal convolution over multichannel input data.

For each output position, the convolution operation extracts a temporal window and combines information from all input channels.

The implementation directly accesses the input and kernel arrays through index calculations, avoiding the explicit construction of large convolution extraction matrices or im2col buffers.

The convolution kernel uses the following logical dimensions:

```text
(kernel_size, input_channels, output_filters)
```

During backward propagation, parameter gradients are accumulated across both temporal convolution windows and training samples.

Calculation of the gradient with respect to the input is optional. Since the first convolutional layer receives raw input features, the corresponding input gradient can be omitted to reduce computation and memory usage.

### 6.2 Dense Layer

Files:

```text
dense.h
dense.cpp
```

Implemented operations:

```cpp
dense_forward();
dense_backward();
```

The dense layer performs a fully connected linear transformation with a bias term.

The weight matrix uses the logical dimensions:

```text
(input_dim, output_dim)
```

Backward propagation calculates:

- Weight gradients.
- Bias gradients.
- Input gradients.

Weight and bias gradients are accumulated into shared parameter gradient buffers, while intermediate input gradients are overwritten for each sample.

### 6.3 Activation Layer

Files:

```text
activation.h
activation.cpp
```

Implemented operations:

```cpp
relu_forward();
relu_backward();
```

The rectified linear unit (ReLU) is implemented using in-place operations.

During forward propagation, negative activation values are replaced with zero.

During backward propagation, gradients associated with inactive neurons are set to zero.

The activated output is sufficient to determine the ReLU gradient. Consequently, an additional buffer for storing pre-activation values is not required.

### 6.4 Pooling Layers

Files:

```text
pooling.h
pooling.cpp
```

Implemented operations:

```cpp
average_pool_forward();
average_pool_backward();

global_max_pool_forward();
global_max_pool_backward();
```

Average pooling reduces the temporal resolution by averaging consecutive non-overlapping input windows.

During backward propagation, each output gradient is distributed equally among the corresponding input elements.

Global max pooling extracts the maximum activation along the temporal dimension for each channel.

Only the maximum temporal index of each channel needs to be stored for backward propagation. The corresponding gradient is propagated to that position, while all other positions receive zero gradient.

## 7. Model Parameter Organization

All trainable parameters are stored in a single contiguous one-dimensional array.

The model parameters and their corresponding gradients and optimizer states use identical memory layouts.

```cpp
static float weights[NUM_PARAMS];
static float gradients[NUM_PARAMS];

static float adam_m[NUM_PARAMS];
static float adam_v[NUM_PARAMS];
```

The current model contains 1,148 trainable parameters.

### 7.1 Parameter arrangement

| Parameter | Logical Shape | Offset | Elements |
|---|---|---:|---:|
| Conv1D weights | (10, 6, 16) | 0 | 960 |
| Conv1D biases | (16,) | 960 | 16 |
| Dense 1 weights | (16, 8) | 976 | 128 |
| Dense 1 biases | (8,) | 1104 | 8 |
| Dense 2 weights | (8, 4) | 1112 | 32 |
| Dense 2 biases | (4,) | 1144 | 4 |
| Total | | | 1,148 |

The physical memory layout is:

```text
weights[1148]

┌────────┬──────┬────────┬──────┬────────┬──────┐
│ Conv W │Conv b│  FC1 W │ FC1 b│  FC2 W │ FC2 b│
└────────┴──────┴────────┴──────┴────────┴──────┘
0       960    976     1104   1112     1144  1148
```

Each layer accesses its own parameters by receiving a pointer to the corresponding offset.

For example:

```cpp
weights + FC1_W_OFFSET
```

points to the first element of the hidden dense weight matrix.

No additional parameter copying is required.

### 7.2 Multidimensional indexing

Although parameters are physically stored in one-dimensional arrays, their logical multidimensional structures are preserved through index calculations.

For dense weights:

```cpp
int index = i * output_dim + j;
```

For convolution weights:

```cpp
int index =
    (k * input_channels + c) * filters + f;
```

This indexing convention follows NumPy's row-major (C-order) memory layout.

### 7.3 Advantages

The contiguous parameter representation simplifies:

- Parameter memory management.
- Gradient accumulation.
- Adam optimization.
- Parameter initialization.
- Binary serialization.
- Model transmission between devices.
- Federated model averaging.

The complete model parameter array requires only 4,592 bytes when stored using float32.

## 8. Loss Function

Files:

```text
src/losses/cross_entropy.h
src/losses/cross_entropy.cpp
```

Implemented operations:

```cpp
softmax_forward();
softmax_cross_entropy();
```

The framework uses a combined softmax and cross-entropy implementation.

The fused loss function calculates:

1. Softmax probabilities.
2. Cross-entropy loss.
3. Gradient with respect to the output logits.

The gradient of the cross-entropy loss with respect to the logits is directly calculated as the predicted probability minus the corresponding one-hot target value.

This avoids constructing the full softmax Jacobian matrix.

Numerical stability is improved by subtracting the maximum logit before calculating exponential values.

## 9. Optimizer

Files:

```text
src/optimizers/adam.h
src/optimizers/adam.cpp
```

The framework implements the Adam optimization algorithm.

The optimizer maintains two persistent state arrays:

```cpp
float adam_m[NUM_PARAMS];
float adam_v[NUM_PARAMS];
```

These arrays represent the first and second moment estimates of the parameter gradients.

The optimizer also maintains:

- Learning rate.
- Beta1 and beta2 coefficients.
- Epsilon.
- Update counter.
- Recursive beta powers for bias correction.

Because all parameters are stored in a contiguous array, Adam performs parameter updates using a single loop.

```cpp
optimizer.step(weights, gradients);
```

The optimizer is independent of the CNN architecture and does not need to distinguish convolution weights, dense weights or biases.

The beta powers are updated recursively, avoiding repeated power calculations.

The optimizer states can also be explicitly reset:

```cpp
reset_optimizer();
```

This is useful when initializing a new training session or starting a new federated learning round.

## 10. Training Interface

Files:

```text
src/training/trainer.h
src/training/trainer.cpp
```

The trainer provides the public application-level interface of the CNN framework.

### 10.1 Model initialization

```cpp
bool initialize_training(
    bool use_external_weights = false,
    const float* initial_weights = nullptr,
    uint32_t num_params = 0,
    uint32_t seed = 42
);
```

Two initialization modes are supported.

Local random initialization:

```cpp
initialize_training();
```

External parameter initialization:

```cpp
initialize_training(
    true,
    initial_weights,
    NUM_PARAMS
);
```

Both initialization modes reset accumulated gradients and Adam optimizer states.

External initialization allows multiple devices to start training from the same global model.

### 10.2 Batch training

```cpp
TrainingResult train_batch(
    const float* batch_data,
    const uint8_t* batch_labels,
    uint16_t batch_size
);
```

The input data is arranged as:

```text
batch_data:   (B, 200, 6)
batch_labels: (B,)
```

The actual batch size may be smaller than the configured maximum batch size, allowing incomplete final batches to be processed.

The training function assumes that the input samples have already been normalized.

### 10.3 Evaluation

```cpp
TrainingResult evaluate_batch(
    const float* batch_data,
    const uint8_t* batch_labels,
    uint16_t batch_size
);
```

This function calculates classification accuracy and loss without performing backward propagation or updating model parameters.

### 10.4 Training results

Both training and evaluation return the following structure:

```cpp
struct TrainingResult
{
    float ce_loss;
    float reg_loss;
    float total_loss;
    float accuracy;

    bool success;
};
```

The structure allows the application to monitor classification performance and detect invalid training or evaluation operations.

### 10.5 Parameter management

Export current model parameters:

```cpp
void get_model_weights(float* output);
```

Import model parameters:

```cpp
void set_model_weights(const float* input);
```

Reset optimizer states:

```cpp
void reset_optimizer();
```

Retrieve the optimizer update counter:

```cpp
uint32_t get_optimizer_step();
```

Importing model parameters through `set_model_weights()` does not automatically reset Adam states. This allows different training strategies to control model parameters and optimizer states independently.

The caller must provide correctly sized parameter buffers.

## 11. Mini-Batch Gradient Accumulation

A key feature of this framework is its memory-efficient mini-batch training implementation.

Conventional batch-vectorized implementations may store intermediate activations and gradients for multiple samples simultaneously.

Instead, this framework processes one sample at a time and accumulates parameter gradients directly into a shared gradient buffer.

The training procedure is:

```text
Reset accumulated gradients
          │
          ▼
Process sample 1
    Forward propagation
    Calculate loss
    Backward propagation
    Accumulate gradients
          │
          ▼
Process sample 2
    Forward propagation
    Calculate loss
    Backward propagation
    Accumulate gradients
          │
          ▼
         ...
          │
          ▼
Process sample B
    Forward propagation
    Calculate loss
    Backward propagation
    Accumulate gradients
          │
          ▼
Average accumulated gradients
          │
          ▼
Add L2 regularization gradients
          │
          ▼
Perform one Adam update
```

The parameter gradient accumulation is implemented directly inside the backward functions of the trainable layers.

For example, dense weight gradients are accumulated using:

```cpp
dW[index] += x[i] * dy[j];
```

Convolution weight gradients are accumulated using:

```cpp
dW[w_index] += x[x_index] * g;
```

After processing the complete mini-batch:

```cpp
model.scale_gradients(1.0f / batch_size);

model.add_regularization_gradients(L2_REG);

optimizer.step(weights, gradients);
```

This is mathematically equivalent to averaging the individual sample gradients when model parameters remain fixed throughout the batch.

Only one Adam update is performed per mini-batch.

Intermediate activation and input-gradient buffers are reused between samples, substantially reducing memory consumption compared with storing the complete batch's intermediate tensors.

## 12. L2 Regularization

L2 regularization is implemented inside the CNN model.

The regularization loss is calculated from the convolution and dense kernel weights.

Bias parameters are excluded from regularization.

The total training objective consists of:

```text
Total loss = Mean cross-entropy loss + L2 regularization loss
```

The regularization gradient is added after averaging the accumulated sample gradients and before the Adam update.

Consequently, regularization is applied once per mini-batch.

## 13. Memory Management

The implementation avoids dynamic memory allocation in the CNN core.

All major arrays have sizes determined at compile time.

### 13.1 Persistent memory

Persistent buffers include:

- Model parameters.
- Accumulated parameter gradients.
- Adam first moments.
- Adam second moments.
- Intermediate activation buffers.
- Intermediate backward propagation buffers.
- Global max pooling indices.

### 13.2 Memory lifetime

| Buffer | Lifetime |
|---|---|
| Model weights | Across training batches |
| Parameter gradients | One mini-batch |
| Adam first moments | Across training batches |
| Adam second moments | Across training batches |
| Intermediate activations | One sample |
| Intermediate input gradients | One sample |
| Input batch | Until batch processing completes |

The input sample is accessed through a pointer rather than copied into an additional internal buffer. It must remain valid until its corresponding backward propagation is completed.

### 13.3 Estimated numerical memory requirement

For the current network configuration:

| Component | Memory |
|---|---:|
| Model parameters | 4,592 bytes |
| Parameter gradients | 4,592 bytes |
| Adam first moments | 4,592 bytes |
| Adam second moments | 4,592 bytes |
| Forward activation buffers and pooling indices | 4,752 bytes |
| Backward propagation buffers | 4,704 bytes |
| Softmax and loss working arrays | 32 bytes |
| Total CNN numerical buffers | 27,856 bytes |
| Input batch, batch size 8 | 38,400 bytes |
| Batch labels | 8 bytes |
| Total numerical buffers including input batch | 66,264 bytes |

The total estimated numerical buffer requirement is approximately 64.7 KiB.

This estimate excludes scalar variables, pointers, alignment, function call stacks, operating system memory and communication libraries.

Actual embedded memory consumption must be measured after compiling the firmware.

## 14. Computational Complexity

The principal computational cost comes from the convolutional layer.

For the current network configuration:

| Layer | Inference MACs |
|---|---:|
| Conv1D | 46,080 |
| Hidden dense layer | 128 |
| Output dense layer | 32 |
| Total | 46,240 |

The MAC count covers convolution and dense multiply-accumulate operations for one input sample.

It excludes activation functions, pooling, bias addition, softmax, normalization and optimizer operations.

Training requires additional computation for backward propagation, gradient accumulation, regularization and Adam updates.

## 15. Platform Independence

The CNN core is independent of hardware-specific interfaces.

It does not directly depend on:

- Arduino libraries.
- Bluetooth communication.
- USB serial communication.
- IMU drivers.
- Operating system-specific interfaces.
- External neural network libraries.

Hardware-specific operations are handled by the application layer.

```text
                 C++ CNN Core
                      │
          ┌───────────┴───────────┐
          │                       │
    PC Verification       Arduino Application
          │                       │
    Binary datasets         IMU measurements
    CMake executable        USB / BLE packets
    CSV logging             Embedded training
```

This design allows the mathematical implementation to be verified on a PC before being deployed to an embedded device.

The same CNN source files are intended to be reused without duplicating the neural network implementation.

## 16. Federated Learning Support

The framework is designed to support federated learning through external parameter initialization and model parameter exchange.

A central server can initialize a global model and distribute the same parameter vector to multiple embedded devices.

Each device independently performs local training using its own dataset.

After local training, the updated model parameters are returned to the server.

```text
              Global Model
                   │
          ┌────────┼────────┐
          │        │        │
       Client A Client B Client C
          │        │        │
       Training Training Training
          │        │        │
          └────────┼────────┘
                   │
          Federated Averaging
                   │
          Updated Global Model
```

Since all model parameters are stored in a contiguous array, federated averaging can be performed directly on the flattened parameter vectors.

Only the model parameters need to be exchanged for conventional FedAvg. Parameter gradients and Adam moment estimates can remain local.

The server may also distribute shared normalization mean and variance parameters so that all devices operate in the same normalized feature space.

Federated aggregation and communication are handled outside the CNN core.

## 17. Continual Learning Support

The framework also supports sequential training without reinitializing the model.

Model parameters and Adam optimizer states persist across calls to `train_batch()`.

Consequently, a device can receive new batches of training data and continue updating its existing model.

```cpp
initialize_training();

// Initial training
train_batch(batch_1, labels_1, batch_size);
train_batch(batch_2, labels_2, batch_size);

// Additional training data
train_batch(batch_3, labels_3, batch_size);
```

This provides the basic training mechanism required for continual learning.

However, strategies for mitigating catastrophic forgetting, such as replay buffers or additional regularization methods, are not currently implemented.

## 18. PC Verification

The framework has been functionally verified on a PC using the existing Python CNN implementation as a reference.

The verification module is located at:

```text
Verifying/TestC/
```

Both implementations were trained using the same network architecture, training dataset, normalization parameters and initial model parameters.

The comparison experiment demonstrated closely matching:

- Training cross-entropy loss.
- L2 regularization loss.
- Total training loss.
- Training accuracy.
- Validation cross-entropy loss.
- Validation accuracy.

Both implementations achieved approximately 100% training accuracy and 99% validation accuracy in the current pooled dataset experiment.

These results provide strong evidence of consistent end-to-end training behavior between the Python and C++ implementations.

Detailed instructions for reproducing the verification experiment are available in:

```text
Verifying/TestC/README.md
```

The convergence experiment does not constitute a complete element-wise numerical gradient verification or an evaluation of generalization to unseen players.

## 19. Future Development

The next development stage focuses on deploying the verified CNN framework to Arduino Nano 33 BLE Sense.

Planned additional modules include:

```text
src/
└── preprocessing/
    ├── normalization.h
    └── normalization.cpp
```

The normalization module will perform in-place Z-normalization using externally supplied channel-wise mean and variance parameters.

The Arduino application will receive raw training batches sequentially from the PC, perform normalization and local training, and return training results.

The PC will remain responsible for dataset management, batch scheduling, experiment logging and federated aggregation.


## 20. Summary

The embedded C++ CNN framework provides a lightweight and trainable neural network implementation designed for resource-constrained devices.

Its modular architecture, contiguous parameter representation, static memory allocation and sample-wise gradient accumulation make it suitable for investigating on-device learning.

The successful PC convergence experiment establishes a verified functional foundation for subsequent Arduino deployment, federated learning and continual learning experiments.