cmake_minimum_required(VERSION 3.16)

project(TestC LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ============================================================
# Embedded CNN directory
# ============================================================

set(CPP_CNN_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/../../Embed/CppCNN"
)

# ============================================================
# Compile reusable CNN core
# ============================================================

add_library(
    cnn_core STATIC

    # Model
    ${CPP_CNN_DIR}/src/models/cnn.cpp

    # Layers
    ${CPP_CNN_DIR}/src/layers/dense.cpp
    ${CPP_CNN_DIR}/src/layers/convolution.cpp
    ${CPP_CNN_DIR}/src/layers/activation.cpp
    ${CPP_CNN_DIR}/src/layers/pooling.cpp

    # Loss
    ${CPP_CNN_DIR}/src/losses/cross_entropy.cpp

    # Optimizer
    ${CPP_CNN_DIR}/src/optimizers/adam.cpp

    # Trainer
    ${CPP_CNN_DIR}/src/training/trainer.cpp
)

# Header search paths
target_include_directories(
    cnn_core PUBLIC

    ${CPP_CNN_DIR}/src
    ${CPP_CNN_DIR}/models
)

# ============================================================
# PC verification executable
# ============================================================

add_executable(
    train_pc
    main.cpp
)

target_link_libraries(
    train_pc PRIVATE cnn_core
)

# ============================================================
# Compiler warnings
# ============================================================

if(MSVC)

    target_compile_options(cnn_core PRIVATE /W4)
    target_compile_options(train_pc PRIVATE /W4)

else()

    target_compile_options(
        cnn_core PRIVATE -Wall -Wextra -Wpedantic
    )

    target_compile_options(
        train_pc PRIVATE -Wall -Wextra -Wpedantic
    )

endif()