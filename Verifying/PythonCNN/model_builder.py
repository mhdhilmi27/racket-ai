from layers.dense import Dense
from layers.convolution import Conv1D

from layers.activation import ReLU, Softmax

from layers.pooling import (
    MaxPooling1D,
    AveragePooling1D,
    GlobalMaxPooling1D,
    GlobalAveragePooling1D
)

from models.sequential import Sequential
from optimizers.adam import Adam
from optimizers.sgd import SGD
from losses.cross_entropy import CategoricalCrossentropy


def build_model(config, input_channels=6, num_classes=4):

    layers = []

    # Validate convolution configuration
    if not (
        len(config["filters"])
        == len(config["kernel_sizes"])
        == len(config["strides"])
    ):
        raise ValueError("Inconsistent convolution configuration")

    # ========================================================
    # 1. Convolution blocks
    # ========================================================

    for filters, kernel_size, stride in zip(
        config["filters"],
        config["kernel_sizes"],
        config["strides"]
    ):

        layers.append(
            Conv1D(
                input_channels=input_channels,
                filters=filters,
                kernel_size=kernel_size,
                strides=stride,
                l2_reg=config["l2_reg"]
            )
        )

        layers.append(ReLU())

        # Local pooling
        if config["pooling_type"] == "average":

            layers.append(
                AveragePooling1D(
                    pool_size=config["pool_size"]
                )
            )

        elif config["pooling_type"] == "max":

            layers.append(
                MaxPooling1D(
                    pool_size=config["pool_size"]
                )
            )

        elif config["pooling_type"] != "none":

            raise ValueError("Unsupported pooling type")

        # Output channels become input channels
        # of the next convolution layer
        input_channels = filters

    # ========================================================
    # 2. Global pooling
    # ========================================================

    if config["global_pooling"] == "max":

        layers.append(GlobalMaxPooling1D())

    elif config["global_pooling"] == "average":

        layers.append(GlobalAveragePooling1D())

    else:

        raise ValueError("Unsupported global pooling")

    # ========================================================
    # 3. Hidden dense layer
    # ========================================================

    layers.append(
        Dense(
            input_dim=input_channels,
            output_dim=config["dense_units"],
            l2_reg=config["l2_reg"]
        )
    )

    layers.append(ReLU())

    # ========================================================
    # 4. Output dense layer
    # ========================================================

    layers.append(
        Dense(
            input_dim=config["dense_units"],
            output_dim=num_classes,
            l2_reg=config["l2_reg"]
        )
    )

    layers.append(Softmax())

    # Dropout is not implemented in the builder yet
    if (
        config["dropout_rate"] != 0
        or config["spatial_dropout_rate"] != 0
    ):
        raise NotImplementedError("Dropout not supported yet")

    # ========================================================
    # 5. Construct and compile model
    # ========================================================

    model = Sequential(layers)

    model.compile(
        optimizer=Adam(
            learning_rate=config["learning_rate"]
        ),
        loss=CategoricalCrossentropy()
    )

    return model