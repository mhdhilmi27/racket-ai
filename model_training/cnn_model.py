import tensorflow as tf

from itertools import product
from tensorflow.keras import layers, regularizers
import time
import json
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
# ========================================
# GENERATE PARAMETER GRID
# ========================================

def generate_param_grid():

    param_grid = {

        "filters": [
            [8],
            [16],
            [8, 16],
            [16, 32]
        ],

        "kernel_sizes": [
            [5],
            [15],
            [31],
            [5, 5],
            [15, 9],
            [31, 15]
        ],

        "strides": [
            [1],
            [2],
            [4],
            [1, 1],
            [2, 2],
            [4, 4]
        ],

        "dense_units": [0, 8, 16],

        "pool_size": [1],

        "pooling_type": ["none"],

        "global_pooling": ["average", "max"],

        "l2_reg": [0, 0.0001],

        "dropout_rate": [0],

        "spatial_dropout_rate": [0],

        "learning_rate": [0.001]
    }

    keys = list(param_grid.keys())

    configs = []

    for values in product(*param_grid.values()):

        config = dict(zip(keys, values))

        # Number of convolutional layers must match
        if not (
            len(config["filters"])
            == len(config["kernel_sizes"])
            == len(config["strides"])
        ):
            continue

        configs.append(config)

    return configs


# ========================================
# BUILD CNN MODEL
# ========================================

def build_cnn(
    config,
    input_shape=(200, 6),
    num_classes=4
):

    regularizer = (
        regularizers.l2(config["l2_reg"])
        if config["l2_reg"] > 0
        else None
    )

    model = tf.keras.Sequential()

    model.add(
        layers.Input(shape=input_shape)
    )

    # ========================================
    # CONVOLUTIONAL LAYERS
    # ========================================

    for filters, kernel_size, stride in zip(
        config["filters"],
        config["kernel_sizes"],
        config["strides"]
    ):

        model.add(
            layers.Conv1D(
                filters=filters,
                kernel_size=kernel_size,
                strides=stride,
                padding="same",
                activation="relu",
                kernel_regularizer=regularizer
            )
        )

        # Local pooling
        if config["pool_size"] > 1:

            if config["pooling_type"] == "max":

                model.add(
                    layers.MaxPooling1D(
                        pool_size=config["pool_size"],
                        padding="same"
                    )
                )

            elif config["pooling_type"] == "average":

                model.add(
                    layers.AveragePooling1D(
                        pool_size=config["pool_size"],
                        padding="same"
                    )
                )

        # Spatial dropout
        if config["spatial_dropout_rate"] > 0:

            model.add(
                layers.SpatialDropout1D(
                    config["spatial_dropout_rate"]
                )
            )

    # ========================================
    # GLOBAL POOLING
    # ========================================

    if config["global_pooling"] == "average":

        model.add(
            layers.GlobalAveragePooling1D()
        )

    elif config["global_pooling"] == "max":

        model.add(
            layers.GlobalMaxPooling1D()
        )

    elif config["global_pooling"] == "flatten":

        model.add(layers.Flatten())

    else:

        raise ValueError("Invalid global pooling type")

    # ========================================
    # DENSE LAYER
    # ========================================

    if config["dense_units"] > 0:

        model.add(
            layers.Dense(
                config["dense_units"],
                activation="relu",
                kernel_regularizer=regularizer
            )
        )

    # Dropout
    if config["dropout_rate"] > 0:

        model.add(
            layers.Dropout(
                config["dropout_rate"]
            )
        )

    # ========================================
    # OUTPUT LAYER
    # ========================================

    model.add(
        layers.Dense(
            num_classes,
            activation="softmax"
        )
    )

    # ========================================
    # COMPILE MODEL
    # ========================================

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=config["learning_rate"]
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def calculate_macs(model):

    total_macs = 0

    for layer in model.layers:

        if isinstance(layer, layers.Conv1D):

            output_length = layer.output.shape[1]

            output_channels = layer.filters
            input_channels = layer.kernel.shape[1]

            kernel_size = layer.kernel_size[0]

            macs = (
                output_length
                * output_channels
                * input_channels
                * kernel_size
            )

            total_macs += macs


        elif isinstance(layer, layers.Dense):

            input_units = layer.kernel.shape[0]
            output_units = layer.units

            total_macs += input_units * output_units

    return int(total_macs)

def calculate_receptive_field(config):

    receptive_field = 1
    jump = 1

    for kernel_size, stride in zip(
        config["kernel_sizes"],
        config["strides"]
    ):

        receptive_field += (kernel_size - 1) * jump
        jump *= stride

        if (
            config["pool_size"] > 1
            and config["pooling_type"] in ["max", "average"]
        ):

            receptive_field += (
                config["pool_size"] - 1
            ) * jump

            jump *= config["pool_size"]

    return receptive_field

def grid_search(
    configs,
    X_train,
    y_train,
    X_val,
    y_val,
    epochs=100,
    batch_size=16,
    top_k=10
):

    results = []
    top_models = []

    for idx, config in enumerate(configs):

        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(42)

        print("\n" + "=" * 60)
        print(f"Configuration {idx + 1}/{len(configs)}")
        print(config)

        # ========================================
        # BUILD MODEL
        # ========================================

        model = build_cnn(
            config,
            input_shape=X_train.shape[1:],
            num_classes=4
        )

        num_params = model.count_params()
        macs = calculate_macs(model)
        receptive_field = calculate_receptive_field(config)

        if len(configs) == 1:
            model.summary()

        # ========================================
        # CALLBACKS
        # ========================================

        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=15,
            restore_best_weights=True
        )

        # ========================================
        # TRAIN MODEL
        # ========================================

        start_time = time.perf_counter()

        history = model.fit(
            X_train,
            y_train,

            validation_data=(X_val, y_val),

            epochs=epochs,
            batch_size=batch_size,

            callbacks=[early_stopping],

            shuffle=True,
            verbose=1 if len(configs) == 1 else 0
        )

        training_time = time.perf_counter() - start_time

        # ========================================
        # VALIDATION
        # ========================================

        probabilities = model.predict(
            X_val,
            verbose=0
        )

        predictions = np.argmax(
            probabilities,
            axis=1
        )

        val_accuracy = accuracy_score(
            y_val,
            predictions
        )

        val_f1 = f1_score(
            y_val,
            predictions,
            labels=[0, 1, 2, 3],
            average="macro",
            zero_division=0
        )

        val_loss, _ = model.evaluate(
            X_val,
            y_val,
            verbose=0
        )

        # ========================================
        # STORE RESULTS
        # ========================================

        result = {
            "config_id": idx,

            **config,

            "val_accuracy": val_accuracy,
            "val_f1": val_f1,
            "val_loss": val_loss,

            "parameters": num_params,
            "macs": macs,

            "receptive_field": receptive_field,
            "receptive_field_ms": receptive_field * 10,

            "parameter_memory_kib": num_params * 4 / 1024,
            "training_memory_kib": num_params * 16 / 1024,

            "epochs_trained": len(history.history["loss"]),
            "training_time": training_time
        }

        results.append(result)

        print(f"Validation accuracy: {val_accuracy:.4f}")
        print(f"Validation F1:       {val_f1:.4f}")
        print(f"Validation loss:     {val_loss:.4f}")
        print(f"Parameters:          {num_params}")
        print(f"MACs:                {macs}")
        print(f"Receptive field:     {receptive_field} samples")
        print(f"Training time:       {training_time:.2f} s")

        # ========================================
        # KEEP TOP K MODELS
        # ========================================

        candidate = {
            **result,

            "config": config.copy(),

            "weights": model.get_weights(),

            "history": history.history.copy()
        }

        top_models.append(candidate)

        # Rank by:
        # 1. Higher validation F1
        # 2. Fewer parameters
        # 3. Fewer MACs
        # 4. Lower validation loss

        top_models.sort(
            key=lambda x: (
                -x["val_f1"],
                x["parameters"],
                x["macs"],
                x["val_loss"]
            )
        )

        # Retain only the top K models
        top_models = top_models[:top_k]

        # ========================================
        # DISPLAY CURRENT BEST
        # ========================================

        if top_models:

            print(
                f"Current best F1: "
                f"{top_models[0]['val_f1']:.4f}"
            )

    # ========================================
    # SORT ALL RESULTS
    # ========================================

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by=[
            "val_f1",
            "parameters",
            "macs",
            "val_loss"
        ],
        ascending=[
            False,
            True,
            True,
            True
        ]
    ).reset_index(drop=True)

    # ========================================
    # DISPLAY TOP K MODELS
    # ========================================

    print("\n" + "=" * 60)
    print(f"TOP {len(top_models)} MODELS")
    print("=" * 60)

    for rank, candidate in enumerate(top_models, start=1):

        candidate["rank"] = rank

        print(
            f"Rank {rank:2d} | "
            f"Config {candidate['config_id']:3d} | "
            f"F1: {candidate['val_f1']:.4f} | "
            f"Acc: {candidate['val_accuracy']:.4f} | "
            f"Params: {candidate['parameters']:6d} | "
            f"MACs: {candidate['macs']:8d}"
        )

    tf.keras.backend.clear_session()

    return results_df, top_models

# ========================================
# EVALUATE TOP MODELS ON TEST SET
# ========================================

def evaluate_top_models(
    top_models,
    X_test,
    y_test
):

    test_results = []

    for rank, candidate in enumerate(top_models, start=1):

        tf.keras.backend.clear_session()

        print("\n" + "=" * 60)
        print(f"Testing model rank {rank}/{len(top_models)}")

        # ========================================
        # RECONSTRUCT MODEL
        # ========================================

        model = build_cnn(
            candidate["config"],
            input_shape=X_test.shape[1:],
            num_classes=4
        )

        model.set_weights(candidate["weights"])

        # ========================================
        # TEST EVALUATION
        # ========================================

        test_loss, test_accuracy = model.evaluate(
            X_test,
            y_test,
            verbose=0
        )

        probabilities = model.predict(
            X_test,
            verbose=0
        )

        predictions = np.argmax(
            probabilities,
            axis=1
        )

        test_f1 = f1_score(
            y_test,
            predictions,
            labels=[0, 1, 2, 3],
            average="macro",
            zero_division=0
        )

        class_f1 = f1_score(
            y_test,
            predictions,
            labels=[0, 1, 2, 3],
            average=None,
            zero_division=0
        )

        # ========================================
        # STORE TEST RESULTS
        # ========================================

        result = {
            "rank": rank,
            "config_id": candidate["config_id"],

            **candidate["config"],

            "parameters": candidate["parameters"],
            "macs": candidate["macs"],

            "val_accuracy": candidate["val_accuracy"],
            "val_f1": candidate["val_f1"],
            "val_loss": candidate["val_loss"],

            "test_accuracy": test_accuracy,
            "test_f1": test_f1,
            "test_loss": test_loss,

            "forehand_f1": class_f1[0],
            "backhand_f1": class_f1[1],
            "overhead_f1": class_f1[2],
            "idle_f1": class_f1[3],

            "f1_gap": candidate["val_f1"] - test_f1
        }

        test_results.append(result)

        # Store test results in candidate as well
        candidate.update(result)

        print(f"Parameters:          {candidate['parameters']}")
        print(f"MACs:                {candidate['macs']}")
        print(f"Validation accuracy: {candidate['val_accuracy']:.4f}")
        print(f"Validation F1:       {candidate['val_f1']:.4f}")
        print(f"Test accuracy:       {test_accuracy:.4f}")
        print(f"Test F1:             {test_f1:.4f}")
        print(f"Test loss:           {test_loss:.4f}")

    tf.keras.backend.clear_session()

    test_results_df = pd.DataFrame(test_results)

    return test_results_df

# ========================================
# PLOT TEST CONFUSION MATRIX
# ========================================

def plot_test_confusion_matrix(
    candidate,
    X_test,
    y_test,
    normalize="true"
):

    class_names = [
        "forehand",
        "backhand",
        "overhead",
        "idle"
    ]

    rank = candidate["rank"]

    # ========================================
    # RECONSTRUCT MODEL
    # ========================================

    model = build_cnn(
        candidate["config"],
        input_shape=X_test.shape[1:],
        num_classes=4
    )

    model.set_weights(candidate["weights"])

    # ========================================
    # PREDICTION
    # ========================================

    probabilities = model.predict(
        X_test,
        verbose=0
    )

    predictions = np.argmax(
        probabilities,
        axis=1
    )

    # ========================================
    # CLASSIFICATION REPORT
    # ========================================

    print(f"\nClassification Report - Rank {rank}")

    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1, 2, 3],
            target_names=class_names,
            digits=4,
            zero_division=0
        )
    )

    # ========================================
    # CONFUSION MATRIX
    # ========================================

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1, 2, 3],
        normalize=normalize
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    disp.plot(
        ax=ax,
        cmap="Blues",
        values_format=".2f" if normalize else "d"
    )

    ax.set_title(
        f"Test Confusion Matrix - Rank {rank}\n"
        f"Validation F1: {candidate['val_f1']:.4f} | "
        f"Test F1: {candidate['test_f1']:.4f}"
    )

    plt.tight_layout()

    return fig, ax