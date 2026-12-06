import tensorflow as tf
from pathlib import Path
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

from itertools import product


def generate_param_grid():

    param_grid = {

        "filters": [
            [10],
            [16],
        ],

        "kernel_sizes": [
            [10],
            [15],
            [20],

        ],

        "strides": [
            [2],
            [4],

        ],

        "dense_units": [8, 16],

        "pool_size": [2],

        "pooling_type": ["none", "average", "max"],

        "global_pooling": ["max", "average"],

        "l2_reg": [0, 0.001, 0.0001],

        "dropout_rate": [0],

        "spatial_dropout_rate": [0],

        "learning_rate": [0.001]
    }

    keys = list(param_grid.keys())

    configs = []

    for values in product(*param_grid.values()):

        config = dict(zip(keys, values))

        num_layers = len(config["filters"])

        # ========================================
        # BROADCAST KERNEL SIZES AND STRIDES
        # ========================================

        if len(config["kernel_sizes"]) == 1:
            config["kernel_sizes"] = (
                config["kernel_sizes"] * num_layers
            )

        if len(config["strides"]) == 1:
            config["strides"] = (
                config["strides"] * num_layers
            )

        # ========================================
        # CHECK COMPATIBILITY
        # ========================================

        if not (
            num_layers
            == len(config["kernel_sizes"])
            == len(config["strides"])
        ):
            continue

        # ========================================
        # REMOVE REDUNDANT POOLING CONFIGURATIONS
        # ========================================

        pooling_type = config["pooling_type"]
        pool_size = config["pool_size"]
        global_pooling = config["global_pooling"]

        # Redundancy 1:
        # Pool size does not matter without local pooling
        if pooling_type == "none":

            if pool_size != param_grid["pool_size"][0]:
                continue

            config["pool_size"] = 1

        # Redundancy 2:
        # Local max pooling followed by global max pooling
        # is redundant for a single convolutional layer
        if (
            num_layers == 1
            and pooling_type == "max"
            and global_pooling == "max"
            and config["spatial_dropout_rate"] == 0
        ):
            continue

        configs.append(config)

    print(f"Number of valid configurations: {len(configs)}")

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
    X_test,
    y_test,
    epochs=100,
    batch_size=16,
    top_k=10,
    random_seeds=(42, 123, 456),
    csv_path=None
):

    results = []
    top_models = []
    architecture_results = []

    configs = list(configs)
    random_seeds = list(random_seeds)

    if not configs:
        raise ValueError("No valid configurations")

    if not random_seeds:
        raise ValueError("No random seeds provided")

    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    total_runs = len(configs) * len(random_seeds)
    run_id = 0

    # ========================================
    # INITIALIZE CSV PATH
    # ========================================

    if csv_path is not None:

        csv_path = Path(csv_path)

        csv_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        summary_path = csv_path.with_name(
            f"{csv_path.stem}_summary.csv"
        )

    # ========================================
    # EVALUATION FUNCTION
    # ========================================

    def evaluate_dataset(model, X, y):

        # ========================================
        # TOTAL LOSS
        # ========================================

        evaluation = model.evaluate(
            X,
            y,
            verbose=0,
            return_dict=True
        )

        total_loss = float(evaluation["loss"])

        # ========================================
        # REGULARIZATION LOSS
        # ========================================

        reg_loss = (
            float(tf.add_n(model.losses).numpy())
            if model.losses
            else 0.0
        )

        # ========================================
        # PURE CROSS-ENTROPY LOSS
        # ========================================

        ce_loss = total_loss - reg_loss

        # ========================================
        # PREDICTIONS
        # ========================================

        probabilities = model.predict(
            X,
            verbose=0
        )

        predictions = np.argmax(
            probabilities,
            axis=1
        )

        # ========================================
        # CLASSIFICATION METRICS
        # ========================================

        accuracy = accuracy_score(
            y,
            predictions
        )

        macro_f1 = f1_score(
            y,
            predictions,
            labels=[0, 1, 2, 3],
            average="macro",
            zero_division=0
        )

        class_f1 = f1_score(
            y,
            predictions,
            labels=[0, 1, 2, 3],
            average=None,
            zero_division=0
        )

        return {
            "loss": total_loss,
            "ce_loss": ce_loss,
            "reg_loss": reg_loss,
            "accuracy": float(accuracy),
            "f1": float(macro_f1),
            "class_f1": class_f1,
            "predictions": predictions
        }

    # ========================================
    # GRID SEARCH LOOP
    # ========================================

    for idx, config in enumerate(configs):

        seed_results = []
        seed_models = []

        print("\n" + "=" * 70)
        print(f"Configuration {idx + 1}/{len(configs)}")
        print(config)

        # ========================================
        # RANDOM SEED LOOP
        # ========================================

        for seed in random_seeds:

            run_id += 1

            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(seed)

            print("\n" + "-" * 70)
            print(f"Run {run_id}/{total_runs}")
            print(f"Configuration: {idx + 1}/{len(configs)}")
            print(f"Random seed: {seed}")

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

            parameter_memory_kib = num_params * 4 / 1024
            training_memory_kib = num_params * 16 / 1024

            if len(configs) == 1 and seed == random_seeds[0]:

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
                verbose=1 if total_runs == 1 else 0
            )

            training_time = (
                time.perf_counter() - start_time
            )

            # ========================================
            # TRAINING SET EVALUATION
            # ========================================

            train_metrics = evaluate_dataset(
                model,
                X_train,
                y_train
            )

            # ========================================
            # VALIDATION SET EVALUATION
            # ========================================

            val_metrics = evaluate_dataset(
                model,
                X_val,
                y_val
            )

            # ========================================
            # TEST SET EVALUATION
            # ========================================

            test_metrics = evaluate_dataset(
                model,
                X_test,
                y_test
            )

            # ========================================
            # STORE INDIVIDUAL RUN
            # ========================================

            result = {
                "run_id": run_id,
                "config_id": idx,

                **config,

                "seed": seed,

                # Training performance
                "train_accuracy": train_metrics["accuracy"],
                "train_f1": train_metrics["f1"],
                "train_loss": train_metrics["loss"],
                "train_ce_loss": train_metrics["ce_loss"],
                "train_reg_loss": train_metrics["reg_loss"],

                # Validation performance
                "val_accuracy": val_metrics["accuracy"],
                "val_f1": val_metrics["f1"],
                "val_loss": val_metrics["loss"],
                "val_ce_loss": val_metrics["ce_loss"],
                "val_reg_loss": val_metrics["reg_loss"],

                # Test performance
                "test_accuracy": test_metrics["accuracy"],
                "test_f1": test_metrics["f1"],
                "test_loss": test_metrics["loss"],
                "test_ce_loss": test_metrics["ce_loss"],
                "test_reg_loss": test_metrics["reg_loss"],

                # Individual test class performance
                "forehand_f1": test_metrics["class_f1"][0],
                "backhand_f1": test_metrics["class_f1"][1],
                "overhead_f1": test_metrics["class_f1"][2],
                "idle_f1": test_metrics["class_f1"][3],

                # Generalization gap
                "f1_gap": (
                    val_metrics["f1"]
                    - test_metrics["f1"]
                ),

                "ce_loss_gap": (
                    test_metrics["ce_loss"]
                    - val_metrics["ce_loss"]
                ),

                # Model complexity
                "parameters": num_params,
                "macs": macs,

                "receptive_field": receptive_field,
                "receptive_field_ms": receptive_field * 10,

                "parameter_memory_kib": parameter_memory_kib,
                "training_memory_kib": training_memory_kib,

                # Training information
                "epochs_trained": len(
                    history.history["loss"]
                ),

                "training_time": training_time
            }

            results.append(result)
            seed_results.append(result)

            # ========================================
            # STORE MODEL WEIGHTS
            # ========================================

            candidate = {
                **result,

                "config": config.copy(),

                "weights": model.get_weights(),

                "history": history.history.copy(),

                "train_predictions": train_metrics["predictions"],

                "val_predictions": val_metrics["predictions"],

                "test_predictions": test_metrics["predictions"]
            }

            seed_models.append(candidate)

            # ========================================
            # SAVE INTERMEDIATE CSV
            # ========================================

            if csv_path is not None:

                pd.DataFrame(results).to_csv(
                    csv_path,
                    index=False
                )

            # ========================================
            # DISPLAY INDIVIDUAL RUN
            # ========================================

            for name, metrics in [
                ("TRAINING", train_metrics),
                ("VALIDATION", val_metrics),
                ("TEST", test_metrics)
            ]:

                print(f"\n{name} PERFORMANCE")
                print("-" * 40)

                print(f"Accuracy:            {metrics['accuracy']:.4f}")
                print(f"Macro F1:            {metrics['f1']:.4f}")
                print(f"Total loss:          {metrics['loss']:.6f}")
                print(f"Cross-entropy loss:  {metrics['ce_loss']:.6f}")
                print(f"Regularization loss: {metrics['reg_loss']:.6f}")

            print("\nTEST CLASS PERFORMANCE")
            print("-" * 40)

            print(f"Forehand F1: {test_metrics['class_f1'][0]:.4f}")
            print(f"Backhand F1: {test_metrics['class_f1'][1]:.4f}")
            print(f"Overhead F1: {test_metrics['class_f1'][2]:.4f}")
            print(f"Idle F1:     {test_metrics['class_f1'][3]:.4f}")

            print("\nMODEL COMPLEXITY")
            print("-" * 40)

            print(f"Parameters:       {num_params}")
            print(f"MACs:             {macs}")
            print(f"Receptive field:  {receptive_field} samples")
            print(f"Parameter memory: {parameter_memory_kib:.2f} KiB")
            print(f"Training memory:  {training_memory_kib:.2f} KiB")
            print(f"Training time:    {training_time:.2f} s")

        # ========================================
        # AGGREGATE RESULTS ACROSS RANDOM SEEDS
        # ========================================

        seed_df = pd.DataFrame(seed_results)

        summary = {
            "config_id": idx,

            **config,

            "num_seeds": len(random_seeds),

            "parameters": num_params,
            "macs": macs,

            "receptive_field": receptive_field,
            "receptive_field_ms": receptive_field * 10,

            "parameter_memory_kib": parameter_memory_kib,
            "training_memory_kib": training_memory_kib,

            "total_training_time": seed_df[
                "training_time"
            ].sum()
        }

        metrics_to_aggregate = [

            # Training
            "train_accuracy",
            "train_f1",
            "train_loss",
            "train_ce_loss",
            "train_reg_loss",

            # Validation
            "val_accuracy",
            "val_f1",
            "val_loss",
            "val_ce_loss",
            "val_reg_loss",

            # Test
            "test_accuracy",
            "test_f1",
            "test_loss",
            "test_ce_loss",
            "test_reg_loss",

            # Individual test classes
            "forehand_f1",
            "backhand_f1",
            "overhead_f1",
            "idle_f1",

            # Generalization
            "f1_gap",
            "ce_loss_gap",

            # Training information
            "epochs_trained",
            "training_time"
        ]

        for metric in metrics_to_aggregate:

            summary[f"{metric}_mean"] = (
                seed_df[metric].mean()
            )

            summary[f"{metric}_std"] = (
                seed_df[metric].std(ddof=1)
                if len(seed_df) > 1
                else np.nan
            )

            summary[f"{metric}_min"] = (
                seed_df[metric].min()
            )

            summary[f"{metric}_max"] = (
                seed_df[metric].max()
            )

        architecture_results.append(summary)

        # ========================================
        # SELECT REPRESENTATIVE MODEL
        # ========================================

        representative = min(
            seed_models,

            key=lambda x: (
                abs(
                    x["val_f1"]
                    - summary["val_f1_mean"]
                ),

                abs(
                    x["val_ce_loss"]
                    - summary["val_ce_loss_mean"]
                )
            )
        )

        representative.update(summary)

        # ========================================
        # KEEP TOP K CONFIGURATIONS
        # ========================================

        top_models.append(representative)

        # Prioritize classification performance,
        # then cross-entropy loss, stability,
        # and finally model complexity.

        top_models.sort(
            key=lambda x: (
                -x["val_f1_mean"],

                x["val_ce_loss_mean"],

                x["val_f1_std"]
                if np.isfinite(x["val_f1_std"])
                else 0.0,

                x["parameters"],

                x["macs"]
            )
        )

        top_models = top_models[:top_k]

        # ========================================
        # SAVE INTERMEDIATE SUMMARY
        # ========================================

        if csv_path is not None:

            pd.DataFrame(
                architecture_results
            ).to_csv(
                summary_path,
                index=False
            )

        # ========================================
        # DISPLAY CONFIGURATION SUMMARY
        # ========================================

        print("\n" + "=" * 70)
        print(f"CONFIGURATION {idx + 1} SUMMARY")
        print("=" * 70)

        for prefix, name in [
            ("train", "TRAINING"),
            ("val", "VALIDATION"),
            ("test", "TEST")
        ]:

            print(f"\n{name} PERFORMANCE")
            print("-" * 40)

            for metric, display_name in [
                ("accuracy", "Accuracy"),
                ("f1", "Macro F1"),
                ("loss", "Total loss"),
                ("ce_loss", "Cross-entropy loss"),
                ("reg_loss", "Regularization loss")
            ]:

                mean_value = summary[
                    f"{prefix}_{metric}_mean"
                ]

                std_value = summary[
                    f"{prefix}_{metric}_std"
                ]

                precision = (
                    6 if "loss" in metric else 4
                )

                print(
                    f"{display_name:22s}: "
                    f"{mean_value:.{precision}f} "
                    f"+/- {std_value:.{precision}f}"
                )

        print("\nMODEL COMPLEXITY")
        print("-" * 40)

        print(f"Parameters:       {num_params}")
        print(f"MACs:             {macs}")
        print(f"Training memory:  {training_memory_kib:.2f} KiB")

        print(
            f"Representative seed: "
            f"{representative['seed']}"
        )

        print("\nCURRENT BEST CONFIGURATION")
        print("-" * 40)

        print(
            f"Mean validation F1: "
            f"{top_models[0]['val_f1_mean']:.4f}"
        )

        print(
            f"Mean validation CE loss: "
            f"{top_models[0]['val_ce_loss_mean']:.6f}"
        )

    # ========================================
    # INDIVIDUAL RUN RESULTS
    # ========================================

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by=["config_id", "seed"]
    ).reset_index(drop=True)

    # ========================================
    # CONFIGURATION SUMMARY
    # ========================================

    summary_df = pd.DataFrame(
        architecture_results
    )

    summary_df = summary_df.sort_values(
        by=[
            "val_f1_mean",
            "val_ce_loss_mean",
            "val_f1_std",
            "parameters",
            "macs"
        ],

        ascending=[
            False,
            True,
            True,
            True,
            True
        ]
    ).reset_index(drop=True)

    summary_df.insert(
        0,
        "rank",
        np.arange(1, len(summary_df) + 1)
    )

    # ========================================
    # SAVE FINAL CSV RESULTS
    # ========================================

    if csv_path is not None:

        results_df.to_csv(
            csv_path,
            index=False
        )

        summary_df.to_csv(
            summary_path,
            index=False
        )

        print(f"\nIndividual results: {csv_path}")
        print(f"Configuration summary: {summary_path}")

    # ========================================
    # DISPLAY TOP K CONFIGURATIONS
    # ========================================

    print("\n" + "=" * 70)
    print(f"TOP {len(top_models)} CONFIGURATIONS")
    print("=" * 70)

    for rank, candidate in enumerate(
        top_models,
        start=1
    ):

        candidate["rank"] = rank

        print(
            f"Rank {rank:2d} | "
            f"Config {candidate['config_id']:4d} | "

            f"Val F1: "
            f"{candidate['val_f1_mean']:.4f} "
            f"+/- {candidate['val_f1_std']:.4f} | "

            f"Val CE: "
            f"{candidate['val_ce_loss_mean']:.6f} | "

            f"Test F1: "
            f"{candidate['test_f1_mean']:.4f} "
            f"+/- {candidate['test_f1_std']:.4f} | "

            f"Test CE: "
            f"{candidate['test_ce_loss_mean']:.6f} | "

            f"Params: {candidate['parameters']:6d} | "

            f"MACs: {candidate['macs']:8d}"
        )

    tf.keras.backend.clear_session()

    return results_df, summary_df, top_models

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