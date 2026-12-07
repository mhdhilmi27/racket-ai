#include <iostream>
#include <fstream>
#include <iomanip>
#include <vector>
#include <algorithm>
#include <numeric>
#include <random>
#include <cstring>
#include <chrono>
#include <cstdint>
#include <cstddef>
#include <string>
#include <filesystem>
#include <stdexcept>

#include "model_config.h"
#include "training/trainer.h"


// ============================================================
// 1. Experiment configuration
// ============================================================

constexpr int EPOCHS = 100;

constexpr uint32_t TEST_SEED = 42;

// true:  Load initial weights exported from Python
// false: Randomly initialize weights in C++
constexpr bool USE_EXTERNAL_WEIGHTS = true;

// Shuffle training samples before each epoch
constexpr bool SHUFFLE_DATA = true;

// Dataset directory
const std::filesystem::path DATA_DIR = "test_data";


// ============================================================
// 2. Dataset structure
// ============================================================

struct Dataset
{
    // Input data: (N, WINDOW_SIZE, INPUT_CHANNELS)
    std::vector<float> X;

    // Labels: (N,)
    std::vector<uint8_t> y;

    int num_samples = 0;
};


// ============================================================
// 3. Epoch metrics
// ============================================================

struct EpochMetrics
{
    double ce_loss = 0.0;

    double reg_loss = 0.0;

    double total_loss = 0.0;

    double accuracy = 0.0;

    int num_samples = 0;

    bool success = true;
};


// ============================================================
// 4. Read binary file
//
// T can be float, uint8_t, etc.
// ============================================================

template<typename T>
bool read_binary(
    const std::filesystem::path& filename,
    T* buffer,
    size_t count
)
{
    std::ifstream file(
        filename,
        std::ios::binary
    );

    if (!file)
    {
        std::cerr
            << "Cannot open file: "
            << filename << '\n';

        return false;
    }

    // Expected number of bytes
    const size_t num_bytes =
        count * sizeof(T);

    // Read binary data directly into the buffer
    file.read(
        reinterpret_cast<char*>(buffer),
        static_cast<std::streamsize>(num_bytes)
    );

    // Verify that the file contains exactly
    // the expected number of bytes
    if (
        file.gcount() !=
        static_cast<std::streamsize>(num_bytes)
        ||
        file.peek() != std::char_traits<char>::eof()
    )
    {
        std::cerr
            << "Invalid file size: "
            << filename << '\n';

        return false;
    }

    return true;
}


// ============================================================
// 5. Load a dataset
// ============================================================

bool load_dataset(
    Dataset& dataset,
    const std::string& name,
    int num_samples
)
{
    if (num_samples <= 0)
    {
        std::cerr
            << "Invalid number of samples: "
            << num_samples << '\n';

        return false;
    }

    dataset.num_samples = num_samples;


    // ========================================================
    // Allocate memory
    // ========================================================

    // X: (N, 200, 6)
    dataset.X.resize(
        static_cast<size_t>(num_samples)
        * INPUT_SIZE
    );

    // y: (N,)
    dataset.y.resize(num_samples);


    // ========================================================
    // Load input samples
    // ========================================================

    if (!read_binary(
            DATA_DIR / ("X_" + name + ".bin"),
            dataset.X.data(),
            dataset.X.size()
        ))
    {
        return false;
    }


    // ========================================================
    // Load class labels
    // ========================================================

    if (!read_binary(
            DATA_DIR / ("y_" + name + ".bin"),
            dataset.y.data(),
            dataset.y.size()
        ))
    {
        return false;
    }


    // ========================================================
    // Validate labels
    // ========================================================

    for (uint8_t label : dataset.y)
    {
        if (label >= NUM_CLASSES)
        {
            std::cerr
                << "Invalid class label in "
                << name << " dataset\n";

            return false;
        }
    }


    std::cout
        << name
        << " samples: "
        << dataset.num_samples
        << '\n';

    return true;
}


// ============================================================
// 6. Accumulate batch metrics
//
// Batch metrics are already averaged over their samples.
//
// Multiply by batch size before accumulating,
// especially because the final batch may be smaller.
// ============================================================

void accumulate_metrics(
    EpochMetrics& metrics,
    const TrainingResult& batch_result,
    int batch_size
)
{
    metrics.ce_loss +=
        static_cast<double>(batch_result.ce_loss)
        * batch_size;

    metrics.reg_loss +=
        static_cast<double>(batch_result.reg_loss)
        * batch_size;

    metrics.total_loss +=
        static_cast<double>(batch_result.total_loss)
        * batch_size;

    metrics.accuracy +=
        static_cast<double>(batch_result.accuracy)
        * batch_size;

    metrics.num_samples += batch_size;
}


// ============================================================
// 7. Average accumulated epoch metrics
// ============================================================

void average_metrics(
    EpochMetrics& metrics
)
{
    if (metrics.num_samples == 0)
    {
        metrics.success = false;

        return;
    }

    const double scale =
        1.0 / metrics.num_samples;

    metrics.ce_loss *= scale;

    metrics.reg_loss *= scale;

    metrics.total_loss *= scale;

    metrics.accuracy *= scale;
}


// ============================================================
// 8. Train one epoch
// ============================================================

EpochMetrics train_epoch(
    const Dataset& dataset,
    std::vector<int>& indices,
    std::mt19937& rng
)
{
    EpochMetrics metrics;


    // ========================================================
    // 8.1 Shuffle sample indices
    //
    // Shuffle indices instead of copying the entire dataset.
    // ========================================================

    if (SHUFFLE_DATA)
    {
        std::shuffle(
            indices.begin(),
            indices.end(),
            rng
        );
    }


    // ========================================================
    // 8.2 Allocate mini-batch buffers
    //
    // batch_data:   (BATCH_SIZE, 200, 6)
    // batch_labels: (BATCH_SIZE,)
    //
    // These buffers are reused for every batch.
    // ========================================================

    static float batch_data[
        BATCH_SIZE * INPUT_SIZE
    ];

    static uint8_t batch_labels[
        BATCH_SIZE
    ];


    // ========================================================
    // 8.3 Mini-batch training loop
    // ========================================================

    for (
        int start = 0;
        start < dataset.num_samples;
        start += BATCH_SIZE
    )
    {
        // The last batch may contain fewer samples
        // than BATCH_SIZE.

        const int current_batch_size =
            std::min(
                BATCH_SIZE,
                dataset.num_samples - start
            );


        // ====================================================
        // 8.4 Extract one mini-batch
        // ====================================================

        for (
            int n = 0;
            n < current_batch_size;
            n++
        )
        {
            // Sample index after shuffling
            const int sample_id =
                indices[start + n];


            // ------------------------------------------------
            // Source sample
            //
            // dataset.X: (N, 200, 6)
            //
            // source points to sample sample_id.
            // ------------------------------------------------

            const float* source =
                dataset.X.data()
                + static_cast<size_t>(sample_id)
                * INPUT_SIZE;


            // ------------------------------------------------
            // Destination sample
            //
            // batch_data: (B, 200, 6)
            //
            // destination points to sample n.
            // ------------------------------------------------

            float* destination =
                batch_data + n * INPUT_SIZE;


            // Copy one complete IMU sample
            std::memcpy(
                destination,
                source,
                INPUT_SIZE * sizeof(float)
            );


            // Copy the corresponding label
            batch_labels[n] =
                dataset.y[sample_id];
        }


        // ====================================================
        // 8.5 Train one mini-batch
        //
        // Internally:
        //
        // 1. Reset parameter gradients
        // 2. Forward each sample
        // 3. Backward each sample
        // 4. Accumulate parameter gradients
        // 5. Average batch gradients
        // 6. Add L2 gradients
        // 7. Perform ONE Adam update
        // ====================================================

        TrainingResult result = train_batch(
            batch_data,
            batch_labels,
            static_cast<uint16_t>(
                current_batch_size
            )
        );


        // Check training status
        if (!result.success)
        {
            std::cerr
                << "Batch training failed at sample "
                << start << '\n';

            metrics.success = false;

            return metrics;
        }


        // ====================================================
        // 8.6 Accumulate batch metrics
        // ====================================================

        accumulate_metrics(
            metrics,
            result,
            current_batch_size
        );
    }


    // ========================================================
    // 8.7 Calculate average epoch metrics
    // ========================================================

    average_metrics(metrics);

    return metrics;
}


// ============================================================
// 9. Evaluate a complete dataset
//
// No gradient calculation or parameter updates.
// ============================================================

EpochMetrics evaluate_dataset(
    const Dataset& dataset
)
{
    EpochMetrics metrics;


    // Process the dataset in batches
    for (
        int start = 0;
        start < dataset.num_samples;
        start += BATCH_SIZE
    )
    {
        const int current_batch_size =
            std::min(
                BATCH_SIZE,
                dataset.num_samples - start
            );


        // No need to copy data into a separate batch buffer,
        // because evaluation does not require shuffling.

        const float* batch_data =
            dataset.X.data()
            + static_cast<size_t>(start)
            * INPUT_SIZE;


        const uint8_t* batch_labels =
            dataset.y.data() + start;


        // Evaluate without updating parameters
        TrainingResult result = evaluate_batch(
            batch_data,
            batch_labels,
            static_cast<uint16_t>(
                current_batch_size
            )
        );


        if (!result.success)
        {
            std::cerr
                << "Evaluation failed at sample "
                << start << '\n';

            metrics.success = false;

            return metrics;
        }


        accumulate_metrics(
            metrics,
            result,
            current_batch_size
        );
    }


    average_metrics(metrics);

    return metrics;
}


// ============================================================
// 10. Save trained model parameters
// ============================================================

bool save_model(
    const std::filesystem::path& filename
)
{
    // One-dimensional parameter array
    std::vector<float> model_weights(
        NUM_PARAMS
    );


    // Retrieve parameters from the trainer
    get_model_weights(
        model_weights.data()
    );


    // Open output binary file
    std::ofstream file(
        filename,
        std::ios::binary
    );

    if (!file)
    {
        std::cerr
            << "Cannot create model file: "
            << filename << '\n';

        return false;
    }


    // Save all weights and biases
    file.write(
        reinterpret_cast<const char*>(
            model_weights.data()
        ),
        static_cast<std::streamsize>(
            model_weights.size() * sizeof(float)
        )
    );

    return static_cast<bool>(file);
}


// ============================================================
// 11. Print evaluation results
// ============================================================

void print_metrics(
    const std::string& title,
    const EpochMetrics& metrics
)
{
    std::cout
        << "\n========================================\n"
        << title
        << "\n========================================\n";

    std::cout
        << "Samples:    "
        << metrics.num_samples << '\n'

        << "CE loss:    "
        << metrics.ce_loss << '\n'

        << "Reg loss:   "
        << metrics.reg_loss << '\n'

        << "Total loss: "
        << metrics.total_loss << '\n'

        << "Accuracy:   "
        << metrics.accuracy << '\n';
}


// ============================================================
// 12. Main experiment
// ============================================================

int main()
{
    std::cout
        << std::fixed
        << std::setprecision(6);


    std::cout
        << "========================================\n"
        << "C++ CNN TRAINING VERIFICATION\n"
        << "========================================\n";


    // ========================================================
    // 12.1 Check dataset directory
    // ========================================================

    if (!std::filesystem::exists(DATA_DIR))
    {
        std::cerr
            << "Dataset directory does not exist: "
            << DATA_DIR << '\n';

        std::cerr
            << "Current working directory: "
            << std::filesystem::current_path()
            << '\n';

        return 1;
    }


    // ========================================================
    // 12.2 Read dataset information
    // ========================================================

    std::ifstream info(
        DATA_DIR / "dataset_info.txt"
    );

    if (!info)
    {
        std::cerr
            << "Cannot open dataset_info.txt\n";

        return 1;
    }


    int num_train = 0;
    int num_val = 0;
    int num_test = 0;

    int window_size = 0;
    int num_channels = 0;
    int num_classes = 0;


    if (!(info >> num_train
               >> num_val
               >> num_test
               >> window_size
               >> num_channels
               >> num_classes))
    {
        std::cerr
            << "Invalid dataset information\n";

        return 1;
    }


    // ========================================================
    // 12.3 Verify dataset dimensions
    // ========================================================

    if (
        window_size != WINDOW_SIZE ||
        num_channels != INPUT_CHANNELS ||
        num_classes != NUM_CLASSES
    )
    {
        std::cerr
            << "Model and dataset dimension mismatch\n";

        std::cerr
            << "Dataset input: "
            << window_size
            << " x "
            << num_channels
            << '\n';

        std::cerr
            << "Model input: "
            << WINDOW_SIZE
            << " x "
            << INPUT_CHANNELS
            << '\n';

        return 1;
    }


    // ========================================================
    // 12.4 Load datasets
    // ========================================================

    Dataset train_data;

    Dataset val_data;

    Dataset test_data;


    if (!load_dataset(
            train_data,
            "train",
            num_train
        ))
    {
        return 1;
    }


    if (!load_dataset(
            val_data,
            "val",
            num_val
        ))
    {
        return 1;
    }


    if (!load_dataset(
            test_data,
            "test",
            num_test
        ))
    {
        return 1;
    }


    // ========================================================
    // 12.5 Initialize model parameters
    // ========================================================

    if (USE_EXTERNAL_WEIGHTS)
    {
        // Receive flattened initial weights from Python
        std::vector<float> initial_weights(
            NUM_PARAMS
        );


        if (!read_binary(
                DATA_DIR / "initial_weights.bin",
                initial_weights.data(),
                NUM_PARAMS
            ))
        {
            return 1;
        }


        // Initialize CNN with external parameters
        bool success = initialize_training(
            true,
            initial_weights.data(),
            NUM_PARAMS,
            TEST_SEED
        );


        if (!success)
        {
            std::cerr
                << "External weight initialization failed\n";

            return 1;
        }


        std::cout
            << "\nUsing Python initial weights\n";
    }
    else
    {
        // Initialize CNN with random parameters
        bool success = initialize_training(
            false,
            nullptr,
            0,
            TEST_SEED
        );


        if (!success)
        {
            std::cerr
                << "Random initialization failed\n";

            return 1;
        }


        std::cout
            << "\nUsing C++ random initialization\n";
    }


    // ========================================================
    // 12.6 Display model configuration
    // ========================================================

    std::cout
        << "\n========================================\n"
        << "MODEL CONFIGURATION\n"
        << "========================================\n";


    std::cout
        << "Window size:       "
        << WINDOW_SIZE << '\n'

        << "Input channels:    "
        << INPUT_CHANNELS << '\n'

        << "Number of classes: "
        << NUM_CLASSES << '\n'

        << "Conv filters:      "
        << CONV_FILTERS << '\n'

        << "Kernel size:       "
        << CONV_KERNEL_SIZE << '\n'

        << "Conv stride:       "
        << CONV_STRIDE << '\n'

        << "Pool size:         "
        << POOL_SIZE << '\n'

        << "Dense units:       "
        << DENSE_UNITS << '\n'

        << "Total parameters:  "
        << NUM_PARAMS << '\n'

        << "Batch size:        "
        << BATCH_SIZE << '\n'

        << "Learning rate:     "
        << LEARNING_RATE << '\n'

        << "L2 regularization: "
        << L2_REG << '\n'

        << "Adam beta1:        "
        << ADAM_BETA1 << '\n'

        << "Adam beta2:        "
        << ADAM_BETA2 << '\n'

        << "Epochs:            "
        << EPOCHS << '\n';


    // ========================================================
    // 12.7 Initialize sample indices
    //
    // indices = [0, 1, 2, ..., N-1]
    // ========================================================

    std::vector<int> indices(num_train);

    std::iota(
        indices.begin(),
        indices.end(),
        0
    );


    // Random generator for dataset shuffling
    std::mt19937 rng(TEST_SEED);


    // ========================================================
    // 12.8 Evaluate initial model
    // ========================================================

    EpochMetrics initial_train =
        evaluate_dataset(train_data);

    EpochMetrics initial_val =
        evaluate_dataset(val_data);


    if (!initial_train.success ||
        !initial_val.success)
    {
        std::cerr
            << "Initial model evaluation failed\n";

        return 1;
    }


    print_metrics(
        "INITIAL TRAINING PERFORMANCE",
        initial_train
    );

    print_metrics(
        "INITIAL VALIDATION PERFORMANCE",
        initial_val
    );


    // Evaluation must not update Adam
    if (get_optimizer_step() != 0)
    {
        std::cerr
            << "Optimizer was modified during evaluation\n";

        return 1;
    }


    // ========================================================
    // 12.9 Create training history file
    // ========================================================

    std::ofstream history(
        DATA_DIR / "cpp_history.csv"
    );


    if (!history)
    {
        std::cerr
            << "Cannot create training history file\n";

        return 1;
    }


    history << std::fixed
            << std::setprecision(9);


    history
        << "epoch,"
        << "ce_loss,"
        << "reg_loss,"
        << "total_loss,"
        << "accuracy,"
        << "val_ce_loss,"
        << "val_reg_loss,"
        << "val_total_loss,"
        << "val_accuracy,"
        << "time_ms,"
        << "adam_step\n";


    // ========================================================
    // 12.10 Calculate number of batches per epoch
    //
    // ceil(N / BATCH_SIZE)
    // ========================================================

    const uint64_t batches_per_epoch =
        (
            static_cast<uint64_t>(num_train)
            + BATCH_SIZE - 1
        )
        / BATCH_SIZE;


    std::cout
        << "\nBatches per epoch: "
        << batches_per_epoch << '\n';


    // ========================================================
    // 12.11 Main training loop
    // ========================================================

    double total_training_time_ms = 0.0;


    std::cout
        << "\n========================================\n"
        << "START TRAINING\n"
        << "========================================\n";


    for (int epoch = 0; epoch < EPOCHS; epoch++)
    {
        // ====================================================
        // Record training start time
        // ====================================================

        const auto start_time =
            std::chrono::steady_clock::now();


        // ====================================================
        // Train one epoch
        // ====================================================

        EpochMetrics train_metrics = train_epoch(
            train_data,
            indices,
            rng
        );


        if (!train_metrics.success)
        {
            std::cerr
                << "Training failed at epoch "
                << epoch + 1 << '\n';

            return 1;
        }


        // ====================================================
        // Record training end time
        //
        // Validation time is excluded.
        // ====================================================

        const auto end_time =
            std::chrono::steady_clock::now();


        const double elapsed_ms =
            std::chrono::duration<
                double,
                std::milli
            >(
                end_time - start_time
            ).count();


        total_training_time_ms += elapsed_ms;


        // ====================================================
        // Evaluate validation dataset
        // ====================================================

        EpochMetrics val_metrics =
            evaluate_dataset(val_data);


        if (!val_metrics.success)
        {
            std::cerr
                << "Validation failed at epoch "
                << epoch + 1 << '\n';

            return 1;
        }


        // ====================================================
        // Verify Adam step counter
        //
        // There must be exactly one optimizer step per batch.
        // ====================================================

        const uint64_t expected_steps =
            static_cast<uint64_t>(epoch + 1)
            * batches_per_epoch;


        const uint64_t actual_steps =
            get_optimizer_step();


        if (actual_steps != expected_steps)
        {
            std::cerr
                << "Unexpected Adam step count\n";

            std::cerr
                << "Expected: "
                << expected_steps << '\n';

            std::cerr
                << "Actual: "
                << actual_steps << '\n';

            return 1;
        }


        // ====================================================
        // Print epoch results
        // ====================================================

        std::cout
            << "Epoch "
            << std::setw(3)
            << epoch + 1
            << "/"
            << EPOCHS

            << " | CE: "
            << train_metrics.ce_loss

            << " | Reg: "
            << train_metrics.reg_loss

            << " | Total: "
            << train_metrics.total_loss

            << " | Acc: "
            << train_metrics.accuracy

            << " | Val CE: "
            << val_metrics.ce_loss

            << " | Val Acc: "
            << val_metrics.accuracy

            << " | Time: "
            << elapsed_ms
            << " ms"

            << " | Adam: "
            << actual_steps

            << '\n';


        // ====================================================
        // Save epoch results to CSV
        // ====================================================

        history
            << epoch + 1 << ","

            << train_metrics.ce_loss << ","
            << train_metrics.reg_loss << ","
            << train_metrics.total_loss << ","
            << train_metrics.accuracy << ","

            << val_metrics.ce_loss << ","
            << val_metrics.reg_loss << ","
            << val_metrics.total_loss << ","
            << val_metrics.accuracy << ","

            << elapsed_ms << ","
            << actual_steps << '\n';


        // Save after every epoch
        history.flush();

        if (!history)
        {
            std::cerr
                << "Failed to write training history\n";

            return 1;
        }
    }


    // ========================================================
    // 12.12 Final model evaluation
    //
    // All datasets are evaluated using the final model.
    // ========================================================

    EpochMetrics final_train =
        evaluate_dataset(train_data);

    EpochMetrics final_val =
        evaluate_dataset(val_data);

    EpochMetrics final_test =
        evaluate_dataset(test_data);


    if (!final_train.success ||
        !final_val.success ||
        !final_test.success)
    {
        std::cerr
            << "Final evaluation failed\n";

        return 1;
    }


    print_metrics(
        "FINAL TRAINING PERFORMANCE",
        final_train
    );

    print_metrics(
        "FINAL VALIDATION PERFORMANCE",
        final_val
    );

    print_metrics(
        "FINAL TEST PERFORMANCE",
        final_test
    );


    // ========================================================
    // 12.13 Save final evaluation results
    // ========================================================

    std::ofstream final_results(
        DATA_DIR / "cpp_final_results.csv"
    );

    if (!final_results)
    {
        std::cerr
            << "Cannot create final results file\n";

        return 1;
    }


    final_results
        << std::fixed
        << std::setprecision(9);


    final_results
        << "dataset,"
        << "ce_loss,"
        << "reg_loss,"
        << "total_loss,"
        << "accuracy,"
        << "num_samples\n";


    auto save_final_metrics =
        [&](const std::string& name,
            const EpochMetrics& metrics)
    {
        final_results
            << name << ","
            << metrics.ce_loss << ","
            << metrics.reg_loss << ","
            << metrics.total_loss << ","
            << metrics.accuracy << ","
            << metrics.num_samples << '\n';
    };


    save_final_metrics("train", final_train);

    save_final_metrics("val", final_val);

    save_final_metrics("test", final_test);


    // ========================================================
    // 12.14 Export final trained model
    // ========================================================

    if (!save_model(
            DATA_DIR / "cpp_trained_weights.bin"
        ))
    {
        std::cerr
            << "Failed to save trained model\n";

        return 1;
    }


    // ========================================================
    // 12.15 Training summary
    // ========================================================

    std::cout
        << "\n========================================\n"
        << "TRAINING SUMMARY\n"
        << "========================================\n";


    std::cout
        << "Total epochs: "
        << EPOCHS << '\n'

        << "Total Adam steps: "
        << get_optimizer_step() << '\n'

        << "Total training time: "
        << total_training_time_ms / 1000.0
        << " seconds\n"

        << "Average epoch time: "
        << total_training_time_ms / EPOCHS
        << " ms\n"

        << "Initial train CE: "
        << initial_train.ce_loss << '\n'

        << "Final train CE: "
        << final_train.ce_loss << '\n'

        << "Final test accuracy: "
        << final_test.accuracy << '\n';


    std::cout
        << "\nOutput files:\n"

        << DATA_DIR / "cpp_history.csv"
        << '\n'

        << DATA_DIR / "cpp_final_results.csv"
        << '\n'

        << DATA_DIR / "cpp_trained_weights.bin"
        << '\n';


    std::cout
        << "\nTraining completed successfully.\n";


    return 0;
}