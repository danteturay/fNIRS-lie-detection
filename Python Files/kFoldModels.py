import scipy.io
import numpy as np
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv1D, MaxPooling1D, LSTM, Input, Concatenate
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import pandas as pd

# Sets deactivated channels to 0
def maskChannels(true_data, lie_data, measList):
    measListAct = []
    for i in measList:
        measListAct.append(int(i[0]))

    active_channels_mask = np.array(measListAct)
    active_channels_mask_expanded = active_channels_mask[None, None, :, None]

    masked_true_data = true_data * active_channels_mask_expanded
    masked_lie_data = lie_data * active_channels_mask_expanded
    return masked_true_data, masked_lie_data


def load_participant_data(mat_file_path):
    """Loads participant fNIRS data from a .mat file."""
    data = scipy.io.loadmat(mat_file_path)

    true_data = data['trueData']  # shape: (61, 3, 432, 5)
    lie_data = data['lieData']  # shape: (61, 3, 432, 5)
    measListAct_raw = data['measListActExport']  # shape: (432, 1)

    return true_data, lie_data, measListAct_raw


# Extract arrays
# True data and lie_data in have to shape (61, 3, 432, 5) which is (time points, concentrations, channels, trials)
# measListAct is a list of the active channels

participant_files = [
    'data/participant1_data.mat',
    'data/participant2_data.mat',
    'data/participant3_data.mat',
    'data/participant4_data.mat',
    'data/participant5_data.mat',
    'data/participant6_data.mat',
    'data/participant7_data.mat',
    'data/participant8_data.mat',
    'data/participant9_data.mat',
    'data/participant10_data.mat'
]

true_data_list = []
lie_data_list = []

for file in participant_files:
    true_raw, lie_raw, measListAct = load_participant_data(file)
    true_masked, lie_masked = maskChannels(true_raw, lie_raw, measListAct)
    print(true_masked.shape)
    true_data_list.append(true_masked)
    lie_data_list.append(lie_masked)


# ========== DATA PREPARATION ===========
# First prepare the data for CNN and LSTM formats

# Function to reshape data appropriately for models
def prepare_data_for_models(true_data_list, lie_data_list):
    # For CNN model: shape (samples, timesteps, features)
    # For LSTM model: shape (samples, timesteps, features)

    all_true_samples = []
    all_lie_samples = []

    for p_true, p_lie in zip(true_data_list, lie_data_list):
        # Original shape: (61, 3, 432, 5) - (time points, HbO/HbR/HbT, channels, trials)

        # Reshape for each trial to be a sample
        for trial in range(p_true.shape[3]):
            # Get this trial's data
            true_trial = p_true[:, :, :, trial]  # shape: (61, 3, 432)
            lie_trial = p_lie[:, :, :, trial]  # shape: (61, 3, 432)

            # Reshape to (61 time points, 3*432 features)
            true_reshaped = true_trial.reshape(true_trial.shape[0], -1)  # shape: (61, 3*432)
            lie_reshaped = lie_trial.reshape(lie_trial.shape[0], -1)  # shape: (61, 3*432)

            all_true_samples.append(true_reshaped)
            all_lie_samples.append(lie_reshaped)

    # Stack all samples
    X_true = np.array(all_true_samples)  # Shape: (num_participants*5, 61, 3*432)
    X_lie = np.array(all_lie_samples)  # Shape: (num_participants*5, 61, 3*432)

    # Create labels
    y_true = np.zeros(X_true.shape[0])
    y_lie = np.ones(X_lie.shape[0])

    # Combine data
    X = np.concatenate([X_true, X_lie], axis=0)
    y = np.concatenate([y_true, y_lie], axis=0)

    return X, y


# Prepare data
X, y = prepare_data_for_models(true_data_list, lie_data_list)
print(f"Final data shape: {X.shape}")  # Should be (num_samples, 61, 3*432)


# ===========MODEL==========
def create_cnn_model(input_shape):
    model = Sequential([
        # 1D Convolutional layers along the time dimension
        Conv1D(64, kernel_size=3, activation='relu', input_shape=input_shape),
        MaxPooling1D(pool_size=2),
        Dropout(0.2),

        Conv1D(128, kernel_size=3, activation='relu'),
        MaxPooling1D(pool_size=2),
        Dropout(0.2),

        Conv1D(256, kernel_size=3, activation='relu'),
        MaxPooling1D(pool_size=2),
        Dropout(0.3),

        # Flatten the outputs to feed into dense layers
        Flatten(),

        # Dense layers
        Dense(128, activation='relu'),
        Dropout(0.4),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(1, activation='sigmoid')
    ])

    # Compile the model
    model.compile(
        optimizer=Adam(learning_rate=0.0005),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return model


def create_lstm_model(input_shape):
    model = Sequential([
        # LSTM layers
        LSTM(64, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),

        LSTM(128, return_sequences=True),
        Dropout(0.2),

        LSTM(64, return_sequences=False),
        Dropout(0.3),

        # Dense layers for classification
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dropout(0.2),
        Dense(1, activation='sigmoid')
    ])

    # Compile the model
    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return model


def create_hybrid_model(input_shape):
    input_layer = Input(shape=input_shape)

    # CNN branch
    cnn = Conv1D(64, kernel_size=3, activation='relu')(input_layer)
    cnn = MaxPooling1D(pool_size=2)(cnn)
    cnn = Conv1D(128, kernel_size=3, activation='relu')(cnn)
    cnn = MaxPooling1D(pool_size=2)(cnn)
    cnn = Flatten()(cnn)

    # LSTM branch
    lstm = LSTM(64, return_sequences=True)(input_layer)
    lstm = LSTM(64)(lstm)

    # Combine branches
    combined = Concatenate()([cnn, lstm])

    # Output layers
    x = Dense(128, activation='relu')(combined)
    x = Dropout(0.3)(x)
    x = Dense(64, activation='relu')(x)
    x = Dropout(0.2)(x)
    output = Dense(1, activation='sigmoid')(x)

    # Create model
    model = Model(inputs=input_layer, outputs=output)

    # Compile the model
    model.compile(
        optimizer=Adam(learning_rate=0.0005),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return model


# =================== CROSS-VALIDATION IMPLEMENTATION ===================

def train_model_on_fold(model, X_train, y_train, X_val, y_val, model_name, fold):
    """Train a model on a single fold with validation"""

    # Define callbacks
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=15,
        restore_best_weights=True,
        verbose=1
    )

    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=0.00001,
        verbose=1
    )

    # Train the model
    history = model.fit(
        X_train, y_train,
        epochs=50,
        batch_size=32,
        validation_data=(X_val, y_val),
        callbacks=[early_stopping, reduce_lr],
        verbose=1
    )

    return model, history


def cross_validate_model(model_creator, model_name, X, y, n_folds=5):
    """Perform k-fold cross-validation on a model"""

    # Initialize KFold
    kfold = KFold(n_splits=n_folds, shuffle=True, random_state=11)

    # Lists to store resultsDist80(25 28)
    fold_accuracies = []
    fold_histories = []
    fold_confusion_matrices = []
    fold_reports = []

    # Track fold number
    current_fold = 1

    # Iterate through folds
    for train_idx, test_idx in kfold.split(X):
        print(f"\n--- Training {model_name} - Fold {current_fold}/{n_folds} ---")

        # Split data for this fold
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Normalize features for this fold
        samples, timesteps, features = X_train.shape
        X_train_reshaped = X_train.reshape(-1, features)
        X_test_reshaped = X_test.reshape(-1, features)

        scaler = StandardScaler()
        X_train_normalized = scaler.fit_transform(X_train_reshaped)
        X_test_normalized = scaler.transform(X_test_reshaped)

        X_train = X_train_normalized.reshape(X_train.shape)
        X_test = X_test_normalized.reshape(X_test.shape)

        # Create a fresh model for this fold
        input_shape = (X_train.shape[1], X_train.shape[2])
        model = model_creator(input_shape)

        # Train model on this fold
        model, history = train_model_on_fold(
            model, X_train, y_train, X_test, y_test,
            f"{model_name}_fold{current_fold}", current_fold
        )

        # Evaluate on test set
        loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
        print(f"{model_name} - Fold {current_fold} Test Accuracy: {accuracy:.4f}")

        # Make predictions
        y_pred_prob = model.predict(X_test)
        y_pred = (y_pred_prob > 0.5).astype(int)

        # Store resultsDist80(25 28)
        fold_accuracies.append(accuracy)
        fold_histories.append(history)
        fold_confusion_matrices.append(confusion_matrix(y_test, y_pred))
        fold_reports.append(classification_report(y_test, y_pred, output_dict=True))

        # Save model for this fold
        model.save(f'{model_name}_fold{current_fold}.h5')
        if model_name == "CNN" and current_fold == 1:
            # netron.start('CNN_fold1.h5')
            model.summary()
        elif model_name == "LSTM" and current_fold == 1:
            # netron.start("LSTM_fold1.h5")
            model.summary()
        elif model_name == "Hybrid" and current_fold == 1:
            # netron.start("Hybrid_fold1.h5")
            model.summary()

        # Increment fold counter
        current_fold += 1

    # Calculate and print average
    avg_accuracy = np.mean(fold_accuracies)
    print(f"\n{model_name} - Average accuracy across {n_folds} folds: {avg_accuracy:.4f}")
    print(f"{model_name} - Accuracy for each fold: {fold_accuracies}")

    return {
        'model_name': model_name,
        'fold_accuracies': fold_accuracies,
        'avg_accuracy': avg_accuracy,
        'fold_histories': fold_histories,
        'fold_confusion_matrices': fold_confusion_matrices,
        'fold_reports': fold_reports
    }


def plot_cv_results(cv_results, n_folds=5):
    """Plot cross-validation training curves and accuracy distributions"""
    model_name = cv_results['model_name']
    histories = cv_results['fold_histories']

    # Plot training curves
    plt.figure(figsize=(15, 10))

    # Plot accuracy
    plt.subplot(2, 2, 1)
    for i in range(n_folds):
        plt.plot(histories[i].history['accuracy'], label=f'Fold {i + 1}')
    plt.title(f'{model_name} - Training Accuracy Across Folds')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend()

    # Plot validation accuracy
    plt.subplot(2, 2, 2)
    for i in range(n_folds):
        plt.plot(histories[i].history['val_accuracy'], label=f'Fold {i + 1}')
    plt.title(f'{model_name} - Validation Accuracy Across Folds')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend()

    # Plot loss
    plt.subplot(2, 2, 3)
    for i in range(n_folds):
        plt.plot(histories[i].history['loss'], label=f'Fold {i + 1}')
    plt.title(f'{model_name} - Training Loss Across Folds')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend()

    # Plot validation loss
    plt.subplot(2, 2, 4)
    for i in range(n_folds):
        plt.plot(histories[i].history['val_loss'], label=f'Fold {i + 1}')
    plt.title(f'{model_name} - Validation Loss Across Folds')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend()

    plt.tight_layout()
    plt.savefig(f'{model_name}_cv_training_history.png')
    plt.show()

    # Plot accuracy distribution
    plt.figure(figsize=(10, 6))
    plt.bar(range(1, n_folds + 1), cv_results['fold_accuracies'])
    plt.axhline(y=cv_results['avg_accuracy'], color='r', linestyle='-',
                label=f'Average: {cv_results["avg_accuracy"]:.4f}')
    plt.xlabel('Fold')
    plt.ylabel('Accuracy')
    plt.title(f'{model_name} - Accuracy Across Folds')
    plt.xticks(range(1, n_folds + 1))
    plt.ylim(0, 1)
    plt.legend()
    plt.savefig(f'{model_name}_cv_accuracy.png')
    plt.show()


def compare_model_results(all_cv_results, n_folds=5):
    """Compare performance across different models"""

    # Extract model names and accuracies
    model_names = [result['model_name'] for result in all_cv_results]
    avg_accuracies = [result['avg_accuracy'] for result in all_cv_results]
    fold_accuracies = [result['fold_accuracies'] for result in all_cv_results]

    # Create a DataFrame for easy comparison
    comparison_df = pd.DataFrame({
        'Model': model_names,
        'Average Accuracy': avg_accuracies
    })

    # Add fold-specific accuracies
    for i in range(n_folds):
        comparison_df[f'Fold {i + 1} Accuracy'] = [accs[i] for accs in fold_accuracies]

    print("Model Comparison:")
    print(comparison_df)

    # Plot average accuracies
    plt.figure(figsize=(12, 8))

    # Bar chart of average accuracies
    plt.subplot(2, 1, 1)
    plt.bar(model_names, avg_accuracies)
    plt.ylabel('Average Accuracy')
    plt.title('Average Model Performance Across All Folds')
    plt.ylim(0, 1)

    # Box plot of accuracy distributions
    plt.subplot(2, 1, 2)
    plt.boxplot([result['fold_accuracies'] for result in all_cv_results], labels=model_names)
    plt.ylabel('Accuracy')
    plt.title('Accuracy Distribution Across Folds')
    plt.ylim(0, 1)

    plt.tight_layout()
    plt.savefig('model_comparison_cv.png')
    plt.show()

    # Plot validation curves for all models
    plt.figure(figsize=(15, 10))

    # First plot: validation accuracy
    plt.subplot(1, 2, 1)
    for result in all_cv_results:
        # Average validation accuracy across folds
        avg_val_acc = np.zeros(len(result['fold_histories'][0].history['val_accuracy']))
        for hist in result['fold_histories']:
            # Handle different lengths by padding with NaN
            hist_len = len(hist.history['val_accuracy'])
            avg_val_acc[:hist_len] += np.array(hist.history['val_accuracy'])

        # Find max length across histories
        max_len = max(len(hist.history['val_accuracy']) for hist in result['fold_histories'])
        valid_counts = np.zeros(max_len)

        # Count valid entries at each epoch
        for hist in result['fold_histories']:
            hist_len = len(hist.history['val_accuracy'])
            valid_counts[:hist_len] += 1

        # Calculate average
        avg_val_acc = avg_val_acc / valid_counts

        # Plot
        plt.plot(avg_val_acc, label=result['model_name'])

    plt.title('Average Validation Accuracy Across Folds')
    plt.ylabel('Validation Accuracy')
    plt.xlabel('Epoch')
    plt.legend()

    # Second plot: validation loss
    plt.subplot(1, 2, 2)
    for result in all_cv_results:
        # Average validation loss across folds
        avg_val_loss = np.zeros(len(result['fold_histories'][0].history['val_loss']))
        for hist in result['fold_histories']:
            # Handle different lengths by padding with NaN
            hist_len = len(hist.history['val_loss'])
            avg_val_loss[:hist_len] += np.array(hist.history['val_loss'])

        # Find max length across histories
        max_len = max(len(hist.history['val_loss']) for hist in result['fold_histories'])
        valid_counts = np.zeros(max_len)

        # Count valid entries at each epoch
        for hist in result['fold_histories']:
            hist_len = len(hist.history['val_loss'])
            valid_counts[:hist_len] += 1

        # Calculate average
        avg_val_loss = avg_val_loss / valid_counts

        # Plot
        plt.plot(avg_val_loss, label=result['model_name'])

    plt.title('Average Validation Loss Across Folds')
    plt.ylabel('Validation Loss')
    plt.xlabel('Epoch')
    plt.legend()

    plt.tight_layout()
    plt.savefig('model_comparison_training_cv.png')
    plt.show()

    return comparison_df


def plot_confusion_matrices(cv_results, n_folds=5):
    """Visualize confusion matrices for each fold and the average confusion matrix."""
    import numpy as np
    import matplotlib.pyplot as plt

    model_name = cv_results['model_name']
    confusion_matrices = cv_results['fold_confusion_matrices']

    # Create figure for individual fold confusion matrices
    plt.figure(figsize=(15, 10))

    # Plot each fold's confusion matrix
    for i in range(n_folds):
        plt.subplot(2, 3, i + 1)
        cm = confusion_matrices[i]

        # Create a simple visualization using imshow
        im = plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)

        # Add title and labels
        plt.title(f'Fold {i + 1}')
        plt.colorbar(im)

        # Classes for binary classification
        classes = ['Truth', 'Lie']
        tick_marks = np.arange(len(classes))
        plt.xticks(tick_marks, classes)
        plt.yticks(tick_marks, classes)

        # Add text annotations
        thresh = cm.max() / 2.
        for i_row in range(cm.shape[0]):
            for j_col in range(cm.shape[1]):
                plt.text(j_col, i_row, format(cm[i_row, j_col], 'd'),
                         ha="center", va="center",
                         color="white" if cm[i_row, j_col] > thresh else "black",
                         fontsize=14)

        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')

    # Calculate and plot average confusion matrix across all folds
    plt.subplot(2, 3, 6)
    avg_cm = np.mean(confusion_matrices, axis=0).astype(int)

    # Create visualization for average confusion matrix
    im = plt.imshow(avg_cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Average Across Folds')
    plt.colorbar(im)

    # Add labels
    plt.xticks(tick_marks, classes)
    plt.yticks(tick_marks, classes)

    # Add text annotations for average confusion matrix
    thresh = avg_cm.max() / 2.
    for i_row in range(avg_cm.shape[0]):
        for j_col in range(avg_cm.shape[1]):
            plt.text(j_col, i_row, format(avg_cm[i_row, j_col], 'd'),
                     ha="center", va="center",
                     color="white" if avg_cm[i_row, j_col] > thresh else "black",
                     fontsize=14)

    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')

    # Add a big title for the entire figure
    plt.suptitle(f'{model_name} - Confusion Matrices Across Folds', fontsize=16)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(f'{model_name}_confusion_matrices.png', dpi=300)
    plt.show()


def plot_aggregated_confusion_matrix(all_cv_results):
    """Create a single figure comparing the aggregated confusion matrices for all models"""
    import numpy as np
    import matplotlib.pyplot as plt

    n_models = len(all_cv_results)
    classes = ['Truth', 'Lie']

    plt.figure(figsize=(n_models * 5, 5))

    # For each model, calculate and plot the aggregated confusion matrix
    for i, result in enumerate(all_cv_results):
        model_name = result['model_name']
        confusion_matrices = result['fold_confusion_matrices']

        # Calculate average confusion matrix
        avg_cm = np.mean(confusion_matrices, axis=0).astype(int)

        # Create subplot
        plt.subplot(1, n_models, i + 1)

        # Plot confusion matrix
        im = plt.imshow(avg_cm, interpolation='nearest', cmap=plt.cm.Blues)

        # Add title and labels
        plt.title(f'{model_name}')
        if i == 0:  # Only add colorbar to the first plot to save space
            plt.colorbar(im)

        # Add axis labels and ticks
        tick_marks = np.arange(len(classes))
        plt.xticks(tick_marks, classes)
        plt.yticks(tick_marks, classes)

        # Calculate metrics
        tn, fp = avg_cm[0]
        fn, tp = avg_cm[1]
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

        # Add text annotations for the confusion matrix values
        thresh = avg_cm.max() / 2.
        for i_row in range(avg_cm.shape[0]):
            for j_col in range(avg_cm.shape[1]):
                plt.text(j_col, i_row, format(avg_cm[i_row, j_col], 'd'),
                         ha="center", va="center",
                         color="white" if avg_cm[i_row, j_col] > thresh else "black",
                         fontsize=14)

        # Add metrics as text below the confusion matrix
        plt.xlabel(f'Predicted Label\nAcc: {accuracy:.2f}, Sens: {sensitivity:.2f}, Spec: {specificity:.2f}')
        if i == 0:  # Only add y-label to the first plot
            plt.ylabel('True Label')

    plt.tight_layout()
    plt.savefig('model_comparison_confusion_matrices.png', dpi=300)
    plt.show()


# =================== RUN CROSS-VALIDATION ===================
# Number of folds
n_folds = 5
print("--- Starting Cross-Validation for CNN Model ---")
cnn_cv_results = cross_validate_model(create_cnn_model, "CNN", X, y, n_folds)
plot_cv_results(cnn_cv_results, n_folds)
plot_confusion_matrices(cnn_cv_results, n_folds)  # Add this line

print("--- Starting Cross-Validation for LSTM Model ---")
lstm_cv_results = cross_validate_model(create_lstm_model, "LSTM", X, y, n_folds)
plot_cv_results(lstm_cv_results, n_folds)
plot_confusion_matrices(lstm_cv_results, n_folds)  # Add this line

print("--- Starting Cross-Validation for Hybrid Model ---")
hybrid_cv_results = cross_validate_model(create_hybrid_model, "Hybrid", X, y, n_folds)
plot_cv_results(hybrid_cv_results, n_folds)
plot_confusion_matrices(hybrid_cv_results, n_folds)  # Add this line

# Compare all models
all_cv_results = [cnn_cv_results, lstm_cv_results, hybrid_cv_results]
comparison = compare_model_results(all_cv_results, n_folds)

# Add this line to visualize the aggregated confusion matrices for all models
plot_aggregated_confusion_matrix(all_cv_results)

# Save comparison results
comparison.to_csv('model_comparison_cv_results.csv', index=False)
