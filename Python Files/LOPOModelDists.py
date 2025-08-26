import scipy.io
import numpy as np
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv1D, MaxPooling1D, LSTM, Input, Concatenate
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import pandas as pd


def load_participant_data(mat_file_path):
    """Loads participant fNIRS data from a .mat file."""
    data = scipy.io.loadmat(mat_file_path)

    true_data = data['trueData']  # shape: (61, 3, 432, 5)
    lie_data = data['lieData']  # shape: (61, 3, 432, 5)
    measListAct_raw = data['measListActExport']  # shape: (432, 1)
    dists = data['dists']  # shape: (1, 432)

    return true_data, lie_data, measListAct_raw, dists


def filter_channels_by_distance(true_data, lie_data, measList, dists, min_dist, max_dist):
    """
    Filter channels based on source-detector distances.
    Only keep channels with distances between min_dist and max_dist.
    """
    # Create distance mask
    distance_mask = np.logical_and(dists >= min_dist, dists <= max_dist).flatten()

    # Extract only channels in the distance range
    true_filtered = true_data[:, :, distance_mask, :]
    lie_filtered = lie_data[:, :, distance_mask, :]

    # Also filter the measList
    measList_filtered = measList[distance_mask]

    num_channels_kept = np.sum(distance_mask)
    print(f"Filtered by distance: kept {num_channels_kept} of {len(dists)} channels")

    return true_filtered, lie_filtered, measList_filtered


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


# Extract arrays
# True data and lie_data have shape (61, 3, 432, 5) which is (time points, concentrations, channels, trials)
# measListAct is a list of the active channels

participant_files = [
    'dataV2/participant2_data.mat',
    'dataV2/participant1_data.mat',
    'dataV2/participant3_data.mat',
    'dataV2/participant4_data.mat',
    'dataV2/participant5_data.mat',
    'dataV2/participant6_data.mat',
    'dataV2/participant7_data.mat',
    'dataV2/participant8_data.mat',
    'dataV2/participant9_data.mat',
    'dataV2/participant10_data.mat'
]

true_data_list = []
lie_data_list = []

for file in participant_files:
    true_raw, lie_raw, measListAct, dists = load_participant_data(file)

    # Then mask inactive channels
    true_masked, lie_masked = maskChannels(true_raw, lie_raw, measListAct)

    # First filter by distance (keep only channels with distances between 25-35mm)
    true_filtered, lie_filtered, measListAct = filter_channels_by_distance(
        true_masked, lie_masked, measListAct, dists, min_dist=25, max_dist=35
    )

    print(f"Final shape after filtering and masking: {true_masked.shape}")
    true_data_list.append(true_filtered)
    lie_data_list.append(lie_filtered)


# ========== DATA PREPARATION ==========
# Modified to keep track of participant IDs for LOPO-CV

def prepare_data_for_models_with_participant_ids(true_data_list, lie_data_list):
    """"""
    all_samples = []
    participant_ids = []
    labels = []

    for p_idx, (p_true, p_lie) in enumerate(zip(true_data_list, lie_data_list)):
        # Process TRUTH trials for this participant
        for trial in range(p_true.shape[3]):
            true_trial = p_true[:, :, :, trial]
            true_reshaped = true_trial.reshape(true_trial.shape[0], -1)
            all_samples.append(true_reshaped)
            participant_ids.append(p_idx)
            labels.append(0)

        # Process LIE trials for the SAME participant
        for trial in range(p_lie.shape[3]):
            lie_trial = p_lie[:, :, :, trial]
            lie_reshaped = lie_trial.reshape(lie_trial.shape[0], -1)
            all_samples.append(lie_reshaped)
            participant_ids.append(p_idx)
            labels.append(1)

    return np.array(all_samples), np.array(labels), np.array(participant_ids)



# Prepare data with participant IDs for LOPO-CV
X, y, participant_ids = prepare_data_for_models_with_participant_ids(true_data_list, lie_data_list)
print(f"Final data shape: {X.shape}")
print(f"Number of unique participants: {len(np.unique(participant_ids))}")


# ========== MODELS ==========

def create_cnn_model(input_shape, l2_lambda=0.001):
    model = Sequential([
        # 1D Convolutional layers with L2 regularization
        Conv1D(64, kernel_size=3, activation='relu', input_shape=input_shape,
               kernel_regularizer=l2(l2_lambda)),
        MaxPooling1D(pool_size=2),
        Dropout(0.2),

        Conv1D(128, kernel_size=3, activation='relu',
               kernel_regularizer=l2(l2_lambda)),
        MaxPooling1D(pool_size=2),
        Dropout(0.2),

        Conv1D(256, kernel_size=3, activation='relu',
               kernel_regularizer=l2(l2_lambda)),
        MaxPooling1D(pool_size=2),
        Dropout(0.3),

        # Flatten the outputs to feed into dense layers
        Flatten(),

        # Dense layers with L2 regularization
        Dense(128, activation='relu', kernel_regularizer=l2(l2_lambda)),
        Dropout(0.4),
        Dense(64, activation='relu', kernel_regularizer=l2(l2_lambda)),
        Dropout(0.3),
        Dense(1, activation='sigmoid', kernel_regularizer=l2(l2_lambda))
    ])

    # Compile the model
    model.compile(
        optimizer=Adam(learning_rate=0.0005),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return model


def create_lstm_model(input_shape, l2_lambda=0.001):
    model = Sequential([
        # LSTM layers
        LSTM(64, return_sequences=True, input_shape=input_shape, kernel_regularizer=l2(l2_lambda)),
        Dropout(0.2),

        LSTM(128, return_sequences=True, kernel_regularizer=l2(l2_lambda)),
        Dropout(0.2),

        LSTM(64, return_sequences=False, kernel_regularizer=l2(l2_lambda)),
        Dropout(0.3),

        # Dense layers for classification
        Dense(64, activation='relu', kernel_regularizer=l2(l2_lambda)),
        Dropout(0.3),
        Dense(32, activation='relu', kernel_regularizer=l2(l2_lambda)),
        Dropout(0.2),
        Dense(1, activation='sigmoid', kernel_regularizer=l2(l2_lambda))
    ])

    # Compile the model
    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return model


def create_hybrid_model(input_shape, l2_lambda=0.001):
    input_layer = Input(shape=input_shape)

    # CNN branch
    cnn = Conv1D(64, kernel_size=3, activation='relu', kernel_regularizer=l2(l2_lambda))(input_layer)
    cnn = MaxPooling1D(pool_size=2)(cnn)
    cnn = Conv1D(128, kernel_size=3, activation='relu', kernel_regularizer=l2(l2_lambda))(cnn)
    cnn = MaxPooling1D(pool_size=2)(cnn)
    cnn = Flatten()(cnn)

    # LSTM branch
    lstm = LSTM(64, return_sequences=True, kernel_regularizer=l2(l2_lambda))(input_layer)
    lstm = LSTM(64)(lstm)

    # Combine branches
    combined = Concatenate()([cnn, lstm])

    # Output layers
    x = Dense(128, activation='relu', kernel_regularizer=l2(l2_lambda))(combined)
    x = Dropout(0.3)(x)
    x = Dense(64, activation='relu', kernel_regularizer=l2(l2_lambda))(x)
    x = Dropout(0.2)(x)
    output = Dense(1, activation='sigmoid', kernel_regularizer=l2(l2_lambda))(x)

    # Create model
    model = Model(inputs=input_layer, outputs=output)

    # Compile the model
    model.compile(
        optimizer=Adam(learning_rate=0.0005),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return model


# ========== CROSS-VALIDATION ==========

def train_model_on_fold(model, X_train, y_train, X_val, y_val):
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


def cross_validate_model_LOPO(model_creator, model_name, X, y, participant_ids):
    """
    Perform Leave-One-Participant-Out Cross-Validation (LOPO-CV).
    Each fold trains on all participants except one and tests on the left-out participant.
    """
    # Get unique participant IDs
    unique_participants = np.unique(participant_ids)
    n_participants = len(unique_participants)

    # Lists to store resultsDist80(25 28)
    participant_accuracies = []
    participant_histories = []
    participant_confusion_matrices = []
    participant_reports = []

    # Store all test predictions for overall metrics
    all_y_true = []
    all_y_pred = []

    # Iterate through each participant as test set
    for p_idx, test_participant in enumerate(unique_participants):
        print(f"\n--- Training {model_name} - Leaving Out Participant {test_participant + 1}/{n_participants} ---")

        # Create train/test masks
        test_mask = (participant_ids == test_participant)
        train_mask = ~test_mask

        # Get train/test data
        X_train, X_test = X[train_mask], X[test_mask]
        y_train, y_test = y[train_mask], y[test_mask]

        print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")

        # Normalize features
        samples_train, timesteps, features = X_train.shape
        X_train_reshaped = X_train.reshape(-1, features)
        X_test_reshaped = X_test.reshape(-1, features)

        scaler = StandardScaler()
        X_train_normalized = scaler.fit_transform(X_train_reshaped)
        X_test_normalized = scaler.transform(X_test_reshaped)

        X_train = X_train_normalized.reshape(X_train.shape)
        X_test = X_test_normalized.reshape(X_test.shape)

        # Create a fresh model
        input_shape = (X_train.shape[1], X_train.shape[2])
        model = model_creator(input_shape)

        # Train model on this fold
        model, history = train_model_on_fold(
            model, X_train, y_train, X_test, y_test)

        # Evaluate on test set
        loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
        print(f"{model_name} - Participant {test_participant + 1} Test Accuracy: {accuracy:.4f}")

        # Make predictions
        y_pred_prob = model.predict(X_test)
        y_pred = (y_pred_prob > 0.5).astype(int)

        # Store resultsDist80(25 28)
        participant_accuracies.append(accuracy)
        participant_histories.append(history)
        participant_confusion_matrices.append(confusion_matrix(y_test, y_pred))
        participant_reports.append(classification_report(y_test, y_pred, output_dict=True))

        # Store for overall metrics
        all_y_true.extend(y_test)
        all_y_pred.extend(y_pred)

        # Save model for this fold
        model.save(f'{model_name}_LOPO_filtered_participant{test_participant + 1}.h5')

    # Calculate overall metrics
    overall_accuracy = accuracy_score(all_y_true, all_y_pred)
    overall_confusion_matrix = confusion_matrix(all_y_true, all_y_pred)
    overall_report = classification_report(all_y_true, all_y_pred, output_dict=True)

    # Calculate and print average resultsDist80(25 28)
    avg_accuracy = np.mean(participant_accuracies)
    print(f"\n{model_name} - Average accuracy across all participants: {avg_accuracy:.4f}")
    print(f"{model_name} - Accuracy for each participant: {participant_accuracies}")
    print(f"{model_name} - Overall accuracy (all predictions): {overall_accuracy:.4f}")
    print(f"{model_name} - Overall confusion matrix:")
    print(overall_confusion_matrix)

    # Return all resultsDist80(25 28)
    return {
        'model_name': model_name,
        'participant_accuracies': participant_accuracies,
        'avg_accuracy': avg_accuracy,
        'overall_accuracy': overall_accuracy,
        'participant_histories': participant_histories,
        'participant_confusion_matrices': participant_confusion_matrices,
        'participant_reports': participant_reports,
        'overall_confusion_matrix': overall_confusion_matrix,
        'overall_report': overall_report
    }


def plot_lopo_cv_results(cv_results):
    """Plots LOPO cross-validation"""
    model_name = cv_results['model_name']
    histories = cv_results['participant_histories']
    n_participants = len(histories)
    overall_cm = cv_results['overall_confusion_matrix']

    # Plot training curves
    plt.figure(figsize=(15, 10))

    # Plot accuracy
    plt.subplot(2, 2, 1)
    for i in range(n_participants):
        plt.plot(histories[i].history['accuracy'], label=f'Participant {i + 1}')
    plt.title(f'{model_name} - Training Accuracy Across Participants')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend()

    # Plot validation accuracy
    plt.subplot(2, 2, 2)
    for i in range(n_participants):
        plt.plot(histories[i].history['val_accuracy'], label=f'Participant {i + 1}')
    plt.title(f'{model_name} - Validation Accuracy Across Participants')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend()

    # Plot loss
    plt.subplot(2, 2, 3)
    for i in range(n_participants):
        plt.plot(histories[i].history['loss'], label=f'Participant {i + 1}')
    plt.title(f'{model_name} - Training Loss Across Participants')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend()

    # Plot validation loss
    plt.subplot(2, 2, 4)
    for i in range(n_participants):
        plt.plot(histories[i].history['val_loss'], label=f'Participant {i + 1}')
    plt.title(f'{model_name} - Validation Loss Across Participants')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend()

    plt.tight_layout()
    plt.savefig(f'A{model_name}_lopo_filtered_cv_training_history.png')
    plt.show()

    # Plot accuracy distribution
    plt.figure(figsize=(12, 6))
    participant_indices = np.arange(1, n_participants + 1)
    plt.bar(participant_indices, cv_results['participant_accuracies'])
    plt.axhline(y=cv_results['avg_accuracy'], color='r', linestyle='-',
                label=f'Average: {cv_results["avg_accuracy"]:.4f}')
    plt.axhline(y=0.5, color='k', linestyle='--', label='Chance Level')
    plt.xlabel('Participant')
    plt.ylabel('Accuracy')
    plt.title(f'{model_name} - Accuracy per Participant (LOPO-CV, Filtered Channels)')
    plt.xticks(participant_indices)
    plt.ylim(0, 1)
    plt.legend()
    plt.savefig(f'A{model_name}_lopo_filtered_cv_accuracy.png')
    plt.show()

    # Add confusion matrix plot
    plt.figure(figsize=(6, 5))
    im = plt.imshow(overall_cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(f'Confusion Matrix - {model_name}')
    plt.colorbar()
    tick_marks = [0, 1]
    plt.xticks(tick_marks, ['Truth', 'Lie'])
    plt.yticks(tick_marks, ['Truth', 'Lie'])

    # Add text annotations with black text for visibility
    for i in range(2):
        for j in range(2):
            plt.text(j, i, f"{overall_cm[i, j]}",
                     horizontalalignment="center",
                     color="black",
                     fontweight='bold')

    plt.xlabel('Predicted label')
    plt.ylabel('True label')
    plt.tight_layout()
    plt.savefig(f'A{model_name}_confusion_matrix.png')
    plt.show()



def compare_model_results_lopo(all_cv_results):
    """Compare performance across different models in LOPO-CV"""
    # Extract model names and accuracies
    model_names = [result['model_name'] for result in all_cv_results]
    avg_accuracies = [result['avg_accuracy'] for result in all_cv_results]
    participant_accuracies = [result['participant_accuracies'] for result in all_cv_results]
    n_participants = len(participant_accuracies[0])

    # Create a DataFrame for easy comparison
    comparison_df = pd.DataFrame({
        'Model': model_names,
        'Average Accuracy': avg_accuracies,
        'Overall Accuracy': [result['overall_accuracy'] for result in all_cv_results]
    })

    # Add participant-specific accuracies
    for i in range(n_participants):
        comparison_df[f'Participant {i + 1} Accuracy'] = [accs[i] for accs in participant_accuracies]

    print("Model Comparison (LOPO Cross-Validation with Filtered Channels):")
    print(comparison_df)

    # Plot average accuracies
    plt.figure(figsize=(12, 8))

    # Bar chart of average accuracies
    plt.subplot(2, 1, 1)
    plt.bar(model_names, avg_accuracies)
    plt.axhline(y=0.5, color='k', linestyle='--', label='Chance Level')
    plt.ylabel('Average Accuracy')
    plt.title('Average Model Performance (LOPO-CV, Filtered Channels)')
    plt.ylim(0, 1)
    plt.legend()

    # Box plot of accuracy distributions
    plt.subplot(2, 1, 2)
    plt.boxplot([result['participant_accuracies'] for result in all_cv_results], labels=model_names)
    plt.axhline(y=0.5, color='k', linestyle='--', label='Chance Level')
    plt.ylabel('Accuracy')
    plt.title('Accuracy Distribution Across Participants')
    plt.ylim(0, 1)
    plt.legend()

    plt.tight_layout()
    plt.savefig('model_comparison_lopo_filtered_cv.png')
    plt.show()

    # Heatmap of participant-wise accuracies
    plt.figure(figsize=(14, 8))
    accuracies = np.array([result['participant_accuracies'] for result in all_cv_results])

    # Create a heatmap-like visualization
    plt.imshow(accuracies, cmap='YlGnBu', aspect='auto', vmin=0, vmax=1)
    plt.colorbar(label='Accuracy')
    plt.xlabel('Participant')
    plt.ylabel('Model')
    plt.title('Participant-wise Accuracy for Each Model (LOPO-CV, Filtered Channels)')
    plt.xticks(range(n_participants), [f'P{i + 1}' for i in range(n_participants)])
    plt.yticks(range(len(model_names)), model_names)

    # Add text annotations
    for i in range(len(model_names)):
        for j in range(n_participants):
            plt.text(j, i, f"{accuracies[i, j]:.2f}", ha="center", va="center", color="black")

    plt.savefig('participant_model_accuracy_filtered_heatmap.png')
    plt.tight_layout()
    plt.show()

    return comparison_df


# =================== RUN LOPO CROSS-VALIDATION ===================

# Run LOPO cross-validation for each model
print("--- Starting LOPO Cross-Validation with Filtered Channels for CNN Model ---")
cnn_cv_results = cross_validate_model_LOPO(create_cnn_model, "CNN", X, y, participant_ids)
plot_lopo_cv_results(cnn_cv_results)

print("--- Starting LOPO Cross-Validation with Filtered Channels for LSTM Model ---")
lstm_cv_results = cross_validate_model_LOPO(create_lstm_model, "LSTM", X, y, participant_ids)
plot_lopo_cv_results(lstm_cv_results)

print("--- Starting LOPO Cross-Validation with Filtered Channels for Hybrid Model ---")
hybrid_cv_results = cross_validate_model_LOPO(create_hybrid_model, "Hybrid", X, y, participant_ids)
plot_lopo_cv_results(hybrid_cv_results)

# Compare all models
all_cv_results = [cnn_cv_results, lstm_cv_results, hybrid_cv_results]
comparison = compare_model_results_lopo(all_cv_results)

# Save
comparison.to_csv('model_comparison_lopo_filtered_cv_results.csv', index=False)