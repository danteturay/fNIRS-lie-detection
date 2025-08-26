import os
import time
import numpy as np
import scipy.io
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from sklearn.preprocessing import StandardScaler

BLOCKS_PATH = "/Users/danteturay/Documents/MATLAB/realtime_blocks"

def load_model(model_path):
    try:
        model = load_model(model_path)
        model.summary()
        print("Model Loaded")
        return model
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        return None

def maskChannels(trial_data, measList):
    """Sets inactive channels to 0"""
    measListAct = []
    for i in measList:
        measListAct.append(int(i[0]))

    active_channels_mask = np.array(measListAct)
    active_channels_mask_expanded = active_channels_mask[None, None, :]

    masked_trial_data = trial_data * active_channels_mask_expanded
    return masked_trial_data

def filter_channels_by_distance(trial_data, measList, dists, min_dist, max_dist):
    """
    Filter channels based on source-detector distances.
    Only keep channels with distances between min_dist and max_dist.
    """
    # Create distance mask
    distance_mask = np.logical_and(dists >= min_dist, dists <= max_dist).flatten()

    # Extract only channels in the distance range
    trail_filtered = trial_data[:, :, distance_mask]

    num_channels_kept = np.sum(distance_mask)
    print(f"Filtered by distance: kept {num_channels_kept} of {len(dists[0])} channels")


    return trail_filtered

def process_block(block_path, model, scaler):
    """Applies mask, filters channels, normalise and then give a predicition"""
    block_data = scipy.io.loadmat(block_path)

    data = block_data["data"]  # Shape (61, 3, 432)
    measListAct = block_data["measListActExport"]
    dists = block_data["dists"]
    print("data loaded")

    # Then mask inactive channels
    data_masked = maskChannels(data, measListAct)

    # First distance
    data_filtered = filter_channels_by_distance(data_masked, measListAct, dists, min_dist=25, max_dist=35
    )

    print(f"Final shape after filtering and masking: {data_filtered.shape}")

    data_reshaped = data_filtered.reshape(data_filtered.shape[0], -1)
    data_normalised = scaler.fit_transform(data_reshaped)

    model_input = np.expand_dims(data_normalised, axis=0)

    prediction = model.predict(model_input, verbose=0)[0][0]
    print(prediction)
    return prediction

def update_plot(prediction_history, fig, ax):
    """Update the prediction history plot"""
    # Clear the plot
    ax.clear()

    if len(prediction_history) > 0:
        # Plot the prediction history
        x = range(1, len(prediction_history) + 1)
        ax.plot(x, prediction_history, 'b-', linewidth=2)

        # Add threshold line
        ax.axhline(y=0.5, color='r', linestyle='--')

        # Add colored regions
        ax.fill_between(x, 0.5, 1.0, alpha=0.2, color='red', label='Lie Zone')
        ax.fill_between(x, 0, 0.5, alpha=0.2, color='green', label='Truth Zone')

        # Labels
        ax.set_xlabel('Block Number')
        ax.set_ylabel('Lie Probability')

        # Set limits
        ax.set_ylim(-0.05, 1.05)

        # If many blocks, show only recent ones
        if len(x) > 30:
            ax.set_xlim(max(1, len(x) - 30), len(x))

        # Add legend
        ax.legend(loc='upper left')



def run_lie_detector():
    """Runs the lie detector """
    # Load the model
    model = load_model("CNN_LOPO_filtered_participant2.h5")
    if not model:
        print("Cannot run without a valid model")
        return

    # Create scaler for normalization
    scaler = StandardScaler()

    # Initialize variables
    prediction_history = []
    block_processed_count = 0
    running = True

    plot_results = True

    # Setup visualization if enabled
    if plot_results:
        plt.ion()  # Enable interactive mode
        fig, ax = plt.subplots(figsize=(10, 6))
        fig.suptitle('Real-Time Lie Detection Results')
        update_plot(prediction_history, fig, ax)

    print(f"Starting to monitor {BLOCKS_PATH} for new blocks...")
    temp = 1
    # while running:
    while running:
        # Check for new blocks
        block_files = [f for f in os.listdir(BLOCKS_PATH)
                       if f.startswith("block_") and f.endswith(".mat")]
        block_files.sort()

        # Process only new blocks
        new_blocks = block_files[block_processed_count:]

        for block_file in new_blocks:
            # Process block
            block_path = os.path.join(BLOCKS_PATH, block_file)
            prediction = process_block(block_path, model, scaler)

            # Store prediction
            prediction_history.append(prediction)

            # Update count and display result
            block_processed_count += 1
            status = "LYING" if prediction > 0.5 else "TRUTH"
            print(f"Block {block_processed_count}: {status} (confidence: {prediction:.4f})")

            temp -= 1
            # Update visualization if enabled
            if plot_results:
                update_plot(prediction_history, fig, ax)
                plt.pause(0.01)  # Give plot time to update


        time.sleep(0.1)


run_lie_detector()
