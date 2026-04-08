#!/usr/bin/env python3
"""
Demo script to show high-quality training plots
This simulates training history data for demonstration purposes
"""

import numpy as np
import matplotlib.pyplot as plt
from generate_publication_plots import plot_training_history, plot_confusion_matrix

# Simulate training history (replace with actual history when training)
def create_sample_history(epochs=20, final_acc=0.85, final_val_acc=0.82):
    """Create sample training history for demonstration"""
    epochs_range = np.arange(1, epochs + 1)

    # Simulate accuracy curves
    acc = 0.1 + (final_acc - 0.1) * (1 - np.exp(-epochs_range / 10))
    val_acc = 0.1 + (final_val_acc - 0.1) * (1 - np.exp(-epochs_range / 12))

    # Add some noise
    acc += np.random.normal(0, 0.02, epochs)
    val_acc += np.random.normal(0, 0.03, epochs)

    # Ensure they don't exceed 1.0 and are monotonically increasing
    acc = np.clip(acc, 0.1, 1.0)
    val_acc = np.clip(val_acc, 0.1, 1.0)

    # Simulate loss curves
    loss = 2.5 * np.exp(-epochs_range / 8) + 0.1
    val_loss = 2.7 * np.exp(-epochs_range / 10) + 0.15

    # Add noise
    loss += np.random.normal(0, 0.05, epochs)
    val_loss += np.random.normal(0, 0.08, epochs)

    # Ensure positive
    loss = np.maximum(loss, 0.05)
    val_loss = np.maximum(val_loss, 0.05)

    class History:
        def __init__(self):
            self.history = {
                'accuracy': acc.tolist(),
                'val_accuracy': val_acc.tolist(),
                'loss': loss.tolist(),
                'val_loss': val_loss.tolist()
            }

    return History()

def create_sample_confusion_matrix():
    """Create sample confusion matrix data"""
    # Sample 11-class confusion matrix
    cm = np.array([
        [120, 15, 8, 12, 5, 3, 0, 2, 1, 4, 2],
        [10, 95, 20, 5, 8, 12, 0, 15, 3, 6, 1],
        [12, 18, 110, 15, 10, 5, 0, 8, 2, 3, 4],
        [8, 5, 12, 125, 6, 2, 0, 4, 15, 1, 3],
        [6, 12, 8, 4, 118, 10, 0, 20, 2, 15, 1],
        [3, 8, 5, 2, 12, 140, 0, 25, 1, 8, 2],
        [0, 0, 0, 0, 0, 0, 95, 0, 0, 0, 0],
        [2, 10, 6, 3, 18, 20, 0, 135, 5, 12, 1],
        [1, 2, 1, 12, 3, 1, 0, 4, 128, 2, 8],
        [5, 8, 4, 1, 20, 12, 0, 15, 3, 110, 2],
        [2, 1, 3, 5, 1, 2, 0, 1, 10, 2, 125]
    ])
    return cm

if __name__ == "__main__":
    print("Generating sample high-quality plots for demonstration...")

    # Sample class names
    class_names = ['Anti-aircraft', 'Armored combat support vehicles', 'Armored personnel carriers',
                   'Infantry fighting vehicles', 'Light armored vehicles', 'Mine-protected vehicles',
                   'Non-Military', 'Prime movers and trucks', 'Self-propelled artillery',
                   'light utility vehicles', 'tanks']

    # Generate sample training history
    sample_history = create_sample_history(epochs=20, final_acc=0.85, final_val_acc=0.82)

    # Generate training plots
    plot_training_history(sample_history, "Sample Model", "sample_training_demo.png")

    # Generate sample confusion matrix
    sample_cm = create_sample_confusion_matrix()
    y_true = []
    y_pred = []

    # Convert confusion matrix to true/pred arrays
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            count = sample_cm[i, j]
            y_true.extend([i] * count)
            y_pred.extend([j] * count)

    plot_confusion_matrix(y_true, y_pred, class_names, "Sample Model", "sample_confusion_demo.png")

    print("Sample plots generated:")
    print("- sample_training_demo.pdf/png")
    print("- sample_confusion_demo.pdf/png")
    print("\nThese demonstrate the high-quality plotting capabilities.")
    print("Replace with actual training data when running your training scripts.")