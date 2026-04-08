import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for better quality

# Set high-quality plotting parameters
plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12,
    'figure.titlesize': 18,
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'axes.linewidth': 1.5,
    'grid.linewidth': 0.5,
    'lines.linewidth': 2,
    'lines.markersize': 6,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
})

# Color scheme suitable for publications
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']

def plot_training_history(history, model_name="Model", save_path=None):
    """
    Generate high-quality training history plots
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # Accuracy plot
    ax1.plot(history.history['accuracy'], label='Training Accuracy', color=colors[0], linewidth=2.5)
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy', color=colors[1], linewidth=2.5, linestyle='--')
    ax1.set_title(f'{model_name} - Training and Validation Accuracy', fontsize=16, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=14)
    ax1.set_ylabel('Accuracy', fontsize=14)
    ax1.legend(frameon=True, fancybox=True, shadow=True, fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim([0, len(history.history['accuracy'])-1])

    # Loss plot
    ax2.plot(history.history['loss'], label='Training Loss', color=colors[2], linewidth=2.5)
    ax2.plot(history.history['val_loss'], label='Validation Loss', color=colors[3], linewidth=2.5, linestyle='--')
    ax2.set_title(f'{model_name} - Training and Validation Loss', fontsize=16, fontweight='bold')
    ax2.set_xlabel('Epoch', fontsize=14)
    ax2.set_ylabel('Loss', fontsize=14)
    ax2.legend(frameon=True, fancybox=True, shadow=True, fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim([0, len(history.history['loss'])-1])

    plt.tight_layout()

    if save_path:
        # Save as both PDF (vector) and high-DPI PNG
        pdf_path = save_path.replace('.png', '.pdf')
        plt.savefig(pdf_path, dpi=300, bbox_inches='tight', format='pdf')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training plots saved as:\n  PDF: {pdf_path}\n  PNG: {save_path}")
    else:
        plt.show()

    plt.close()

def plot_confusion_matrix(y_true, y_pred, class_names, model_name="Model", save_path=None):
    """
    Generate high-quality confusion matrix plot
    """
    cm = confusion_matrix(y_true, y_pred)

    # Calculate percentages for better readability
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

    fig, ax = plt.subplots(figsize=(14, 12))

    # Create heatmap with custom formatting
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                ax=ax, cbar_kws={'shrink': 0.8, 'label': 'Count'},
                linewidths=0.5, linecolor='gray', square=True)

    # Add percentage annotations
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if cm[i, j] > 0:
                percentage = cm_normalized[i, j]
                ax.text(j + 0.5, i + 0.3, f'\n({percentage:.1f}%)',
                       ha='center', va='center', fontsize=8, color='darkred')

    ax.set_title(f'{model_name} - Confusion Matrix', fontsize=18, fontweight='bold', pad=20)
    ax.set_xlabel('Predicted Label', fontsize=14, labelpad=10)
    ax.set_ylabel('True Label', fontsize=14, labelpad=10)

    # Rotate x-axis labels for better readability
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')
    plt.setp(ax.get_yticklabels(), rotation=0)

    plt.tight_layout()

    if save_path:
        # Save as both PDF (vector) and high-DPI PNG
        pdf_path = save_path.replace('.png', '.pdf')
        plt.savefig(pdf_path, dpi=300, bbox_inches='tight', format='pdf')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved as:\n  PDF: {pdf_path}\n  PNG: {save_path}")
    else:
        plt.show()

    plt.close()

def evaluate_and_plot_model(model_path, model_name, test_ds, class_names):
    """
    Load model, evaluate, and generate plots
    """
    print(f"\n{'='*50}")
    print(f"Evaluating {model_name}")
    print(f"{'='*50}")

    # Load model
    if model_path.endswith('.h5'):
        model = tf.keras.models.load_model(model_path)
    else:
        model = tf.keras.models.load_model(model_path)

    # Evaluate on test set
    test_loss, test_acc = model.evaluate(test_ds, verbose=0)
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Test Loss: {test_loss:.4f}")

    # Get predictions
    y_true = np.concatenate([y for x, y in test_ds], axis=0)
    y_pred_probs = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    # Generate confusion matrix plot
    cm_save_path = f"{model_name.lower().replace(' ', '_')}_confusion_matrix.png"
    plot_confusion_matrix(y_true, y_pred, class_names, model_name, cm_save_path)

    # Print classification report
    print(f"\n{model_name} Classification Report:")
    print("-" * 50)
    print(classification_report(y_true, y_pred, target_names=class_names))

    return test_acc, test_loss

def create_comparison_plots(results, save_path=None):
    """
    Create comparison plots for multiple models
    """
    models = list(results.keys())
    accuracies = [results[m]['accuracy'] for m in models]
    losses = [results[m]['loss'] for m in models]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # Accuracy comparison
    bars1 = ax1.bar(models, accuracies, color=colors[:len(models)], alpha=0.7)
    ax1.set_title('Model Comparison - Test Accuracy', fontsize=16, fontweight='bold')
    ax1.set_ylabel('Accuracy', fontsize=14)
    ax1.set_ylim([0, 1])
    ax1.grid(True, alpha=0.3, axis='y')

    # Add value labels on bars
    for bar, acc in zip(bars1, accuracies):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{acc:.4f}', ha='center', va='bottom', fontsize=12, fontweight='bold')

    # Loss comparison
    bars2 = ax2.bar(models, losses, color=colors[len(models):2*len(models)], alpha=0.7)
    ax2.set_title('Model Comparison - Test Loss', fontsize=16, fontweight='bold')
    ax2.set_ylabel('Loss', fontsize=14)
    ax2.grid(True, alpha=0.3, axis='y')

    # Add value labels on bars
    for bar, loss in zip(bars2, losses):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{loss:.4f}', ha='center', va='bottom', fontsize=12, fontweight='bold')

    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()

    if save_path:
        pdf_path = save_path.replace('.png', '.pdf')
        plt.savefig(pdf_path, dpi=300, bbox_inches='tight', format='pdf')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Comparison plots saved as:\n  PDF: {pdf_path}\n  PNG: {save_path}")
    else:
        plt.show()

    plt.close()

if __name__ == "__main__":
    print("High-Quality Plot Generation for Military Vehicle Classification")
    print("=" * 60)

    # Setup data
    test_dir = "dataset/test"
    img_size = (224, 224)
    batch_size = 32

    test_ds_raw = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        image_size=img_size,
        batch_size=batch_size,
        shuffle=False
    )

    class_names = test_ds_raw.class_names
    print(f"Classes: {class_names}")
    print(f"Number of classes: {len(class_names)}")

    # Apply normalization
    normalization_layer = tf.keras.layers.Rescaling(1.0 / 255)
    test_ds = test_ds_raw.map(lambda x, y: (normalization_layer(x), y))

    # Prefetch for performance
    AUTOTUNE = tf.data.AUTOTUNE
    test_ds = test_ds.prefetch(buffer_size=AUTOTUNE)

    # Evaluate models
    results = {}

    # Custom CNN Model
    if os.path.exists("military_vehicle_classifier.h5"):
        acc, loss = evaluate_and_plot_model(
            "military_vehicle_classifier.h5",
            "Custom CNN",
            test_ds,
            class_names
        )
        results["Custom CNN"] = {"accuracy": acc, "loss": loss}

    # MobileNetV2 Model
    if os.path.exists("mobilenetv2_military_classifier.keras"):
        acc, loss = evaluate_and_plot_model(
            "mobilenetv2_military_classifier.keras",
            "MobileNetV2",
            test_ds,
            class_names
        )
        results["MobileNetV2"] = {"accuracy": acc, "loss": loss}

    # Create comparison plots
    if len(results) > 1:
        create_comparison_plots(results, "model_comparison.png")

    print("\n" + "=" * 60)
    print("High-quality plots generated successfully!")
    print("All plots saved in both PDF (vector) and PNG (300 DPI) formats.")
    print("=" * 60)