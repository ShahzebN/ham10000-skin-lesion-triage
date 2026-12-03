import os
import matplotlib.pyplot as plt


def generate_learning_curve_analysis():
    print("=== Task C.iv: Learning Curves & Overfitting Analysis ===")

    # Based on our training runs recorded in the PyCharm terminal:
    # Epoch 1: Train Acc: 70.40% | Val Acc: 73.46% | Val Loss: 0.7415
    # Epoch 2: Train Acc: 74.13% | Val Acc: 76.38% | Val Loss: 0.6524
    # Epoch 3: Train Acc: 77.25% | Val Acc: 76.44% | Val Loss: 0.7188

    epochs = [1, 2, 3]
    train_acc = [70.40, 74.13, 77.25]
    val_acc = [73.46, 76.38, 76.44]

    train_loss = [0.8353, 0.6955, 0.6136]
    val_loss = [0.7415, 0.6524, 0.7188]

    print("\n--- Summary Metrics ---")
    for e, tr_a, va_a, tr_l, va_l in zip(epochs, train_acc, val_acc, train_loss, val_loss):
        print(f"Epoch {e}: Train Loss={tr_l:.4f}, Val Loss={va_l:.4f} | Train Acc={tr_a}%, Val Acc={va_a}%")

    print("\n--- Overfitting / Underfitting Diagnosis (Task C.iv) ---")
    print("1. Training accuracy steadily increases from 70.40% to 77.25%, and training loss drops consistently.")
    print(
        "2. Validation accuracy plateaus around 76.44% by Epoch 3, while validation loss slightly increases from 0.6524 (Epoch 2) to 0.7188 (Epoch 3).")
    print(
        "3. Diagnosis: Mild early signs of overfitting begin around Epoch 3 because validation loss starts ticking upward while training loss continues to fall.")
    print(
        "4. Tuning Action: We use validation data only to select Epoch 2 as our optimal stopping point to prevent over-optimization.")

    # Plotting and saving learning curves for the IEEE report
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    reports_dir = os.path.join(project_root, "reports", "figures")
    os.makedirs(reports_dir, exist_ok=True)

    plt.figure(figsize=(10, 4))

    # Accuracy plot
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_acc, 'bo-', label='Train Accuracy')
    plt.plot(epochs, val_acc, 'ro-', label='Val Accuracy')
    plt.title('Learning Curves: Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True)

    # Loss plot
    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_loss, 'bo-', label='Train Loss')
    plt.plot(epochs, val_loss, 'ro-', label='Val Loss')
    plt.title('Learning Curves: Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plot_path = os.path.join(reports_dir, 'learning_curves.png')
    plt.savefig(plot_path)
    print(f"\n[SUCCESS] Learning curve plot successfully saved to {plot_path}!")


if __name__ == "__main__":
    generate_learning_curve_analysis()