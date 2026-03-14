from ultralytics import YOLO
import torch
import os

def main():
    # Automatically select GPU if available, else fallback to CPU
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Directory to save YOLO11 models
    save_dir = "trained_models/yolo11n"
    os.makedirs(save_dir, exist_ok=True)

    # Load YOLO11 nano pretrained model
    model = YOLO("yolo11n.pt")

    # Train the model (GPU-optimized)
    model.train(
        data="CACAO-5/data.yaml",      # path to your dataset
        epochs=100,                    # number of epochs
        imgsz=640,                     # image size
        batch=16,                      # increase batch if GPU memory allows
        device=device,                 # automatically use GPU
        project=save_dir,              # main directory to save runs
        name="train_yolo11_gpu_fast",  # subfolder for this training
        pretrained=True,               # use pretrained weights
        optimizer="Adam",              # Adam optimizer
        lr0=0.01,                      # initial learning rate
        augment=True,                  # data augmentation
        workers=4,                     # Windows-safe multiprocessing
        amp=True                        # enable mixed-precision training (faster on GPU)
    )

    # Save final trained weights
    final_weights_path = os.path.join(save_dir, "train_yolo11_gpu_fast", "yolo11n_final.pt")
    model.save(final_weights_path)
    print(f"YOLO11 training complete! Model saved at {final_weights_path}")

if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()  # required for Windows multiprocessing
    main()