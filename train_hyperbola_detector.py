"""
YOLO training script for hyperbola detection.
Tailored for GTX 1650 Ti (4GB VRAM) with 16GB RAM.

"""

from ultralytics import YOLO
from pathlib import Path
import torch

def check_system_resources():
    """Check available GPU and system resources."""
    print("=" * 60)
    print("System Resource Check")
    print("=" * 60)
    
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)  # Convert to GB
        print(f" GPU Available: {gpu_name}")
        print(f"  Total VRAM: {gpu_memory:.2f} GB")
        print(f"  CUDA Version: {torch.version.cuda}")
        device = 'cuda'
        
        if gpu_memory <= 4:
            recommended_batch = 8
            print(f"\n  Recommended batch size for {gpu_memory:.0f}GB VRAM: {recommended_batch}")
            print("  (Can reduce to 4 if you encounter memory errors)")
        elif gpu_memory <= 8:
            recommended_batch = 16
            print(f"\n  Recommended batch size for {gpu_memory:.0f}GB VRAM: {recommended_batch}")
        else:
            recommended_batch = 32
            print(f"\n  Recommended batch size for {gpu_memory:.0f}GB VRAM: {recommended_batch}")
    else:
        print(" No GPU detected - training will use CPU")
        device = 'cpu'
        recommended_batch = 8
    
    return device, recommended_batch


def train_hyperbola_detector():
    """Train YOLO model for hyperbola detection."""

    device, recommended_batch = check_system_resources()
    
    print("\n" + "=" * 60)
    print("Training Configuration")
    print("=" * 60)
    
    # --- Training Configuration ---
    MODEL_SIZE = 'yolo12s.pt'
    DATA_YAML = 'hyperbola_data.yaml'
    # Training hyperparameters
    MAX_EPOCHS = 100
    IMAGE_SIZE = 640
    BATCH_SIZE = 8
    PATIENCE = 35
    # Output directory
    PROJECT_NAME = 'runs/hyperbola_detector'
    EXPERIMENT_NAME = 'train_v12s_800_8'

    
    print(f"\nModel Configuration:")
    print(f"  Model: {MODEL_SIZE}")
    print(f"  Data config: {DATA_YAML}")
    print(f"  Device: {device}")
    print(f"\nTraining Parameters:")
    print(f"  Max epochs: {MAX_EPOCHS}")
    print(f"  Image size: {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  Patience: {PATIENCE} epochs")
    
    # Verify data configuration file exists
    data_yaml_path = Path(DATA_YAML)
    if not data_yaml_path.exists():
        print(f"\n Error: Data configuration file not found: {DATA_YAML}")
        print("  Make sure hyperbola_data.yaml exists in the current directory")
        return None, None

    print(f"\n Data configuration found: {data_yaml_path.absolute()}")
    
    print("\n" + "=" * 60)
    print("Starting Training")
    print("=" * 60)
    
    # Load pre-trained YOLO model
    model = YOLO(MODEL_SIZE)
    
    # Train the model
    results = model.train(
        data=DATA_YAML,
        epochs=MAX_EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        patience=PATIENCE,
        device=device,
        
        # Output configuration
        project=PROJECT_NAME,
        name=EXPERIMENT_NAME,
        exist_ok=True,           # Overwrite existing runs
        
        # Checkpoint configuration
        save=True,               # Save best and last checkpoints
        save_period=-1,          # Don't save intermediate checkpoints (only best and last)
        
        # Validation and visualization
        val=True,                # Validate after each epoch
        plots=True,              # Generate training plots
        verbose=True,            # Print detailed progress
        
        # Data augmentation parameters
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.7,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=0.2,
        mixup=0.1,
        copy_paste=0.0,
        close_mosaic=20,
        
        # Optimization parameters
        optimizer='auto',       # Let YOLO choose the best optimizer
        lr0=0.01,               # Initial learning rate
        lrf=0.01,               # Final learning rate (as fraction of lr0)
        momentum=0.937,         # SGD momentum/Adam beta1
        weight_decay=0.002,     # Weight decay for regularization
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        
        # Performance optimization
        workers=4,
        amp=True,
    )
    
    # Locate the best model
    best_model_path = Path(PROJECT_NAME) / EXPERIMENT_NAME / 'weights' / 'best.pt'
    last_model_path = Path(PROJECT_NAME) / EXPERIMENT_NAME / 'weights' / 'last.pt'
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"\n Best model saved to: {best_model_path}")
    print(f" Last model saved to: {last_model_path}")
    print(f"\nTraining results directory: {Path(PROJECT_NAME) / EXPERIMENT_NAME}")
    
    # Validate the best model
    print("\n" + "=" * 60)
    print("Validating Best Model")
    print("=" * 60)
    
    best_model = YOLO(best_model_path)
    metrics = best_model.val()
    
    # Display validation metrics
    print(f"\nValidation Metrics on Best Model:")
    print(f"  Precision: {metrics.box.mp:.4f}")
    print(f"  Recall: {metrics.box.mr:.4f}")
    print(f"  mAP@0.5: {metrics.box.map50:.4f}")
    print(f"  mAP@0.5:0.95: {metrics.box.map:.4f}")

    return best_model, metrics

def main():
    
    try:
        # Train the model
        model, metrics = train_hyperbola_detector()
        
        if model is None:
            print("\n Training failed.")
            return
        
        best_model_path = Path('runs/hyperbola_detector/train_optimized/weights/best.pt')
                
        print("\n" + "=" * 70)
        print(" " * 25 + "DONE!")
        print("=" * 70)
        
        
    except KeyboardInterrupt:
        print("\n\n Training interrupted (Ctrl+C)")
        print("  Partial results may be saved in runs/hyperbola_detector/")
    except Exception as e:
        print(f"\n Error during training: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()