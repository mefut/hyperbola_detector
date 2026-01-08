"""
Prediction and inference script for trained hyperbola detection models.
Supports testing single images, batch prediction, and model comparison.
"""

from ultralytics import YOLO
from pathlib import Path
import cv2
import numpy as np
from datetime import datetime
import json


def test_single_image(model_path, image_path, conf_threshold=0.25, save_dir=None):

    print(f"\n{'='*60}")
    print(f"Testing Single Image")
    print(f"{'='*60}")
    print(f"Model: {model_path}")
    print(f"Image: {image_path}")
    print(f"Confidence threshold: {conf_threshold}")
    
    # Load model
    model = YOLO(model_path)
    
    # Run prediction
    results = model.predict(
        source=image_path,
        conf=conf_threshold,
        save=True if save_dir else False,
        project=save_dir,
        name='v12s_single_prediction',
        verbose=True
    )
    
    # Extract and display results
    for result in results:
        boxes = result.boxes
        num_detections = len(boxes)
        
        print(f"\n Detected {num_detections} hyperbola(s)")
        
        if num_detections > 0:
            print(f"\nDetection details:")
            for i, box in enumerate(boxes):
                conf = float(box.conf[0])
                xyxy = box.xyxy[0].cpu().numpy()
                print(f"  Hyperbola {i+1}: confidence={conf:.3f}, "
                      f"bbox=[{xyxy[0]:.1f}, {xyxy[1]:.1f}, {xyxy[2]:.1f}, {xyxy[3]:.1f}]")
    
    return results


def test_batch_images(model_path, images_dir, conf_threshold=0.25, save_dir='runs/predict'):
    
    print(f"\n{'='*60}")
    print(f"Testing Batch of Images")
    print(f"{'='*60}")
    
    images_dir = Path(images_dir)
    if not images_dir.exists():
        print(f"✗ Error: Directory not found: {images_dir}")
        return None
    
    # Find all image files
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = []
    for ext in image_extensions:
        image_files.extend(list(images_dir.glob(f'*{ext}')))
        image_files.extend(list(images_dir.glob(f'*{ext.upper()}')))
    
    if not image_files:
        print(f"✗ Error: No images found in {images_dir}")
        return None
    
    print(f"Found {len(image_files)} images")
    print(f"Model: {model_path}")
    print(f"Confidence threshold: {conf_threshold}")
    
    # Load model
    model = YOLO(model_path)
    
    # Run batch prediction
    results = model.predict(
        source=str(images_dir),
        conf=conf_threshold,
        save=True,
        project=save_dir,
        name='v12s_batch_prediction',
        verbose=True
    )
    
    # Summarize results
    total_detections = sum(len(r.boxes) for r in results)
    images_with_detections = sum(1 for r in results if len(r.boxes) > 0)
    
    print(f"\n{'='*60}")
    print(f"Batch Prediction Summary")
    print(f"{'='*60}")
    print(f"Total images processed: {len(results)}")
    print(f"Images with detections: {images_with_detections}")
    print(f"Total hyperbolas detected: {total_detections}")
    print(f"Average detections per image: {total_detections/len(results):.2f}")
    
    return results


def compare_models(model_paths, test_image_or_dir, conf_threshold=0.25, save_dir='runs/comparison'):

    print(f"\n{'='*70}")
    print(f"{'Model Comparison':^70}")
    print(f"{'='*70}")
    print(f"\nTesting {len(model_paths)} models on: {test_image_or_dir}")
    print(f"Confidence threshold: {conf_threshold}\n")
    
    test_path = Path(test_image_or_dir)
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    comparison_results = {}
    
    for model_name, model_path in model_paths.items():
        print(f"\n{'-'*70}")
        print(f"Testing: {model_name}")
        print(f"Model path: {model_path}")
        print(f"{'-'*70}")
        
        if not Path(model_path).exists():
            print(f"✗ Model file not found: {model_path}")
            continue
        
        try:
            model = YOLO(model_path)
            # Run prediction
            results = model.predict(
                source=str(test_path),
                conf=conf_threshold,
                save=True,
                project=str(save_dir),
                name=f'{model_name}_{datetime.now().strftime("%Y%m%d_%H%M%S")}',
                verbose=False
            )    
            # Calculate statistics
            if test_path.is_file():
                # Single image
                num_detections = len(results[0].boxes)
                avg_confidence = float(results[0].boxes.conf.mean()) if num_detections > 0 else 0.0
                inference_time = results[0].speed['inference']
                
                comparison_results[model_name] = {
                    'num_detections': num_detections,
                    'avg_confidence': avg_confidence,
                    'inference_time_ms': inference_time,
                    'model_path': model_path
                }
                
                print(f"  Detections: {num_detections}")
                print(f"  Avg confidence: {avg_confidence:.3f}")
                print(f"  Inference time: {inference_time:.1f}ms")
                
            else:
                # Directory of images
                total_detections = sum(len(r.boxes) for r in results)
                images_with_detections = sum(1 for r in results if len(r.boxes) > 0)
                avg_confidence = np.mean([float(r.boxes.conf.mean()) for r in results if len(r.boxes) > 0]) if total_detections > 0 else 0.0
                avg_inference_time = np.mean([r.speed['inference'] for r in results])
                
                comparison_results[model_name] = {
                    'total_images': len(results),
                    'images_with_detections': images_with_detections,
                    'total_detections': total_detections,
                    'avg_detections_per_image': total_detections / len(results),
                    'avg_confidence': avg_confidence,
                    'avg_inference_time_ms': avg_inference_time,
                    'model_path': model_path
                }
                
                print(f"  Total images: {len(results)}")
                print(f"  Images with detections: {images_with_detections}")
                print(f"  Total detections: {total_detections}")
                print(f"  Avg detections/image: {total_detections/len(results):.2f}")
                print(f"  Avg confidence: {avg_confidence:.3f}")
                print(f"  Avg inference time: {avg_inference_time:.1f}ms")
        
        except Exception as e:
            print(f"✗ Error testing {model_name}: {e}")
            comparison_results[model_name] = {'error': str(e)}
    
    # Save comparison results to JSON
    results_file = save_dir / f'comparison_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
    with open(results_file, 'w') as f:
        json.dump(comparison_results, f, indent=2)
    
    print(f"\n{'='*70}")
    print(f"Comparison Complete")
    print(f"{'='*70}")
    print(f"Results saved to: {results_file}")
    
    
    print(f"\n{'Model Performance Summary':^70}")
    print(f"{'-'*70}")
    if test_path.is_file():
        print(f"{'Model':<20} {'Detections':<15} {'Avg Conf':<15} {'Time (ms)':<15}")
        print(f"{'-'*70}")
        for name, data in comparison_results.items():
            if 'error' not in data:
                print(f"{name:<20} {data['num_detections']:<15} "
                      f"{data['avg_confidence']:<15.3f} {data['inference_time_ms']:<15.1f}")
    else:
        print(f"{'Model':<15} {'Images':<10} {'w/Detect':<10} {'Total':<10} {'Avg/img':<10} {'Conf':<10} {'Time':<10}")
        print(f"{'-'*70}")
        for name, data in comparison_results.items():
            if 'error' not in data:
                print(f"{name:<15} {data['total_images']:<10} "
                      f"{data['images_with_detections']:<10} {data['total_detections']:<10} "
                      f"{data['avg_detections_per_image']:<10.2f} "
                      f"{data['avg_confidence']:<10.3f} {data['avg_inference_time_ms']:<10.1f}")
    
    return comparison_results


def validate_model(model_path, data_yaml, imgsz=640, batch=16, save_dir='runs/validate'):
    
    print(f"\n{'='*60}")
    print(f"Model Validation")
    print(f"{'='*60}")
    print(f"Model: {model_path}")
    print(f"Data config: {data_yaml}")
    print(f"Image size: {imgsz}")
    print(f"Batch size: {batch}")
    
    model = YOLO(model_path)
    
    # Run validation
    metrics = model.val(
        data=data_yaml,
        imgsz=imgsz,
        batch=batch,
        project=save_dir,
        name='v12s_validation_results',
        save_json=True,
        plots=True
    )
    
    print(f"\n{'='*60}")
    print(f"Validation Results")
    print(f"{'='*60}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")
    print(f"mAP@0.5: {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
    
    return metrics


def main():
    
    TRAINED_MODEL = 'runs/hyperbola_detector/train_v12s_800_8/weights/best.pt'
    DATA_YAML = 'hyperbola_data.yaml'
    
    # Example test images
    TEST_SINGLE_IMAGE = 'hyperbola-classifier/my_target_image/target_image.jpg'
    TEST_IMAGES_DIR = 'hyperbola-classifier/test_images/'
    
    # Models to compare
    MODELS_TO_COMPARE = {
        'YOLOv8s_640': 'runs/hyperbola_detector/train_v8s_640_8/weights/best.pt',
        'YOLOv11n_800': 'runs/hyperbola_detector/train_v11n_800_8/weights/best.pt',
        'YOLOv11s_800': 'runs/hyperbola_detector/train_v11s_800_8/weights/best.pt',
        'YOLOv12n_800': 'runs/hyperbola_detector/train_v12n_800_8/weights/best.pt',
        'YOLOv12s_800': 'runs/hyperbola_detector/train_v12s_800_8/weights/best.pt',
    }
    # =========================
    
    print("\n" + "="*70)
    print(" "*20 + "HYPERBOLA DETECTION INFERENCE")
    print("="*70)
    
    # Test on a single image
    # if Path(TEST_SINGLE_IMAGE).exists() and Path(TRAINED_MODEL).exists():
    #     print("\nTesting single image...")
    #     results = test_single_image(
    #         model_path=TRAINED_MODEL,
    #         image_path=TEST_SINGLE_IMAGE,
    #         conf_threshold=0.405,
    #         save_dir='runs/predict'
    #     )
    
    # Test on a batch of images
    # if Path(TEST_IMAGES_DIR).exists() and Path(TRAINED_MODEL).exists():
    #     print("\n Testing batch of images...")
    #     results = test_batch_images(
    #         model_path=TRAINED_MODEL,
    #         images_dir=TEST_IMAGES_DIR,
    #         conf_threshold=0.405,
    #         save_dir='runs/predict'
    #     )

    # Compare multiple models
    if Path(TEST_SINGLE_IMAGE).exists():
        print("\n Comparing multiple models...")
        comparison = compare_models(
            model_paths=MODELS_TO_COMPARE,
            test_image_or_dir=TEST_SINGLE_IMAGE,
            conf_threshold=0.25,
            save_dir='runs/comparison'
        )

    # Validate model on validation set
    # if Path(TRAINED_MODEL).exists() and Path(DATA_YAML).exists():
    #     print("\n Running validation...")
    #     metrics = validate_model(
    #         model_path=TRAINED_MODEL,
    #         data_yaml=DATA_YAML,
    #         imgsz=640,
    #         batch=8,
    #         save_dir='runs/validate'
    #     )
    
    print("\n" + "="*70)
    print(" "*25 + "INFERENCE COMPLETE")
    print("="*70)


if __name__ == "__main__":
    main()