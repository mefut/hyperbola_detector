from ultralytics import YOLO
from pathlib import Path
import shutil
import json
from datetime import datetime
import cv2
import numpy as np


def generate_model_labels(model_path, base_dir, conf_threshold=0.25):
    """
    Use a trained YOLO model to generate labels for unlabeled images.
    
    This function runs YOLOv model on all images in the randomly_selected_images
    subfolder and saves predictions as YOLO-format label files. These are the initial
    rough draft labels that'll be manually correct later.
    
    Args:
        model_path: Path to trained YOLO model
        base_dir: Base directory
        conf_threshold: Confidence threshold for detections (lower = more detections, but more false positives)
    
    Returns:
        dict: Statistics about the labeling process including bounding box coordinates
    """
    print("\n" + "="*70)
    print("Step 1: Generating Model Labels")
    print("="*70)

    base_path = Path(base_dir)
    images_path = base_path / "randomly_selected_images"
    # Labels will be saved directly in the images folder
    model_labels_dir = images_path

    classes_file = images_path / "classes.txt"
    with open(classes_file, 'w') as f:
        f.write('hyperbola')
    print(f"  Created classes.txt in {images_path}")
    
    # Verify paths exist
    if not images_path.exists():
        print(f"Error: Images directory not found: {images_path}")
        return None
    
    if not Path(model_path).exists():
        print(f"Error: Model file not found: {model_path}")
        return None
    
    print(f"\nConfiguration:")
    print(f"  Model: {model_path}")
    print(f"  Images: {images_path}")
    print(f"  Labels will be saved in: {images_path}")
    print(f"  Confidence threshold: {conf_threshold}")
    
    # Load the trained model
    print(f"\nLoading model...")
    model = YOLO(model_path)
    
    # Get all images in the directory
    image_files = list(images_path.glob('*.jpg'))
    print(f"Found {len(image_files)} images to label")
    
    # Run predictions and save labels
    print(f"\nGenerating predictions...")
    stats = {
        'total_images': len(image_files),
        'images_with_detections': 0,
        'total_detections': 0,
        'avg_confidence': 0.0,
        'images_processed': []
    }
    
    all_confidences = []
    
    for i, img_path in enumerate(image_files, 1):
        print(f"  Processing {i}/{len(image_files)}: {img_path.name}", end='\r')
        
        # Run prediction
        results = model.predict(
            source=str(img_path),
            conf=conf_threshold,
            save=False,
            verbose=False
        )
        
        # Extract predictions
        result = results[0]
        boxes = result.boxes

        # Create label file
        label_path = model_labels_dir / f"{img_path.stem}.txt"
        
        # Store detailed detection info for this image
        image_detections = []
        
        if len(boxes) > 0:
            stats['images_with_detections'] += 1
            stats['total_detections'] += len(boxes)
            
            # Write YOLO format labels
            with open(label_path, 'w') as f:
                for box in boxes:
                    # Get box coordinates in YOLO format (normalized)
                    # YOLO format: class_id x_center y_center width height
                    class_id = int(box.cls[0])
                    x_center, y_center, width, height = box.xywhn[0].tolist()
                    confidence = float(box.conf[0])   
                    all_confidences.append(confidence)
                    # Store detailed info about this detection
                    image_detections.append({
                        'class_id': class_id,
                        'confidence': confidence,
                        'bbox_normalized': {
                            'x_center': x_center,
                            'y_center': y_center,
                            'width': width,
                            'height': height
                        }
                    })
                    
                    # Write to file (YOLO format doesn't include confidence in label files)
                    f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
            
            stats['images_processed'].append({
                'filename': img_path.name,
                'num_detections': len(boxes),
                'avg_confidence': float(sum([b.conf[0] for b in boxes]) / len(boxes)),
                'detections': image_detections  # Include full detection details
            })
        else:
            # Create empty label file for images with no detections
            label_path.touch()
            stats['images_processed'].append({
                'filename': img_path.name,
                'num_detections': 0,
                'avg_confidence': 0.0,
                'detections': []
            })
    
    print(f"\n")
    
    # Calculate average confidence
    if all_confidences:
        stats['avg_confidence'] = sum(all_confidences) / len(all_confidences)
    
    # Save statistics with full detection details
    stats_file = base_path / "model_labeling_stats.json"
    with open(stats_file, 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"\n Model labeling complete!")
    print(f"  Images processed: {stats['total_images']}")
    print(f"  Images with detections: {stats['images_with_detections']}")
    print(f"  Total hyperbolas detected: {stats['total_detections']}")
    print(f"  Average detections per image: {stats['total_detections']/stats['total_images']:.2f}")
    print(f"  Average confidence: {stats['avg_confidence']:.3f}")
    print(f"\n Labels saved to: {model_labels_dir}")
    print(f" Statistics saved to: {stats_file}")
    
    return stats


def visualize_model_predictions(base_dir):
    """
    Visualize model-generated predictions by drawing bounding boxes on images.
    
    This helps to see what the model detected before starting manual corrections.
    Useful for understanding the model's strengths/weaknesses.
    
    Args:
        base_dir: Base directory (e.g., 'randomly_selected/randomly_selected_1')
    """
    print("\n" + "="*70)
    print("Step 2: Creating Label Visualizations")
    print("="*70)
    
    base_path = Path(base_dir)
    images_path = base_path / "randomly_selected_images"
    labels_path = images_path  # Labels are in the randomly_selected_images folder
    output_path = base_path / "model_labels_visualized"
    
    # Create output directory
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Get all images
    image_files = list(images_path.glob('*.jpg')) + list(images_path.glob('*.png'))
    print(f"\nVisualizing {len(image_files)} images...")
    print(f"  Images from: {images_path}")
    print(f"  Labels from: {labels_path}")
    print(f"  Saving to: {output_path}")
    
    for i, img_file in enumerate(image_files, 1):
        print(f"  Processing {i}/{len(image_files)}: {img_file.name}", end='\r')
        
        # Read image
        img = cv2.imread(str(img_file), cv2.IMREAD_COLOR)
        if img is None:
            print(f"\n Warning: Could not read image: {img_file.name}")
            continue
        
        h, w = img.shape[:2]
        
        # Find corresponding label file
        label_file = labels_path / f"{img_file.stem}.txt"
        
        num_boxes = 0
        if label_file.exists() and label_file.stat().st_size > 0:
            with open(label_file, 'r') as f:
                lines = f.readlines()
            
            # Draw each bounding box
            for line in lines:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                
                try:
                    class_id = int(parts[0])
                    x_center = float(parts[1])
                    y_center = float(parts[2])
                    width = float(parts[3])
                    height = float(parts[4])
                    
                    # Convert normalized coordinates to pixel coordinates
                    x_center_px = int(x_center * w)
                    y_center_px = int(y_center * h)
                    width_px = int(width * w)
                    height_px = int(height * h)
                    
                    # Calculate corners
                    x1 = int(x_center_px - width_px / 2)
                    y1 = int(y_center_px - height_px / 2)
                    x2 = int(x_center_px + width_px / 2)
                    y2 = int(y_center_px + height_px / 2)
                    
                    # Clamp to image boundaries
                    x1 = max(0, min(x1, w-1))
                    y1 = max(0, min(y1, h-1))
                    x2 = max(0, min(x2, w-1))
                    y2 = max(0, min(y2, h-1))
                    
                    # Draw box (green for model predictions)
                    color = (0, 255, 0)  # Green in BGR
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
                    
                    # Draw center point
                    cv2.circle(img, (x_center_px, y_center_px), 5, color, -1)
                    
                    # Add label text with background for readability
                    label_text = f'Hyperbola #{num_boxes+1}'
                    text_size = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                    
                    # Draw text background
                    text_y = y1 - 5 if y1 > 30 else y2 + 20
                    cv2.rectangle(img, (x1, text_y - text_size[1] - 5), 
                                (x1 + text_size[0] + 5, text_y), color, -1)
                    cv2.putText(img, label_text, (x1 + 2, text_y - 2), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                    
                    num_boxes += 1
                    
                except ValueError as e:
                    print(f"\n Warning: Error parsing label in {label_file.name}: {e}")
                    continue
        
        # Add info bar at top showing number of predictions
        info_text = f'Model predictions: {num_boxes}'
        cv2.rectangle(img, (0, 0), (400, 35), (0, 0, 0), -1)
        cv2.putText(img, info_text, (10, 25), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Save visualized image
        output_file = output_path / f"{img_file.stem}_predicted.jpg"
        success = cv2.imwrite(str(output_file), img)
        
        if not success:
            print(f"\n Warning: Failed to save visualization: {output_file.name}")
    
    print(f"\n\n Visualizations complete!")
    print(f"  {len(list(output_path.glob('*.jpg')))} images saved to: {output_path}")


def run_complete_workflow(model_path, base_dir, round_number=1, conf_threshold=0.25):

    print("\n" + "="*80)
    print(f" "*20 + f"AUTO-LABELING WORKFLOW - ROUND {round_number}")
    print("="*80)
    
    # Step 1: Generate model labels with full detection details
    stats = generate_model_labels(
        model_path=model_path,
        base_dir=base_dir,
        conf_threshold=conf_threshold
    )
    
    if stats is None:
        print("\n Workflow failed at label generation step")
        return
    
    # Step 2: Visualize model predictions
    visualize_model_predictions(base_dir=base_dir)
    
    # Instructions for manual correction
    base_path = Path(base_dir)

def main():
    
    # Configuration - adjust these paths as needed
    TRAINED_MODEL = 'runs/hyperbola_detector/train_v12n_800_8/weights/best.pt'
    BASE_DIR = 'randomly_selected/randomly_selected_2'
    ROUND_NUMBER = 2
    CONFIDENCE_THRESHOLD = 0.25
    
    # Run the complete workflow
    run_complete_workflow(
        model_path=TRAINED_MODEL,
        base_dir=BASE_DIR,
        round_number=ROUND_NUMBER,
        conf_threshold=CONFIDENCE_THRESHOLD
    )


if __name__ == "__main__":
    main()