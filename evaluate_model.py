"""
Evaluate YOLOv11 model on test set with detailed analysis.

This script runs inference on the test set and analyzes results by:
- Time of day (daytime, night, dawn/dusk)
- Bounding box size (small, medium, large)
- Location/scene
"""

import json
import numpy as np
from pathlib import Path
from collections import defaultdict
from ultralytics import YOLO
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import yaml
import cv2
import random

# COCO-style thresholds for bbox sizes
SMALL_THRESHOLD = 1024  # 32x32 pixels
LARGE_THRESHOLD = 9216  # 96x96 pixels

VEHICLE_CLASSES = ['car', 'truck', 'bus', 'train', 'motor', 'bike']

# YOLO class name to index mapping (based on dataset.yaml)
CLASS_NAME_TO_IDX = {
    'car': 0, 'truck': 1, 'bus': 2, 
    'train': 3, 'motor': 4, 'bike': 5
}


def calculate_iou(box1, box2):
    """Calculate IoU between two boxes [x1, y1, x2, y2]."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    if x2 < x1 or y2 < y1:
        return 0.0
    
    intersection = (x2 - x1) * (y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0.0


def get_bbox_size_category(bbox):
    """Categorize bbox as small, medium, or large."""
    x1, y1, x2, y2 = bbox
    area = (x2 - x1) * (y2 - y1)
    
    if area < SMALL_THRESHOLD:
        return 'small'
    elif area < LARGE_THRESHOLD:
        return 'medium'
    else:
        return 'large'


def load_bdd100k_labels(labels_dir, split='test'):
    """Load BDD100K labels."""
    labels_path = Path(labels_dir) / '100k' / split
    
    annotations = {}
    json_files = list(labels_path.glob('*.json'))
    
    print(f"Loading {len(json_files)} label files from {labels_path}...")
    
    for json_file in tqdm(json_files, desc="Loading labels"):
        with open(json_file, 'r') as f:
            data = json.load(f)
        
        # Get image name without extension
        image_name = json_file.stem + '.jpg'
        
        # Extract metadata
        attributes = data.get('attributes', {})
        timeofday = attributes.get('timeofday', 'undefined')
        scene = attributes.get('scene', 'undefined')
        weather = attributes.get('weather', 'undefined')
        
        # Extract vehicle annotations
        labels = []
        frames = data.get('frames', [])
        if frames:
            objects = frames[0].get('objects', [])
            for obj in objects:
                category = obj.get('category', '')
                if category in VEHICLE_CLASSES:
                    box2d = obj.get('box2d', {})
                    if box2d:
                        x1 = box2d.get('x1', 0)
                        y1 = box2d.get('y1', 0)
                        x2 = box2d.get('x2', 0)
                        y2 = box2d.get('y2', 0)
                        
                        bbox = [x1, y1, x2, y2]
                        bbox_size = get_bbox_size_category(bbox)
                        
                        labels.append({
                            'category': category,
                            'bbox': bbox,
                            'bbox_size': bbox_size
                        })
        
        annotations[image_name] = {
            'timeofday': timeofday,
            'scene': scene,
            'weather': weather,
            'objects': labels
        }
    
    return annotations


def calculate_ap(precisions, recalls):
    """
    Calculate Average Precision using 11-point interpolation.
    
    NOTE: This function is defined but not currently used.
    The script calculates F1 Score instead of true mAP for performance evaluation.
    To calculate true mAP@0.5, this function would need to be integrated with
    confidence-sorted predictions to build precision-recall curves.
    """
    ap = 0.0
    for t in np.arange(0, 1.1, 0.1):
        if np.sum(recalls >= t) == 0:
            p = 0
        else:
            p = np.max(precisions[recalls >= t])
        ap += p / 11.0
    return ap


def evaluate_predictions(gt_annotations, predictions, iou_threshold=0.5):
    """
    Evaluate predictions against ground truth.
    
    Returns metrics grouped by:
    - timeofday
    - bbox_size
    - scene
    - class
    """
    # Initialize containers for TP, FP, FN
    results = {
        'timeofday': defaultdict(lambda: {'tp': 0, 'fp': 0, 'fn': 0, 'gt_count': 0}),
        'bbox_size': defaultdict(lambda: {'tp': 0, 'fp': 0, 'fn': 0, 'gt_count': 0}),
        'scene': defaultdict(lambda: {'tp': 0, 'fp': 0, 'fn': 0, 'gt_count': 0}),
        'class': defaultdict(lambda: {'tp': 0, 'fp': 0, 'fn': 0, 'gt_count': 0}),
        'overall': {'tp': 0, 'fp': 0, 'fn': 0, 'gt_count': 0}
    }
    
    # Process each image
    for image_name, gt_data in tqdm(gt_annotations.items(), desc="Evaluating"):
        gt_objects = gt_data['objects']
        pred_objects = predictions.get(image_name, [])
        
        timeofday = gt_data['timeofday']
        scene = gt_data['scene']
        
        # Track which GT boxes have been matched
        gt_matched = [False] * len(gt_objects)
        
        # Update ground truth counts
        for gt_obj in gt_objects:
            results['timeofday'][timeofday]['gt_count'] += 1
            results['bbox_size'][gt_obj['bbox_size']]['gt_count'] += 1
            results['scene'][scene]['gt_count'] += 1
            results['class'][gt_obj['category']]['gt_count'] += 1
            results['overall']['gt_count'] += 1
        
        # Match predictions to ground truth
        for pred in pred_objects:
            pred_bbox = pred['bbox']
            pred_class = pred['class']
            
            best_iou = 0
            best_gt_idx = -1
            
            # Find best matching GT box
            for gt_idx, gt_obj in enumerate(gt_objects):
                if gt_matched[gt_idx]:
                    continue
                
                if gt_obj['category'] == pred_class:
                    iou = calculate_iou(pred_bbox, gt_obj['bbox'])
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = gt_idx
            
            # Check if it's a true positive
            if best_iou >= iou_threshold and best_gt_idx >= 0:
                # True Positive
                gt_matched[best_gt_idx] = True
                gt_obj = gt_objects[best_gt_idx]
                
                results['timeofday'][timeofday]['tp'] += 1
                results['bbox_size'][gt_obj['bbox_size']]['tp'] += 1
                results['scene'][scene]['tp'] += 1
                results['class'][pred_class]['tp'] += 1
                results['overall']['tp'] += 1
            else:
                # False Positive
                results['timeofday'][timeofday]['fp'] += 1
                # For FP, use predicted bbox size
                pred_size = get_bbox_size_category(pred_bbox)
                results['bbox_size'][pred_size]['fp'] += 1
                results['scene'][scene]['fp'] += 1
                results['class'][pred_class]['fp'] += 1
                results['overall']['fp'] += 1
        
        # Count false negatives (unmatched GT boxes)
        for gt_idx, gt_obj in enumerate(gt_objects):
            if not gt_matched[gt_idx]:
                results['timeofday'][timeofday]['fn'] += 1
                results['bbox_size'][gt_obj['bbox_size']]['fn'] += 1
                results['scene'][scene]['fn'] += 1
                results['class'][gt_obj['category']]['fn'] += 1
                results['overall']['fn'] += 1
    
    return results


def evaluate_by_weather(gt_annotations, predictions, dataset_yaml, model_path, split, dataset_dir):
    """Evaluate model performance separately for each weather condition."""
    import shutil
    
    # Group images by weather
    weather_groups = defaultdict(list)
    weather_stats = defaultdict(lambda: {'images': 0, 'objects': 0})
    
    for image_name, gt_data in gt_annotations.items():
        weather = gt_data.get('weather', 'undefined')
        weather_groups[weather].append(image_name)
        weather_stats[weather]['images'] += 1
        weather_stats[weather]['objects'] += len(gt_data['objects'])
    
    print(f"\nWeather Condition Distribution:")
    for weather in sorted(weather_groups.keys()):
        stats = weather_stats[weather]
        print(f"  {weather:15s}: {stats['images']:5d} images, {stats['objects']:6d} objects")
    
    # Create weather-specific dataset structure
    weather_dataset_base = Path(f"{dataset_dir}_by_weather")
    weather_dataset_base.mkdir(exist_ok=True)
    
    print(f"\nOrganizing images by weather into: {weather_dataset_base}/")
    
    # Get source paths
    source_images_dir = Path(dataset_dir) / 'images' / split
    source_labels_dir = Path(dataset_dir) / 'labels' / split
    
    # Calculate metrics for each weather condition
    weather_results = {}
    
    for weather, image_list in sorted(weather_groups.items()):
        print(f"\nProcessing {weather} ({len(image_list)} images)...")
        
        # Create weather-specific directories
        weather_dir = weather_dataset_base / weather
        weather_images_dir = weather_dir / 'images' / split
        weather_labels_dir = weather_dir / 'labels' / split
        weather_images_dir.mkdir(parents=True, exist_ok=True)
        weather_labels_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy images and labels for this weather
        for img_name in tqdm(image_list, desc=f"Copying {weather} files", leave=False):
            # Copy image
            src_img = source_images_dir / img_name
            dst_img = weather_images_dir / img_name
            if src_img.exists() and not dst_img.exists():
                shutil.copy2(src_img, dst_img)
            
            # Copy corresponding label
            label_name = img_name.replace('.jpg', '.txt')
            src_label = source_labels_dir / label_name
            dst_label = weather_labels_dir / label_name
            if src_label.exists() and not dst_label.exists():
                shutil.copy2(src_label, dst_label)
        
        # Create weather-specific dataset.yaml
        import yaml
        with open(dataset_yaml, 'r') as f:
            base_config = yaml.safe_load(f)
        
        weather_yaml = weather_dir / 'dataset.yaml'
        weather_config = {
            'path': str(weather_dir.absolute()),
            'train': f'images/{split}',  # Using same split for simplicity
            'val': f'images/{split}',
            'test': f'images/{split}',
            'names': base_config['names'],
            'nc': base_config['nc']
        }
        
        with open(weather_yaml, 'w') as f:
            yaml.dump(weather_config, f)
        
        # Calculate F1-based metrics
        weather_gt = {img: gt_annotations[img] for img in image_list}
        weather_pred = {img: predictions.get(img, []) for img in image_list}
        results = evaluate_predictions(weather_gt, weather_pred, iou_threshold=0.5)
        f1_metrics = calculate_metrics(results)
        
        # Run YOLO validation on weather-specific dataset
        try:
            model = YOLO(model_path)
            val_results = model.val(
                data=str(weather_yaml.absolute()),
                split=split,
                batch=16,
                conf=0.25,
                iou=0.45,
                device='cuda:0',
                verbose=False,
                plots=False
            )
            
            map50 = float(val_results.box.map50)
            map50_95 = float(val_results.box.map)
            precision = float(val_results.box.mp)
            recall = float(val_results.box.mr)
            
        except Exception as e:
            print(f"  Warning: Could not calculate mAP for {weather}: {e}")
            map50 = None
            map50_95 = None
            precision = None
            recall = None
        
        weather_results[weather] = {
            'num_images': len(image_list),
            'num_objects': weather_stats[weather]['objects'],
            'map50': map50,
            'map50_95': map50_95,
            'precision': precision,
            'recall': recall,
            'f1_overall': f1_metrics['overall']['overall']['f1_score'],
            'tp': f1_metrics['overall']['overall']['tp'],
            'fp': f1_metrics['overall']['overall']['fp'],
            'fn': f1_metrics['overall']['overall']['fn'],
            'dataset_path': str(weather_dir)
        }
        
        # Format mAP string properly
        map50_str = f"{map50:.4f}" if map50 is not None else "N/A"
        print(f"  {weather}: mAP@0.5={map50_str}, F1={weather_results[weather]['f1_overall']:.4f}")
    
    print(f"\n✓ Weather-organized datasets saved to: {weather_dataset_base}/")
    print(f"  You can now inspect samples for each weather condition in their respective folders.")
    
    return weather_results


def calculate_metrics(results):
    """Calculate Precision, Recall, and F1 Score from results."""
    metrics = {}
    
    for category_type, category_data in results.items():
        metrics[category_type] = {}
        
        # Handle different data structures
        if category_type == 'overall':
            # Overall is a single dict
            counts = category_data
            tp = counts['tp']
            fp = counts['fp']
            fn = counts['fn']
            gt_count = counts['gt_count']
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
            
            metrics[category_type]['overall'] = {
                'precision': precision,
                'recall': recall,
                'f1_score': f1_score,
                'tp': tp,
                'fp': fp,
                'fn': fn,
                'gt_count': gt_count
            }
        else:
            # Other categories are dicts of dicts
            for category_name, counts in category_data.items():
                tp = counts['tp']
                fp = counts['fp']
                fn = counts['fn']
                gt_count = counts['gt_count']
                
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
                
                metrics[category_type][category_name] = {
                    'precision': precision,
                    'recall': recall,
                    'f1_score': f1_score,
                    'tp': tp,
                    'fp': fp,
                    'fn': fn,
                    'gt_count': gt_count
                }
    
    return metrics


def run_inference(model_path, test_images_dir, conf_threshold=0.25):
    """Run YOLO inference on test set."""
    print(f"\nLoading model from {model_path}...")
    model = YOLO(model_path)
    
    # Get list of test images
    test_images = list(Path(test_images_dir).glob('*.jpg'))
    print(f"Found {len(test_images)} test images")
    
    # Clear GPU cache before starting
    import torch
    import gc
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    predictions = {}
    failed_images = []
    
    print("Running inference...")
    for idx, img_path in enumerate(tqdm(test_images, desc="Inference")):
        try:
            results = model.predict(
                source=str(img_path),
                conf=conf_threshold,
                iou=0.45,
                verbose=False,
                device='cuda:0' if torch.cuda.is_available() else 'cpu'
            )
            
            image_name = img_path.name
            pred_boxes = []
            
            if results and len(results) > 0:
                result = results[0]
                boxes = result.boxes
                
                if boxes is not None and len(boxes) > 0:
                    for box in boxes:
                        # Get box coordinates (xyxy format)
                        xyxy = box.xyxy[0].cpu().numpy()
                        cls = int(box.cls[0].cpu().numpy())
                        conf = float(box.conf[0].cpu().numpy())
                        
                        # Map class index to name
                        class_names = ['car', 'truck', 'bus', 'train', 'motor', 'bike']
                        class_name = class_names[cls] if cls < len(class_names) else 'unknown'
                        
                        pred_boxes.append({
                            'bbox': xyxy.tolist(),
                            'class': class_name,
                            'confidence': conf
                        })
            
            predictions[image_name] = pred_boxes
            
            # Periodic GPU cache clearing for larger models
            if torch.cuda.is_available() and (idx + 1) % 100 == 0:
                torch.cuda.empty_cache()
                gc.collect()
                
        except Exception as e:
            print(f"\n⚠ Error processing {img_path.name}: {e}")
            failed_images.append(img_path.name)
            predictions[img_path.name] = []  # Empty predictions for failed images
            
            # Try to recover from GPU errors
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                gc.collect()
            continue
    
    if failed_images:
        print(f"\n⚠ Failed to process {len(failed_images)} images:")
        for img in failed_images[:10]:  # Show first 10
            print(f"  - {img}")
        if len(failed_images) > 10:
            print(f"  ... and {len(failed_images) - 10} more")
    
    return predictions


def create_visualizations(metrics, output_dir):
    """Create visualization plots for metrics."""
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    # Set style
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (12, 6)
    
    # 1. F1 Score by Time of Day
    timeofday_metrics = metrics['timeofday']
    if timeofday_metrics:
        categories = list(timeofday_metrics.keys())
        f1_values = [timeofday_metrics[cat]['f1_score'] for cat in categories]
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(categories, f1_values, color=sns.color_palette("husl", len(categories)))
        plt.xlabel('Time of Day', fontsize=12)
        plt.ylabel('F1 Score', fontsize=12)
        plt.title('Model Performance by Time of Day', fontsize=14, fontweight='bold')
        plt.ylim(0, 1.0)
        
        # Add value labels on bars
        for bar, val in zip(bars, f1_values):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.3f}',
                    ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(output_dir / 'f1_score_by_timeofday.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # 2. F1 Score by Bbox Size
    bbox_metrics = metrics['bbox_size']
    if bbox_metrics:
        sizes = ['small', 'medium', 'large']
        sizes = [s for s in sizes if s in bbox_metrics]
        f1_values = [bbox_metrics[s]['f1_score'] for s in sizes]
        
        plt.figure(figsize=(8, 6))
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
        bars = plt.bar(sizes, f1_values, color=colors)
        plt.xlabel('Bounding Box Size', fontsize=12)
        plt.ylabel('F1 Score', fontsize=12)
        plt.title('Model Performance by Bounding Box Size', fontsize=14, fontweight='bold')
        plt.ylim(0, 1.0)
        
        # Add value labels
        for bar, val in zip(bars, f1_values):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.3f}',
                    ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(output_dir / 'f1_score_by_bbox_size.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # 3. F1 Score by Scene/Location (top 10)
    scene_metrics = metrics['scene']
    if scene_metrics:
        # Sort by number of ground truth objects
        scenes_sorted = sorted(scene_metrics.items(), 
                              key=lambda x: x[1]['gt_count'], 
                              reverse=True)[:10]
        
        scenes = [s[0] for s in scenes_sorted]
        f1_values = [s[1]['f1_score'] for s in scenes_sorted]
        
        plt.figure(figsize=(12, 6))
        bars = plt.barh(scenes, f1_values, color=sns.color_palette("viridis", len(scenes)))
        plt.xlabel('F1 Score', fontsize=12)
        plt.ylabel('Scene/Location', fontsize=12)
        plt.title('Model Performance by Scene/Location (Top 10)', fontsize=14, fontweight='bold')
        plt.xlim(0, 1.0)
        
        # Add value labels
        for bar, val in zip(bars, f1_values):
            width = bar.get_width()
            plt.text(width, bar.get_y() + bar.get_height()/2.,
                    f'{val:.3f}',
                    ha='left', va='center', fontsize=9, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(output_dir / 'f1_score_by_scene.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # 4. Performance by Vehicle Class
    class_metrics = metrics['class']
    if class_metrics:
        classes = list(class_metrics.keys())
        precision = [class_metrics[c]['precision'] for c in classes]
        recall = [class_metrics[c]['recall'] for c in classes]
        f1_score = [class_metrics[c]['f1_score'] for c in classes]
        
        x = np.arange(len(classes))
        width = 0.25
        
        plt.figure(figsize=(12, 6))
        bars1 = plt.bar(x - width, precision, width, label='Precision', color='#3498db')
        bars2 = plt.bar(x, recall, width, label='Recall', color='#2ecc71')
        bars3 = plt.bar(x + width, f1_score, width, label='F1 Score', color='#e74c3c')
        
        plt.xlabel('Vehicle Class', fontsize=12)
        plt.ylabel('Score', fontsize=12)
        plt.title('Model Performance by Vehicle Class', fontsize=14, fontweight='bold')
        plt.xticks(x, classes)
        plt.ylim(0, 1.0)
        plt.legend()
        plt.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_dir / 'performance_by_class.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    print(f"\nVisualizations saved to {output_dir}/")


def save_results_to_excel(metrics, output_path, weather_metrics=None):
    """Save detailed metrics to Excel file."""
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        # Overall metrics
        overall_df = pd.DataFrame([metrics['overall']['overall']])
        overall_df.to_excel(writer, sheet_name='Overall', index=False)
        
        # Time of day metrics
        timeofday_df = pd.DataFrame(metrics['timeofday']).T
        timeofday_df.to_excel(writer, sheet_name='Time of Day')
        
        # Bbox size metrics
        bbox_df = pd.DataFrame(metrics['bbox_size']).T
        bbox_df.to_excel(writer, sheet_name='Bbox Size')
        
        # Scene metrics
        scene_df = pd.DataFrame(metrics['scene']).T
        scene_df = scene_df.sort_values('gt_count', ascending=False)
        scene_df.to_excel(writer, sheet_name='Scene Location')
        
        # Class metrics
        class_df = pd.DataFrame(metrics['class']).T
        class_df.to_excel(writer, sheet_name='Vehicle Class')
        
        # Weather metrics (if available)
        if weather_metrics:
            weather_df = pd.DataFrame(weather_metrics).T
            weather_df.to_excel(writer, sheet_name='Weather Conditions')
    
    print(f"\nDetailed metrics saved to {output_path}")


def calculate_per_image_metrics(gt_annotations, predictions, iou_threshold=0.5):
    """Calculate metrics for each image to identify worst performers."""
    image_metrics = {}
    
    for image_name, gt_data in gt_annotations.items():
        gt_objects = gt_data['objects']
        pred_objects = predictions.get(image_name, [])
        
        gt_matched = [False] * len(gt_objects)
        tp = 0
        fp = 0
        
        # Match predictions to ground truth
        for pred in pred_objects:
            pred_bbox = pred['bbox']
            pred_class = pred['class']
            
            best_iou = 0
            best_gt_idx = -1
            
            for gt_idx, gt_obj in enumerate(gt_objects):
                if gt_matched[gt_idx]:
                    continue
                
                if gt_obj['category'] == pred_class:
                    iou = calculate_iou(pred_bbox, gt_obj['bbox'])
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = gt_idx
            
            if best_iou >= iou_threshold and best_gt_idx >= 0:
                gt_matched[best_gt_idx] = True
                tp += 1
            else:
                fp += 1
        
        fn = sum(1 for matched in gt_matched if not matched)
        
        # Calculate error score (higher = worse)
        error_score = fp + fn
        f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        
        image_metrics[image_name] = {
            'tp': tp,
            'fp': fp,
            'fn': fn,
            'error_score': error_score,
            'f1': f1,
            'gt_count': len(gt_objects),
            'pred_count': len(pred_objects)
        }
    
    return image_metrics


def visualize_predictions(gt_annotations, predictions, test_images_dir, output_dir, num_samples=200):
    """Visualize predictions on random sample of test images."""
    output_dir = Path(output_dir)
    vis_dir = output_dir / 'visualizations'
    vis_dir.mkdir(exist_ok=True, parents=True)
    
    # Colors (BGR format for OpenCV)
    gt_color = (0, 0, 255)      # Red for Ground Truth
    pred_color = (0, 255, 0)    # Green for Predictions
    
    # Calculate per-image metrics to find worst performers
    print("\nCalculating per-image metrics...")
    image_metrics = calculate_per_image_metrics(gt_annotations, predictions)
    
    # Sample random images
    image_names = list(gt_annotations.keys())
    sample_size = min(num_samples, len(image_names))
    sampled_images = random.sample(image_names, sample_size)
    
    print(f"\nVisualizing {sample_size} random test images...")
    
    for img_name in tqdm(sampled_images, desc="Creating visualizations"):
        img_path = Path(test_images_dir) / img_name
        
        if not img_path.exists():
            continue
        
        # Read image
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        
        # Draw ground truth boxes (red, thicker lines)
        gt_data = gt_annotations[img_name]
        for obj in gt_data['objects']:
            bbox = obj['bbox']
            category = obj['category']
            
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(img, (x1, y1), (x2, y2), gt_color, 3)
            
            # Label
            label = f"GT: {category}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (x1, y1 - label_size[1] - 4), 
                         (x1 + label_size[0], y1), gt_color, -1)
            cv2.putText(img, label, (x1, y1 - 2), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Draw predicted boxes (green, thinner lines)
        pred_data = predictions.get(img_name, [])
        for pred in pred_data:
            bbox = pred['bbox']
            category = pred['class']
            conf = pred['confidence']
            
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(img, (x1, y1), (x2, y2), pred_color, 2)
            
            # Label with confidence
            label = f"Pred: {category} {conf:.2f}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (x1, y2), 
                         (x1 + label_size[0], y2 + label_size[1] + 4), pred_color, -1)
            cv2.putText(img, label, (x1, y2 + label_size[1] + 2), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        
        # Add legend
        legend_height = 80
        legend = np.ones((legend_height, img.shape[1], 3), dtype=np.uint8) * 255
        cv2.putText(legend, "Legend: RED = Ground Truth (GT) | GREEN = Predictions", 
                   (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        cv2.putText(legend, f"Image: {img_name} | Scene: {gt_data['scene']} | Time: {gt_data['timeofday']}", 
                   (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)
        
        # Combine image with legend
        result = np.vstack([legend, img])
        
        # Save
        output_path = vis_dir / img_name
        cv2.imwrite(str(output_path), result)
    
    print(f"\nVisualizations saved to {vis_dir}/")
    print(f"Created {sample_size} visualization images")
    
    # Create worst 20 folder
    worst_dir = vis_dir / 'worst_20'
    worst_dir.mkdir(exist_ok=True, parents=True)
    
    # Find worst 20 images by error score
    sorted_images = sorted(image_metrics.items(), key=lambda x: x[1]['error_score'], reverse=True)
    worst_20 = [img[0] for img in sorted_images[:20]]
    
    print(f"\nVisualizing worst 20 performing images...")
    
    for img_name in tqdm(worst_20, desc="Creating worst 20 visualizations"):
        img_path = Path(test_images_dir) / img_name
        
        if not img_path.exists():
            continue
        
        # Read image
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        
        metrics = image_metrics[img_name]
        gt_data = gt_annotations[img_name]
        gt_objects = gt_data['objects']
        pred_data = predictions.get(img_name, [])
        
        # Identify FN and FP by matching predictions to ground truth
        gt_matched = [False] * len(gt_objects)
        pred_matched = [False] * len(pred_data)
        
        # Match predictions to ground truth
        for pred_idx, pred in enumerate(pred_data):
            pred_bbox = pred['bbox']
            pred_class = pred['class']
            
            best_iou = 0
            best_gt_idx = -1
            
            for gt_idx, gt_obj in enumerate(gt_objects):
                if gt_matched[gt_idx]:
                    continue
                
                if gt_obj['category'] == pred_class:
                    iou = calculate_iou(pred_bbox, gt_obj['bbox'])
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = gt_idx
            
            if best_iou >= 0.5 and best_gt_idx >= 0:
                # True Positive - mark both as matched
                gt_matched[best_gt_idx] = True
                pred_matched[pred_idx] = True
        
        # Draw False Negatives (unmatched GT boxes in red)
        for gt_idx, gt_obj in enumerate(gt_objects):
            if not gt_matched[gt_idx]:  # This is a False Negative
                bbox = gt_obj['bbox']
                category = gt_obj['category']
                
                x1, y1, x2, y2 = map(int, bbox)
                cv2.rectangle(img, (x1, y1), (x2, y2), gt_color, 3)
                
                # Label
                label = f"FN: {category}"
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(img, (x1, y1 - label_size[1] - 4), 
                             (x1 + label_size[0], y1), gt_color, -1)
                cv2.putText(img, label, (x1, y1 - 2), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Draw False Positives (unmatched predictions in green)
        for pred_idx, pred in enumerate(pred_data):
            if not pred_matched[pred_idx]:  # This is a False Positive
                bbox = pred['bbox']
                category = pred['class']
                conf = pred['confidence']
                
                x1, y1, x2, y2 = map(int, bbox)
                cv2.rectangle(img, (x1, y1), (x2, y2), pred_color, 2)
                
                # Label with confidence
                label = f"FP: {category} {conf:.2f}"
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(img, (x1, y2), 
                             (x1 + label_size[0], y2 + label_size[1] + 4), pred_color, -1)
                cv2.putText(img, label, (x1, y2 + label_size[1] + 2), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        
        # Add detailed legend with metrics
        legend_height = 110
        legend = np.ones((legend_height, img.shape[1], 3), dtype=np.uint8) * 255
        cv2.putText(legend, "Legend: RED = False Negatives (Missed) | GREEN = False Positives (Wrong Pred)", 
                   (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        cv2.putText(legend, f"Image: {img_name} | Scene: {gt_data['scene']} | Time: {gt_data['timeofday']}", 
                   (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)
        
        # Add performance metrics
        perf_text = f"Performance: TP={metrics['tp']} | FP={metrics['fp']} | FN={metrics['fn']} | F1={metrics['f1']:.3f} | Error={metrics['error_score']}"
        cv2.putText(legend, perf_text, 
                   (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200), 1)
        
        # Combine image with legend
        result = np.vstack([legend, img])
        
        # Save
        output_path = worst_dir / img_name
        cv2.imwrite(str(output_path), result)
    
    print(f"\nWorst 20 images saved to {worst_dir}/")
    print(f"\nTop 5 worst performing images:")
    for i, (img_name, metrics) in enumerate(sorted_images[:5], 1):
        print(f"  {i}. {img_name}: Error={metrics['error_score']} (FP={metrics['fp']}, FN={metrics['fn']}, F1={metrics['f1']:.3f})")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate YOLOv11 on test set')
    parser.add_argument('--model', type=str, default=None,
                       help='Path to model weights (default: auto-find latest)')
    parser.add_argument('--output', type=str, default='test_evaluation_results',
                       help='Output directory for results')
    parser.add_argument('--split', type=str, default='test', choices=['train', 'val', 'test'],
                       help='Dataset split to evaluate (default: test)')
    parser.add_argument('--dataset', type=str, default='yolo_all_weather_dataset',
                       help='Dataset directory (default: yolo_all_weather_dataset)')
    parser.add_argument('--by-weather', action='store_true',
                       help='Calculate separate mAP for each weather condition')
    
    args = parser.parse_args()
    
    # Configuration based on split
    SPLIT = args.split
    DATASET_DIR = args.dataset
    TEST_IMAGES_DIR = f"{DATASET_DIR}/images/{SPLIT}"
    LABELS_DIR = "bdd100k_labels"
    OUTPUT_DIR = args.output if args.output != 'test_evaluation_results' else f'{SPLIT}_evaluation_results'
    BY_WEATHER = args.by_weather
    
    # Determine selection file based on dataset
    if 'clear' in DATASET_DIR.lower():
        SELECTED_TEST_IMAGES = f"clear_weather_selection/clear_{SPLIT}_images.txt"
    else:
        SELECTED_TEST_IMAGES = f"all_weather_selection/all_weather_{SPLIT}_images.txt"
    
    # Determine model path
    if args.model:
        MODEL_PATH = args.model
    else:
        # Auto-find latest model
        MODEL_PATH = "runs/detect/bdd100k_clear_baseline/yolo11s_20260127_230513/weights/best.pt"
    
    print("="*60)
    print(f"YOLOv11 {SPLIT.upper()} Set Evaluation")
    print("="*60)
    print(f"Dataset: {DATASET_DIR}")
    print(f"Split: {SPLIT}")
    
    # Check if model exists
    if not Path(MODEL_PATH).exists():
        print(f"Error: Model not found at {MODEL_PATH}")
        print("\nSearching for available models...")
        model_dir = Path("runs/detect/bdd100k_clear_baseline")
        if model_dir.exists():
            models = list(model_dir.glob("*/weights/best.pt"))
            if models:
                MODEL_PATH = str(sorted(models, key=lambda p: p.stat().st_mtime)[-1])
                print(f"Using most recent: {MODEL_PATH}")
            else:
                print("No trained models found!")
                return
        else:
            print("No training output directory found!")
            return
    
    # Load list of selected images
    print("\n" + "="*60)
    print(f"Loading Selected {SPLIT.upper()} Images")
    print("="*60)
    
    selected_images = set()
    if Path(SELECTED_TEST_IMAGES).exists():
        with open(SELECTED_TEST_IMAGES, 'r') as f:
            for line in f:
                # The file contains image IDs without .jpg extension
                img_id = line.strip()
                if img_id:  # Skip empty lines
                    # Add both with and without .jpg to handle different formats
                    selected_images.add(img_id + '.jpg')
                    selected_images.add(img_id)
        print(f"Loaded {len(selected_images)//2} selected {SPLIT} images from {SELECTED_TEST_IMAGES}")
    else:
        print(f"Warning: {SELECTED_TEST_IMAGES} not found. Using all images in {SPLIT} directory.")
        selected_images = None
    
    # 1. Load ground truth annotations (ONLY for selected images)
    print("\n" + "="*60)
    print("Step 1: Loading Ground Truth Annotations")
    print("="*60)
    all_gt_annotations = load_bdd100k_labels(LABELS_DIR, split=SPLIT)
    
    # Filter to only selected images
    if selected_images:
        gt_annotations = {k: v for k, v in all_gt_annotations.items() if k in selected_images}
        print(f"Filtered to {len(gt_annotations)} images from selected {SPLIT} set")
        print(f"(Discarded {len(all_gt_annotations) - len(gt_annotations)} images not in selection)")
    else:
        gt_annotations = all_gt_annotations
        print(f"Using all {len(gt_annotations)} {SPLIT} images")
    
    # 2. Run inference
    print("\n" + "="*60)
    print("Step 2: Running Model Inference")
    print("="*60)
    predictions = run_inference(MODEL_PATH, TEST_IMAGES_DIR, conf_threshold=0.25)
    
    # 3. Run YOLO's Official Validation for True mAP@0.5
    print("\n" + "="*60)
    print("Step 3: YOLO Official Validation (True mAP@0.5)")
    print("="*60)
    
    # Determine the correct yaml file
    dataset_yaml = Path(f"{DATASET_DIR}/dataset.yaml")
    
    if not dataset_yaml.exists():
        print(f"Warning: Dataset YAML not found at {dataset_yaml}")
        yolo_metrics = None
    else:
        print(f"Running YOLO validation on {SPLIT} split...")
        print(f"Dataset: {dataset_yaml}")
        
        # Load model fresh for validation (reusing from inference can cause issues)
        val_model = YOLO(MODEL_PATH)
        
        # Run validation - YOLO will compute true mAP@0.5 with PR curves
        val_results = val_model.val(
            data=str(dataset_yaml),
            split=SPLIT,
            batch=16,
            conf=0.25,
            iou=0.45,  # IoU threshold for validation matching
            device='cuda:0',
            verbose=False,
            half=False,
            imgsz=640,
            max_det=300,
            plots=False
        )
        
        # Extract metrics
        yolo_metrics = {
            'map50': float(val_results.box.map50),  # True mAP@0.5
            'map50_95': float(val_results.box.map),  # mAP@0.5:0.95
            'precision': float(val_results.box.mp),  # Mean precision
            'recall': float(val_results.box.mr),  # Mean recall
            'map50_per_class': val_results.box.ap50.tolist() if hasattr(val_results.box, 'ap50') else [],
            'class_names': ['car', 'truck', 'bus', 'train', 'motor', 'bike']
        }
        
        print(f"\n{'='*60}")
        print("YOLO VALIDATION RESULTS (Official mAP)")
        print(f"{'='*60}")
        print(f"  mAP@0.5:      {yolo_metrics['map50']:.4f}")
        print(f"  mAP@0.5:0.95: {yolo_metrics['map50_95']:.4f}")
        print(f"  Precision:    {yolo_metrics['precision']:.4f}")
        print(f"  Recall:       {yolo_metrics['recall']:.4f}")
        
        if yolo_metrics['map50_per_class']:
            print(f"\n  Per-Class mAP@0.5:")
            for class_name, ap50 in zip(yolo_metrics['class_names'], yolo_metrics['map50_per_class']):
                print(f"    {class_name:8s}: {ap50:.4f}")
    
    # 4. Evaluate predictions for categorical analysis
    print("\n" + "="*60)
    print("Step 4: Categorical Analysis (F1 Score by Time/Size)")
    print("="*60)
    results = evaluate_predictions(gt_annotations, predictions, iou_threshold=0.5)
    
    # 5. Calculate metrics
    print("\n" + "="*60)
    print("Step 5: Calculating Categorical Metrics")
    print("="*60)
    metrics = calculate_metrics(results)
    
    # Store YOLO metrics in the results
    if yolo_metrics:
        metrics['yolo_official'] = yolo_metrics
    
    # 5a. Weather-based evaluation (if requested), DATASET_DIR
    weather_metrics = None
    if BY_WEATHER:
        print("\n" + "="*60)
        print("Step 5a: Weather-Based Performance Analysis")
        print("="*60)
        weather_metrics = evaluate_by_weather(gt_annotations, predictions, dataset_yaml, MODEL_PATH, SPLIT, DATASET_DIR)
        if weather_metrics:
            metrics['weather'] = weather_metrics
    
    # 6. Print summary
    print("\n" + "="*60)
    print("EVALUATION RESULTS SUMMARY")
    print("="*60)
    
    if yolo_metrics:
        print(f"\n{'='*60}")
        print("TRUE mAP@0.5 (From YOLO Official Validation)")
        print(f"{'='*60}")
        print(f"  mAP@0.5:      {yolo_metrics['map50']:.4f}")
        print(f"  mAP@0.5:0.95: {yolo_metrics['map50_95']:.4f}")
        print(f"  Precision:    {yolo_metrics['precision']:.4f}")
        print(f"  Recall:       {yolo_metrics['recall']:.4f}")
        
        if yolo_metrics['map50_per_class']:
            print(f"\n  Per-Class mAP@0.5:")
            for class_name, ap50 in zip(yolo_metrics['class_names'], yolo_metrics['map50_per_class']):
                print(f"    {class_name:8s}: {ap50:.4f}")
    
    print(f"\n{'='*60}")
    print("F1 SCORE ANALYSIS (Categorical Breakdown)")
    print(f"{'='*60}")
    
    overall = metrics['overall']['overall']
    print(f"\nOverall Performance:")
    print(f"  Precision: {overall['precision']:.4f}")
    print(f"  Recall:    {overall['recall']:.4f}")
    print(f"  F1 Score:  {overall['f1_score']:.4f}")
    print(f"  TP: {overall['tp']}, FP: {overall['fp']}, FN: {overall['fn']}")
    
    print(f"\nBy Time of Day:")
    for tod, vals in sorted(metrics['timeofday'].items()):
        print(f"  {tod:10s}: F1 = {vals['f1_score']:.4f} | TP: {vals['tp']:4d}, FP: {vals['fp']:4d}, FN: {vals['fn']:4d} (GT: {vals['gt_count']:4d})")
    
    print(f"\nBy Bbox Size:")
    for size in ['small', 'medium', 'large']:
        if size in metrics['bbox_size']:
            vals = metrics['bbox_size'][size]
            print(f"  {size:8s}: F1 = {vals['f1_score']:.4f} | TP: {vals['tp']:4d}, FP: {vals['fp']:4d}, FN: {vals['fn']:4d} (GT: {vals['gt_count']:5d})")
    
    print(f"\nBy Vehicle Class:")
    for cls, vals in sorted(metrics['class'].items()):
        print(f"  {cls:8s}: F1 = {vals['f1_score']:.4f} | TP: {vals['tp']:4d}, FP: {vals['fp']:4d}, FN: {vals['fn']:4d} (GT: {vals['gt_count']:5d})")
    
    # Print weather-based results if available
    if weather_metrics:
        print(f"\n{'='*60}")
        print("WEATHER-BASED PERFORMANCE ANALYSIS")
        print(f"{'='*60}")
        print(f"\n{'Weather':<15} {'Images':<8} {'Objects':<8} {'mAP@0.5':<10} {'mAP@0.5:0.95':<14} {'Precision':<10} {'Recall':<10} {'F1':<10}")
        print("-" * 95)
        for weather in sorted(weather_metrics.keys()):
            wm = weather_metrics[weather]
            map50_str = f"{wm['map50']:.4f}" if wm['map50'] is not None else "N/A"
            map50_95_str = f"{wm['map50_95']:.4f}" if wm['map50_95'] is not None else "N/A"
            prec_str = f"{wm['precision']:.4f}" if wm['precision'] is not None else "N/A"
            rec_str = f"{wm['recall']:.4f}" if wm['recall'] is not None else "N/A"
            print(f"{weather:<15} {wm['num_images']:<8} {wm['num_objects']:<8} {map50_str:<10} {map50_95_str:<14} {prec_str:<10} {rec_str:<10} {wm['f1_overall']:<10.4f}")
    
    # 7. Create visualizations
    print("\n" + "="*60)
    print("Step 6: Creating Visualizations")
    print("="*60)
    create_visualizations(metrics, OUTPUT_DIR)
    
    # 8. Save to Excel
    print("\n" + "="*60)
    print("Step 7: Saving Results")
    print("="*60)
    save_results_to_excel(metrics, Path(OUTPUT_DIR) / 'test_evaluation_metrics.xlsx', weather_metrics)
    
    # Cache results for comparison
    import pickle
    with open(Path(OUTPUT_DIR) / 'standard_results.pkl', 'wb') as f:
        pickle.dump(metrics, f)
    print(f"Results cached for comparison")
    
    # 9. Visualize random sample of predictions
    print("\n" + "="*60)
    print("Step 8: Creating Image Visualizations")
    print("="*60)
    visualize_predictions(gt_annotations, predictions, TEST_IMAGES_DIR, OUTPUT_DIR, num_samples=200)
    
    print("\n" + "="*60)
    print("Evaluation Complete!")
    print("="*60)
    print(f"\nResults saved to: {OUTPUT_DIR}/")
    print(f"  - Metric visualizations: *.png")
    print(f"  - Detailed metrics: test_evaluation_metrics.xlsx")
    print(f"  - Image predictions: visualizations/*.jpg (200 samples)")
    
    print(f"\nTo evaluate other splits:")
    print(f"  Train: python evaluate_test_set.py --split train --dataset {DATASET_DIR}")
    print(f"  Val:   python evaluate_test_set.py --split val --dataset {DATASET_DIR}")
    print(f"  Test:  python evaluate_test_set.py --split test --dataset {DATASET_DIR}")
    print(f"\nTo evaluate by weather conditions:")
    print(f"  python evaluate_test_set.py --split {SPLIT} --dataset {DATASET_DIR} --by-weather")


if __name__ == "__main__":
    main()
