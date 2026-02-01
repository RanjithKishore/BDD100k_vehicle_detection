"""
Train YOLOv11 on BDD100K all-weather dataset with weather-weighted sampling.

This script implements weather-weighted dataset sampling where rare weather
conditions (foggy, snowy, rainy) are sampled more frequently than clear weather.

Uses conservative sqrt inverse frequency weighting to prevent overfitting on
specific scenes while balancing weather representation. Uses YOLO's built-in
augmentation (same as train_yolo.py).
"""

from ultralytics import YOLO
from pathlib import Path
import torch
import yaml
from datetime import datetime
import os
import gc
import json
from collections import Counter
from tqdm import tqdm
import shutil
import numpy as np


class AllWeatherYOLOTrainer:
    """YOLOv11 training with weather-weighted dataset sampling."""
    
    def __init__(self, dataset_yaml, model_size='s', project_name='bdd100k_all_weather'):
        """
        Initialize trainer.
        
        Args:
            dataset_yaml: Path to dataset.yaml file
            model_size: YOLOv11 model size ('n', 's', 'm', 'l', 'x')
            project_name: Name for the training project
        """
        self.dataset_yaml = Path(dataset_yaml)
        self.model_size = model_size
        self.project_name = project_name
        
        # Verify dataset exists
        if not self.dataset_yaml.exists():
            raise FileNotFoundError(f"Dataset config not found: {dataset_yaml}")
        
        # Load dataset config
        with open(self.dataset_yaml, 'r') as f:
            self.dataset_config = yaml.safe_load(f)
        
        # Check GPU availability
        self.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        
        # Vehicle classes from BDD100K
        self.class_names = self.dataset_config['names']
        
        print(f"\n{'='*60}")
        print(f"All-Weather YOLOv11 Training Setup")
        print(f"{'='*60}")
        print(f"Model: YOLOv11{model_size}")
        print(f"Dataset: {self.dataset_yaml}")
        print(f"Classes: {self.dataset_config['nc']}")
        print(f"Names: {', '.join(self.class_names)}")
        print(f"Device: {self.device}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"{'='*60}\n")
    
    def analyze_weather_distribution(self, labels_dir, image_list_file):
        """
        Analyze weather condition distribution from BDD100K labels.
        
        Args:
            labels_dir: Path to BDD100K labels directory (train split)
            image_list_file: Text file with image names
        
        Returns:
            tuple: (weather_counts dict, total_images int)
        """
        print(f"\n{'='*60}")
        print("ANALYZING WEATHER DISTRIBUTION")
        print(f"{'='*60}\n")
        
        labels_path = Path(labels_dir)
        
        # Load selected images
        with open(image_list_file, 'r') as f:
            selected_images = [line.strip() for line in f if line.strip()]
        
        print(f"Analyzing {len(selected_images)} training images...")
        
        weather_counts = Counter()
        
        for img_name in tqdm(selected_images, desc="Scanning BDD100K labels"):
            json_file = labels_path / f"{img_name}.json"
            
            if json_file.exists():
                try:
                    with open(json_file, 'r') as f:
                        data = json.load(f)
                    weather = data.get('attributes', {}).get('weather', 'undefined')
                    weather_counts[weather] += 1
                except Exception as e:
                    print(f"Warning: Error reading {json_file}: {e}")
                    weather_counts['undefined'] += 1
            else:
                weather_counts['undefined'] += 1
        
        total_images = sum(weather_counts.values())
        
        print(f"\nWeather Distribution:")
        print(f"{'='*60}")
        for weather in sorted(weather_counts.keys()):
            count = weather_counts[weather]
            pct = (count / total_images) * 100
            print(f"  {weather:15s}: {count:5d} ({pct:5.2f}%)")
        print(f"{'='*60}")
        print(f"  Total: {total_images} images\n")
        
        return weather_counts, total_images
    
    def calculate_weather_weights(self, weather_counts, total_images, method='sqrt_inv_freq'):
        """
        Calculate conservative weather weights to prevent overfitting on specific scenes.
        
        Args:
            weather_counts: Counter with weather type counts
            total_images: Total number of images
            method: 'sqrt_inv_freq' for conservative square root weighting
        
        Returns:
            dict: Weather condition to weight mapping
        """
        print(f"\n{'='*60}")
        print(f"CALCULATING WEATHER WEIGHTS ({method})")
        print(f"{'='*60}\n")
        print("Using conservative sqrt weighting to prevent overfitting on specific scenes.\n")
        
        weights = {}
        
        if method == 'sqrt_inv_freq':
            # Calculate sqrt(1 / frequency) for each weather - dampens extreme weights
            for weather, count in weather_counts.items():
                frequency = count / total_images
                weights[weather] = np.sqrt(1.0 / frequency)
            
            # Normalize so average weight is 1.0
            avg_weight = sum(weights.values()) / len(weights)
            weights = {w: wt / avg_weight for w, wt in weights.items()}
        
        print("Weather Weights (conservative, normalized):")
        print(f"{'Weather':<15s} {'Count':>6s} {'Freq%':>7s} {'Weight':>7s} {'Boost':>7s}")
        print("-" * 60)
        for weather in sorted(weights.keys()):
            count = weather_counts[weather]
            freq = (count / total_images) * 100
            weight = weights[weather]
            boost = f"{weight:.2f}x"
            print(f"{weather:<15s} {count:6d} {freq:6.2f}% {weight:7.3f} {boost:>7s}")
        print()
        
        # Check for extreme weights
        max_weight = max(weights.values())
        if max_weight > 3.0:
            print(f"⚠ Warning: Maximum weight is {max_weight:.2f}x")
            print("  This prevents overfitting but may still be high. Monitor training carefully.\n")
        else:
            print(f"✓ Maximum weight is {max_weight:.2f}x (safe range, low overfitting risk)\n")
        
        return weights
    
    def create_weather_weighted_dataset(self, dataset_path, labels_dir, image_list_file, 
                                        weather_weights, output_path):
        """
        Create dataset with weather-weighted sampling (repeat images based on weather).
        Conservative weighting prevents overfitting on specific scenes.
        
        Args:
            dataset_path: Path to original YOLO dataset
            labels_dir: Path to BDD100K labels directory (train split)
            image_list_file: Text file with selected image names
            weather_weights: Dict of weather to weight
            output_path: Output path for weighted dataset
        """
        print(f"\n{'='*60}")
        print("CREATING WEATHER-WEIGHTED DATASET")
        print(f"{'='*60}\n")
        print("Sampling rare weather more frequently than clear weather.")
        print("Using conservative weights to prevent scene overfitting.\n")
        
        output_path = Path(output_path)
        dataset_path = Path(dataset_path)
        labels_path = Path(labels_dir)
        
        # Create directory structure
        for split in ['train', 'val', 'test']:
            (output_path / 'images' / split).mkdir(exist_ok=True, parents=True)
            (output_path / 'labels' / split).mkdir(exist_ok=True, parents=True)
        
        # Load selected images and their weather
        with open(image_list_file, 'r') as f:
            selected_images = [line.strip() for line in f if line.strip()]
        
        print(f"Loading weather info for {len(selected_images)} training images...")
        image_weather = {}
        
        for img_name in tqdm(selected_images, desc="Loading weather"):
            json_file = labels_path / f"{img_name}.json"
            if json_file.exists():
                try:
                    with open(json_file, 'r') as f:
                        data = json.load(f)
                    weather = data.get('attributes', {}).get('weather', 'undefined')
                    image_weather[img_name] = weather
                except:
                    image_weather[img_name] = 'undefined'
        
        # Process training split with weighting
        print(f"\nProcessing training split with weather weighting...")
        
        img_src_dir = dataset_path / 'images' / 'train'
        lbl_src_dir = dataset_path / 'labels' / 'train'
        img_dst_dir = output_path / 'images' / 'train'
        lbl_dst_dir = output_path / 'labels' / 'train'
        
        copied_count = Counter()
        
        for img_name in tqdm(selected_images, desc="Copying weighted train"):
            img_file = img_src_dir / f"{img_name}.jpg"
            lbl_file = lbl_src_dir / f"{img_name}.txt"
            
            if not img_file.exists():
                continue
            
            weather = image_weather.get(img_name, 'undefined')
            weight = weather_weights.get(weather, 1.0)
            
            # Determine number of copies (round weight)
            num_copies = max(1, int(round(weight)))
            
            # Copy image and label multiple times
            for copy_idx in range(num_copies):
                if copy_idx == 0:
                    # Original copy keeps original name
                    dst_img = img_dst_dir / f"{img_name}.jpg"
                    dst_lbl = lbl_dst_dir / f"{img_name}.txt"
                else:
                    # Additional copies get suffixed names
                    dst_img = img_dst_dir / f"{img_name}_w{copy_idx}.jpg"
                    dst_lbl = lbl_dst_dir / f"{img_name}_w{copy_idx}.txt"
                
                shutil.copy2(img_file, dst_img)
                if lbl_file.exists():
                    shutil.copy2(lbl_file, dst_lbl)
            
            copied_count[weather] += num_copies
        
        print(f"\nWeather-weighted training set:")
        print(f"{'Weather':<15s} {'Copies':>7s}")
        print("-" * 25)
        for weather in sorted(copied_count.keys()):
            print(f"{weather:<15s} {copied_count[weather]:7d}")
        total_train = sum(copied_count.values())
        print(f"{'Total':<15s} {total_train:7d}")
        
        # Copy val/test splits without weighting (single copy each)
        for split in ['val', 'test']:
            print(f"\nCopying {split} split (no weighting)...")
            
            img_src = dataset_path / 'images' / split
            lbl_src = dataset_path / 'labels' / split
            img_dst = output_path / 'images' / split
            lbl_dst = output_path / 'labels' / split
            
            if not img_src.exists():
                continue
            
            images = list(img_src.glob('*.jpg'))
            for img_file in tqdm(images, desc=f"Copying {split}"):
                lbl_file = lbl_src / f"{img_file.stem}.txt"
                shutil.copy2(img_file, img_dst / img_file.name)
                if lbl_file.exists():
                    shutil.copy2(lbl_file, lbl_dst / lbl_file.name)
        
        print(f"\n✓ Weather-weighted dataset created at: {output_path}\n")
        
        # Update dataset.yaml
        new_yaml = output_path / 'dataset.yaml'
        yaml_data = self.dataset_config.copy()
        yaml_data['path'] = str(output_path.absolute())
        yaml_data['train'] = 'images/train'
        yaml_data['val'] = 'images/val'
        yaml_data['test'] = 'images/test'
        
        with open(new_yaml, 'w') as f:
            yaml.dump(yaml_data, f, default_flow_style=False)
        
        return new_yaml
    
    def train(self,
              epochs=100,
              imgsz=640,
              batch=8,
              lr0=0.01,
              patience=10,
              save_period=5,
              workers=4,
              cache=False,
              resume=False,
              use_weather_weighting=True,
              labels_dir='bdd100k_labels/100k/train',
              image_list_file='all_weather_selection/all_weather_train_images.txt',
              **kwargs):
        """
        Train YOLOv11 with weather-weighted sampling.
        
        Args:
            epochs: Number of training epochs
            imgsz: Input image size
            batch: Batch size
            lr0: Initial learning rate
            patience: Early stopping patience
            save_period: Save checkpoint interval
            workers: Dataloader workers
            cache: Cache images in RAM
            resume: Resume from checkpoint
            use_weather_weighting: Apply weather-weighted sampling
            labels_dir: Path to BDD100K labels directory (train split)
            image_list_file: Path to training image list
            **kwargs: Additional training arguments
        """
        print(f"\n{'='*60}")
        print(f"Starting All-Weather Training - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'='*60}\n")
        
        original_dataset_path = Path(self.dataset_config['path'])
        
        # Analyze weather distribution
        weather_counts, total_images = self.analyze_weather_distribution(
            labels_dir, image_list_file
        )
        
        # Calculate weather weights and create weighted dataset
        if use_weather_weighting:
            print("\n✓ Weather weighting ENABLED")
            weather_weights = self.calculate_weather_weights(
                weather_counts, total_images, method='sqrt_inv_freq'
            )
            
            # Create weather-weighted dataset
            print("  Creating weather-weighted dataset (sampling by weather)...")
            weighted_dataset_path = original_dataset_path.parent / f"{original_dataset_path.name}_weighted"
            dataset_yaml = self.create_weather_weighted_dataset(
                original_dataset_path,
                labels_dir,
                image_list_file,
                weather_weights,
                weighted_dataset_path
            )
        else:
            print("\n✗ Weather weighting DISABLED")
            dataset_yaml = self.dataset_yaml
        
        print(f"{'='*60}")
        print(f"TRAINING STRATEGIES SUMMARY")
        print(f"{'='*60}")
        print(f"  Dataset: {dataset_yaml}")
        print(f"  Weather weighting: {'YES (sqrt inv freq sampling)' if use_weather_weighting else 'NO'}")
        print(f"  Augmentation: YOLO built-in defaults (same as train_yolo.py)")
        print(f"  Overfitting prevention: Conservative sqrt weighting + YOLO augmentation")
        print(f"{'='*60}\n")
        
        # Initialize model
        if resume:
            # Try to find checkpoint
            runs_base = Path('runs') / 'detect' / self.project_name
            if runs_base.exists():
                checkpoints = list(runs_base.glob(f"yolo11{self.model_size}_*/weights/last.pt"))
                if checkpoints:
                    checkpoint_path = str(max(checkpoints, key=lambda p: p.stat().st_mtime))
                    print(f"✓ Found checkpoint: {checkpoint_path}")
                    model = YOLO(checkpoint_path)
                else:
                    print("⚠ No checkpoint found, starting fresh training")
                    model = YOLO(f"yolo11{self.model_size}.pt")
                    resume = False
            else:
                print("⚠ No previous runs found, starting fresh training")
                model = YOLO(f"yolo11{self.model_size}.pt")
                resume = False
        else:
            model = YOLO(f"yolo11{self.model_size}.pt")
        
        # Training arguments - EXACTLY matching train_yolo.py defaults
        train_args = {
            'data': str(dataset_yaml.absolute()) if isinstance(dataset_yaml, Path) else str(Path(dataset_yaml).absolute()),
            'epochs': epochs,
            'imgsz': imgsz,
            'batch': batch,
            'lr0': lr0,

            'momentum': 0.937,
            'weight_decay': 0.0005,
            'warmup_epochs': 5.0,
            'warmup_momentum': 0.8,
            'warmup_bias_lr': 0.1,
            'box': 10,
            'dfl':1.5,
            'patience': patience,
            'save_period': save_period,
            'workers': workers,
            'device': self.device,
            'project': self.project_name,
            'name': f'yolo11{self.model_size}_{datetime.now().strftime("%Y%m%d_%H%M%S")}',
            'exist_ok': True,
            'pretrained': True,
            'optimizer': 'auto',
            'verbose': False,
            'seed': 42,
            'deterministic': False,
            'single_cls': False,
            'rect': False,
            'cos_lr': True,
            'close_mosaic': 25,
            'resume': resume,
            'amp': True,
            'fraction': 1.0,
            'profile': False,
            'freeze': None,
            'multi_scale': False,

            'scale':0.5,
            'overlap_mask': True,
            'mask_ratio': 4,
            'dropout': 0.0,
            'val': True,
            'save': True,
            'save_json': False,
            'save_hybrid': False,
            'conf': None,
            'iou': 0.7,
            'max_det': 300,
            'half': False,
            'dnn': False,
            'plots': True,
            'cache': cache,
            **kwargs
        }
        
        print("Training Configuration:")
        print(f"  Epochs: {epochs}")
        print(f"  Image size: {imgsz}")
        print(f"  Batch size: {batch}")
        print(f"  Learning rate: {lr0}")
        print(f"  Device: {train_args['device']}")
        print(f"  Workers: {workers}")
        print(f"  Patience: {patience}")
        print(f"  Augmentation: YOLO defaults (no custom params)")
        print(f"\nStarting training...\n")
        
        try:
            # Train the model
            results = model.train(**train_args)
            
            print(f"\n{'='*60}")
            print(f"Training Complete!")
            print(f"{'='*60}")
            print(f"\nResults saved to: {results.save_dir if hasattr(results, 'save_dir') else 'check project folder'}")
            
            return model, results
            
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"\n{'='*60}")
                print("ERROR: GPU Out of Memory!")
                print(f"{'='*60}")
                print(f"Current batch size: {batch}")
                print("\nSolutions:")
                print(f"  1. Reduce batch size: --batch {max(1, batch//2)}")
                print(f"  2. Reduce image size: --imgsz {imgsz//2}")
                print(f"  3. Use smaller model: --model n")
                
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    gc.collect()
            raise
        except Exception as e:
            print(f"\n{'='*60}")
            print(f"Training Error: {e}")
            print(f"{'='*60}")
            raise


def main():
    """Main training execution."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Train YOLOv11 on all-weather BDD100K dataset')
    parser.add_argument('--dataset', type=str, default='yolo_all_weather_dataset/dataset.yaml',
                        help='Path to YOLO dataset.yaml')
    parser.add_argument('--model', type=str, default='s', choices=['n', 's', 'm', 'l', 'x'],
                        help='YOLOv11 model size (n/s/m/l/x)')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--batch', type=int, default=8,
                        help='Batch size')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='Image size')
    parser.add_argument('--workers', type=int, default=4,
                        help='Number of dataloader workers')
    parser.add_argument('--patience', type=int, default=10,
                        help='Early stopping patience')
    parser.add_argument('--cache', action='store_true',
                        help='Cache images in RAM')
    parser.add_argument('--resume', action='store_true',
                        help='Resume from checkpoint')
    parser.add_argument('--project', type=str, default='bdd100k_all_weather',
                        help='Project name')
    parser.add_argument('--no-weather-weighting', action='store_true',
                        help='Disable weather-weighted sampling')
    parser.add_argument('--labels-dir', type=str, default='bdd100k_labels/100k/train',
                        help='Path to BDD100K labels directory (train split)')
    parser.add_argument('--image-list', type=str, 
                        default='all_weather_selection/all_weather_train_images.txt',
                        help='Path to training image list')
    
    args = parser.parse_args()
    
    # Initialize trainer
    trainer = AllWeatherYOLOTrainer(
        dataset_yaml=args.dataset,
        model_size=args.model,
        project_name=args.project
    )
    
    # Train model
    model, results = trainer.train(
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        workers=args.workers,
        patience=args.patience,
        cache=args.cache,
        resume=args.resume,
        use_weather_weighting=not args.no_weather_weighting,
        labels_dir=args.labels_dir,
        image_list_file=args.image_list
    )
    
    print("\n" + "="*60)
    print("Training pipeline completed successfully!")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
