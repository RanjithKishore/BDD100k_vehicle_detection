"""
Convert BDD100K dataset to YOLO format for selected clear weather images.

This script:
1. Reads the selected image lists from clear_weather_selection/
2. Converts BDD100K JSON annotations to YOLO format
3. Copies images and creates label files
4. Generates dataset.yaml for YOLO training
"""

import json
import shutil
from pathlib import Path
from tqdm import tqdm
import yaml


class BDD100KToYOLO:
    """Convert BDD100K annotations to YOLO format."""
    
    # BDD100K categories to YOLO class indices
    VEHICLE_CLASSES = {
        'car': 0,
        'truck': 1,
        'bus': 2,
        'train': 3,
        'motor': 4,
        'bike': 5
    }
    
    # BDD100K image dimensions (standard size)
    IMG_WIDTH = 1280
    IMG_HEIGHT = 720
    
    def __init__(self, bdd100k_root, output_root, selection_dir="clear_weather_selection"):
        self.bdd100k_root = Path(bdd100k_root)
        self.output_root = Path(output_root)
        self.selection_dir = Path(selection_dir)
        
        # Create output directory structure
        self.setup_directories()
    
    def setup_directories(self):
        """Create YOLO dataset directory structure."""
        print("Setting up YOLO dataset directories...")
        
        for split in ['train', 'val', 'test']:
            (self.output_root / 'images' / split).mkdir(parents=True, exist_ok=True)
            (self.output_root / 'labels' / split).mkdir(parents=True, exist_ok=True)
        
        print(f"✓ Created directory structure at: {self.output_root}")
    
    def load_image_list(self, split):
        """Load list of selected images for a split."""
        # Try different filename patterns
        possible_files = [
            f'{self.selection_dir.name.replace("_selection", "")}_{split}_images.txt',
            f'clear_{split}_images.txt',
            f'all_weather_{split}_images.txt'
        ]
        
        filepath = None
        for filename in possible_files:
            candidate = self.selection_dir / filename
            if candidate.exists():
                filepath = candidate
                break
        
        if not filepath:
            raise FileNotFoundError(f"Could not find image list for {split} in {self.selection_dir}")
        
        with open(filepath, 'r') as f:
            image_names = [line.strip() for line in f if line.strip()]
        
        print(f"Loaded {len(image_names)} images for {split} split from {filepath.name}")
        return set(image_names)
    
    def convert_bbox_to_yolo(self, box2d, img_width=IMG_WIDTH, img_height=IMG_HEIGHT):
        """
        Convert BDD100K bounding box to YOLO format.
        
        BDD100K format: {x1, y1, x2, y2} (absolute coordinates)
        YOLO format: (center_x, center_y, width, height) normalized [0, 1]
        """
        x1 = box2d['x1']
        y1 = box2d['y1']
        x2 = box2d['x2']
        y2 = box2d['y2']
        
        # Calculate center and dimensions
        center_x = (x1 + x2) / 2.0
        center_y = (y1 + y2) / 2.0
        width = x2 - x1
        height = y2 - y1
        
        # Normalize to [0, 1]
        center_x /= img_width
        center_y /= img_height
        width /= img_width
        height /= img_height
        
        # Clip to valid range
        center_x = max(0.0, min(1.0, center_x))
        center_y = max(0.0, min(1.0, center_y))
        width = max(0.0, min(1.0, width))
        height = max(0.0, min(1.0, height))
        
        return center_x, center_y, width, height
    
    def process_annotation(self, json_path, output_label_path):
        """
        Process a single JSON annotation file and create YOLO label file.
        
        Returns: Number of vehicle annotations found
        """
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        vehicle_annotations = []
        
        # Process all frames and objects
        for frame in data.get('frames', []):
            for obj in frame.get('objects', []):
                category = obj.get('category', '')
                
                # Only process vehicle classes
                if category in self.VEHICLE_CLASSES:
                    box2d = obj.get('box2d', {})
                    if box2d:
                        class_id = self.VEHICLE_CLASSES[category]
                        center_x, center_y, width, height = self.convert_bbox_to_yolo(box2d)
                        
                        # YOLO format: class_id center_x center_y width height
                        vehicle_annotations.append(
                            f"{class_id} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}"
                        )
        
        # Write YOLO label file
        if vehicle_annotations:
            with open(output_label_path, 'w') as f:
                f.write('\n'.join(vehicle_annotations))
        
        return len(vehicle_annotations)
    
    def process_split(self, split):
        """Process a complete dataset split (train/val/test)."""
        print(f"\n{'='*60}")
        print(f"Processing {split.upper()} split")
        print(f"{'='*60}")
        
        # Load selected images
        selected_images = self.load_image_list(split)
        
        # Determine source folder based on where images originally came from
        # Since we selected from all folders, we need to check all source folders
        source_folders = ['train', 'val', 'test']
        
        images_processed = 0
        total_annotations = 0
        images_not_found = []
        
        for image_name in tqdm(selected_images, desc=f"Converting {split}"):
            found = False
            
            # Search for the image in all source folders
            for source_folder in source_folders:
                # Check JSON annotation
                json_path = self.bdd100k_root / 'bdd100k_labels' / '100k' / source_folder / f"{image_name}.json"
                img_source_path = self.bdd100k_root / 'bdd100k_images_100k' / '100k' / source_folder / f"{image_name}.jpg"
                
                if json_path.exists() and img_source_path.exists():
                    # Copy image
                    img_dest_path = self.output_root / 'images' / split / f"{image_name}.jpg"
                    shutil.copy2(img_source_path, img_dest_path)
                    
                    # Convert and save labels
                    label_dest_path = self.output_root / 'labels' / split / f"{image_name}.txt"
                    num_annotations = self.process_annotation(json_path, label_dest_path)
                    
                    images_processed += 1
                    total_annotations += num_annotations
                    found = True
                    break
            
            if not found:
                images_not_found.append(image_name)
        
        print(f"\n{'='*60}")
        print(f"{split.upper()} Split Summary:")
        print(f"{'='*60}")
        print(f"Images processed: {images_processed}/{len(selected_images)}")
        print(f"Total vehicle annotations: {total_annotations}")
        print(f"Average annotations per image: {total_annotations/images_processed:.1f}")
        
        if images_not_found:
            print(f"\nWarning: {len(images_not_found)} images not found:")
            for img in images_not_found[:5]:
                print(f"  - {img}")
            if len(images_not_found) > 5:
                print(f"  ... and {len(images_not_found) - 5} more")
        
        return images_processed, total_annotations
    
    def create_dataset_yaml(self, stats):
        """Create dataset.yaml file for YOLO training."""
        dataset_config = {
            'path': str(self.output_root.absolute()),
            'train': 'images/train',
            'val': 'images/val',
            'test': 'images/test',
            
            'nc': len(self.VEHICLE_CLASSES),  # number of classes
            'names': list(self.VEHICLE_CLASSES.keys()),  # class names
            
            # Dataset statistics
            'dataset_info': {
                'train_images': stats['train']['images'],
                'val_images': stats['val']['images'],
                'test_images': stats['test']['images'],
                'train_annotations': stats['train']['annotations'],
                'val_annotations': stats['val']['annotations'],
                'test_annotations': stats['test']['annotations'],
            }
        }
        
        yaml_path = self.output_root / 'dataset.yaml'
        with open(yaml_path, 'w') as f:
            yaml.dump(dataset_config, f, sort_keys=False, default_flow_style=False)
        
        print(f"\n{'='*60}")
        print("Dataset Configuration")
        print(f"{'='*60}")
        print(f"✓ Created dataset.yaml at: {yaml_path}")
        print(f"\nClasses ({len(self.VEHICLE_CLASSES)}):")
        for class_name, class_id in self.VEHICLE_CLASSES.items():
            print(f"  {class_id}: {class_name}")
        
        return yaml_path
    
    def run_conversion(self):
        """Run complete dataset conversion."""
        print("\n" + "="*60)
        print("BDD100K to YOLO Conversion")
        print("="*60)
        print(f"Source: {self.bdd100k_root}")
        print(f"Output: {self.output_root}")
        print("="*60)
        
        stats = {}
        
        # Process each split
        for split in ['train', 'val', 'test']:
            images, annotations = self.process_split(split)
            stats[split] = {
                'images': images,
                'annotations': annotations
            }
        
        # Create dataset.yaml
        yaml_path = self.create_dataset_yaml(stats)
        
        # Print final summary
        print(f"\n{'='*60}")
        print("CONVERSION COMPLETE!")
        print(f"{'='*60}")
        print(f"\nDataset ready for YOLO training:")
        print(f"  Location: {self.output_root}")
        print(f"  Config: {yaml_path}")
        print(f"\nDataset Statistics:")
        print(f"  Train: {stats['train']['images']} images, {stats['train']['annotations']} vehicles")
        print(f"  Val:   {stats['val']['images']} images, {stats['val']['annotations']} vehicles")
        print(f"  Test:  {stats['test']['images']} images, {stats['test']['annotations']} vehicles")
        print(f"  Total: {sum(s['images'] for s in stats.values())} images, "
              f"{sum(s['annotations'] for s in stats.values())} vehicles")
        print(f"\n{'='*60}\n")


def main():
    """Main execution function."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Convert BDD100K to YOLO format')
    parser.add_argument('--selection', type=str, default='clear_weather_selection',
                        help='Selection directory (clear_weather_selection or all_weather_selection)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output directory (default: yolo_<selection_name>_dataset)')
    
    args = parser.parse_args()
    
    # Paths
    bdd100k_root = Path(__file__).parent  # Assumes script is in same directory as bdd100k folders
    
    # Auto-generate output name if not specified
    if args.output is None:
        selection_name = args.selection.replace('_selection', '')
        output_root = bdd100k_root / f"yolo_{selection_name}_dataset"
    else:
        output_root = Path(args.output)
    
    selection_path = bdd100k_root / args.selection
    
    # Verify paths
    labels_path = bdd100k_root / "bdd100k_labels" / "100k"
    images_path = bdd100k_root / "bdd100k_images_100k" / "100k"
    
    if not labels_path.exists():
        print(f"Error: Labels path not found: {labels_path}")
        return
    
    if not images_path.exists():
        print(f"Error: Images path not found: {images_path}")
        return
    
    if not selection_path.exists():
        print(f"Error: Selection path not found: {selection_path}")
        print(f"Please run the image selection script first!")
        return
    
    print(f"\nConverting selection: {args.selection}")
    print(f"Output directory: {output_root}\n")
    
    # Run conversion
    converter = BDD100KToYOLO(bdd100k_root, output_root, selection_dir=args.selection)
    converter.run_conversion()
    
    print(f"\nNext step: Run training script with --dataset {output_root}/dataset.yaml")


if __name__ == "__main__":
    main()
