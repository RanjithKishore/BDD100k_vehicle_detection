"""
Train YOLOv11 on BDD100K clear weather dataset.

This script trains YOLOv11 models using the Ultralytics library on the
converted YOLO format dataset.
"""

from ultralytics import YOLO
from pathlib import Path
import torch
import yaml
from datetime import datetime
import os
import gc


class YOLOv11Trainer:
    """YOLOv11 training pipeline for BDD100K vehicle detection."""
    
    def __init__(self, dataset_yaml, model_size='n', project_name='bdd100k_clear_baseline'):
        """
        Initialize trainer.
        
        Args:
            dataset_yaml: Path to dataset.yaml file
            model_size: YOLOv11 model size ('n', 's', 'm', 'l', 'x')
                - n (nano): Fastest, smallest
                - s (small): Good balance
                - m (medium): Better accuracy
                - l (large): High accuracy
                - x (xlarge): Best accuracy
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
        
        # Check GPU availability and setup
        self.device = self.setup_device()
        
        print(f"\n{'='*60}")
        print(f"YOLOv11 Training Setup")
        print(f"{'='*60}")
        print(f"Model: YOLOv11{model_size}")
        print(f"Dataset: {self.dataset_yaml}")
        print(f"Classes: {self.dataset_config['nc']}")
        print(f"Names: {', '.join(self.dataset_config['names'])}")
        print(f"Device: {self.device}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
            print(f"CUDA Version: {torch.version.cuda}")
        print(f"{'='*60}\n")
    
    def setup_device(self):
        """Setup and verify GPU/CPU device."""
        if torch.cuda.is_available():
            device = 'cuda:0'
            print("\n✓ GPU detected and available!")
            
            # Clear GPU cache
            torch.cuda.empty_cache()
            gc.collect()
            
            # Test GPU
            try:
                test_tensor = torch.randn(100, 100).cuda()
                del test_tensor
                torch.cuda.empty_cache()
                print("✓ GPU test successful!")
            except Exception as e:
                print(f"⚠ GPU test failed: {e}")
                print("Falling back to CPU...")
                device = 'cpu'
        else:
            print("\n⚠ No GPU detected. Training will use CPU (this will be very slow).")
            print("To use GPU:")
            print("  1. Install CUDA-enabled PyTorch")
            print("  2. Ensure CUDA drivers are installed")
            device = 'cpu'
        
        return device
    

    def _get_checkpoint_epoch(self, checkpoint_path):
        """Extract epoch number from checkpoint if possible."""
        try:
            import torch as torch_load
            ckpt = torch_load.load(checkpoint_path, map_location='cpu')
            if isinstance(ckpt, dict) and 'epoch' in ckpt:
                return ckpt['epoch'] + 1  # Next epoch to train
            return "unknown"
        except:
            return "unknown"
    
    def train(self,
              epochs=100,
              imgsz=640,
              batch=8,
              lr0=0.01,
              patience=7,
              save_period=5,
              workers=4,
              cache=False,
              resume=False,
              **kwargs):
        """
        Train YOLOv11 model.
        
        Args:
            epochs: Number of training epochs
            imgsz: Input image size (square)
            batch: Batch size (default 8 for safety, adjust based on GPU)
            lr0: Initial learning rate
            patience: Early stopping patience
            save_period: Save checkpoint every N epochs
            workers: Number of dataloader workers (reduced for stability)
            cache: Cache images in RAM for faster training (use only if enough RAM)
            resume: Resume from last checkpoint (True/False or path to last.pt)
            **kwargs: Additional YOLO training arguments
        """
        print(f"\n{'='*60}")
        print(f"Starting Training - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'='*60}\n")
        
        # Memory optimization
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()
        
        # Initialize model
        if resume:
            # Resume from checkpoint
            if isinstance(resume, str) and resume.lower() != 'true' and Path(resume).exists():
                checkpoint_path = resume
                print(f"Resuming training from checkpoint: {checkpoint_path}")
            else:
                # Try to find last.pt in runs directory (where YOLO saves by default)
                search_paths = [
                    Path('runs') / 'detect' / self.project_name / f"yolo11{self.model_size}_*" / 'weights' / 'last.pt',
                    Path(self.project_name) / f"yolo11{self.model_size}_*" / 'weights' / 'last.pt',
                ]
                
                checkpoints = []
                for search_pattern in search_paths:
                    checkpoints.extend(list(search_pattern.parent.parent.parent.glob(str(search_pattern).replace(str(search_pattern.parent.parent.parent) + os.sep, ''))))
                
                # More robust glob search
                if not checkpoints:
                    runs_base = Path('runs') / 'detect' / self.project_name
                    if runs_base.exists():
                        checkpoints = list(runs_base.glob(f"yolo11{self.model_size}_*/weights/last.pt"))
                
                if checkpoints:
                    # Sort by modification time to get most recent
                    checkpoint_path = str(max(checkpoints, key=lambda p: p.stat().st_mtime))
                    print(f"✓ Found checkpoint: {checkpoint_path}")
                    print(f"Resuming training from epoch {self._get_checkpoint_epoch(checkpoint_path)}...")
                else:
                    print(f"⚠ No checkpoint found for model size '{self.model_size}'.")
                    print(f"  Searched in: runs/detect/{self.project_name}/yolo11{self.model_size}_*/weights/last.pt")
                    
                    # Check if there are checkpoints for other model sizes
                    all_checkpoints = list((Path('runs') / 'detect' / self.project_name).glob("*/weights/last.pt")) if (Path('runs') / 'detect' / self.project_name).exists() else []
                    if all_checkpoints:
                        print(f"\n  Found checkpoints for other model sizes:")
                        for ckpt in all_checkpoints:
                            print(f"    {ckpt}")
                        print(f"\n  To resume from a different model, use: --resume \"{all_checkpoints[0]}\"")
                    
                    print("\n  Starting fresh training instead...")
                    checkpoint_path = f"yolo11{self.model_size}.pt"
                    resume = False
            
            if resume:
                model = YOLO(checkpoint_path)
            else:
                model = YOLO(f"yolo11{self.model_size}.pt")
        else:
            # Start fresh training
            model_name = f"yolo11{self.model_size}.pt"
            print(f"Loading YOLOv11{self.model_size} pretrained weights...")
            
            try:
                model = YOLO(model_name)
            except Exception as e:
                print(f"Error loading model: {e}")
                print("Downloading pretrained weights...")
                model = YOLO(model_name)
        
        # Adjust batch size based on GPU memory
        if torch.cuda.is_available() and batch > 8:
            gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            if gpu_memory_gb < 8 and batch > 8:
                print(f"⚠ GPU has only {gpu_memory_gb:.1f}GB memory. Reducing batch size to 8.")
                batch = 8
            elif gpu_memory_gb < 6 and batch > 4:
                print(f"⚠ GPU has only {gpu_memory_gb:.1f}GB memory. Reducing batch size to 4.")
                batch = 4
        
        # Training arguments
        train_args = {
            'data': str(self.dataset_yaml.absolute()),
            'epochs': epochs,
            'imgsz': imgsz,
            'batch': batch,
            'lr0': 0.01,
            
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
            'mosaic': 1.0,
            'close_mosaic': 25,
            'resume': resume,
            'amp': True,  # Automatic Mixed Precision
            'fraction': 1.0,
            'profile': False,
            'freeze': None,
            'multi_scale': False,

            'scale': 0.5,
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
            'cache': False,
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
        print(f"  Cache: {cache}")
        print(f"  Resume: {resume}")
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
                print(f"  4. Close other GPU applications")
                
                # Clear GPU cache
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    gc.collect()
            raise
        except Exception as e:
            print(f"\n{'='*60}")
            print(f"Training Error: {e}")
            print(f"{'='*60}")
            raise
    
    def validate(self, model_path=None, imgsz=640, batch=16, **kwargs):
        """
        Validate trained model on validation set.
        
        Args:
            model_path: Path to trained model weights (if None, uses last trained)
            imgsz: Image size for validation
            batch: Batch size
            **kwargs: Additional validation arguments
        """
        print(f"\n{'='*60}")
        print(f"Running Validation")
        print(f"{'='*60}\n")
        
        if model_path:
            model = YOLO(model_path)
        else:
            print("Error: Please provide model_path for validation")
            return
        
        val_args = {
            'data': str(self.dataset_yaml),
            'imgsz': imgsz,
            'batch': batch,
            'split': 'val',
            'save_json': True,
            'save_hybrid': False,
            'conf': 0.001,
            'iou': 0.6,
            'max_det': 300,
            'half': False,
            'device': '0' if torch.cuda.is_available() else 'cpu',
            'dnn': False,
            'plots': True,
            'rect': False,
            **kwargs
        }
        
        results = model.val(**val_args)
        
        print(f"\n{'='*60}")
        print(f"Validation Complete!")
        print(f"{'='*60}\n")
        
        return results
    
    def test(self, model_path, imgsz=640, batch=8, conf=0.25, iou=0.45, **kwargs):
        """
        Test trained model on test set.
        
        Args:
            model_path: Path to trained model weights
            imgsz: Image size for testing
            batch: Batch size
            conf: Confidence threshold
            iou: IoU threshold for NMS
            **kwargs: Additional testing arguments
        """
        print(f"\n{'='*60}")
        print(f"Running Test Inference")
        print(f"{'='*60}\n")
        
        model = YOLO(model_path)
        
        # Get test images directory
        dataset_path = Path(self.dataset_config['path'])
        test_images = dataset_path / 'images' / 'test'
        
        if not test_images.exists():
            print(f"Error: Test images not found at {test_images}")
            return
        
        predict_args = {
            'source': str(test_images),
            'imgsz': imgsz,
            'conf': conf,
            'iou': iou,
            'max_det': 300,
            'device': self.device,
            'save': True,
            'save_txt': True,
            'save_conf': True,
            'show': False,
            'line_width': 2,
            'visualize': False,
            'augment': False,
            'agnostic_nms': False,
            'retina_masks': False,
            'show_labels': True,
            'show_conf': True,
            'project': self.project_name,
            'name': 'test_predictions',
            'exist_ok': True,
            **kwargs
        }
        
        results = model.predict(**predict_args)
        
        print(f"\n{'='*60}")
        print(f"Test Inference Complete!")
        print(f"{'='*60}")
        print(f"Predictions saved to: {self.project_name}/test_predictions/")
        
        return results


def main():
    """Main training execution."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Train YOLOv11 on BDD100K clear weather dataset')
    parser.add_argument('--dataset', type=str, default='yolo_clear_weather_dataset/dataset.yaml',
                        help='Path to dataset.yaml')
    parser.add_argument('--model', type=str, default='n', choices=['n', 's', 'm', 'l', 'x'],
                        help='YOLOv11 model size (n/s/m/l/x)')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--batch', type=int, default=8,
                        help='Batch size (default 8 for safety, increase if GPU allows)')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='Image size')
    parser.add_argument('--workers', type=int, default=4,
                        help='Number of dataloader workers (reduced for stability)')
    parser.add_argument('--patience', type=int, default=50,
                        help='Early stopping patience')
    parser.add_argument('--cache', action='store_true',
                        help='Cache images in RAM (only if enough memory)')
    parser.add_argument('--resume', type=str, default=None,
                        help='Resume from checkpoint (True to auto-find, or path to last.pt)')
    parser.add_argument('--project', type=str, default='bdd100k_clear_baseline',
                        help='Project name')
    
    args = parser.parse_args()
    
    # Initialize trainer
    trainer = YOLOv11Trainer(
        dataset_yaml=args.dataset,
        model_size=args.model,
        project_name=args.project
    )
    
    # Train model
    resume_training = args.resume if args.resume else False
    if args.resume and args.resume.lower() == 'true':
        resume_training = True  # Auto-find checkpoint
    
    model, results = trainer.train(
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        workers=args.workers,
        patience=args.patience,
        cache=args.cache,
        resume=resume_training
    )
    
    print("\n" + "="*60)
    print("Training pipeline completed successfully!")
    print("="*60)
    print("\nTo validate your model:")
    print(f"  python train_yolo.py --validate --weights {args.project}/yolo11{args.model}_<timestamp>/weights/best.pt")
    print("\nTo test your model:")
    print(f"  python train_yolo.py --test --weights {args.project}/yolo11{args.model}_<timestamp>/weights/best.pt")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
