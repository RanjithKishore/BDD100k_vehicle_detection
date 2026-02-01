# YOLOv11 Training on BDD100K Dataset
Author: Ranjith Kishore A V
email: avrk2000@gmail.com

This project trains YOLOv11 models on the BDD100K dataset to create:
- A baseline model optimized for clear weather conditions
- An all-weather model with robust performance across various weather conditions

## Setup and Usage

### 1. Environment Setup
Set up the project by creating the conda environment using `environment.yml` (built on CUDA 12.8 and PyTorch 2.9.1) and downloading the BDD100K dataset with corresponding labels from the official website.
```bash
conda env create -f environment.yml
conda activate 
```

### 2. Data Analysis (Optional)
The `data_summariser.py` and `correlation_analysis.py` files can be run to understand the data. Results are already present in the root folder.

- `data_summariser.py` generates an Excel file for each BDD100K dataset split
- `correlation_analysis.py` analyzes and plots relationships between data attributes
```bash
python data_summariser.py
python correlation_analysis.py
```

### 3. Image Selection (Optional)
The `clear_weather_selection/` and `all_weather_selection/` folders contain text documents with image splits and filenames for the training subsets. If needed, you can regenerate these using:
```bash
python select_clear_images.py
python select_all_weather_images.py
```

### 4. Label Conversion
Convert the BDD100K dataset labels into YOLO format:
```bash
python convert_to_yolo.py
```

### 5. Training - Clear Weather Baseline Model
Train the baseline model using:
```bash
python train_yolo.py --model s --epochs 40 --batch 16 --imgsz 640 --cache
```

**Parameters:**
- `--model`: Model size (used: `s`)
- `--epochs`: Number of training epochs (used: `40`)
- `--batch`: Batch size (used: `16`)
- `--imgsz`: Image size (used: `640`)
- `--cache`: Enable image caching

### 6. Training - All-Weather Model
Train the all-weather model with the same parameters:
```bash
python train_yolo_all_weather.py --model s --epochs 40 --batch 16 --imgsz 640 --cache
```

### 7. Model Evaluation
Evaluate the trained models using:
```bash
python evaluate_model.py [-h] [--model MODEL] [--output OUTPUT] [--split {train,val,test}] [--dataset DATASET] [--by-weather]
```

**Parameters:**
- `--model`: Path to model weights
- `--output`: Output directory for results
- `--split`: Dataset split to evaluate (train/val/test)
- `--dataset`: Dataset to use (`yolo_all_weather_dataset` or `yolo_clear_weather_dataset`)
- `--by-weather`: Generate weather-specific performance metrics

**Example:**
```bash
python evaluate_model.py --model training_run_all_weather/weights/best.pt --dataset yolo_all_weather_dataset --split test --by-weather
```

The evaluation results for the all-weather model are available in the `result_all_weather_model/` folder.

### 8. Pre-trained Models
The `training_run_baseline/` and `training_run_all_weather/` folders in the root directory contain the models and training results presented in the report. The `best.pt` model from each run was used for evaluation.

**Directory structure:**
- `training_run_baseline/weights/best.pt` - Best baseline model checkpoint
- `training_run_all_weather/weights/best.pt` - Best all-weather model checkpoint