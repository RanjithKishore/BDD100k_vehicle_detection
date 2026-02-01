import json
import os
from pathlib import Path
from collections import defaultdict
import pandas as pd
import numpy as np
from tqdm import tqdm


class AllWeatherImageSelector:
    """Select images from all weather conditions with stratified sampling to maintain distribution."""
    
    def __init__(self, base_path):
        self.base_path = Path(base_path)
        self.all_images = {'train': [], 'val': [], 'test': []}
        
    def load_all_images(self):
        """Load all images from all weather conditions."""
        print("="*60)
        print("LOADING ALL WEATHER IMAGES")
        print("="*60)
        
        folders = ['train', 'val', 'test']
        
        for folder in folders:
            folder_path = self.base_path / folder
            if not folder_path.exists():
                print(f"Warning: {folder} folder not found!")
                continue
            
            json_files = list(folder_path.glob('*.json'))
            print(f"\nProcessing {folder} folder ({len(json_files)} files)...")
            
            for json_file in tqdm(json_files, desc=f"Scanning {folder}"):
                try:
                    with open(json_file, 'r') as f:
                        data = json.load(f)
                    
                    attributes = data.get('attributes', {})
                    weather = attributes.get('weather', 'undefined')
                    timeofday = attributes.get('timeofday', 'undefined')
                    scene = attributes.get('scene', 'undefined')
                    
                    # Count vehicles by type
                    vehicle_count = 0
                    vehicle_types = {
                        'car': 0,
                        'truck': 0,
                        'bus': 0,
                        'train': 0,
                        'motor': 0,
                        'bike': 0
                    }
                    
                    for frame in data.get('frames', []):
                        for obj in frame.get('objects', []):
                            category = obj.get('category', '')
                            if category in vehicle_types:
                                vehicle_count += 1
                                vehicle_types[category] += 1
                    
                    # Determine dominant vehicle type (for stratification)
                    dominant_vehicle = 'none'
                    if vehicle_count > 0:
                        dominant_vehicle = max(vehicle_types.items(), key=lambda x: x[1])[0]
                    
                    self.all_images[folder].append({
                        'image_name': data.get('name', ''),
                        'folder': folder,
                        'weather': weather,
                        'timeofday': timeofday,
                        'scene': scene,
                        'vehicle_count': vehicle_count,
                        'car_count': vehicle_types['car'],
                        'truck_count': vehicle_types['truck'],
                        'bus_count': vehicle_types['bus'],
                        'train_count': vehicle_types['train'],
                        'motor_count': vehicle_types['motor'],
                        'bike_count': vehicle_types['bike'],
                        'dominant_vehicle': dominant_vehicle,
                        'has_truck': vehicle_types['truck'] > 0,
                        'has_bus': vehicle_types['bus'] > 0,
                        'has_bike': vehicle_types['bike'] > 0,
                        'has_motor': vehicle_types['motor'] > 0,
                        'has_train': vehicle_types['train'] > 0
                    })
                except Exception as e:
                    continue
        
        # Convert to DataFrames
        for folder in folders:
            self.all_images[folder] = pd.DataFrame(self.all_images[folder])
        
        print(f"\n{'='*60}")
        print("IMAGES FOUND:")
        print(f"{'='*60}")
        print(f"Train: {len(self.all_images['train'])} images")
        print(f"Val: {len(self.all_images['val'])} images")
        print(f"Test: {len(self.all_images['test'])} images")
        print(f"Total: {sum(len(df) for df in self.all_images.values())} images")
        print(f"{'='*60}\n")
    
    def print_distribution_stats(self, df, name):
        """Print distribution statistics for a dataset."""
        print(f"\n{name} Distribution:")
        print(f"  Total images: {len(df)}")
        
        print(f"\n  Weather:")
        for weather, count in df['weather'].value_counts().items():
            pct = (count / len(df)) * 100
            print(f"    {weather}: {count} ({pct:.1f}%)")
        
        print(f"\n  Time of Day:")
        for tod, count in df['timeofday'].value_counts().items():
            pct = (count / len(df)) * 100
            print(f"    {tod}: {count} ({pct:.1f}%)")
        
        print(f"\n  Scene (top 5):")
        for scene, count in df['scene'].value_counts().head(5).items():
            pct = (count / len(df)) * 100
            print(f"    {scene}: {count} ({pct:.1f}%)")
        
        print(f"\n  Vehicle Type Distribution (by bbox count):")
        total_cars = df['car_count'].sum()
        total_trucks = df['truck_count'].sum()
        total_buses = df['bus_count'].sum()
        total_trains = df['train_count'].sum()
        total_motors = df['motor_count'].sum()
        total_bikes = df['bike_count'].sum()
        total_vehicles = total_cars + total_trucks + total_buses + total_trains + total_motors + total_bikes
        
        if total_vehicles > 0:
            print(f"    Car: {total_cars} ({total_cars/total_vehicles*100:.1f}%)")
            print(f"    Truck: {total_trucks} ({total_trucks/total_vehicles*100:.1f}%)")
            print(f"    Bus: {total_buses} ({total_buses/total_vehicles*100:.1f}%)")
            print(f"    Bike: {total_bikes} ({total_bikes/total_vehicles*100:.1f}%)")
            print(f"    Motor: {total_motors} ({total_motors/total_vehicles*100:.1f}%)")
            print(f"    Train: {total_trains} ({total_trains/total_vehicles*100:.1f}%)")
        
        print(f"\n  Images with rare vehicles:")
        print(f"    Has truck: {df['has_truck'].sum()} ({(df['has_truck'].sum()/len(df)*100):.1f}%)")
        print(f"    Has bus: {df['has_bus'].sum()} ({(df['has_bus'].sum()/len(df)*100):.1f}%)")
        print(f"    Has bike: {df['has_bike'].sum()} ({(df['has_bike'].sum()/len(df)*100):.1f}%)")
        print(f"    Has motor: {df['has_motor'].sum()} ({(df['has_motor'].sum()/len(df)*100):.1f}%)")
        print(f"    Avg vehicles per image: {df['vehicle_count'].mean():.1f}")
    
    def stratified_sample(self, df, n_samples, min_per_strata=1):
        """Perform multi-factor stratified sampling to maintain distribution."""
        if len(df) <= n_samples:
            return df
        
        df = df.copy()
        
        # Create scene groupings (group rare scenes together)
        scene_counts = df['scene'].value_counts()
        common_scenes = scene_counts[scene_counts >= 50].index.tolist()
        df['scene_group'] = df['scene'].apply(lambda x: x if x in common_scenes else 'other_scenes')
        
        # Group rare weather conditions
        weather_counts = df['weather'].value_counts()
        common_weather = weather_counts[weather_counts >= 100].index.tolist()
        df['weather_group'] = df['weather'].apply(lambda x: x if x in common_weather else 'rare_weather')
        
        # Create vehicle type feature for stratification
        df['has_rare_vehicle'] = (df['has_truck'] | df['has_bus'] | df['has_bike'] | 
                                   df['has_motor'] | df['has_train']).astype(str)
        
        # Create stratification key: weather + time + scene_group + rare_vehicle
        df['strata'] = (df['weather_group'].astype(str) + '_' + 
                       df['timeofday'].astype(str) + '_' + 
                       df['scene_group'].astype(str) + '_' + 
                       df['has_rare_vehicle'])
        
        # First pass: ensure minimum representation for each stratum
        sampled_indices = []
        remaining_indices = list(df.index)
        strata_groups = df.groupby('strata')
        
        print(f"  Found {len(strata_groups)} unique strata")
        
        # Reserve samples for minimum representation
        min_samples_reserved = 0
        for strata, group in strata_groups:
            if len(group) > 0:
                n_min = min(min_per_strata, len(group))
                sampled = group.sample(n=n_min, random_state=42)
                sampled_indices.extend(sampled.index.tolist())
                remaining_indices = [i for i in remaining_indices if i not in sampled.index]
                min_samples_reserved += n_min
        
        print(f"  Reserved {min_samples_reserved} samples for minimum representation")
        
        # Second pass: proportionally sample remaining slots
        remaining_needed = n_samples - min_samples_reserved
        
        if remaining_needed > 0 and len(remaining_indices) > 0:
            df_remaining = df.loc[remaining_indices]
            total_remaining = len(df_remaining)
            
            additional_samples = []
            for strata, group in df_remaining.groupby('strata'):
                strata_size = len(group)
                strata_proportion = strata_size / total_remaining
                n_from_strata = int(np.round(remaining_needed * strata_proportion))
                
                if n_from_strata > 0:
                    n_sample = min(n_from_strata, len(group))
                    sampled = group.sample(n=n_sample, random_state=42)
                    additional_samples.extend(sampled.index.tolist())
            
            sampled_indices.extend(additional_samples)
        
        result = df.loc[sampled_indices].copy()
        
        # Adjust to exact sample size if needed
        if len(result) > n_samples:
            # Remove excess, preferring to keep rare combinations
            excess = len(result) - n_samples
            # Prioritize keeping rare weather and rare vehicles
            df_temp = result.copy()
            df_temp['priority'] = (
                (df_temp['weather_group'] == 'rare_weather').astype(int) * 100 +
                df_temp['has_rare_vehicle'].astype(bool).astype(int) * 10
            )
            df_temp = df_temp.sort_values('priority', ascending=True)
            to_remove = df_temp.head(excess)
            result = result[~result.index.isin(to_remove.index)]
            
        elif len(result) < n_samples:
            # Add more samples
            remaining = df[~df.index.isin(result.index)]
            if len(remaining) > 0:
                additional_needed = min(n_samples - len(result), len(remaining))
                additional = remaining.sample(n=additional_needed, random_state=42)
                result = pd.concat([result, additional], ignore_index=True)
        
        # Clean up temporary columns
        result = result.drop(columns=['strata', 'scene_group', 'weather_group', 'has_rare_vehicle'], errors='ignore')
        if 'priority' in result.columns:
            result = result.drop(columns=['priority'])
        
        return result
    
    def select_images(self, n_train=14400, n_val=1800, n_test=1800):
        """Select images maintaining distribution across all weather conditions."""
        print("\n" + "="*60)
        print("SELECTING IMAGES WITH STRATIFIED SAMPLING")
        print("="*60)
        
        # Combine all images to show overall stats
        all_combined = pd.concat([
            self.all_images['train'],
            self.all_images['val'],
            self.all_images['test']
        ], ignore_index=True)
        
        print(f"\nTotal images available: {len(all_combined)}")
        print(f"Requested: {n_train + n_val + n_test} images (80:10:10 split)")
        
        # Show original distribution
        self.print_distribution_stats(all_combined, "Original Full Dataset")
        
        # Perform stratified sampling from each split separately
        print("\n" + "-"*60)
        print("Performing multi-factor stratified sampling...")
        print("Factors: Weather + Time of Day + Scene + Vehicle Types")
        print("-"*60)
        
        print(f"\nSampling from TRAIN split ({len(self.all_images['train'])} -> {n_train})...")
        selected_train = self.stratified_sample(self.all_images['train'], n_train, min_per_strata=2)
        
        print(f"\nSampling from VAL split ({len(self.all_images['val'])} -> {n_val})...")
        selected_val = self.stratified_sample(self.all_images['val'], n_val, min_per_strata=1)
        
        print(f"\nSampling from TEST split ({len(self.all_images['test'])} -> {n_test})...")
        selected_test = self.stratified_sample(self.all_images['test'], n_test, min_per_strata=1)
        
        # Print selected distributions
        self.print_distribution_stats(selected_train, "Selected TRAIN")
        self.print_distribution_stats(selected_val, "Selected VAL")
        self.print_distribution_stats(selected_test, "Selected TEST")
        
        # Print combined selected distribution
        combined_selected = pd.concat([selected_train, selected_val, selected_test], ignore_index=True)
        self.print_distribution_stats(combined_selected, "Selected COMBINED")
        
        return selected_train, selected_val, selected_test
    
    def save_image_lists(self, train_df, val_df, test_df):
        """Save image names to text files."""
        print("\n" + "="*60)
        print("SAVING IMAGE LISTS")
        print("="*60)
        
        # Create output directory
        output_dir = Path("all_weather_selection")
        output_dir.mkdir(exist_ok=True)
        
        # Save train images
        train_file = output_dir / "all_weather_train_images.txt"
        with open(train_file, 'w') as f:
            for img_name in sorted(train_df['image_name'].values):
                f.write(f"{img_name}\n")
        print(f"✓ Saved {len(train_df)} training images to: {train_file}")
        
        # Save val images
        val_file = output_dir / "all_weather_val_images.txt"
        with open(val_file, 'w') as f:
            for img_name in sorted(val_df['image_name'].values):
                f.write(f"{img_name}\n")
        print(f"✓ Saved {len(val_df)} validation images to: {val_file}")
        
        # Save test images
        test_file = output_dir / "all_weather_test_images.txt"
        with open(test_file, 'w') as f:
            for img_name in sorted(test_df['image_name'].values):
                f.write(f"{img_name}\n")
        print(f"✓ Saved {len(test_df)} test images to: {test_file}")
        
        # Save detailed summary
        summary_file = output_dir / "selection_summary.txt"
        with open(summary_file, 'w') as f:
            f.write("="*60 + "\n")
            f.write("ALL WEATHER IMAGE SELECTION SUMMARY\n")
            f.write("="*60 + "\n\n")
            
            f.write(f"Total Images Selected: {len(train_df) + len(val_df) + len(test_df)}\n")
            f.write(f"  Training: {len(train_df)} (80%)\n")
            f.write(f"  Validation: {len(val_df)} (10%)\n")
            f.write(f"  Testing: {len(test_df)} (10%)\n\n")
            
            # Combined statistics
            combined = pd.concat([train_df, val_df, test_df], ignore_index=True)
            
            f.write("-"*60 + "\n")
            f.write("COMBINED WEATHER DISTRIBUTION\n")
            f.write("-"*60 + "\n")
            for weather, count in combined['weather'].value_counts().items():
                pct = (count / len(combined)) * 100
                f.write(f"  {weather}: {count} ({pct:.1f}%)\n")
            
            f.write("\n" + "-"*60 + "\n")
            f.write("COMBINED TIME OF DAY DISTRIBUTION\n")
            f.write("-"*60 + "\n")
            for tod, count in combined['timeofday'].value_counts().items():
                pct = (count / len(combined)) * 100
                f.write(f"  {tod}: {count} ({pct:.1f}%)\n")
            
            f.write("\n" + "-"*60 + "\n")
            f.write("TRAINING SET DISTRIBUTION\n")
            f.write("-"*60 + "\n")
            f.write(f"Weather:\n")
            for weather, count in train_df['weather'].value_counts().items():
                pct = (count / len(train_df)) * 100
                f.write(f"  {weather}: {count} ({pct:.1f}%)\n")
            
            f.write(f"\nTime of Day:\n")
            for tod, count in train_df['timeofday'].value_counts().items():
                pct = (count / len(train_df)) * 100
                f.write(f"  {tod}: {count} ({pct:.1f}%)\n")
            
            f.write(f"\nTop 5 Scenes:\n")
            for scene, count in train_df['scene'].value_counts().head(5).items():
                pct = (count / len(train_df)) * 100
                f.write(f"  {scene}: {count} ({pct:.1f}%)\n")
            
            f.write(f"\n" + "-"*60 + "\n")
            f.write("VALIDATION SET DISTRIBUTION\n")
            f.write("-"*60 + "\n")
            f.write(f"Weather:\n")
            for weather, count in val_df['weather'].value_counts().items():
                pct = (count / len(val_df)) * 100
                f.write(f"  {weather}: {count} ({pct:.1f}%)\n")
            
            f.write(f"\nTime of Day:\n")
            for tod, count in val_df['timeofday'].value_counts().items():
                pct = (count / len(val_df)) * 100
                f.write(f"  {tod}: {count} ({pct:.1f}%)\n")
            
            f.write(f"\n" + "-"*60 + "\n")
            f.write("TEST SET DISTRIBUTION\n")
            f.write("-"*60 + "\n")
            f.write(f"Weather:\n")
            for weather, count in test_df['weather'].value_counts().items():
                pct = (count / len(test_df)) * 100
                f.write(f"  {weather}: {count} ({pct:.1f}%)\n")
            
            f.write(f"\nTime of Day:\n")
            for tod, count in test_df['timeofday'].value_counts().items():
                pct = (count / len(test_df)) * 100
                f.write(f"  {tod}: {count} ({pct:.1f}%)\n")
            
            # Vehicle statistics
            total_cars = combined['car_count'].sum()
            total_trucks = combined['truck_count'].sum()
            total_buses = combined['bus_count'].sum()
            total_trains = combined['train_count'].sum()
            total_motors = combined['motor_count'].sum()
            total_bikes = combined['bike_count'].sum()
            total_vehicles = total_cars + total_trucks + total_buses + total_trains + total_motors + total_bikes
            
            f.write(f"\n" + "-"*60 + "\n")
            f.write("VEHICLE TYPE DISTRIBUTION (Combined)\n")
            f.write("-"*60 + "\n")
            if total_vehicles > 0:
                f.write(f"  Car: {total_cars} ({total_cars/total_vehicles*100:.1f}%)\n")
                f.write(f"  Truck: {total_trucks} ({total_trucks/total_vehicles*100:.1f}%)\n")
                f.write(f"  Bus: {total_buses} ({total_buses/total_vehicles*100:.1f}%)\n")
                f.write(f"  Bike: {total_bikes} ({total_bikes/total_vehicles*100:.1f}%)\n")
                f.write(f"  Motor: {total_motors} ({total_motors/total_vehicles*100:.1f}%)\n")
                f.write(f"  Train: {total_trains} ({total_trains/total_vehicles*100:.1f}%)\n")
        
        print(f"✓ Saved summary to: {summary_file}")
        print(f"\n{'='*60}\n")
    
    def run(self):
        """Run complete image selection process."""
        self.load_all_images()
        train_df, val_df, test_df = self.select_images(n_train=14400, n_val=1800, n_test=1800)
        self.save_image_lists(train_df, val_df, test_df)
        
        print("="*60)
        print("SELECTION COMPLETE!")
        print("="*60)
        print(f"\nCheck the 'all_weather_selection' folder for:")
        print("  - all_weather_train_images.txt (9,600 images)")
        print("  - all_weather_val_images.txt (1,200 images)")
        print("  - all_weather_test_images.txt (1,200 images)")
        print("  - selection_summary.txt (distribution details)")


def main():
    """Main execution function."""
    base_path = Path(__file__).parent / 'bdd100k_labels' / '100k'
    
    if not base_path.exists():
        print(f"Error: Path {base_path} does not exist!")
        return
    
    selector = AllWeatherImageSelector(base_path)
    selector.run()


if __name__ == "__main__":
    main()
