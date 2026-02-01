import json
import os
from pathlib import Path
from collections import defaultdict
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.model_selection import train_test_split


class ClearImageSelector:
    """Select clear weather images with stratified sampling to maintain distribution."""
    
    def __init__(self, base_path):
        self.base_path = Path(base_path)
        self.clear_images = {'train': [], 'val': [], 'test': []}
        
    def load_clear_images(self):
        """Load all clear weather images from all folders."""
        print("="*60)
        print("LOADING CLEAR WEATHER IMAGES")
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
                    weather = attributes.get('weather', 'unknown')
                    
                    if weather == 'clear':
                        timeofday = attributes.get('timeofday', 'unknown')
                        scene = attributes.get('scene', 'unknown')
                        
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
                        
                        self.clear_images[folder].append({
                            'image_name': data.get('name', ''),
                            'folder': folder,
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
            self.clear_images[folder] = pd.DataFrame(self.clear_images[folder])
        
        print(f"\n{'='*60}")
        print("CLEAR WEATHER IMAGES FOUND:")
        print(f"{'='*60}")
        print(f"Train: {len(self.clear_images['train'])} images")
        print(f"Val: {len(self.clear_images['val'])} images")
        print(f"Test: {len(self.clear_images['test'])} images")
        print(f"Total: {sum(len(df) for df in self.clear_images.values())} images")
        print(f"{'='*60}\n")
    
    def print_distribution_stats(self, df, name):
        """Print distribution statistics for a dataset."""
        print(f"\n{name} Distribution:")
        print(f"  Total images: {len(df)}")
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
    
    def stratified_sample(self, df, n_samples):
        """Perform multi-factor stratified sampling to maintain distribution."""
        if len(df) <= n_samples:
            return df
        
        # Create composite stratification key based on time, scene, and vehicle presence
        # We'll use a simplified approach: time + scene + whether it has rare vehicles
        df = df.copy()
        
        # Create scene groupings (group rare scenes together)
        scene_counts = df['scene'].value_counts()
        common_scenes = scene_counts[scene_counts >= 50].index.tolist()
        df['scene_group'] = df['scene'].apply(lambda x: x if x in common_scenes else 'other_scenes')
        
        # Create vehicle type feature for stratification
        df['has_rare_vehicle'] = (df['has_truck'] | df['has_bus'] | df['has_bike'] | 
                                   df['has_motor'] | df['has_train']).astype(str)
        
        # Create stratification key: time + scene_group + rare_vehicle
        df['strata'] = (df['timeofday'].astype(str) + '_' + 
                       df['scene_group'].astype(str) + '_' + 
                       df['has_rare_vehicle'])
        
        # Sample proportionally from each stratum
        sampled_dfs = []
        total_strata = len(df)
        
        for strata, group in df.groupby('strata'):
            strata_size = len(group)
            strata_proportion = strata_size / total_strata
            n_from_strata = int(np.round(n_samples * strata_proportion))
            
            # Ensure at least 1 sample from each stratum if it exists
            if n_from_strata == 0 and strata_size > 0:
                n_from_strata = 1
            
            if n_from_strata >= len(group):
                sampled_dfs.append(group)
            else:
                sampled_dfs.append(group.sample(n=n_from_strata, random_state=42))
        
        result = pd.concat(sampled_dfs, ignore_index=True)
        
        # Adjust to exact sample size
        if len(result) > n_samples:
            # Remove excess, preferring to keep rare vehicle images
            excess = len(result) - n_samples
            common_only = result[~result['has_rare_vehicle'].astype(bool)]
            if len(common_only) >= excess:
                to_remove = common_only.sample(n=excess, random_state=42)
                result = result[~result.index.isin(to_remove.index)]
            else:
                result = result.sample(n=n_samples, random_state=42)
        elif len(result) < n_samples:
            # Add more samples
            remaining = df[~df.index.isin(result.index)]
            if len(remaining) > 0:
                additional_needed = min(n_samples - len(result), len(remaining))
                additional = remaining.sample(n=additional_needed, random_state=42)
                result = pd.concat([result, additional], ignore_index=True)
        
        # Clean up temporary columns
        result = result.drop(columns=['strata', 'scene_group', 'has_rare_vehicle'])
        return result
    
    def select_images(self, n_train=8000, n_val=1000, n_test=1000):
        """Select images maintaining distribution."""
        print("\n" + "="*60)
        print("SELECTING IMAGES WITH STRATIFIED SAMPLING")
        print("="*60)
        
        # Combine all clear images
        all_clear = pd.concat([
            self.clear_images['train'],
            self.clear_images['val'],
            self.clear_images['test']
        ], ignore_index=True)
        
        print(f"\nTotal clear weather images available: {len(all_clear)}")
        print(f"Requested: {n_train + n_val + n_test} images")
        
        # Show original distribution
        self.print_distribution_stats(all_clear, "Original Dataset")
        
        # Perform stratified sampling
        print("\n" + "-"*60)
        print("Performing multi-factor stratified sampling...")
        print("Factors: Time of Day + Scene + Vehicle Types")
        print("-"*60)
        
        selected_train = self.stratified_sample(self.clear_images['train'], n_train)
        selected_val = self.stratified_sample(self.clear_images['val'], n_val)
        selected_test = self.stratified_sample(self.clear_images['test'], n_test)
        
        # Print selected distributions
        self.print_distribution_stats(selected_train, "Selected TRAIN")
        self.print_distribution_stats(selected_val, "Selected VAL")
        self.print_distribution_stats(selected_test, "Selected TEST")
        
        return selected_train, selected_val, selected_test
    
    def save_image_lists(self, train_df, val_df, test_df):
        """Save image names to text files."""
        print("\n" + "="*60)
        print("SAVING IMAGE LISTS")
        print("="*60)
        
        # Create output directory
        output_dir = Path("clear_weather_selection")
        output_dir.mkdir(exist_ok=True)
        
        # Save train images
        train_file = output_dir / "clear_train_images.txt"
        with open(train_file, 'w') as f:
            for img_name in sorted(train_df['image_name'].values):
                f.write(f"{img_name}\n")
        print(f"✓ Saved {len(train_df)} training images to: {train_file}")
        
        # Save val images
        val_file = output_dir / "clear_val_images.txt"
        with open(val_file, 'w') as f:
            for img_name in sorted(val_df['image_name'].values):
                f.write(f"{img_name}\n")
        print(f"✓ Saved {len(val_df)} validation images to: {val_file}")
        
        # Save test images
        test_file = output_dir / "clear_test_images.txt"
        with open(test_file, 'w') as f:
            for img_name in sorted(test_df['image_name'].values):
                f.write(f"{img_name}\n")
        print(f"✓ Saved {len(test_df)} test images to: {test_file}")
        
        # Save summary
        summary_file = output_dir / "selection_summary.txt"
        with open(summary_file, 'w') as f:
            f.write("="*60 + "\n")
            f.write("CLEAR WEATHER IMAGE SELECTION SUMMARY\n")
            f.write("="*60 + "\n\n")
            
            f.write(f"Total Images Selected: {len(train_df) + len(val_df) + len(test_df)}\n")
            f.write(f"  Training: {len(train_df)}\n")
            f.write(f"  Validation: {len(val_df)}\n")
            f.write(f"  Testing: {len(test_df)}\n\n")
            
            f.write("-"*60 + "\n")
            f.write("TRAINING SET DISTRIBUTION\n")
            f.write("-"*60 + "\n")
            f.write(f"Time of Day:\n")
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
            f.write(f"Time of Day:\n")
            for tod, count in val_df['timeofday'].value_counts().items():
                pct = (count / len(val_df)) * 100
                f.write(f"  {tod}: {count} ({pct:.1f}%)\n")
            
            f.write(f"\n" + "-"*60 + "\n")
            f.write("TEST SET DISTRIBUTION\n")
            f.write("-"*60 + "\n")
            f.write(f"Time of Day:\n")
            for tod, count in test_df['timeofday'].value_counts().items():
                pct = (count / len(test_df)) * 100
                f.write(f"  {tod}: {count} ({pct:.1f}%)\n")
        
        print(f"✓ Saved summary to: {summary_file}")
        print(f"\n{'='*60}\n")
    
    def run(self):
        """Run complete image selection process."""
        self.load_clear_images()
        train_df, val_df, test_df = self.select_images(n_train=8000, n_val=1000, n_test=1000)
        self.save_image_lists(train_df, val_df, test_df)
        
        print("="*60)
        print("SELECTION COMPLETE!")
        print("="*60)
        print(f"\nCheck the 'clear_weather_selection' folder for:")
        print("  - clear_train_images.txt (8,000 images)")
        print("  - clear_val_images.txt (1,000 images)")
        print("  - clear_test_images.txt (1,000 images)")
        print("  - selection_summary.txt (distribution details)")


def main():
    """Main execution function."""
    base_path = Path(__file__).parent / 'bdd100k_labels' / '100k'
    
    if not base_path.exists():
        print(f"Error: Path {base_path} does not exist!")
        return
    
    selector = ClearImageSelector(base_path)
    selector.run()


if __name__ == "__main__":
    main()
