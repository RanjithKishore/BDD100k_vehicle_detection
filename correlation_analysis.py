import json
import os
from pathlib import Path
from collections import defaultdict, Counter
import pandas as pd
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
import warnings
warnings.filterwarnings('ignore')

# Set style for visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10


class BDD100KCorrelationAnalyzer:
    """Analyzes correlations and patterns in BDD100K dataset."""
    
    VEHICLE_CLASSES = ['car', 'truck', 'bus', 'train', 'motor', 'bike']
    
    def __init__(self, base_path):
        self.base_path = Path(base_path)
        self.all_data = []
        self.output_dir = Path("correlation_analysis_output")
        self.output_dir.mkdir(exist_ok=True)
        
    def calculate_bbox_area(self, box2d):
        """Calculate bounding box area."""
        width = box2d['x2'] - box2d['x1']
        height = box2d['y2'] - box2d['y1']
        return width * height
    
    def classify_bbox_size(self, area, thresholds=None):
        """Classify bounding box size based on COCO-style fixed thresholds."""
        if area < 1024:  # < 32x32
            return 'small'
        elif area < 9216:  # < 96x96
            return 'medium'
        else:
            return 'large'
    
    def process_json_file(self, json_path, folder_name):
        """Extract relevant information from a single JSON file."""
        try:
            with open(json_path, 'r') as f:
                data = json.load(f)
            
            attributes = data.get('attributes', {})
            weather = attributes.get('weather', 'unknown')
            timeofday = attributes.get('timeofday', 'unknown')
            scene = attributes.get('scene', 'unknown')
            image_name = data.get('name', '')
            
            frames = data.get('frames', [])
            frame_data = []
            
            for frame in frames:
                objects = frame.get('objects', [])
                for obj in objects:
                    category = obj.get('category', '')
                    if category in self.VEHICLE_CLASSES:
                        box2d = obj.get('box2d', {})
                        if box2d:
                            area = self.calculate_bbox_area(box2d)
                            frame_data.append({
                                'folder': folder_name,
                                'image_name': image_name,
                                'weather': weather,
                                'timeofday': timeofday,
                                'scene': scene,
                                'vehicle_class': category,
                                'bbox_area': area,
                                'occluded': obj.get('attributes', {}).get('occluded', False)
                            })
            
            return frame_data
        except Exception as e:
            return []
    
    def load_all_data(self):
        """Load data from all three folders."""
        print("="*60)
        print("LOADING DATA FROM ALL FOLDERS")
        print("="*60)
        
        folders = ['train', 'val', 'test']
        
        for folder in folders:
            folder_path = self.base_path / folder
            if not folder_path.exists():
                print(f"Warning: {folder} folder not found!")
                continue
            
            json_files = list(folder_path.glob('*.json'))
            print(f"\nProcessing {folder} folder ({len(json_files)} files)...")
            
            for json_file in tqdm(json_files, desc=f"Reading {folder}"):
                frame_data = self.process_json_file(json_file, folder)
                self.all_data.extend(frame_data)
        
        # Create DataFrame
        self.df = pd.DataFrame(self.all_data)
        
        # Use fixed COCO-style thresholds
        thresholds = {
            'small': 1024,  # 32x32
            'large': 9216   # 96x96
        }
        
        # Add bbox size classification
        self.df['bbox_size'] = self.df['bbox_area'].apply(
            lambda x: self.classify_bbox_size(x)
        )
        
        print(f"\n{'='*60}")
        print(f"TOTAL DATA LOADED:")
        print(f"{'='*60}")
        print(f"Total Images: {self.df['image_name'].nunique()}")
        print(f"Total Vehicle Bounding Boxes: {len(self.df)}")
        print(f"Train: {len(self.df[self.df['folder']=='train'])} bboxes")
        print(f"Val: {len(self.df[self.df['folder']=='val'])} bboxes")
        print(f"Test: {len(self.df[self.df['folder']=='test'])} bboxes")
        print(f"{'='*60}\n")
        
        return thresholds
    
    def weather_vs_timeofday_analysis(self):
        """Analyze correlation between weather and time of day."""
        print("Analyzing Weather vs Time of Day...")
        
        # Create crosstab
        weather_time_ct = pd.crosstab(
            self.df['weather'], 
            self.df['timeofday'],
            margins=True
        )
        
        # Percentage distribution
        weather_time_pct = pd.crosstab(
            self.df['weather'], 
            self.df['timeofday'],
            normalize='index'
        ) * 100
        
        # Visualization
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Heatmap of counts
        sns.heatmap(
            weather_time_ct.iloc[:-1, :-1],  # Exclude margins
            annot=True, 
            fmt='d', 
            cmap='YlOrRd',
            ax=axes[0],
            cbar_kws={'label': 'Number of Bounding Boxes'}
        )
        axes[0].set_title('Weather vs Time of Day - Absolute Counts', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Time of Day', fontsize=12)
        axes[0].set_ylabel('Weather Condition', fontsize=12)
        
        # Heatmap of percentages
        sns.heatmap(
            weather_time_pct,
            annot=True, 
            fmt='.1f', 
            cmap='Blues',
            ax=axes[1],
            cbar_kws={'label': 'Percentage (%)'}
        )
        axes[1].set_title('Weather vs Time of Day - Percentage Distribution', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Time of Day', fontsize=12)
        axes[1].set_ylabel('Weather Condition', fontsize=12)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'weather_vs_timeofday.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        return weather_time_ct, weather_time_pct
    
    def vehicle_distribution_analysis(self):
        """Analyze vehicle type distribution."""
        print("Analyzing Vehicle Distribution...")
        
        # Overall distribution
        vehicle_counts = self.df['vehicle_class'].value_counts()
        vehicle_pct = (vehicle_counts / vehicle_counts.sum() * 100).round(2)
        
        # By folder
        vehicle_by_folder = pd.crosstab(
            self.df['vehicle_class'],
            self.df['folder'],
            margins=True
        )
        
        # Visualization
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Pie chart
        colors = plt.cm.Set3(range(len(vehicle_counts)))
        axes[0, 0].pie(
            vehicle_counts, 
            labels=[f'{v}\n({vehicle_pct[v]:.1f}%)' for v in vehicle_counts.index],
            autopct='%1.1f%%',
            startangle=90,
            colors=colors
        )
        axes[0, 0].set_title('Vehicle Class Distribution', fontsize=14, fontweight='bold')
        
        # Bar chart
        vehicle_counts.plot(kind='bar', ax=axes[0, 1], color=colors)
        axes[0, 1].set_title('Vehicle Class Counts', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Vehicle Class', fontsize=12)
        axes[0, 1].set_ylabel('Count', fontsize=12)
        axes[0, 1].tick_params(axis='x', rotation=45)
        axes[0, 1].grid(axis='y', alpha=0.3)
        
        # Stacked bar by folder
        vehicle_by_folder_pct = vehicle_by_folder.iloc[:-1, :-1].T
        vehicle_by_folder_pct.plot(kind='bar', stacked=True, ax=axes[1, 0])
        axes[1, 0].set_title('Vehicle Distribution by Dataset Split', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Dataset Split', fontsize=12)
        axes[1, 0].set_ylabel('Count', fontsize=12)
        axes[1, 0].legend(title='Vehicle Class', bbox_to_anchor=(1.05, 1), loc='upper left')
        axes[1, 0].tick_params(axis='x', rotation=0)
        
        # Vehicle by weather
        vehicle_by_weather = pd.crosstab(
            self.df['vehicle_class'],
            self.df['weather']
        )
        sns.heatmap(
            vehicle_by_weather,
            annot=True,
            fmt='d',
            cmap='Greens',
            ax=axes[1, 1],
            cbar_kws={'label': 'Count'}
        )
        axes[1, 1].set_title('Vehicle Class vs Weather Condition', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Weather', fontsize=12)
        axes[1, 1].set_ylabel('Vehicle Class', fontsize=12)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'vehicle_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        return vehicle_counts, vehicle_pct, vehicle_by_folder
    
    def bbox_size_analysis(self):
        """Analyze bounding box size distribution."""
        print("Analyzing Bounding Box Sizes...")
        
        # Overall distribution
        bbox_size_counts = self.df['bbox_size'].value_counts()
        bbox_size_pct = (bbox_size_counts / bbox_size_counts.sum() * 100).round(2)
        
        # By weather
        bbox_by_weather = pd.crosstab(
            self.df['bbox_size'],
            self.df['weather'],
            normalize='columns'
        ) * 100
        
        # By time of day
        bbox_by_time = pd.crosstab(
            self.df['bbox_size'],
            self.df['timeofday'],
            normalize='columns'
        ) * 100
        
        # Visualization
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Overall distribution pie
        colors = ['#ff9999', '#66b3ff', '#99ff99']
        axes[0, 0].pie(
            bbox_size_counts,
            labels=[f'{s}\n({bbox_size_pct[s]:.1f}%)' for s in bbox_size_counts.index],
            autopct='%1.1f%%',
            startangle=90,
            colors=colors
        )
        axes[0, 0].set_title('Bounding Box Size Distribution', fontsize=14, fontweight='bold')
        
        # Bar chart
        bbox_size_counts.plot(kind='bar', ax=axes[0, 1], color=colors)
        axes[0, 1].set_title('Bounding Box Size Counts', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('BBox Size', fontsize=12)
        axes[0, 1].set_ylabel('Count', fontsize=12)
        axes[0, 1].tick_params(axis='x', rotation=0)
        axes[0, 1].grid(axis='y', alpha=0.3)
        
        # BBox size by weather
        bbox_by_weather.T.plot(kind='bar', stacked=True, ax=axes[1, 0], color=colors)
        axes[1, 0].set_title('BBox Size Distribution by Weather (%)', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Weather Condition', fontsize=12)
        axes[1, 0].set_ylabel('Percentage (%)', fontsize=12)
        axes[1, 0].legend(title='BBox Size')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # BBox size by time of day
        bbox_by_time.T.plot(kind='bar', stacked=True, ax=axes[1, 1], color=colors)
        axes[1, 1].set_title('BBox Size Distribution by Time of Day (%)', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Time of Day', fontsize=12)
        axes[1, 1].set_ylabel('Percentage (%)', fontsize=12)
        axes[1, 1].legend(title='BBox Size')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'bbox_size_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        return bbox_size_counts, bbox_by_weather, bbox_by_time
    
    def occlusion_analysis(self):
        """Analyze occlusion patterns."""
        print("Analyzing Occlusion Patterns...")
        
        # Occlusion by time of day
        occlusion_time = self.df.groupby('timeofday')['occluded'].agg([
            ('total', 'count'),
            ('occluded_count', 'sum'),
            ('occlusion_rate', lambda x: (x.sum() / len(x) * 100))
        ]).round(2)
        
        # Occlusion by weather
        occlusion_weather = self.df.groupby('weather')['occluded'].agg([
            ('total', 'count'),
            ('occluded_count', 'sum'),
            ('occlusion_rate', lambda x: (x.sum() / len(x) * 100))
        ]).round(2)
        
        # Visualization
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Occlusion by time of day
        occlusion_time['occlusion_rate'].plot(kind='bar', ax=axes[0], color='coral')
        axes[0].set_title('Occlusion Rate by Time of Day', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Time of Day', fontsize=12)
        axes[0].set_ylabel('Occlusion Rate (%)', fontsize=12)
        axes[0].tick_params(axis='x', rotation=45)
        axes[0].grid(axis='y', alpha=0.3)
        for i, v in enumerate(occlusion_time['occlusion_rate']):
            axes[0].text(i, v + 0.5, f'{v:.1f}%', ha='center', va='bottom')
        
        # Occlusion by weather
        occlusion_weather['occlusion_rate'].plot(kind='bar', ax=axes[1], color='steelblue')
        axes[1].set_title('Occlusion Rate by Weather Condition', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Weather Condition', fontsize=12)
        axes[1].set_ylabel('Occlusion Rate (%)', fontsize=12)
        axes[1].tick_params(axis='x', rotation=45)
        axes[1].grid(axis='y', alpha=0.3)
        for i, v in enumerate(occlusion_weather['occlusion_rate']):
            axes[1].text(i, v + 0.5, f'{v:.1f}%', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'occlusion_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        return occlusion_time, occlusion_weather
    
    def identify_undersampled_conditions(self, threshold_pct=1.0):
        """Identify badly undersampled conditions."""
        print("Identifying Undersampled Conditions...")
        
        undersampled_combinations = []
        
        # Weather + Time of Day combinations
        weather_time_combo = self.df.groupby(['weather', 'timeofday']).size()
        total_samples = len(self.df)
        
        for (weather, timeofday), count in weather_time_combo.items():
            pct = (count / total_samples) * 100
            if pct < threshold_pct:
                undersampled_combinations.append({
                    'Combination Type': 'Weather + Time',
                    'Weather': weather,
                    'Time of Day': timeofday,
                    'Scene': '-',
                    'Vehicle Class': '-',
                    'Count': count,
                    'Percentage': f'{pct:.3f}%',
                    'Status': 'Severely Undersampled' if pct < 0.1 else 'Undersampled'
                })
        
        # Weather + Scene combinations
        weather_scene_combo = self.df.groupby(['weather', 'scene']).size()
        for (weather, scene), count in weather_scene_combo.items():
            pct = (count / total_samples) * 100
            if pct < threshold_pct:
                undersampled_combinations.append({
                    'Combination Type': 'Weather + Scene',
                    'Weather': weather,
                    'Time of Day': '-',
                    'Scene': scene,
                    'Vehicle Class': '-',
                    'Count': count,
                    'Percentage': f'{pct:.3f}%',
                    'Status': 'Severely Undersampled' if pct < 0.1 else 'Undersampled'
                })
        
        # Weather + Vehicle combinations
        weather_vehicle_combo = self.df.groupby(['weather', 'vehicle_class']).size()
        for (weather, vehicle), count in weather_vehicle_combo.items():
            pct = (count / total_samples) * 100
            if pct < threshold_pct:
                undersampled_combinations.append({
                    'Combination Type': 'Weather + Vehicle',
                    'Weather': weather,
                    'Time of Day': '-',
                    'Scene': '-',
                    'Vehicle Class': vehicle,
                    'Count': count,
                    'Percentage': f'{pct:.3f}%',
                    'Status': 'Severely Undersampled' if pct < 0.1 else 'Undersampled'
                })
        
        undersampled_df = pd.DataFrame(undersampled_combinations)
        undersampled_df = undersampled_df.sort_values('Count')
        
        return undersampled_df
    
    def generate_summary_statistics(self):
        """Generate comprehensive summary statistics."""
        print("Generating Summary Statistics...")
        
        summary_stats = []
        
        # Overall statistics
        summary_stats.append({
            'Category': 'Dataset Overview',
            'Metric': 'Total Images',
            'Value': self.df['image_name'].nunique(),
            'Details': ''
        })
        summary_stats.append({
            'Category': 'Dataset Overview',
            'Metric': 'Total Vehicle BBoxes',
            'Value': len(self.df),
            'Details': ''
        })
        summary_stats.append({
            'Category': 'Dataset Overview',
            'Metric': 'Avg BBoxes per Image',
            'Value': f"{len(self.df) / self.df['image_name'].nunique():.2f}",
            'Details': ''
        })
        
        # Weather distribution
        for weather, count in self.df['weather'].value_counts().items():
            img_count = self.df[self.df['weather']==weather]['image_name'].nunique()
            pct = (count / len(self.df)) * 100
            summary_stats.append({
                'Category': 'Weather Distribution',
                'Metric': weather,
                'Value': count,
                'Details': f'{img_count} images ({pct:.2f}%)'
            })
        
        # Time of Day distribution
        for timeofday, count in self.df['timeofday'].value_counts().items():
            pct = (count / len(self.df)) * 100
            summary_stats.append({
                'Category': 'Time of Day Distribution',
                'Metric': timeofday,
                'Value': count,
                'Details': f'{pct:.2f}%'
            })
        
        # Vehicle distribution
        for vehicle, count in self.df['vehicle_class'].value_counts().items():
            pct = (count / len(self.df)) * 100
            summary_stats.append({
                'Category': 'Vehicle Distribution',
                'Metric': vehicle,
                'Value': count,
                'Details': f'{pct:.2f}%'
            })
        
        # BBox size distribution
        for size, count in self.df['bbox_size'].value_counts().items():
            pct = (count / len(self.df)) * 100
            summary_stats.append({
                'Category': 'BBox Size Distribution',
                'Metric': size,
                'Value': count,
                'Details': f'{pct:.2f}%'
            })
        
        return pd.DataFrame(summary_stats)
    
    def save_excel_report(self, weather_time_ct, weather_time_pct, vehicle_counts, 
                         vehicle_by_folder, bbox_size_counts, bbox_by_weather, 
                         bbox_by_time, occlusion_time, occlusion_weather, 
                         undersampled_df, summary_stats):
        """Save all analysis to Excel."""
        print("\nGenerating Excel Report...")
        
        excel_path = self.output_dir / 'correlation_analysis_report.xlsx'
        
        with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
            # Summary
            summary_stats.to_excel(writer, sheet_name='Summary', index=False)
            
            # Weather vs Time
            weather_time_ct.to_excel(writer, sheet_name='Weather_vs_Time_Counts')
            weather_time_pct.to_excel(writer, sheet_name='Weather_vs_Time_Percent')
            
            # Vehicle distribution
            vehicle_summary = pd.DataFrame({
                'Vehicle Class': vehicle_counts.index,
                'Count': vehicle_counts.values,
                'Percentage': [(c/vehicle_counts.sum()*100) for c in vehicle_counts.values]
            })
            vehicle_summary.to_excel(writer, sheet_name='Vehicle_Distribution', index=False)
            vehicle_by_folder.to_excel(writer, sheet_name='Vehicle_by_Folder')
            
            # BBox size
            bbox_summary = pd.DataFrame({
                'BBox Size': bbox_size_counts.index,
                'Count': bbox_size_counts.values,
                'Percentage': [(c/bbox_size_counts.sum()*100) for c in bbox_size_counts.values]
            })
            bbox_summary.to_excel(writer, sheet_name='BBox_Distribution', index=False)
            bbox_by_weather.to_excel(writer, sheet_name='BBox_by_Weather')
            bbox_by_time.to_excel(writer, sheet_name='BBox_by_Time')
            
            # Occlusion
            occlusion_time.to_excel(writer, sheet_name='Occlusion_by_Time')
            occlusion_weather.to_excel(writer, sheet_name='Occlusion_by_Weather')
            
            # Undersampled
            if not undersampled_df.empty:
                undersampled_df.to_excel(writer, sheet_name='Undersampled_Conditions', index=False)
        
        print(f"✓ Excel report saved: {excel_path}")
    
    def run_complete_analysis(self):
        """Run complete correlation analysis."""
        print("\n" + "="*60)
        print("STARTING COMPREHENSIVE CORRELATION ANALYSIS")
        print("="*60 + "\n")
        
        # Load data
        thresholds = self.load_all_data()
        
        # Run analyses
        weather_time_ct, weather_time_pct = self.weather_vs_timeofday_analysis()
        vehicle_counts, vehicle_pct, vehicle_by_folder = self.vehicle_distribution_analysis()
        bbox_size_counts, bbox_by_weather, bbox_by_time = self.bbox_size_analysis()
        occlusion_time, occlusion_weather = self.occlusion_analysis()
        undersampled_df = self.identify_undersampled_conditions(threshold_pct=1.0)
        summary_stats = self.generate_summary_statistics()
        
        # Save Excel report
        self.save_excel_report(
            weather_time_ct, weather_time_pct, vehicle_counts, vehicle_by_folder,
            bbox_size_counts, bbox_by_weather, bbox_by_time, occlusion_time,
            occlusion_weather, undersampled_df, summary_stats
        )
        
        print("\n" + "="*60)
        print("ANALYSIS COMPLETE!")
        print("="*60)
        print(f"\nOutput directory: {self.output_dir.absolute()}")
        print("\nGenerated files:")
        print("  ✓ correlation_analysis_report.xlsx")
        print("  ✓ weather_vs_timeofday.png")
        print("  ✓ vehicle_distribution.png")
        print("  ✓ bbox_size_distribution.png")
        print("  ✓ occlusion_analysis.png")
        
        # Print key insights
        print("\n" + "="*60)
        print("KEY INSIGHTS")
        print("="*60)
        
        print(f"\n1. WEATHER DISTRIBUTION:")
        print(f"   Most common: {self.df['weather'].value_counts().index[0]} "
              f"({self.df['weather'].value_counts().values[0]} samples)")
        print(f"   Least common: {self.df['weather'].value_counts().index[-1]} "
              f"({self.df['weather'].value_counts().values[-1]} samples)")
        
        print(f"\n2. VEHICLE DISTRIBUTION:")
        for vehicle, count in vehicle_counts.head(3).items():
            print(f"   {vehicle}: {count} ({vehicle_pct[vehicle]:.1f}%)")
        
        print(f"\n3. OCCLUSION RATES:")
        for timeofday, rate in occlusion_time['occlusion_rate'].items():
            print(f"   {timeofday}: {rate:.2f}%")
        
        print(f"\n4. UNDERSAMPLED CONDITIONS:")
        print(f"   Found {len(undersampled_df)} undersampled combinations (<1% of dataset)")
        if len(undersampled_df) > 0:
            print(f"   Most critical: {undersampled_df.iloc[0]['Combination Type']} - "
                  f"{undersampled_df.iloc[0]['Count']} samples")
        
        print("\n" + "="*60 + "\n")


def main():
    """Main execution function."""
    base_path = Path(__file__).parent / 'bdd100k_labels' / '100k'
    
    if not base_path.exists():
        print(f"Error: Path {base_path} does not exist!")
        return
    
    analyzer = BDD100KCorrelationAnalyzer(base_path)
    analyzer.run_complete_analysis()


if __name__ == "__main__":
    main()
