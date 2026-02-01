import json
import os
from pathlib import Path
from collections import defaultdict
import pandas as pd
import numpy as np
from tqdm import tqdm
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter


class BDD100KDataSummarizer:
    """Analyzes BDD100K dataset and generates comprehensive Excel reports."""
    
    VEHICLE_CLASSES = ['car', 'truck', 'bus', 'train', 'motor', 'bike']
    
    def __init__(self, base_path):
        self.base_path = Path(base_path)
        self.data = []
        self.bbox_areas = []
        self.thresholds = {}
        
    def calculate_bbox_area(self, box2d):
        """Calculate bounding box area."""
        width = box2d['x2'] - box2d['x1']
        height = box2d['y2'] - box2d['y1']
        return width * height
    
    def classify_bbox_size(self, area):
        """Classify bounding box size based on COCO-style fixed thresholds."""
        if area < 1024:  # < 32x32
            return 'small'
        elif area < 9216:  # < 96x96
            return 'medium'
        else:
            return 'large'
    
    def process_json_file(self, json_path):
        """Extract relevant information from a single JSON file."""
        try:
            with open(json_path, 'r') as f:
                data = json.load(f)
            
            # Extract metadata
            attributes = data.get('attributes', {})
            weather = attributes.get('weather', 'unknown')
            timeofday = attributes.get('timeofday', 'unknown')
            scene = attributes.get('scene', 'unknown')
            
            # Extract vehicle objects
            frames = data.get('frames', [])
            for frame in frames:
                objects = frame.get('objects', [])
                for obj in objects:
                    category = obj.get('category', '')
                    if category in self.VEHICLE_CLASSES:
                        box2d = obj.get('box2d', {})
                        if box2d:
                            area = self.calculate_bbox_area(box2d)
                            self.bbox_areas.append(area)
                            
                            self.data.append({
                                'image_name': data.get('name', ''),
                                'weather': weather,
                                'timeofday': timeofday,
                                'scene': scene,
                                'vehicle_class': category,
                                'bbox_area': area,
                                'occluded': obj.get('attributes', {}).get('occluded', False)
                            })
            
            return True
        except Exception as e:
            print(f"Error processing {json_path}: {e}")
            return False
    
    def calculate_dynamic_thresholds(self):
        """Display fixed COCO-style thresholds and classify bounding boxes."""
        if not self.bbox_areas:
            print("No bounding box areas found!")
            return
        
        # Use fixed COCO-style thresholds
        self.thresholds['small_threshold'] = 1024  # 32x32
        self.thresholds['large_threshold'] = 9216  # 96x96
        
        print(f"\n{'='*60}")
        print("COCO-Style Fixed Bounding Box Size Thresholds:")
        print(f"{'='*60}")
        print(f"Small (S):  area < 32² = 1,024 pixels²")
        print(f"Medium (M): 1,024 ≤ area < 96² = 9,216 pixels²")
        print(f"Large (L):  area ≥ 9,216 pixels²")
        print(f"{'='*60}\n")
        
        # Add size classification to data
        for item in self.data:
            item['bbox_size'] = self.classify_bbox_size(item['bbox_area'])
    
    def process_folder(self, folder_name):
        """Process all JSON files in a folder."""
        folder_path = self.base_path / folder_name
        json_files = list(folder_path.glob('*.json'))
        
        print(f"\nProcessing {folder_name} folder...")
        print(f"Found {len(json_files)} JSON files")
        
        # Reset data for this folder
        self.data = []
        self.bbox_areas = []
        
        for json_file in tqdm(json_files, desc=f"Reading {folder_name}"):
            self.process_json_file(json_file)
        
        print(f"Processed {len(json_files)} files")
        print(f"Extracted {len(self.data)} vehicle bounding boxes")
        
        # Calculate thresholds after processing all files
        self.calculate_dynamic_thresholds()
        
        return pd.DataFrame(self.data)
    
    def create_summary_statistics(self, df, weather_condition):
        """Create detailed summary statistics for a weather condition."""
        summary_data = []
        
        # Get unique combinations
        for timeofday in df['timeofday'].unique():
            for scene in df['scene'].unique():
                for vehicle_class in self.VEHICLE_CLASSES:
                    # Filter data
                    mask = (
                        (df['timeofday'] == timeofday) &
                        (df['scene'] == scene) &
                        (df['vehicle_class'] == vehicle_class)
                    )
                    filtered_df = df[mask]
                    
                    if len(filtered_df) > 0:
                        # Count by bbox size
                        size_counts = filtered_df['bbox_size'].value_counts()
                        
                        summary_data.append({
                            'Weather': weather_condition,
                            'Time of Day': timeofday,
                            'Location (Scene)': scene,
                            'Vehicle Class': vehicle_class,
                            'Total Bounding Boxes': len(filtered_df),
                            'Small BBoxes': size_counts.get('small', 0),
                            'Medium BBoxes': size_counts.get('medium', 0),
                            'Large BBoxes': size_counts.get('large', 0),
                            'Avg BBox Area': f"{filtered_df['bbox_area'].mean():.2f}",
                            'Occluded Count': filtered_df['occluded'].sum(),
                            'Unique Images': filtered_df['image_name'].nunique()
                        })
        
        return pd.DataFrame(summary_data)
    
    def create_overview_sheet(self, df):
        """Create an overview sheet with high-level statistics."""
        overview_data = []
        
        # Overall statistics
        overview_data.append({
            'Metric': 'Total Images',
            'Value': df['image_name'].nunique()
        })
        overview_data.append({
            'Metric': 'Total Vehicle Bounding Boxes',
            'Value': len(df)
        })
        
        # Weather distribution
        overview_data.append({'Metric': '', 'Value': ''})
        overview_data.append({'Metric': '=== Weather Distribution ===', 'Value': ''})
        for weather, count in df.groupby('weather')['image_name'].nunique().items():
            overview_data.append({
                'Metric': f"  {weather}",
                'Value': count
            })
        
        # Time of day distribution
        overview_data.append({'Metric': '', 'Value': ''})
        overview_data.append({'Metric': '=== Time of Day Distribution ===', 'Value': ''})
        for timeofday, count in df.groupby('timeofday')['image_name'].nunique().items():
            overview_data.append({
                'Metric': f"  {timeofday}",
                'Value': count
            })
        
        # Vehicle class distribution
        overview_data.append({'Metric': '', 'Value': ''})
        overview_data.append({'Metric': '=== Vehicle Class Distribution ===', 'Value': ''})
        for vehicle_class, count in df['vehicle_class'].value_counts().items():
            overview_data.append({
                'Metric': f"  {vehicle_class}",
                'Value': count
            })
        
        # BBox size distribution
        overview_data.append({'Metric': '', 'Value': ''})
        overview_data.append({'Metric': '=== BBox Size Distribution ===', 'Value': ''})
        for size, count in df['bbox_size'].value_counts().items():
            overview_data.append({
                'Metric': f"  {size}",
                'Value': count
            })
        
        # Threshold info
        overview_data.append({'Metric': '', 'Value': ''})
        overview_data.append({'Metric': '=== BBox Size Thresholds (COCO-style) ===', 'Value': ''})
        overview_data.append({
            'Metric': '  Small (S): < 32×32',
            'Value': '< 1,024 pixels²'
        })
        overview_data.append({
            'Metric': '  Medium (M): 32×32 to 96×96',
            'Value': '1,024 - 9,216 pixels²'
        })
        overview_data.append({
            'Metric': '  Large (L): ≥ 96×96',
            'Value': '≥ 9,216 pixels²'
        })
        
        return pd.DataFrame(overview_data)
    
    def format_excel_sheet(self, worksheet, is_overview=False):
        """Apply formatting to Excel worksheet."""
        # Header formatting
        header_fill = PatternFill(start_color='366092', end_color='366092', fill_type='solid')
        header_font = Font(bold=True, color='FFFFFF', size=11)
        
        for cell in worksheet[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal='center', vertical='center')
        
        # Auto-adjust column widths
        for column in worksheet.columns:
            max_length = 0
            column_letter = get_column_letter(column[0].column)
            
            for cell in column:
                try:
                    if len(str(cell.value)) > max_length:
                        max_length = len(str(cell.value))
                except:
                    pass
            
            adjusted_width = min(max_length + 2, 50)
            worksheet.column_dimensions[column_letter].width = adjusted_width
        
        # Freeze top row
        worksheet.freeze_panes = 'A2'
    
    def generate_excel_report(self, df, output_filename):
        """Generate comprehensive Excel report with multiple sheets."""
        print(f"\nGenerating Excel report: {output_filename}")
        
        with pd.ExcelWriter(output_filename, engine='openpyxl') as writer:
            # Overview sheet
            overview_df = self.create_overview_sheet(df)
            overview_df.to_excel(writer, sheet_name='Overview', index=False)
            
            # Weather-wise detailed sheets
            weather_conditions = sorted(df['weather'].unique())
            
            for weather in weather_conditions:
                weather_df = df[df['weather'] == weather]
                summary_df = self.create_summary_statistics(weather_df, weather)
                
                if not summary_df.empty:
                    sheet_name = f"{weather.replace('/', '_')[:31]}"  # Excel sheet name limit
                    summary_df.to_excel(writer, sheet_name=sheet_name, index=False)
            
            # All data combined sheet (sample)
            sample_df = df.head(1000)[['weather', 'timeofday', 'scene', 'vehicle_class', 
                                       'bbox_size', 'bbox_area', 'occluded']]
            sample_df.to_excel(writer, sheet_name='Sample_Data', index=False)
        
        # Apply formatting
        workbook = openpyxl.load_workbook(output_filename)
        for sheet_name in workbook.sheetnames:
            worksheet = workbook[sheet_name]
            self.format_excel_sheet(worksheet, is_overview=(sheet_name == 'Overview'))
        
        workbook.save(output_filename)
        print(f"✓ Report saved: {output_filename}")
    
    def analyze_folder(self, folder_name):
        """Complete analysis pipeline for a folder."""
        print(f"\n{'='*60}")
        print(f"ANALYZING {folder_name.upper()} FOLDER")
        print(f"{'='*60}")
        
        # Process folder
        df = self.process_folder(folder_name)
        
        if df.empty:
            print(f"No data found in {folder_name} folder!")
            return
        
        # Generate report
        output_file = self.base_path / f"bdd100k_{folder_name}_analysis.xlsx"
        self.generate_excel_report(df, str(output_file))
        
        # Print summary
        print(f"\n{'='*60}")
        print(f"SUMMARY FOR {folder_name.upper()}:")
        print(f"{'='*60}")
        print(f"Total Images: {df['image_name'].nunique()}")
        print(f"Total Vehicle Bounding Boxes: {len(df)}")
        print(f"\nWeather Conditions:")
        for weather, count in df['weather'].value_counts().items():
            img_count = df[df['weather'] == weather]['image_name'].nunique()
            print(f"  {weather}: {img_count} images, {count} bboxes")
        print(f"{'='*60}\n")


def main():
    """Main execution function."""
    # Set base path
    base_path = Path(__file__).parent / 'bdd100k_labels' / '100k'
    
    if not base_path.exists():
        print(f"Error: Path {base_path} does not exist!")
        return
    
    # Create summarizer
    summarizer = BDD100KDataSummarizer(base_path)
    
    # Analyze each folder
    folders = ['train', 'val', 'test']
    
    for folder in folders:
        folder_path = base_path / folder
        if folder_path.exists():
            summarizer.analyze_folder(folder)
        else:
            print(f"Warning: Folder {folder} not found at {folder_path}")
    
    print("\n" + "="*60)
    print("ALL ANALYSES COMPLETE!")
    print("="*60)
    print("\nGenerated files:")
    for folder in folders:
        output_file = base_path.parent.parent / f"bdd100k_{folder}_analysis.xlsx"
        if output_file.exists():
            print(f"  ✓ {output_file}")


if __name__ == "__main__":
    main()
