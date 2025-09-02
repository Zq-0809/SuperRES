# -*- coding: utf-8 -*-
"""
Enhanced raster cropping script with 10% boundary expansion - Fixed window intersection
Created on Sat Aug  2 18:02:15 2025
@author: zhouy
"""

import rasterio
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds, Window
import os
from glob import glob
import numpy as np

def expand_bounds(original_bounds, expansion_factor=0.1):
    """
    Expand bounds by a given percentage in all directions
    
    Args:
        original_bounds (tuple): (left, bottom, right, top)
        expansion_factor (float): Fraction to expand (0.1 = 10%)
    
    Returns:
        tuple: Expanded bounds (left, bottom, right, top)
    """
    left, bottom, right, top = original_bounds
    width = right - left
    height = top - bottom
    
    # Calculate expansion amounts
    x_expand = width * expansion_factor
    y_expand = height * expansion_factor
    
    # Apply expansion
    expanded_left = left - x_expand
    expanded_right = right + x_expand
    expanded_bottom = bottom - y_expand
    expanded_top = top + y_expand
    
    return expanded_left, expanded_bottom, expanded_right, expanded_top

def crop_by_bound(multi_band_file,
                 crop_bound_file,
                 output_file,
                 expansion_factor=0.1):
    """Crops a multi-band raster with expanded boundaries and fixed window intersection"""
    
    # Read boundary file properties
    with rasterio.open(crop_bound_file) as bnd_src:
        b_bounds = bnd_src.bounds
        b_crs = bnd_src.crs
    
    # Process source file with CRS handling
    with rasterio.open(multi_band_file) as src:
        # Check CRS mismatch and transform bounds if needed
        if src.crs != b_crs:
            b_bounds = transform_bounds(
                b_crs, src.crs, *b_bounds
            )
        
        # Apply boundary expansion
        expanded_bounds = expand_bounds(b_bounds, expansion_factor)
        
        # Create window in source CRS
        window = from_bounds(*expanded_bounds, transform=src.transform)
        
        # Create full image window for intersection
        full_window = Window(0, 0, src.width, src.height)
        
        # Get intersection with source image bounds
        window = window.intersection(full_window)
        
        # Validate window overlap
        if window.height <= 0 or window.width <= 0:
            print(f"No spatial overlap: {crop_bound_file}")
            return
        
        # Read data with no-data handling
        data = src.read(window=window)
        new_transform = src.window_transform(window)
        
        # Handle no-data values
        nodata = src.nodata
        meta = src.meta.copy()
        meta.update({
            'height': window.height,
            'width': window.width,
            'transform': new_transform,
            'crs': src.crs  # Maintain source CRS
        })
        if nodata is not None:
            meta.update({'nodata': nodata})
    
    # Write output
    with rasterio.open(output_file, 'w', **meta) as dst:
        dst.write(data)
    
    # Calculate expansion metrics
    orig_width = b_bounds[2] - b_bounds[0]
    orig_height = b_bounds[3] - b_bounds[1]
    new_width = expanded_bounds[2] - expanded_bounds[0]
    new_height = expanded_bounds[3] - expanded_bounds[1]
    
    print(f"Cropped: {os.path.basename(output_file)} | "
          f"Size: {window.width}x{window.height} | "
          f"Res: {abs(meta['transform'].a):.2f} | "
          f"Expanded: width +{((new_width - orig_width)/orig_width)*100:.1f}%, "
          f"height +{((new_height - orig_height)/orig_height)*100:.1f}%")
    return

def crop(multi_band_file, crop_dir, output_dir, expansion_factor=0.1):
    """Batch processing for multiple crop files with boundary expansion"""
    os.makedirs(output_dir, exist_ok=True)
    geotiff_files = sorted(glob(os.path.join(crop_dir, '*.tif')))
    
    for crop_file in geotiff_files:
        fname = os.path.basename(crop_file)
        output_path = os.path.join(output_dir, fname)
        crop_by_bound(multi_band_file, crop_file, output_path, expansion_factor)
        
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Crop raster with expanded boundaries')
    parser.add_argument('--crop-dir', type=str, 
                        default=r'D:\Data\ZHG\PJ',
                        help='Directory with boundary TIFF files')
    parser.add_argument('--multiband', type=str,
                        default=r'D:\Data\ZHG\PJ.tif',
                        help='Multi-band raster to crop')
    parser.add_argument('--output-dir', type=str,
                        default=r'D:\Data\ZHG\PJ_MS',
                        help='Output directory for cropped files')
    parser.add_argument('--expand', type=float, default=0.1,
                        help='Boundary expansion factor (0.1 = 10%%)')
    args = parser.parse_args()
    
    crop(args.multiband, args.crop_dir, args.output_dir, args.expand)