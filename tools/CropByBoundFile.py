# -*- coding: utf-8 -*-
"""
Created on Sat Aug  2 18:02:15 2025

@author: zhouy
"""

import rasterio
from rasterio.windows import from_bounds
import os
from glob import glob

def crop_by_bound(multi_band_file,
                 crop_bound_file,
                 output_file):

    with rasterio.open(crop_bound_file) as src:
        b_bounds = src.bounds
        b_crs = src.crs
    
    with rasterio.open(multi_band_file) as src:
        window = from_bounds(
            left=b_bounds.left,
            bottom=b_bounds.bottom,
            right=b_bounds.right,
            top=b_bounds.top,
            transform=src.transform
        )
        
        data = src.read(window=window)
        new_transform = src.window_transform(window)
        
        meta = src.meta.copy()
        meta.update({
            'height': window.height,
            'width': window.width,
            'transform': new_transform,
            'crs': b_crs
        })
        
    with rasterio.open(output_file, 'w', **meta) as dst:
        dst.write(data)
    
    print(f"Success, saved to: {output_file}")
    print(f"Original resolution maintained: "
          f"X={abs(meta['transform'].a)}, Y={abs(meta['transform'].e)}")
    
    return

def crop(multi_band_file, crop_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    geotiff_files = sorted(glob(os.path.join(crop_dir, '*.tif')))
    for crop_file in geotiff_files:
        _, fname = os.path.split(crop_file)
        output_path = os.path.join(output_dir, fname)
        crop_by_bound(multi_band_file, crop_file, output_path)
        
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Merge bands')
    parser.add_argument('--crop-dir', type=str, 
                        default=r'D:\Data\ZHG\DD3')
    parser.add_argument('--multiband', type=str,
                        default=r'D:\Data\ZHG\dd6.tif')
    parser.add_argument('--output-dir', type=str,
                        default=r'D:\Data\ZHG\DD_MS6')
    args = parser.parse_args()
    
    crop_dir = args.crop_dir
    output_dir = args.output_dir
    multiband_file = args.multiband
    
    crop(multiband_file, crop_dir, output_dir)
    