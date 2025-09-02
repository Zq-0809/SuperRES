# -*- coding: utf-8 -*-
"""
Created on Sat Aug  2 14:58:13 2025

@author: zhouy
"""

import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling

def convert_crs(source_path, target_path, output_path):
    with rasterio.open(target_path) as target_ds:
        target_crs = target_ds.crs
    
    with rasterio.open(source_path) as src_ds:
        transform, width, height = calculate_default_transform(
            src_ds.crs, target_crs, src_ds.width, src_ds.height, *src_ds.bounds)
        
        profile = src_ds.profile
        profile.update({
            'crs': target_crs,
            'transform': transform,
            'width': width,
            'height': height
        })
        
        with rasterio.open(output_path, 'w', **profile) as dst_ds:
            for band in range(1, src_ds.count + 1):
                reproject(
                    source=rasterio.band(src_ds, band),
                    destination=rasterio.band(dst_ds, band),
                    src_transform=src_ds.transform,
                    src_crs=src_ds.crs,
                    dst_transform=transform,
                    dst_crs=target_crs,
                    resampling=Resampling.nearest)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Transform CRS')
    
    parser.add_argument('--source-file', 
                        type=str, 
                        default=r'D:\Data\ZHG\DD_Label.tif',
                        help='Path to source GeoTIFF file')
    parser.add_argument('--reference-file', 
                        type=str, 
                        default=r'D:\Data\ZHG\DD_MS.tif',
                        help='Path to reference GeoTIFF file (target CRS)')
    parser.add_argument('--output-file', 
                        type=str,
                        default=r'D:\Data\ZHG\DD_Label2.tif',
                        help='Output file path')
    
    args = parser.parse_args()
    
    source_file = args.source_file
    reference_file = args.reference_file
    output_file = args.output_file
    
    convert_crs(source_file, reference_file, output_file)