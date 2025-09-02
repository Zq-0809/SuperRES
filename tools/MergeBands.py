# -*- coding: utf-8 -*-
"""
Created on Sat Aug  2 17:25:07 2025

@author: zhouy
"""

import rasterio
from rasterio.enums import Resampling
import numpy as np
import os
from glob import glob

def merge_bands(band_files, output_path):
    with rasterio.open(band_files[0]) as src_base:
        base_profile = src_base.profile.copy()
        base_res = (src_base.transform.a, abs(src_base.transform.e))
        base_shape = (src_base.height, src_base.width)
    
    bands_data = []
    for i, file in enumerate(band_files):
        with rasterio.open(file) as src:
            current_res = (src.transform.a, abs(src.transform.e))
            
            if current_res == base_res:
                bands_data.append(src.read(1))
            else:
                data = src.read(
                    1,
                    out_shape=base_shape,  # 目标形状
                    resampling=Resampling.bilinear  # 双线性重采样
                )
                bands_data.append(data)
                
    stacked_data = np.stack(bands_data, axis=0)
    base_profile.update({
        'count': len(band_files),
        'dtype': stacked_data.dtype
    })
    with rasterio.open(output_path, 'w', **base_profile) as dst:
        dst.write(stacked_data)
        
    return

def merge(input_dir, output_path, pattern='*.tif'):
    geotiff_files = sorted(glob(os.path.join(input_dir, '*.tif')))
    print(geotiff_files)
    merge_bands(geotiff_files, output_path)
    return

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Merge bands')
    parser.add_argument('--input-dir', 
                        type=str, 
                        default=r'D:\Data\ZHG\DD')
    parser.add_argument('--output-path', type=str,
                        default=r'D:\Data\ZHG\DD.tif')
    args = parser.parse_args()
    
    input_dir = args.input_dir
    output_path = args.output_path
    
    merge(input_dir, output_path)