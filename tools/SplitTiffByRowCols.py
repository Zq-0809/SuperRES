# -*- coding: utf-8 -*-
"""
Created on Sat Aug  2 17:04:45 2025

@author: zhouy
"""

# -*- coding: utf-8 -*-
"""
Created on Thu Jul 31 21:14:45 2025

@author: zhouy
"""

import os
import rasterio
from rasterio.windows import Window
from glob import glob

def split_geotiff(input_path, 
                  output_dir, 
                  n_cols,  # 改为列数
                  n_rows): # 改为行数
    
    os.makedirs(output_dir, exist_ok=True)
    
    with rasterio.open(input_path) as src:
        meta = src.meta.copy()
        crs = src.crs
        
        width = src.width
        height = src.height
        
        # 计算每个分块的理论宽度和高度（向下取整）
        tile_width = width // n_cols
        tile_height = height // n_rows
        
        for row in range(n_rows):
            for col in range(n_cols):
                # 计算当前分块的偏移量
                x_offset = col * tile_width
                y_offset = row * tile_height
                
                # 计算当前分块的实际宽度和高度
                win_width = tile_width
                win_height = tile_height
                
                # 处理最后一列
                if col == n_cols - 1:
                    win_width = width - x_offset
                
                # 处理最后一行
                if row == n_rows - 1:
                    win_height = height - y_offset
                
                window = Window(x_offset, y_offset, win_width, win_height)
                
                data = src.read(window=window)
                win_transform = src.window_transform(window)
                
                tile_meta = meta.copy()
                tile_meta.update({
                    'width': win_width,
                    'height': win_height,
                    'transform': win_transform
                })
                
                output_path = os.path.join(
                    output_dir,
                    f"{os.path.splitext(os.path.basename(input_path))[0]}_R{row}_C{col}.tif"
                )
                
                with rasterio.open(output_path, 'w', **tile_meta) as dst:
                    dst.write(data)
                    dst.crs = crs
                    
                print(f"{output_path} ({win_width}x{win_height})")
    return

def batch_process_directory(input_dir, 
                            output_dir, 
                            n_cols,   # 改为列数
                            n_rows,   # 改为行数
                            pattern="*.tif"):
    os.makedirs(output_dir, exist_ok=True)
    input_files = glob(os.path.join(input_dir, pattern))
    
    for input_path in input_files:
        split_geotiff(input_path, output_dir, n_cols, n_rows)
        print(input_path)
        
    return

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Split GeoTIFF into tiles')
    # 修改参数描述
    parser.add_argument('--input-dir', 
                        type=str, 
                        default=r'..\output')
    parser.add_argument('--output-dir', 
                        type=str,
                        default=r'..\output1')
    # 修改参数名称和描述
    parser.add_argument('--n-cols', type=int, default=4, 
                       help='Number of columns to split into')
    parser.add_argument('--n-rows', type=int, default=4, 
                       help='Number of rows to split into')
    args = parser.parse_args()
    
    input_dir = args.input_dir
    output_dir = args.output_dir
    
    if os.path.isfile(input_dir):
        split_geotiff(
            input_path=input_dir,
            output_dir=output_dir,
            n_cols=args.n_cols,    # 使用列数参数
            n_rows=args.n_rows      # 使用行数参数
        )
    elif os.path.isdir(input_dir):
        batch_process_directory(
            input_dir, 
            output_dir,
            n_cols=args.n_cols,    # 使用列数参数
            n_rows=args.n_rows     # 使用行数参数
        )