# -*- coding: utf-8 -*-
"""
Created on Sat Aug  2 17:13:20 2025

@author: zhouy
"""

# -*- coding: utf-8 -*-
"""
Created on Thu Jul 31 21:43:18 2025

@author: zhouy
"""

import os
from glob import glob
from PIL import Image
Image.MAX_IMAGE_PIXELS = None

def split_png(input_path, 
              output_dir, 
              rows, 
              cols):
    """
    将单个PNG图像分割成指定行数和列数的网格
    
    Args:
        input_path (str): 输入图像路径
        output_dir (str): 输出目录
        rows (int): 分割的行数
        cols (int): 分割的列数
    """
    os.makedirs(output_dir, exist_ok=True)
    
    with Image.open(input_path) as src:
        width, height = src.size
        
        # 计算每个图块的宽度和高度
        tile_width = width // cols
        tile_height = height // rows
        
        filename_prefix = os.path.splitext(os.path.basename(input_path))[0]
        
        for row in range(rows):
            for col in range(cols):
                # 计算当前图块的边界
                left = col * tile_width
                upper = row * tile_height
                right = left + tile_width
                lower = upper + tile_height
                
                # 处理最后一列/行可能超出边界的情况
                if col == cols - 1:
                    right = width
                if row == rows - 1:
                    lower = height
                
                tile = src.crop((left, upper, right, lower))
                tile_width_actual = right - left
                tile_height_actual = lower - upper

                output_path = os.path.join(
                    output_dir,
                    f"{filename_prefix}_R{row}_C{col}.png"
                )

                tile.save(output_path)
                print(f"Saved: {output_path} ({tile_width_actual}x{tile_height_actual})")
    return

def batch_process_png_directory(input_dir, 
                                output_dir, 
                                rows,
                                cols,
                                pattern="*.png"):
    """
    批量处理目录中的所有PNG图像
    
    Args:
        input_dir (str): 输入目录
        output_dir (str): 输出目录
        rows (int): 分割的行数
        cols (int): 分割的列数
        pattern (str): 文件匹配模式
    """
    os.makedirs(output_dir, exist_ok=True)
    input_files = glob(os.path.join(input_dir, pattern))
    
    for input_path in input_files:
        print(f"\nProcessing: {os.path.basename(input_path)}")
        split_png(input_path, output_dir, rows, cols)
    return

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Split PNG images into tiles by rows and columns')
    parser.add_argument('--input-dir', type=str, required=False,
                        default=r'..\..\..\datasets\segment\AWSD2025\testing\annotations')
    parser.add_argument('--output-dir', type=str, required=False,
                        default=r'..\..\..\datasets\segment\AWSD2025\testing\annotations')
    parser.add_argument('--rows', type=int, required=False, default=4,
                        help='Number of rows to split the image into')
    parser.add_argument('--cols', type=int, required=False, default=4,
                        help='Number of columns to split the image into')
    parser.add_argument('--pattern', type=str, default="*.png")
    
    args = parser.parse_args()
    
    if os.path.isfile(args.input_dir):
        split_png(
            input_path=args.input_dir,
            output_dir=args.output_dir,
            rows=args.rows,
            cols=args.cols
        )
    elif os.path.isdir(args.input_dir):
        batch_process_png_directory(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            rows=args.rows,
            cols=args.cols,
            pattern=args.pattern
        )
        
    print('Done.')