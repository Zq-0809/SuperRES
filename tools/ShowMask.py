# -*- coding: utf-8 -*-
"""
Created on Sat Aug  2 16:18:42 2025

@author: zhouy
"""
import cv2
import os
import numpy as np

def show_mask(image_file, mask_file, outpath):
    palette = [[0, 0, 0],   #background (RED, GREEN, BLUE)
               [255, 255, 0], #
               [0, 255, 0], #
               [186, 85, 211]
               ]
    palette = np.array(palette, dtype=np.uint8)
    alpha = 0.3
    _, fname = os.path.split(mask_file)
    fn = os.path.splitext(fname)[0]
    
    image = cv2.imread(image_file)
    label = cv2.imread(mask_file, cv2.IMREAD_UNCHANGED)
    
    path = os.path.join(outpath, f'{fn}.png')
    cv2.imwrite(path, label.astype(np.uint8))
    
    color_mask = palette[label]
    path = os.path.join(outpath, f'{fn}-viz.png')
    cv2.imwrite(path, color_mask[:,:,::-1]) # RGB==>BGR
    
    overlayed = (image * (1 - alpha) + color_mask * alpha).astype(np.uint8)
    path = os.path.join(outpath, f'{fn}-overlap.jpg')
    cv2.imwrite(path, overlayed[:,:,::-1]) # RGB==>BGR
    
    return
    


def batch_process_directory(geotiff_dir, 
                            mask_dir,
                            output_dir,
                            scale=4):
    from glob import glob
    import os
    
    os.makedirs(output_dir, exist_ok=True)
    geotiff_files = sorted(glob(os.path.join(geotiff_dir, '*.tif')))
    mask_files = sorted(glob(os.path.join(mask_dir, '*.png')))
    
    for i, tiff in enumerate(geotiff_files):
        mask_file = mask_files[i]
        show_mask(tiff, mask_file, output_dir)
            
    return

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Transfer CRS')
    parser.add_argument('--geotiff-dir', 
                        type=str, 
                        default=r'..\select\img')
    parser.add_argument('--mask-dir', 
                        type=str, 
                        default=r'..\select\ann')
    parser.add_argument('--output-dir', 
                        type=str,
                        default=r'..\select\viz')
    
    args = parser.parse_args()
    
    geotiff_dir = args.geotiff_dir
    mask_dir = args.mask_dir
    output_dir = args.output_dir

    if os.path.isfile(geotiff_dir) and os.path.isfile(mask_dir):
        show_mask(geotiff_dir, mask_dir)
    elif os.path.isdir(geotiff_dir) and os.path.isdir(mask_dir):
        batch_process_directory(geotiff_dir, 
                                mask_dir,
                                output_dir)
    
    print("Done!")