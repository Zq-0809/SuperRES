# -*- coding: utf-8 -*-
"""
Created on Sat Aug  2 14:23:11 2025

@author: zhouy
"""

import numpy as np
from osgeo import gdal, ogr, osr
import os
import cv2

def apply_georeference_to_raster(segmentation_array, 
                                 reference_raster, 
                                 output_raster):
    """
    Transfer geospatial reference and affine transformation from the 
    reference image to the segmentation outputs
    
    Args:
    segmentation_raster
    reference_raster
    output_raster
    """
    
    # Access georeferencing information from the reference image
    ref_ds = gdal.Open(reference_raster, gdal.GA_ReadOnly)
    if ref_ds is None:
        raise RuntimeError(f"Failed to open reference raster: {reference_raster}")
    srs = ref_ds.GetSpatialRef()
    if srs is None:
        print(f'{reference_raster} has no Spatial Refference.')
        return None
    
    geotransform = ref_ds.GetGeoTransform()
    projection = ref_ds.GetProjection()
    x_size = ref_ds.RasterXSize
    y_size = ref_ds.RasterYSize
    
    # Open segmentation
    if (segmentation_array.shape[0] != y_size) or (segmentation_array.shape[1] != x_size):
        ref_ds = None
        raise RuntimeError(f"Array shape {segmentation_array.shape} does not match reference raster dimensions ({x_size}, {y_size}).")
        
    # Create output raster
    driver = gdal.GetDriverByName('GTiff')
    out_ds = driver.Create(
        output_raster, 
        x_size, 
        y_size, 
        1,
        gdal.GDT_Byte
    )
    
    if out_ds is None:
        ref_ds = None
        raise RuntimeError(f"Can not create output raster: {output_raster}")
    
    # Set CRS
    out_ds.SetGeoTransform(geotransform)
    out_ds.SetProjection(projection)
    
    # Copy data
    out_band = out_ds.GetRasterBand(1)
    out_band.WriteArray(segmentation_array)
    out_band.FlushCache()
    
    # Free
    ref_ds = None
    out_ds = None
    
    return output_raster

def transfer_crs(segmentation_raster, reference_raster, output_raster):
    segment_mask = cv2.imread(segmentation_raster, cv2.IMREAD_UNCHANGED)
    output_dir = apply_georeference_to_raster(segment_mask, 
                                 reference_raster, output_raster)
    
    return

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Transfer CRS to mask')
    
    parser.add_argument('--geotiff-dir', 
                        type=str, 
                        default=r'D:\Data\ZHG\PJ_RGB.tif')
    parser.add_argument('--mask-dir', 
                        type=str, 
                        default=r'D:\Data\ZHG\PJ_MASK.png')
    parser.add_argument('--output-dir', 
                        type=str,
                        default=r'D:\Data\ZHG\PJ_Label.tif')
    
    args = parser.parse_args()
    
    geotiff_dir = args.geotiff_dir
    mask_dir = args.mask_dir
    output_dir = args.output_dir
    
    transfer_crs(mask_dir, geotiff_dir, output_dir)