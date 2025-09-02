# -*- coding: utf-8 -*-
"""
Created on Sun Nov 24 19:03:09 2024

@author: zhouy
"""

import os
import lightning as L
from torch.utils.data.dataloader import DataLoader
from .datasets import build_dataset, build_val_dataset, build_predict_dataset

class SuperDataModule(L.LightningDataModule):
    def __init__(self,
                 dataset=None,
                 val_set=None,
                 test_set=None,
                 predict_set=None,
                 image_width=512,
                 image_height=512,
                 batch_size=8,
                 num_workers=4,
                 data_root='../datasets',
                 upscale_factor=4,
                 **kwargs):
        super(SuperDataModule, self).__init__()
        
        self.train_set = dataset
        self.val_set = val_set
        self.test_set = test_set
        self.predict_set = predict_set
        
        self.image_height = image_height
        self.image_width = image_width
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.data_root = data_root
        self.upscale_factor = upscale_factor
        
        # save hyperparameter with Pytorch Lightening
        self.save_hyperparameters() 
        
        self.train_loader_config = {
            'batch_size': self.batch_size,
            'num_workers': self.num_workers,
            'drop_last': True,
            'pin_memory': True,
            'shuffle': True,
            'persistent_workers': True,
            'prefetch_factor': 2}
        
        self.valid_loader_config = {
            'batch_size': self.batch_size,
            'num_workers': self.num_workers,
            'drop_last': False,
            'pin_memory': True,
            'shuffle': False,
            'persistent_workers': True}
        
        return
    
    def prepare_data(self):
        train_path = self.data_root
        if os.path.exists(train_path):
            self.train_path = train_path
        else:
            self.train_path = self.data_root
        
        val_path = self.data_root
        if os.path.exists(val_path):
            self.val_path = val_path
        else:
            self.val_path = self.data_root
            
        test_path = self.data_root
        if os.path.exists(test_path):
            self.test_path = test_path
        else:
            self.test_path = self.data_root
            
        predict_path = self.data_root
        if os.path.exists(predict_path):
            self.predict_path = predict_path
        else:
            self.predict_path = self.data_root
            
        return
    
    def setup(self, stage):
        if stage == 'fit':
            self.train_dataset = build_dataset(self.train_set, 
                self.train_path, self.image_width, self.image_height, self.upscale_factor)
            self.val_dataset = build_val_dataset(self.val_set, self.val_path, 
                self.image_width, self.image_height, self.upscale_factor)
            
        elif stage == 'validate':
            self.val_dataset = build_val_dataset(self.val_set, self.val_path, 
                self.image_width, self.image_height, self.upscale_factor)
            
        elif stage == 'test':
            self.test_dataset = build_val_dataset(self.val_set, self.val_path, 
                self.image_width, self.image_height, self.upscale_factor)
            
        elif stage == 'predict':
            self.predict_dataset = build_predict_dataset(self.val_set, self.val_path, 
                self.image_width, self.image_height)
            
        return
    
    def train_dataloader(self):
        return DataLoader(dataset=self.train_dataset,
                          **self.train_loader_config)
    
    def val_dataloader(self):
        return DataLoader(dataset=self.val_dataset,
                          **self.valid_loader_config)
    
    def test_dataloader(self):
        return DataLoader(dataset=self.test_dataset,
                          **self.valid_loader_config)
    
    def predict_dataloader(self):
        return DataLoader(self.predict_dataset,
                          **self.valid_loader_config)
    