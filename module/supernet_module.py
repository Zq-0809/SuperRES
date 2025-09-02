# -*- coding: utf-8 -*-
"""
Created on Wed May 28 11:38:15 2025

@author: zhouyc
"""
import copy
import math
import lightning as L
import torch
import torch.nn as nn
from torch.optim import lr_scheduler
from piqa import SSIM, PSNR
from core.supernet import create_supernet
from einops import rearrange

class SuperModule(L.LightningModule):
    def __init__(self, args, **kwargs):
        super(SuperModule, self).__init__()
        self.args = args
        
        kwp = {'mlla_enable': not args.mlla_disable,
               'fft_enable': not args.fft_disable,
               'gate_enable': not args.gate_disable}
        #----------------
        dargs = copy.deepcopy(args)
        dargs.upscale_factor = 2
        #----------------
        self.model = create_supernet(dargs, **kwp)
        
        self.ssim_loss_weight = self.args.ssim_loss
        if self.ssim_loss_weight is not None:
            self.ssim_loss = SSIM(n_channels=args.in_channels, 
                                  value_range=args.value_range)
            
        self.l1_criterion = nn.L1Loss()
        self.ssim = SSIM(n_channels=args.in_channels, 
                         value_range=args.value_range)
        self.psnr = PSNR(value_range=args.value_range)
        
        self.save_hyperparameters() # write hyperparams into a file
        
        return
    
    # OVERLOAD: the forward pass of the lightning model
    def forward(self, image):
        outputs = self.model(image)
        return outputs
    
    # OVERLOAD: configure the optimizer 
    def configure_optimizers(self):
        param_dicts = [{"params": [p for _, p in self.named_parameters() if p.requires_grad]},]
        
        if self.args.optimizer.lower() == 'sgd':
            optimizer = torch.optim.SGD(
                param_dicts, #self.parameters(),
                lr=self.args.lr,
                weight_decay=self.args.weight_decay,
                momentum=self.args.momentum)
        elif self.args.optimizer.lower() == 'adamw':
            optimizer = torch.optim.AdamW(
                param_dicts, #self.parameters(),
                lr=self.args.lr,
                weight_decay=self.args.weight_decay)
        elif self.args.optimizer.lower() == 'adam':
            optimizer = torch.optim.Adam(
                param_dicts, #self.parameters(), 
                lr=self.args.lr,
                weight_decay=self.args.weight_decay)
        else:
            raise ValueError(f'Optimizer {self.optimizer} has not been added to "configure_optimizers()"')
            
        if self.args.lr_sched.lower() == 'multistep':
            scheduler = lr_scheduler.MultiStepLR(
                optimizer, 
                milestones=self.args.milestones, 
                gamma=self.args.gamma
                )
        elif self.args.lr_sched.lower() == 'step' or self.args.lr_sched.lower() == 'steplr':
            scheduler = lr_scheduler.StepLR(
                optimizer, 
                step_size=self.args.step_size,
                gamma=self.args.gamma
                )
        elif self.args.lr_sched.lower() == 'cosine':
            scheduler = lr_scheduler.CosineAnnealingLR(
                optimizer, 
                self.args.T_max
                )
        elif self.args.lr_sched.lower() == 'linear':
            scheduler = lr_scheduler.LinearLR(
                optimizer, 
                start_factor=self.args.start_factor, 
                end_factor=self.args.end_factor,
                total_iters=self.args.total_iters
                )
        elif self.args.lr_sched.lower() == 'onecycle':
            scheduler = lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=self.args.lr,
                total_steps=self.args.num_steps+100,
                pct_start=self.args.pct_start,
                cycle_momentum=self.args.cycle_momentum,
                anneal_strategy=self.args.anneal_strategy,
                )
        return [optimizer], [{'scheduler':scheduler, 'interval': self.args.lr_update_interval}]
    
    def metric_function(self, predicts, labels, work=None):
        predicts = torch.clamp(predicts, 0.0, self.args.value_range)
        predicts = torch.where(torch.isnan(predicts), torch.tensor(0), predicts)
        
        ssim = self.ssim(predicts, labels)
        ssim = ssim.item()
        psnr = self.psnr(predicts, labels)
        psnr = psnr.item()
        
        outputs = {'PSNR' if work is None else work + '/' + 'PSNR': psnr, 
                   'SSIM' if work is None else work + '/' + 'SSIM': ssim }
        
        return outputs
    
    def loss_function(self, predicts, labels):
        # loss
        loss = self.l1_criterion(predicts, labels)
        
        if self.ssim_loss_weight is not None:
            #predicts = torch.clamp(predicts, 0.0, self.args.value_range)
            predicts = torch.where(torch.isnan(predicts), torch.tensor(0), predicts)
            ssim = self.ssim_loss(predicts, labels)
            loss = (1. - self.ssim_loss_weight) * loss + self.ssim_loss_weight * (1. - ssim)
            
        return loss
    
    # OVERLOAD: This is the training step that's executed at each iteration
    def training_step(self, batch, batch_idx):
        image, label4 = batch
        label2 = nn.functional.interpolate(label4, scale_factor=0.5, mode='bilinear') 
        
        predicts = self(image)
        predicts = torch.clamp(predicts, 0.0, self.args.value_range)
        loss2 = self.loss_function(predicts, label2)
        
        image2 = rearrange(label2, 'b c (p1 h) (p2 w) -> (b p1 p2) c h w', p1=2, p2=2)
        predicts = predicts.detach().clone()
        image = rearrange(predicts, 'b c (p1 h) (p2 w) -> (b p1 p2) c h w', p1=2, p2=2)
        image = torch.cat((image2, image), dim=0)
        predicts = self(image)
        predicts = rearrange(predicts, '(b p1 p2) c h w -> b c (p1 h) (p2 w)', p1=2, p2=2)
        predicts = torch.clamp(predicts, 0.0, self.args.value_range)
        label = torch.cat((label4, label4), dim=0)
        loss4 = self.loss_function(predicts, label)
        
        loss = 0.6 * loss2 + 0.4 * loss4
        _, predict = torch.chunk(predicts, 2)
        metrics = self.metric_function(predict, label4)
        metrics.update({'loss': loss})
        
        self.log_dict(metrics, on_step=True, prog_bar=True, logger=True)
        
        return {'loss': loss}
    
    # OVERLOAD: 
    def validation_step(self, batch, batch_idx, dataloader_idx=None):
        image, label = batch
        
        iters = int(math.log2(self.args.upscale_factor))
        for i in range(iters):
            predict = self(image)
            image = torch.clamp(predict, 0.0, self.args.value_range)
            #image = torch.where(torch.isnan(image), torch.tensor(0), image)
            image = rearrange(predict, 'b c (p1 h) (p2 w) -> (b p1 p2) c h w', p1=2, p2=2)
        predict = rearrange(predict, '(b p1 p2) c h w -> b c (p1 h) (p2 w)', p1=2, p2=2)   
        
        metric = self.metric_function(predict, label, 'val')
        self.val_outputs.append(metric)
        
        return
    
    def on_validation_epoch_start(self):
        self.val_outputs = []
        return
    
    def on_validation_epoch_end(self):
        if len(self.val_outputs) > 0:
            first = self.val_outputs[0]
            for i in range(1, len(self.val_outputs)):
                item = self.val_outputs[i]
                for key in item:
                    first[key] += item[key]
            metric = dict()
            for key in first:
                metric[key] = first[key] / len(self.val_outputs)
            self.log_dict(metric, prog_bar=True, logger=True)
        self.val_outputs = []
        
        return
    
    # OVERLOAD: 
    def test_step(self, batch, batch_idx, dataloader_idx=0):
        image, label = batch
        
        iters = int(math.log2(self.args.upscale_factor))
        for i in range(iters):
            predict = self(image)
            image = torch.clamp(predict, 0.0, self.args.value_range)
            image = torch.where(torch.isnan(image), torch.tensor(0), image)
            image = rearrange(predict, 'b c (p1 h) (p2 w) -> (b p1 p2) c h w', p1=2, p2=2)
        predict = rearrange(predict, '(b p1 p2) c h w -> b c (p1 h) (p2 w)', p1=2, p2=2)    
        metric = self.metric_function(predict, label, 'test')
        self.log_dict(metric, logger=True, prog_bar=True)
        self.test_outputs.append(metric)
        
        return
    
    def on_test_epoch_start(self):
        self.test_outputs = []
        return
    
    def on_test_epoch_end(self):
        if len(self.test_outputs) > 0:
            first = self.test_outputs[0]
            for i in range(1, len(self.test_outputs)):
                item = self.test_outputs[i]
                for key in item:
                    first[key] += item[key]
            metric = dict()
            for key in first:
                metric[key] = first[key] / len(self.test_outputs)
            self.log_dict(metric, prog_bar=True, logger=True)
        self.test_outputs = []
        
        return
    
    # OVERLOAD
    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        factor = self.args.upscale_factor
        
        patch = batch['patch']
        pad = batch['pad']
        file = batch['file']
        full_size = batch['full_size']
        pos = batch['pos']
        
        predict = self(patch)
        predict = predict * 255.0
        predict = predict.clip(0, 255).to(torch.uint8)
        pad = pad * factor
        full_size = full_size * factor
        pos = pos * factor
        
        output = {'patch': predict.cpu().numpy(),
                  'pad': pad.cpu().numpy(),
                  'file': file,
                  'full_size': full_size.cpu().numpy(),
                  'pos': pos.cpu().numpy()
                  }
        
        return output
    