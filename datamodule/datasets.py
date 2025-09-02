import torch.utils.data as data
import torch
import torch.nn.functional as F
import os
import cv2
import math
from os import listdir
from os.path import join
from PIL import Image, ImageOps
import random
from torchvision import transforms
from torchvision.transforms import Compose, ToTensor, CenterCrop, RandomCrop, Lambda
from glob import glob

def is_image_file(filename):
    return any(filename.endswith(extension) for extension in [".png", ".jpg", ".jpeg"])


def load_img(filepath):
    img = Image.open(filepath).convert('RGB')
    # y, _, _ = img.split()
    return img


def rescale_img(img_in, scale):
    size_in = img_in.size
    new_size_in = tuple([int(x * scale) for x in size_in])
    img_in = img_in.resize(new_size_in, resample=Image.BICUBIC)
    return img_in


def get_patch(img_in, img_tar, patch_size, scale, ix=-1, iy=-1):
    (ih, iw) = img_in.size
    #(th, tw) = (scale * ih, scale * iw)

    patch_mult = scale  # if len(scale) > 1 else 1
    tp = patch_mult * patch_size
    ip = tp // scale

    if ix == -1:
        ix = random.randrange(0, iw - ip + 1)
    if iy == -1:
        iy = random.randrange(0, ih - ip + 1)

    (tx, ty) = (scale * ix, scale * iy)

    img_in = img_in.crop((iy, ix, iy + ip, ix + ip))
    img_tar = img_tar.crop((ty, tx, ty + tp, tx + tp))
    #img_bic = img_bic.crop((ty, tx, ty + tp, tx + tp))

    #info_patch = {
    #    'ix': ix, 'iy': iy, 'ip': ip, 'tx': tx, 'ty': ty, 'tp': tp}

    return img_in, img_tar


def augment(img_in, img_tar, flip_h=True, rot=True):
    info_aug = {'flip_h': False, 'flip_v': False, 'trans': False}

    if random.random() < 0.5 and flip_h:
        img_in = ImageOps.flip(img_in)
        img_tar = ImageOps.flip(img_tar)
        #img_bic = ImageOps.flip(img_bic)
        info_aug['flip_h'] = True

    if rot:
        if random.random() < 0.5:
            img_in = ImageOps.mirror(img_in)
            img_tar = ImageOps.mirror(img_tar)
            #img_bic = ImageOps.mirror(img_bic)
            info_aug['flip_v'] = True
        if random.random() < 0.5:
            img_in = img_in.rotate(180)
            img_tar = img_tar.rotate(180)
            #img_bic = img_bic.rotate(180)
            info_aug['trans'] = True

    return img_in, img_tar, info_aug


class DatasetFromFolder(data.Dataset):
    def __init__(self, 
                 HR_dir, 
                 LR_dir, 
                 patch_size, 
                 upscale_factor, 
                 data_augmentation, 
                 transform=None):
        super(DatasetFromFolder, self).__init__()
        
        self.hr_image_filenames = [join(HR_dir, x) for x in listdir(HR_dir) if is_image_file(x)]
        self.lr_image_filenames = [join(LR_dir, x) for x in listdir(LR_dir) if is_image_file(x)]
        self.patch_size = patch_size
        self.upscale_factor = upscale_factor
        self.transform = transform
        self.data_augmentation = data_augmentation

    def __getitem__(self, index):

        target = load_img(self.hr_image_filenames[index])
        name = self.hr_image_filenames[index]
        lr_name = name.replace('GT', 'LR')

        input = load_img(lr_name)

        input, target, = get_patch(input, target, self.patch_size, self.upscale_factor)

        if self.data_augmentation:
            input, target, _ = augment(input, target)

        if self.transform:
            input = self.transform(input)
            target = self.transform(target)

        return input, target

    def __len__(self):
        return len(self.hr_image_filenames)


class DatasetFromFolderEval(data.Dataset):
    def __init__(self, 
                 HR_dir, 
                 LR_dir, 
                 upscale_factor, 
                 transform=None):
        super(DatasetFromFolderEval, self).__init__()
        
        self.hr_image_filenames = [join(HR_dir, x) for x in listdir(HR_dir) if is_image_file(x)]
        self.lr_image_filenames = [join(LR_dir, x) for x in listdir(LR_dir) if is_image_file(x)]
        self.upscale_factor = upscale_factor
        self.transform = transform

    def __getitem__(self, index):
        target = load_img(self.hr_image_filenames[index])
        name = self.hr_image_filenames[index]
        lr_name = name.replace('GT', 'LR')
        input = load_img(lr_name)

        if self.transform:
            input = self.transform(input)
            target = self.transform(target)

        return input, target, name

    def __len__(self):
        return len(self.hr_image_filenames)

def transform():
    return Compose([
        ToTensor(),
        #Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

def get_training_set(data_dir, upscale_factor, patch_size, data_augmentation):
    hr_dir = join(data_dir, 'GT')
    lr_dir = join(data_dir, 'LR')
    return DatasetFromFolder(hr_dir, lr_dir, patch_size, upscale_factor, data_augmentation, transform=transform())

def get_eval_set(data_dir, upscale_factor):
    hr_dir = join(data_dir, 'GT')
    lr_dir = join(data_dir, 'LR')
    return DatasetFromFolderEval(hr_dir, lr_dir, upscale_factor, transform=transform())

class AWSDataset(data.Dataset):
    def __init__(self, 
                 data_root='.',
                 mode='training',
                 transform = None,
                 patch_size = (64, 64),
                 upscale_factor = 4,
                 ):
        super(AWSDataset, self).__init__()
        assert mode in ['training', 'testing']
        
        self.mode = mode
        self.transform = transform
        self.patch_size = patch_size
        self.upscale_factor = upscale_factor
        
        data_dir= os.path.join(data_root, 'AWSD2025', mode)
        image_files = glob(data_dir + "/images/*.[tT][iI][fF]") + \
            glob(data_dir + "/images/*.[tT][iI][fF][fF]") + \
            glob(data_dir + "/images/*.[jJ][pP][gG]") + \
            glob(data_dir + "/images/*.[jJ][pP][eE][gG]") + \
            glob(data_dir + "/images/*.[pP][nN][gG]") + \
            glob(data_dir + "/images/*.[gG][iI][fF]") + \
            glob(data_dir + "/images/*.[bB][mM][pP]")
        images = sorted(image_files)
        #images = sorted(glob(data_dir + '/images/*.tif'))
        self.num_files = len(images)
        
        self.samples = []
        
        # iterating samples
        num_patches = 0
        for i in range(self.num_files):
            sample = dict()
        
            sample['image'] = images[i]
            with Image.open(images[i]) as img:
                w, h = img.size
                rows = h // (self.patch_size[0]*upscale_factor)
                cols = w // (self.patch_size[1]*upscale_factor)
                num_patches += rows*cols
                sample['step'] = num_patches
                sample['patches'] = (rows, cols)
                sample['size'] = (h, w)
                
            self.samples.append(sample)
        
        self.samples_count = num_patches
        self.train_croper = None #self.create_croper()
        self.resizer = transforms.Resize(self.patch_size, 
                                         interpolation=transforms.InterpolationMode.BICUBIC, 
                                         antialias=True)
        self.to_tensor = transforms.ToTensor()
        return
    
    def create_croper(self):
        initial_crop_size = (self.patch_size[0]*self.upscale_factor*2,
                             self.patch_size[1]*self.upscale_factor*2)
        scale_range = (0.5, 1.0)
        final_crop_size = (self.patch_size[0]*self.upscale_factor,
                           self.patch_size[1]*self.upscale_factor)
        return Compose([
            RandomCrop(initial_crop_size),
            Lambda(
                lambda img: transforms.functional.resize(
                    img, 
                    size=[int(initial_crop_size[0] * torch.empty(1).uniform_(*scale_range).item()),
                          int(initial_crop_size[1] * torch.empty(1).uniform_(*scale_range).item())],
                    interpolation=transforms.InterpolationMode.BILINEAR
                )
            ),
            CenterCrop(final_crop_size)
        ])
        
    def __len__(self):
        return self.samples_count
    
    def __getitem__(self, index):
        # load sample
        for i, one in enumerate(self.samples):
            if index < one['step']:
                break
        sample = self.samples[i]
        if 'img' not in sample:
            #imgdata = Image.open(sample['image']).convert('RGB')
            imgdata = cv2.imread(sample['image'])
            imgdata = cv2.cvtColor(imgdata, cv2.COLOR_BGR2RGB)
            imgdata = Image.fromarray(imgdata)
            sample['img'] = imgdata
        
        img = sample['img']
        if self.mode == 'training':
            if self.train_croper is None:
                self.train_croper = self.create_croper()
            high = self.train_croper(img)
        elif self.mode == 'testing':
            k = self.samples[i-1]['step'] if i > 0 else 0
            ix = index - k
            rows, cols = self.samples[i]['patches']
            h, w = self.samples[i]['size']
            row = ix // cols
            col = ix % cols
            x1, y1 = col*self.patch_size[1]*self.upscale_factor, \
                row*self.patch_size[0]*self.upscale_factor
            x2, y2 = x1+self.patch_size[1]*self.upscale_factor, \
                y1+self.patch_size[0]*self.upscale_factor
            
            if x2 > w:
                x2 = w
                x1 = x2 - self.patch_size[1]*self.upscale_factor
                print('warning x')
            if y2 > h:
                y2 = h
                y1 = y2 - self.patch_size[0]*self.upscale_factor
                print('warning y')
                
            high = transforms.functional.crop(img, y1, x1, y2-y1, x2-x1)
            
        if self.transform is not None:
            high = self.transform(high)    
        low = self.resizer(high)
        
        high = self.to_tensor(high)
        low = self.to_tensor(low)
        
        return low, high


class PredictDataset(data.Dataset):
    def __init__(self, 
                 data_root='.',
                 patch_size = (64, 64),
                 extent = '*.tif',
                 ):
        super(PredictDataset, self).__init__()
        self.patch_size = patch_size
        
        image_files = glob(data_root + "/*.[tT][iI][fF]") + \
            glob(data_root + "/*.[tT][iI][fF][fF]") + \
            glob(data_root + "/*.[jJ][pP][gG]") + \
            glob(data_root + "/*.[jJ][pP][eE][gG]") + \
            glob(data_root + "/*.[pP][nN][gG]") + \
            glob(data_root + "/*.[gG][iI][fF]") + \
            glob(data_root + "/*.[bB][mM][pP]")
        images = sorted(image_files)
        
        #data_dir = os.path.join(data_root, extent)
        #images = sorted(glob(data_dir))
        self.num_files = len(images)
        
        self.samples = []
        
        # iterating samples
        num_patches = 0
        for i in range(self.num_files):
            sample = dict()
        
            sample['image'] = images[i]
            with Image.open(images[i]) as img:
                w, h = img.size
                rows = math.ceil(h / self.patch_size[0])
                cols = math.ceil(w / self.patch_size[1])
                num_patches += rows*cols
                sample['step'] = num_patches
                sample['patches'] = (rows, cols)
                sample['size'] = (h, w)
                
            self.samples.append(sample)
        
        self.samples_count = num_patches
        self.to_tensor = transforms.ToTensor()
        
        return
        
    def __len__(self):
        return self.samples_count
    
    def __getitem__(self, index):
        # load sample
        for i, one in enumerate(self.samples):
            if index < one['step']:
                break
        sample = self.samples[i]
        if 'img' not in sample:
            #imgdata = Image.open(sample['image']).convert('RGB')
            imgdata = cv2.imread(sample['image'])
            imgdata = cv2.cvtColor(imgdata, cv2.COLOR_BGR2RGB)
            imgdata = Image.fromarray(imgdata)
            sample['img'] = imgdata
        
        img = sample['img']
        
        k = self.samples[i-1]['step'] if i > 0 else 0
        ix = index - k
        rows, cols = self.samples[i]['patches']
        h, w = self.samples[i]['size']
        row = ix // cols
        col = ix % cols
        x1, y1 = col*self.patch_size[1], row*self.patch_size[0]
        x2, y2 = x1+self.patch_size[1], y1+self.patch_size[0]
        
        if x2 > w:
            x2 = w
        if y2 > h:
            y2 = h
            
        patch = transforms.functional.crop(img, y1, x1, y2-y1, x2-x1)
        patch = self.to_tensor(patch)
        
        H, W = patch.shape[-2:]
        h_, w_ = self.patch_size
        if H != h_ or W != w_:
            ph, pw = h_ - H, w_ - W
            patch = F.pad(patch, (0, pw, 0, ph, 0, 0))
        else:
            ph, pw = 0, 0
            
        output = {'patch': patch, 
                  'pad': torch.tensor((ph, pw)),
                  'file': os.path.basename(sample['image']),
                  'full_size': torch.tensor(sample['size']),
                  'pos': torch.tensor((y1,x1,y2,x2)),
                  }
        
        return output

def build_dataset(stage='awsd', 
                  data_root='../../../datasets/superres', 
                  img_width=64, 
                  img_height=64, 
                  upscale_factor=4):
    
    patch_size = (img_height, img_width)
    
    if stage.lower() == 'awsd':
        transform = transforms.Compose([
            transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5)
            ])
        awsd = AWSDataset(data_root=data_root,
                          mode='training',
                          transform = transform,
                          patch_size = patch_size,
                          upscale_factor = upscale_factor)
        return awsd
    else:
        ds = get_training_set(data_root, upscale_factor, 
                         patch_size, data_augmentation=True)
        return ds

def build_val_dataset(dataset='awsd',
                      data_root='../../../datasets', 
                      img_width=64, 
                      img_height=64, 
                      upscale_factor=4):
    patch_size = (img_height, img_width)
    if dataset.lower() == 'awsd':
        awsd = AWSDataset(data_root=data_root,
                          mode='testing',
                          transform = None,
                          patch_size = patch_size,
                          upscale_factor = upscale_factor)
        return awsd
    else:
        ds = get_eval_set(data_root, upscale_factor)
        return ds

def build_predict_dataset(dataset='awsd', 
                          data_root='../../../datasets',
                          img_width=64,
                          img_height=64,):
    patch_size = (img_height, img_width)
    if dataset.lower() == 'awsd':
        data_dir = os.path.join(data_root, 'AWSD2025', 'predict')
        awsd = PredictDataset(data_root=data_dir,
                              patch_size = patch_size)
        return awsd
    else:
        raise NotImplementedError
        
if __name__ == '__main__':
    ds = build_dataset(img_width=512, img_height=512)
    print(len(ds))
    for i in range(len(ds)):
        output = ds[i]
        pad = output['pad']
        pos = output['pos']
        print(output['patch'].shape, pad, pos)
        
        