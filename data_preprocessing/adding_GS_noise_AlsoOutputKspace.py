import os
import scipy.io
from skimage.io import imread, imsave
from PIL import Image
import torchvision
import numpy as np


import os

import numpy as np
import random


import pandas as pd
import matplotlib.pyplot as plt
import h5py
from PIL import Image
from scipy.ndimage import zoom
import skimage.transform as T

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import fastmri
from fastmri.data import transforms, mri_data, subsample

import copy

from sample_mask import RandomMaskGaussian


def add_kspace_noise(image, acc=4, frac_c=0.08, seed=3):

    # 4 --- 0.08
    # 8 --- 0.04

    # adv training comparison

    # image: H*W np.array [0-255], a grey-level image

    # print(image.max())
    # print(image.shape)

    kspace_i = transforms.to_tensor((image).astype(np.complex))
    kspace_i = fastmri.fft2c(kspace_i)

    mask_func = RandomMaskGaussian(center_fraction=frac_c, acceleration=acc, seed=seed)  # gaussian sampling

    img_k = kspace_i  # [H,W,2]
    # print(img_k.shape)

    # ---------------- to replace the apply_mask

    mask = mask_func()

    # print(mask.shape)

    mask = mask.reshape(256, 256)
    # print(mask.shape)

    mask = np.stack((mask, mask), axis=-1)
    # print(mask.shape)

    # aa

    img_k_masked = img_k * mask + 0.0  # the + 0.0 removes the sign of the zeros

    # -----------------------

    # print(img_k_masked)
    # print(img_k_masked.shape)
    # print(torch.permute(img_k_masked,(2,0,1)).shape)
    # aa

    img_masked = fastmri.ifft2c(img_k_masked)  # [H,W,2]
    img_masked = fastmri.complex_abs(img_masked)  # [H,W]

    img_masked[img_masked > 255] = 255
    # img_masked=(img_masked*(255/img_masked.max())).numpy().astype(np.uint8)

    '''print(img_masked.max())
    if img_masked.max()>255:
      bb'''

    img_masked = img_masked.numpy().astype(np.uint)  # now return the real number, so the image and kspace can be stored together

    # print('img_masked.shape:', img_masked.shape)

    return img_masked, torch.permute(img_k_masked, (2, 0, 1)).numpy()  # also return the 2*H*W kspace image!


def add_GS(input_folder, acc, frac_c, seed):

    np.random.seed(seed)
    random.seed(seed)

    output_prefix = input_folder[:-4]
    augment_suffix = ''
    if output_prefix.endswith('_augment'):
        output_prefix = output_prefix[: -len('_augment')]
        augment_suffix = '_augment'

    output_file = output_prefix + '_WithKspaceMinMax2_GS_' + str(frac_c) + augment_suffix + '.npy'
    output_file_head = output_prefix + '_WithKspaceMinMax2_GS_' + str(frac_c) + augment_suffix + '_head.npy'
    # output_file_kspace=input_folder[:-4]+'_WithKspace_KS_'+str(frac_c)+'_kspace.npy'

    # filenames=sorted(os.listdir(input_folder))

    n = 0
    final_data = []
    kspace_data = []

    lines = np.load(input_folder)

    magnitudes = []

    for i in range(lines.shape[0]):

        image = lines[i, 3:]
        PID = lines[i, 0]
        slice_id = lines[i, 1]
        label = lines[i, 2]
        image = image.reshape(2, 256, 256)

        # print(image)
        # print(image.shape)
        # print(label)

        if frac_c != 1:
            rand_stat = random.randint(1, 10000)
            perturbed_image = copy.deepcopy(image)
            perturbed_MR_image, perturbed_kspace = add_kspace_noise(image=image[0, :, :], frac_c=frac_c, acc=acc, seed=rand_stat)
            # perturbed_image[0,:,:]=perturbed_MR_image
            perturbed_image = perturbed_MR_image

            magnitude = np.sqrt(perturbed_kspace[0, :, :] ** 2 + perturbed_kspace[1, :, :] ** 2)

            magnitudes.append(magnitude)

            # perturbed_image[1,:,:]=add_kspace_noise(image=image[1,:,:],frac_c = frac_c, acc=acc,seed=rand_stat)
        else:
            perturbed_image = image[0, :, :]

            kspace_i = transforms.to_tensor((perturbed_image).astype(np.complex))
            perturbed_kspace = fastmri.fft2c(kspace_i)
            # print(perturbed_kspace.shape)
            perturbed_kspace = torch.permute(perturbed_kspace, (2, 0, 1)).numpy()
            # print(perturbed_kspace.shape)
            magnitude = np.sqrt(perturbed_kspace[0, :, :] ** 2 + perturbed_kspace[1, :, :] ** 2)

            # perturbed_kspace=perturbed_kspace/magnitude.max()
            magnitudes.append(magnitude)

        perturbed_image = np.expand_dims(perturbed_image, axis=0)

        perturbed_image = perturbed_image.astype(float)
        perturbed_kspace_and_image = np.concatenate((perturbed_kspace, perturbed_image), axis=0)  # first 2 channels are kspace, 3rd channel is image!!!

        # print(perturbed_kspace_and_image.shape)
        # perturbed_image=perturbed_image.reshape(1*256*256).tolist()
        # perturbed_kspace=perturbed_kspace.reshape(2*256*256).tolist()
        perturbed_kspace_and_image = perturbed_kspace_and_image.reshape(3 * 256 * 256).tolist()
        # aa
        # final_data.append([typ,label]+perturbed_image)
        # final_data.append(np.array([PID,slice_id,PID%2]+perturbed_image)) # PID%2: a pseudo label!! just for fitting the code and will not be really used anyway later
        # kspace_data.append(np.array([PID,slice_id,PID%2]+perturbed_kspace))
        final_data.append(np.array([PID, slice_id, label] + perturbed_kspace_and_image))

        # perturbed_image=np.stack([perturbed_image]*3, axis=2)
        # print(perturbed_image.shape)
        # imsave(output_folder+f,perturbed_image)

        n += 1
        print('now image ', n)

    min_magnitude = np.min(magnitudes)
    max_magnitude = np.max(magnitudes)

    final_data = np.array(final_data)
    # final_data[:,3:]=(final_data[:,3:]-min_magnitude)/(max_magnitude-min_magnitude) # scale to [0,1], but using the whole dataset's max and min!!
    final_data[:, 3 : 3 + 2 * 256 * 256] = final_data[:, 3 : 3 + 2 * 256 * 256] / max_magnitude  # MinMax2!!
    final_data_head = copy.deepcopy(final_data[:, :2]).astype(np.uint)
    final_data_lines = final_data[:, 2:].astype(np.float32)
    # kspace_data=np.array(kspace_data)[:,2:].astype(np.float32)

    np.save(output_file, final_data_lines)
    np.save(output_file_head, final_data_head)
    # np.save(output_file_kspace, kspace_data)

    print(final_data)
    print(final_data_lines.shape)

    print(final_data_head.shape)
    # print(kspace_data)
    # print(kspace_data.shape)
    # print(kspace_data[0,1:].tolist())


# add_KS(input_folder='tumor/', acc = 4,frac_c = 0.08, seed=2)


add_GS(input_folder='stroke_sample_b1000_adc.npy', acc=4, frac_c=0.08, seed=8)
add_GS(input_folder='stroke_sample_b1000_adc.npy', acc=8, frac_c=0.04, seed=9)
add_GS(input_folder='stroke_sample_b1000_adc.npy', acc=9, frac_c=0.035, seed=33)
add_GS(input_folder='stroke_sample_b1000_adc.npy', acc=10, frac_c=0.03, seed=22)
add_GS(input_folder='stroke_sample_b1000_adc.npy', acc=10.5, frac_c=0.0275, seed=34)
add_GS(input_folder='stroke_sample_b1000_adc.npy', acc=11, frac_c=0.025, seed=35)
add_GS(input_folder='stroke_sample_b1000_adc.npy', acc=11.5, frac_c=0.0225, seed=36)
add_GS(input_folder='stroke_sample_b1000_adc.npy', acc=12, frac_c=0.02, seed=10)
add_GS(input_folder='stroke_sample_b1000_adc.npy', acc=13, frac_c=0.0175, seed=37)
add_GS(input_folder='stroke_sample_b1000_adc.npy', acc=14, frac_c=0.015, seed=38)
add_GS(input_folder='stroke_sample_b1000_adc.npy', acc=15, frac_c=0.0125, seed=39)

add_GS(input_folder='stroke_sample_b1000_adc_augment.npy', acc=4, frac_c=0.08, seed=12)
add_GS(input_folder='stroke_sample_b1000_adc_augment.npy', acc=8, frac_c=0.04, seed=13)
add_GS(input_folder='stroke_sample_b1000_adc_augment.npy', acc=9, frac_c=0.035, seed=42)
add_GS(input_folder='stroke_sample_b1000_adc_augment.npy', acc=10, frac_c=0.03, seed=25)
add_GS(input_folder='stroke_sample_b1000_adc_augment.npy', acc=10.5, frac_c=0.0275, seed=43)
add_GS(input_folder='stroke_sample_b1000_adc_augment.npy', acc=11, frac_c=0.025, seed=44)
add_GS(input_folder='stroke_sample_b1000_adc_augment.npy', acc=11.5, frac_c=0.0225, seed=45)
add_GS(input_folder='stroke_sample_b1000_adc_augment.npy', acc=12, frac_c=0.02, seed=14)
add_GS(input_folder='stroke_sample_b1000_adc_augment.npy', acc=13, frac_c=0.0175, seed=46)
add_GS(input_folder='stroke_sample_b1000_adc_augment.npy', acc=14, frac_c=0.015, seed=47)
add_GS(input_folder='stroke_sample_b1000_adc_augment.npy', acc=15, frac_c=0.0125, seed=48)
