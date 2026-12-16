import os
import sys

# os.environ['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
# os.environ['CUDA_VISIBLE_DEVICES']='0'

import torch
import torch.nn as nn
import numpy as np

# from skimage.io import imread,imsave
import random

seed = 3
random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
np.random.seed(seed)

import torchvision
from torchvision.models.resnet import ResNet, BasicBlock, Bottleneck
from typing import Type, Any, Callable, Union, List, Optional

import csv
import copy
import pandas as pd
from scipy.linalg import sqrtm
import pickle

from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix
from sklearn.metrics import average_precision_score

pair = lambda x: x if isinstance(x, tuple) else (x, x)

from torchvision.models import resnet50, resnet18

# NOTE: this code requires a modified torchvision (0.12.0) ResNet, whose forward() returns both the logits and the
# 512-dimensional feature vector before the final fc layer, i.e., logits, repr_ = resnet18(...)(x). See README.md.


# formal_v1: a formal version to wrap up the current results


our_config = {
    'eval_epochs': 1,
    'save_epochs': 1,  # 100,
    'training_epoch': 100,
    'batchsize': 128,
    'eval_batchsize': 128,
    'wd': 0.01,
    'lr': 1e-5,
    'ckpt': None,
    'current_model': sys.argv[1],
    'is_training': sys.argv[2] == 'ERM',
    'is_predict': sys.argv[2] == 'estimate',
    'is_gen_repr_csv': sys.argv[2] == 'estimate',
    'is_DRO_training': sys.argv[2] == 'DRO',
    'is_adv_training': sys.argv[2] == 'AT',
    'is_UAP_generating': sys.argv[2].find('UAPgen') != -1,  # sys.argv[2]=='UAPgen',
    'DRO_coef': float(sys.argv[3]),
    #'DRO_coef':2e-6,
    'DRO_lr': float(sys.argv[4]),
    'epochs_each_DRO_stage': int(sys.argv[5]),
    'performance_record_file': sys.argv[6],
    'DRO_seed': int(float(sys.argv[7])),  # this seed is for DRO training minibatches, since we don't want all stages have the same orders
    'noisy_sample_used': int(float(sys.argv[8])),
    'DRO_target_layer': int(float(sys.argv[9])) if sys.argv[9] not in ['P', 'B'] else sys.argv[9],
    'friend_in_DRO': sys.argv[10],  # 'AT' or 'PGD' or 'None'
    'channel_num': 2,
    'channel_num_out': 1,
    'layer_num': 4,
    'head_num': 4,
    'training_set_balanced': False,
    'training_set_augmented': True,
    #'test_set_balanced':False,
    'PID_split': True,
    'data_folder': '...',
    'split_seed': int(float(sys.argv[11])),
}


# ----------------------------------- load and split the images


def load_and_split(filename):

    filename = filename
    filename_head = filename[:-4] + '_head.npy'

    filename_augment = filename[:-4] + '_augment.npy'
    filename_augment_head = filename[:-4] + '_augment_head.npy'

    split_seed = our_config['split_seed']
    random.seed(split_seed)
    np.random.seed(split_seed)

    lines = np.load(filename)
    lines_head = np.load(filename_head)
    lines_augment = np.load(filename_augment)
    lines_augment_head = np.load(filename_augment_head)

    sample_num = lines.shape[0]

    if our_config['PID_split'] == False:

        all_ind = [i for i in range(lines.shape[0])]
        random.shuffle(all_ind)
        train_index = all_ind[: int(sample_num * 0.8)]
        test_index = all_ind[int(sample_num * 0.8) : int(sample_num * 0.9)]
        val_index = all_ind[int(sample_num * 0.9) :]

        train = lines[train_index, :]
        val = lines[val_index, :]
        test = lines[test_index, :]

        train_head = lines_head[train_index, :]

        if our_config['training_set_augmented'] == True:

            train_id_list = {(train_head[i, 0], train_head[i, 1]): 0 for i in range(train.shape[0])}  # for slice split, we record tuple (PID, slice_id) as unique id
            # print(train_id_list)
            train_augment = np.array([lines_augment[i, :] for i in range(lines_augment.shape[0]) if (lines_augment_head[i, 0], lines_augment_head[i, 1]) in train_id_list]).astype(np.float32)
            # print(train_augment)
            train = np.concatenate((train, train_augment), axis=0)
            np.random.shuffle(train)

    else:

        # print('getting unique PIDs...')
        all_PID = np.unique(lines_head[:, 0])  # the 1st column is PID
        # print('PIDs loaded')
        all_PID = all_PID.tolist()  # for patient split, we directly use PID as unique id

        np.random.shuffle(all_PID)

        train_PID = all_PID[: int(len(all_PID) * 0.8)]
        val_PID = all_PID[int(len(all_PID) * 0.8) : int(len(all_PID) * 0.9)]
        test_PID = all_PID[int(len(all_PID) * 0.9) :]

        train_PID = {i: 0 for i in train_PID}  # dic is faster
        val_PID = {i: 0 for i in val_PID}
        test_PID = {i: 0 for i in test_PID}

        train_index = [i for i in range(lines.shape[0]) if lines_head[i, 0] in train_PID]
        val_index = [i for i in range(lines.shape[0]) if lines_head[i, 0] in val_PID]
        test_index = [i for i in range(lines.shape[0]) if lines_head[i, 0] in test_PID]

        # print('index loaded')

        train = lines[train_index, :]
        val = lines[val_index, :]
        test = lines[test_index, :]

        train_head = lines_head[train_index, :]

        if our_config['training_set_augmented'] == True:
            train_augment = np.array([lines_augment[i, :] for i in range(lines_augment.shape[0]) if lines_augment_head[i, 0] in train_PID]).astype(np.float32)
            train = np.concatenate((train, train_augment), axis=0)
            np.random.shuffle(train)

    # ----------------------  for balanced sets

    if our_config['training_set_balanced'] == True:

        train_pos = [train[i, :] for i in range(train.shape[0]) if train[i, 2] == 1]
        train_neg = [train[i, :] for i in range(train.shape[0]) if train[i, 2] == 0]
        train_neg_DownSampled = train_neg[: len(train_pos)]
        train = train_pos + train_neg_DownSampled

        train = np.array(train)
        np.random.shuffle(train)

    test_balance = test  # now we don't care about balanced test set

    return train, val, test, test_balance


# -------------------------------------- build the model


import collections.abc


class vision_model(nn.Module):

    # def __init__(self,config):
    def __init__(self):

        super().__init__()

        self.cnn_kspace = resnet18(pretrained=True)
        self.cnn_mrimage = resnet18(pretrained=True)

        self.B = nn.Linear(512, 2)

    def forward(
        self,
        features=None,
        labels=None,
        output_attentions=False,
        DRO_layer=None,
    ):

        hidden_states_before_linear = None
        patches_before_linear = None

        features_kspace = torch.cat([features[:, 0:2, :], features[:, 0:1, :]], 1)  # the default input channels are 3
        logits_kspace, repr_kspace = self.cnn_kspace(features_kspace)  # requires the modified torchvision ResNet (see README.md); only the 512-d features are used, the logits of its ImageNet fc layer are discarded

        features_mrimage = torch.cat([features[:, 2:3, :], features[:, 2:3, :], features[:, 2:3, :]], 1)
        logits_mrimage, repr_mrimage = self.cnn_mrimage(features_mrimage)

        # repr_=torch.cat([repr_kspace,repr_mrimage],1)
        repr_ = (repr_kspace + repr_mrimage) / 2  # no concatenation in bothV2, but average them

        logits = self.B(repr_)

        loss = None

        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, 2), labels.view(-1))

        if output_attentions == False:
            return loss, logits, repr_, hidden_states_before_linear, patches_before_linear
        else:
            return loss, logits, repr_, hidden_states_before_linear, patches_before_linear, all_att_mats


# --------------------------------- model training/test

# for m in model.named_parameters():
#  print(m)


def pred_one_dataset_batch(model, dataset, batchsize=our_config['eval_batchsize'], output_repr=False, DRO_layer=None):

    model.eval()
    PRED = []
    AUC = None
    ACC = None
    REPR = []
    REPR_inViT = []
    PATCHES = []

    LOSS = []
    SCORES = []

    for r in range(int(len(dataset) / batchsize) + 1):  # +1: fix the previous bug

        # print(r)

        eval_index = [i for i in range(len(dataset))]
        ind_slice = eval_index[r * batchsize : (r + 1) * batchsize]

        if ind_slice == []:
            continue

        X = dataset[ind_slice, 1:]
        y = dataset[ind_slice, 0]

        # if X==[]: # to deal with the bug when the total sample number is a integer times of the batchsize
        # continue

        X = torch.Tensor(X).to('cuda')
        X = torch.reshape(X, (-1, 3, 256, 256))
        # X=X[:,0:2,:,:] # this is kspace 2 channels
        X[:, 2:3, :, :] = X[:, 2:3, :, :] / 255  # normalize the MR image channel

        # X=X/255
        y = torch.LongTensor(y).to('cuda')

        _, output, repr_, repr_inViT, raw_patches = model(features=X, labels=y, DRO_layer=DRO_layer)

        # print(output.shape)
        # pred=output.cpu().detach().numpy().tolist()
        pred = torch.argmax(output, dim=-1).cpu().numpy().tolist()
        # score=output[:,1].cpu().detach().numpy().tolist()
        score = torch.nn.functional.softmax(output, dim=-1)[:, 1].cpu().detach().numpy().tolist()  # correct AUC!!
        # repr_inViT=repr_inViT.cpu().detach().numpy()#.tolist()
        # raw_patches=raw_patches.cpu().detach().numpy()#.tolist()

        repr_ = repr_.cpu().detach().numpy()  # .tolist()
        PRED.extend(pred)
        REPR.extend(repr_)
        # REPR_inViT.extend(repr_inViT)
        # PATCHES.extend(raw_patches)
        SCORES.extend(score)

        loss = _.cpu().detach().numpy()
        # print(loss) # here loss is a number
        # print(loss.shape)

        LOSS.append(loss * len(ind_slice))
    LOSS = np.sum(LOSS) / len(dataset)

    GT = dataset[:, 0].astype(np.uint8).tolist()

    # AUC=roc_auc_score(GT,PRED) # THIS IS VERY WRONG!!!!
    AUC = roc_auc_score(GT, SCORES)
    AUPRC = average_precision_score(GT, SCORES)

    cm = confusion_matrix(GT, PRED)

    assert len(PRED) == len(GT)

    ACC = np.mean([GT[i] == PRED[i] for i in range(len(GT))])

    metrics = {'AUC': AUC, 'ACC': ACC, 'AUPRC': AUPRC, 'cm': cm}

    if not output_repr:
        return PRED, metrics
    else:
        return PRED, metrics, REPR, REPR_inViT, PATCHES


from torch.autograd import Variable


def LinfPGDAttack(model, features, labels, epsilon=0.2, k=5, a=0.1):

    features_nat = copy.deepcopy(features)

    for i in range(k):

        features_ = Variable(copy.deepcopy(features), requires_grad=True)
        labels_ = copy.deepcopy(labels)

        # loss, output, repr_=model(features=features_, labels=labels_)
        loss, output, repr_, repr_inViT, raw_patches = model(features=features_, labels=labels_, DRO_layer=our_config['DRO_target_layer'])

        # print(features_.grad)
        loss.backward()
        gradient = features_.grad
        # print(features_.grad)
        # print(features_.grad.shape)

        features_tp = features + a * torch.sign(gradient)
        features_tp = torch.clamp(features_tp, min=features_nat - epsilon, max=features_nat + epsilon)
        features_tp[:, 2, :, :] = torch.clamp(features_tp[:, 2, :, :], min=0, max=1)  # for MR image, make sure it's between 0 to 1! for k-space, we don't care about it
        # features_tp=torch.clamp(features_tp,min=0,max=1)

        features = features_tp

        features_.grad.zero_()

    return features


################### ERM training


if our_config['is_training'] == True:

    train, val, test, test_balance = load_and_split(filename=our_config['data_folder'] + "stroke_sample_b1000_adc_WithKspaceMinMax2_KS_1.npy")

    # print(train)
    # print(val)
    print(train.shape)
    print(val.shape)
    print(test.shape)
    print(test_balance.shape)

    model = vision_model().cuda()
    if our_config['current_model'] != 'None':
        print('pretrained model loaded')
        model.load_state_dict(torch.load(our_config['current_model']))

    optimizer = torch.optim.Adam(model.parameters(), lr=2e-5)

    batchsize = our_config['batchsize']
    all_index = [i for i in range(len(train))]
    random.seed(seed)

    best_val_auc = 0
    for e in range(1, our_config['training_epoch'] + 1):

        if our_config['is_training'] == False:
            break

        # training for each epoch -----------------------------------

        model.train()

        random.shuffle(all_index)
        for r in range(int(len(train) / batchsize)):  # no +1: in training, make sure the batchsize is stable

            ind_slice = all_index[r * batchsize : (r + 1) * batchsize]
            # X=[train[i,1:] for i in ind_slice]
            X = train[ind_slice, 1:]
            # y=[train[i,0] for i in ind_slice]
            y = train[ind_slice, 0]

            X = torch.Tensor(X).to('cuda')
            X = torch.reshape(X, (-1, 3, 256, 256))
            # print(X.shape)
            # X=X[:,0:2,:,:] # kspace 2 channels
            X[:, 2:3, :, :] = X[:, 2:3, :, :] / 255  # normalize the MR image channel
            # X=X/255
            y = torch.LongTensor(y).to('cuda')

            optimizer.zero_grad()
            loss, output, repr_, repr_inViT, raw_patches = model(features=X, labels=y, DRO_layer=our_config['DRO_target_layer'])
            # print(output.shape)
            l_numerical = loss.item()

            loss.backward()
            optimizer.step()

        print(f"Epoch: {e}, Loss: {l_numerical}")

        if e % our_config['eval_epochs'] == 0:
            # continue

            PRED, metrics, REPR, REPR_inViT, PATCHES = pred_one_dataset_batch(model, dataset=val, output_repr=True, DRO_layer=our_config['DRO_target_layer'])
            print(metrics['cm'])
            print('ep' + str(e) + ' val AUC: ', metrics['AUC'])
            print('ep' + str(e) + ' val ACC: ', metrics['ACC'])
            print('ep' + str(e) + ' val AUPRC: ', metrics['AUPRC'])

            if metrics['AUC'] >= best_val_auc and e >= 60:
                best_val_auc = metrics['AUC']
                torch.save(model.state_dict(), 'ERM_model.pt')

            out_line = sys.argv + [e, l_numerical, metrics['AUC'], metrics['ACC'], metrics['AUPRC']]

            PRED, metrics, REPR, REPR_inViT, PATCHES = pred_one_dataset_batch(model, dataset=test, output_repr=True, DRO_layer=our_config['DRO_target_layer'])
            print(metrics['cm'])
            print('ep' + str(e) + ' test AUC: ', metrics['AUC'])
            print('ep' + str(e) + ' test ACC: ', metrics['ACC'])
            print('ep' + str(e) + ' test AUPRC: ', metrics['AUPRC'])

            out_line = out_line + [metrics['AUC'], metrics['ACC'], metrics['AUPRC']]

            # for balanced test set performance recording
            PRED, metrics, REPR, REPR_inViT, PATCHES = pred_one_dataset_batch(model, dataset=test_balance, output_repr=True, DRO_layer=our_config['DRO_target_layer'])

            out_line = out_line + [metrics['AUC'], metrics['ACC'], metrics['AUPRC']]

            out = open(our_config['performance_record_file'], 'a', newline='', encoding='utf-8')
            csv_write = csv.writer(out, dialect='excel')
            csv_write.writerow(out_line)
            out.close()

        # if e%our_config['save_epochs']==0:
        # torch.save(model.state_dict(), 'ERM_model_ep'+str(e)+'.pt')


def write_repr_csv(filename, repr_vectors, labels, dim=2):

    out = open(filename, 'a', newline='', encoding='utf-8')
    csv_write = csv.writer(out, dialect='excel')

    assert len(repr_vectors) == len(labels)

    for i in range(len(labels)):

        if dim == 2:
            csv_write.writerow([labels[i]] + repr_vectors[i].tolist())
        elif dim == 3:
            flattened_vectors = []
            for vec in repr_vectors[i].tolist():
                flattened_vectors.extend(vec)
            csv_write.writerow([labels[i]] + flattened_vectors)
        else:
            print('not implemented')
            raise NotImplementedError('dim must be 2 or 3')

    out.close()


############# filename list


filename_list = [
    our_config['data_folder'] + "stroke_sample_b1000_adc_WithKspaceMinMax2_KS_1.npy",
    our_config['data_folder'] + "stroke_sample_b1000_adc_WithKspaceMinMax2_GS_0.08.npy",
    our_config['data_folder'] + "stroke_sample_b1000_adc_WithKspaceMinMax2_GS_0.04.npy",
    our_config['data_folder'] + "stroke_sample_b1000_adc_WithKspaceMinMax2_GS_0.035.npy",
    our_config['data_folder'] + "stroke_sample_b1000_adc_WithKspaceMinMax2_GS_0.03.npy",
    our_config['data_folder'] + "stroke_sample_b1000_adc_WithKspaceMinMax2_GS_0.0275.npy",
    our_config['data_folder'] + "stroke_sample_b1000_adc_WithKspaceMinMax2_GS_0.025.npy",
    our_config['data_folder'] + "stroke_sample_b1000_adc_WithKspaceMinMax2_GS_0.0225.npy",
    our_config['data_folder'] + "stroke_sample_b1000_adc_WithKspaceMinMax2_GS_0.02.npy",
    our_config['data_folder'] + "stroke_sample_b1000_adc_WithKspaceMinMax2_GS_0.0175.npy",
    our_config['data_folder'] + "stroke_sample_b1000_adc_WithKspaceMinMax2_GS_0.015.npy",
    our_config['data_folder'] + "stroke_sample_b1000_adc_WithKspaceMinMax2_GS_0.0125.npy",
]


filename_for_repr = our_config['data_folder'] + "stroke_sample_b1000_adc_WithKspaceMinMax2_GS_0.08.npy"
# filename_for_repr=our_config['data_folder']+"stroke_sample_b1000_adc_GW_0.02.npy"
# filename_for_repr=our_config['data_folder']+"stroke_sample_b1000_adc_KS_0.08_GW_0.02.npy"


if our_config['is_predict'] == True:

    model = vision_model().cuda()
    model.load_state_dict(torch.load(our_config['current_model']))

    model.eval()

    print('Now testing the training set in ' + our_config['data_folder'] + "stroke_sample_b1000_adc_WithKspaceMinMax2_KS_1.npy")
    train, val, test, test_balance = load_and_split(filename=our_config['data_folder'] + "stroke_sample_b1000_adc_WithKspaceMinMax2_KS_1.npy")
    # PRED, AUC, ACC, REPR=pred_one_dataset_batch(model,dataset=val,output_repr=True)
    PRED, metrics, REPR, REPR_inViT, PATCHES = pred_one_dataset_batch(model, dataset=train[: our_config['noisy_sample_used'], :], output_repr=True, DRO_layer=our_config['DRO_target_layer'])  # use training set in v2
    print(metrics['cm'])
    print('train AUC: ', metrics['AUC'])
    print('train ACC: ', metrics['ACC'])
    print('train AUPRC: ', metrics['AUPRC'])

    if our_config['is_gen_repr_csv'] == True:
        if our_config['DRO_target_layer'] == 'P':
            pickle.dump({'reprs': np.array(PATCHES), 'labels': train[: our_config['noisy_sample_used'], 0].tolist()}, open('currentrepr_mnist_clean.pkl', 'wb'))
        elif our_config['DRO_target_layer'] == 'B':
            pickle.dump({'reprs': np.array(REPR), 'labels': train[: our_config['noisy_sample_used'], 0].tolist()}, open('currentrepr_mnist_clean.pkl', 'wb'))
        else:
            pickle.dump({'reprs': np.array(REPR_inViT), 'labels': train[: our_config['noisy_sample_used'], 0].tolist()}, open('currentrepr_mnist_clean.pkl', 'wb'))

    print('Now testing the training set in ' + filename_for_repr)
    noisy_train, noisy_val, noisy_test, noisy_test_balance = load_and_split(filename=filename_for_repr)
    # PRED, AUC, ACC, REPR_noisy=pred_one_dataset_batch(model,dataset=noisy_val,output_repr=True)
    PRED, metrics, REPR_noisy, REPR_inViT_noisy, PATCHES_noisy = pred_one_dataset_batch(model, dataset=noisy_train[: our_config['noisy_sample_used'], :], output_repr=True, DRO_layer=our_config['DRO_target_layer'])  # use training set in v2
    print(metrics['cm'])
    print('train AUC: ', metrics['AUC'])
    print('train ACC: ', metrics['ACC'])
    print('train AUPRC: ', metrics['AUPRC'])

    if our_config['is_gen_repr_csv'] == True:
        if our_config['DRO_target_layer'] == 'P':
            pickle.dump({'reprs': np.array(PATCHES_noisy), 'labels': noisy_train[: our_config['noisy_sample_used'], 0].tolist()}, open('currentrepr_mnist.pkl', 'wb'))
        elif our_config['DRO_target_layer'] == 'B':
            pickle.dump({'reprs': np.array(REPR_noisy), 'labels': noisy_train[: our_config['noisy_sample_used'], 0].tolist()}, open('currentrepr_mnist.pkl', 'wb'))
        else:
            pickle.dump({'reprs': np.array(REPR_inViT_noisy), 'labels': noisy_train[: our_config['noisy_sample_used'], 0].tolist()}, open('currentrepr_mnist.pkl', 'wb'))

    if our_config['is_gen_repr_csv'] == True:
        if our_config['DRO_target_layer'] == 'P':
            pickle.dump({'reprs': np.array(PATCHES_noisy) - np.array(PATCHES), 'labels': train[: our_config['noisy_sample_used'], 0].tolist()}, open('currentreprDiff_mnist.pkl', 'wb'))
        elif our_config['DRO_target_layer'] == 'B':
            pickle.dump({'reprs': np.array(REPR_noisy) - np.array(REPR), 'labels': train[: our_config['noisy_sample_used'], 0].tolist()}, open('currentreprDiff_mnist.pkl', 'wb'))
        else:
            pickle.dump({'reprs': np.array(REPR_inViT_noisy) - np.array(REPR_inViT), 'labels': train[: our_config['noisy_sample_used'], 0].tolist()}, open('currentreprDiff_mnist.pkl', 'wb'))


# ---------------- DRO training


class DRO(nn.Module):

    # def __init__(self,config):
    def __init__(self):

        super().__init__()

        self.cnn_kspace = resnet18(pretrained=False)
        self.cnn_mrimage = resnet18(pretrained=False)

        # self.B= nn.Linear(config.hidden_size, 4)
        self.B = nn.Linear(512, 2)

    def forward(
        self,
        features=None,
        labels=None,
        output_attentions=False,
        DRO_layer=None,
        W_minus_half=None,
        DRO_coef=None,
    ):

        features_kspace = torch.cat([features[:, 0:2, :], features[:, 0:1, :]], 1)  # the default input channels are 3
        logits_kspace, repr_kspace = self.cnn_kspace(features_kspace)  # requires the modified torchvision ResNet (see README.md); only the 512-d features are used, the logits of its ImageNet fc layer are discarded

        features_mrimage = torch.cat([features[:, 2:3, :], features[:, 2:3, :], features[:, 2:3, :]], 1)
        logits_mrimage, repr_mrimage = self.cnn_mrimage(features_mrimage)

        repr_ = (repr_kspace + repr_mrimage) / 2  # no concatenation in bothV2, but average them

        output = self.B(repr_)

        # print(repr_.shape)
        loss = None

        if labels is not None:

            loss_fct = nn.CrossEntropyLoss()
            # loss_fct = nn.MSELoss()

            if our_config['DRO_target_layer'] == 'B':
                for W in self.B.named_parameters():
                    if "weight" in W[0]:
                        U, S, Vh = torch.linalg.svd(torch.matmul(W_minus_half, W[1].T), full_matrices=False)
                        r = torch.max(S)

            loss = loss_fct(output.view(-1, 2), labels.view(-1)) + DRO_coef * r

        return loss, output


import scipy.io

if our_config['is_DRO_training'] == True:

    train, val, test, test_balance = load_and_split(filename=our_config['data_folder'] + "stroke_sample_b1000_adc_WithKspaceMinMax2_KS_1.npy")

    print(train.shape)
    print(val.shape)
    print(test.shape)
    print(test_balance.shape)

    if our_config['friend_in_DRO'] == 'AT':
        noisy_train, noisy_val, noisy_test, noisy_test_balance = load_and_split(filename=filename_for_repr)

        train = np.concatenate((train, noisy_train[: our_config['noisy_sample_used'], :]), axis=0)

    W = scipy.io.loadmat('current_W.mat')

    W = W['W']

    W_inv = np.linalg.inv(W)
    W_minus_half = sqrtm(W_inv)
    W_half = sqrtm(W)
    # W_minus_half=W_inv
    # W_half=W

    W = W.astype(np.float32)
    W_inv = W_inv.astype(np.float32)
    W_minus_half = W_minus_half.astype(np.float32)
    W_half = W_half.astype(np.float32)

    W_minus_half = torch.Tensor(W_minus_half).cuda()

    # model=vision_model(config).cuda()
    # model.load_state_dict(torch.load(our_config['current_model']))
    model = vision_model().cuda()
    model.load_state_dict(torch.load(our_config['current_model']))
    model.eval()

    # DRO_trainer=DRO(config).cuda()
    DRO_trainer = DRO().cuda()
    DRO_trainer.load_state_dict(model.state_dict(), strict=True)  # directly load all layers
    DRO_trainer.train()

    for param in DRO_trainer.parameters():  # when we train the P layer, it seems that unfreeze the downstream layer will help. we also had this observation before
        param.requires_grad = False

    if our_config['DRO_target_layer'] == 'B':
        for param in DRO_trainer.B.parameters():
            param.requires_grad = True

    optimizer = torch.optim.Adam(DRO_trainer.parameters(), lr=our_config['DRO_lr'])

    batchsize = our_config['batchsize']
    all_index = [i for i in range(len(train))]
    random.seed(our_config['DRO_seed'])

    for e in range(1, our_config['epochs_each_DRO_stage'] + 1):

        random.shuffle(all_index)

        # print(DRO_trainer.fc3.state_dict())

        for r in range(int(len(train) / batchsize)):  # no +1: in training, make sure the batchsize is stable

            ind_slice = all_index[r * batchsize : (r + 1) * batchsize]

            X = train[ind_slice, 1:]
            y = train[ind_slice, 0]

            X = torch.Tensor(X).to('cuda')
            X = torch.reshape(X, (-1, 3, 256, 256))
            # X=X[:,0:2,:,:]
            X[:, 2:3, :, :] = X[:, 2:3, :, :] / 255  # normalize the MR image channel

            # X=X/255
            y = torch.LongTensor(y).to('cuda')

            optimizer.zero_grad()

            if our_config['friend_in_DRO'] == 'PGD':
                X = LinfPGDAttack(model=model, features=X, labels=y, epsilon=1e-4, k=3, a=4e-5)

            loss, output = DRO_trainer(features=X, labels=y, W_minus_half=W_minus_half, DRO_coef=our_config['DRO_coef'])  # use PGD attacked images in each iteration
            # loss, output, repr_ = model(features=X, labels=y)
            # print(output.shape)
            l_numerical = loss.item()

            loss.backward()
            optimizer.step()

            model.load_state_dict(DRO_trainer.state_dict(), strict=True)  # directly load all layers, now for every iteration to perform PGD

        print(f"Epoch: {e}, Loss: {l_numerical}")

    if our_config['epochs_each_DRO_stage'] == 0:
        e = 0  # use these to quickly output the ERM model performance!!!!!
        l_numerical = 0  # use these to quickly output the ERM model performance!!!!!

    model.load_state_dict(DRO_trainer.state_dict(), strict=True)  # directly load all layers
    # print(model.cnn.fc2.state_dict()['weight'])

    # ------------------ test DRO model

    all_AUC = []
    all_ACC = []
    all_AUPRC = []

    all_balance_AUC = []
    all_balance_ACC = []
    all_balance_AUPRC = []

    out = open(our_config['performance_record_file'], 'a', newline='', encoding='utf-8')
    csv_write = csv.writer(out, dialect='excel')

    for filename in filename_list:

        print('Now testing the test set in ' + filename)
        noisy_train, noisy_val, noisy_test, noisy_test_balance = load_and_split(filename=filename)

        PRED, metrics, REPR, REPR_inViT, PATCHES = pred_one_dataset_batch(model, dataset=noisy_test, output_repr=True, DRO_layer=our_config['DRO_target_layer'])
        print(metrics['cm'])
        print('ep' + str(e) + ' test AUC: ', metrics['AUC'])
        print('ep' + str(e) + ' test ACC: ', metrics['ACC'])
        print('ep' + str(e) + ' test AUPRC: ', metrics['AUPRC'])

        all_AUC.append(metrics['AUC'])
        all_ACC.append(metrics['ACC'])
        all_AUPRC.append(metrics['AUPRC'])

        PRED, metrics, REPR, REPR_inViT, PATCHES = pred_one_dataset_batch(model, dataset=noisy_test_balance, output_repr=True, DRO_layer=our_config['DRO_target_layer'])

        all_balance_AUC.append(metrics['AUC'])
        all_balance_ACC.append(metrics['ACC'])
        all_balance_AUPRC.append(metrics['AUPRC'])

    csv_write.writerow(sys.argv + [e, l_numerical] + all_AUC + all_ACC + all_AUPRC + [''] + all_balance_AUC + all_balance_ACC + all_balance_AUPRC)

    out.close()

    # torch.save(model.state_dict(), 'current_mnist_mlp8L_ep'+str(e)+'.pt')
    torch.save(model.state_dict(), 'current_mnist_vit.pt')
