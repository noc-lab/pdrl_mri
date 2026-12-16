import matlab.engine

eng = matlab.engine.start_matlab()
print('matlab engine started')


import os
import random
import sys

split_seed = sys.argv[1]
DRO_total_stages = sys.argv[2]
epochs_each_DRO_stage = sys.argv[3]
ERM_training = sys.argv[4]
starting_model = sys.argv[5]
coef_P = sys.argv[6]
coef_B = sys.argv[7]
coef_0 = sys.argv[8]
coef_1 = sys.argv[9]
coef_2 = sys.argv[10]
coef_3 = sys.argv[11]
friend_in_DRO = sys.argv[12]
random.seed(8)

os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ['CUDA_VISIBLE_DEVICES'] = '2'


DRO_total_stages = int(float(DRO_total_stages))
epochs_each_DRO_stage = epochs_each_DRO_stage
# epochs_each_DRO_stage='0'


# DRO_total_stages=500
# epochs_each_DRO_stage='1'


noisy_sample_used = '10000'


DRO_target_layer_list = [random.sample(['P', 'B'], 1)[0] for i in range(DRO_total_stages)]
DRO_seed_list = [str(random.randint(1, 10000)) for i in range(DRO_total_stages)]


DRO_coef = {
    'P': coef_P,  # for ks noise
    'B': coef_B,
    '0': coef_0,
    '1': coef_1,
    '2': coef_2,
    '3': coef_3,
    '4': None,
    '5': None,
}


DRO_lr = '1e-5'
performance_record_file = 'results_mnist.csv'


DRO_target_layer_list = ['B']


friend_in_DRO = friend_in_DRO


for i, DRO_target_layer in enumerate(DRO_target_layer_list):

    print('Now stage ' + str(i))

    if os.path.exists('break_flag'):
        print('manually stopped')
        break

    # -------------------------- ERM training

    if ERM_training == 'yes':
        ERM_model = 'None'
        mode = 'ERM'
        os.system("python mlp_train_mnist_StopGradVer.py %s %s %s %s %s %s %s %s %s %s %s" % (ERM_model, mode, DRO_coef[DRO_target_layer], DRO_lr, epochs_each_DRO_stage, 'results_mnist_erm.csv', DRO_seed_list[i], noisy_sample_used, str(DRO_target_layer), friend_in_DRO, split_seed))

        sys.exit('Designed stop: ERM training finished.')

    # ---------------   generate the repr vectors needed for W estimation

    if starting_model == 'default':

        if i == 0:
            ERM_model = 'ERM_model.pt'
            # ERM_model='current_mnist_vit.pt'
        else:
            ERM_model = 'current_mnist_vit.pt'

    else:
        ERM_model = starting_model

    # --------------------------

    mode = 'estimate'
    os.system("python mlp_train_mnist_StopGradVer.py %s %s %s %s %s %s %s %s %s %s %s" % (ERM_model, mode, DRO_coef[DRO_target_layer], DRO_lr, epochs_each_DRO_stage, performance_record_file, DRO_seed_list[i], noisy_sample_used, str(DRO_target_layer), friend_in_DRO, split_seed))

    if DRO_target_layer == 'B':
        os.system("python gen_all_3d.py %s %s %s" % (noisy_sample_used, '512', '1'))

    try:
        eng.cvxTC2_sdp(nargout=0)
    except:
        print('matlab crushed, try to restart')
        del eng
        eng = 0
        eng = matlab.engine.start_matlab()  # in case that strange error happen
        eng.cvxTC2_sdp(nargout=0)

    # cmd='''/data/brhao/MATLAB/R2018b/bin/matlab -nodisplay -r "run('cvxTC2_sdp.m');exit;"'''
    # cmd='''/data/brhao/MATLAB_2022/bin/matlab -nodisplay -r "run('cvxTC2_sdp.m');exit;"'''

    # os.system(cmd)

    if os.path.exists('current_W_.mat'):
        print('matlab running well')  # add this check to make sure the previous issue of matlab failing to start won't influence the result
        os.system("mv current_W_.mat current_W.mat")
    else:
        print('MATLAB fails')
        raise RuntimeError('MATLAB failed to produce current_W_.mat')

    # ---------------   run DRO

    mode = 'DRO'

    os.system("python mlp_train_mnist_StopGradVer.py %s %s %s %s %s %s %s %s %s %s %s" % (ERM_model, mode, DRO_coef[DRO_target_layer], DRO_lr, epochs_each_DRO_stage, performance_record_file, DRO_seed_list[i], noisy_sample_used, str(DRO_target_layer), friend_in_DRO, split_seed))
