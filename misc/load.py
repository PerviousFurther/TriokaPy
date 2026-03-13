import numpy as np
import matplotlib.pyplot as plt
import pickle

plt.style.use('seaborn-v0_8-muted')
np.set_printoptions(precision=4, suppress=True)

ppg_fs = 64  # Hz
acc_fs = 32

import os
if not os.path.exists('cache'):
    os.mkdir('cache')

def load_ppg_data(file_path):
    with open(file_path, 'rb') as f:
        data_dict = pickle.load(f, encoding='latin1')

    subject_id = data_dict['subject']
    ppg_signal = np.array(data_dict['signal']['wrist']['BVP']).flatten()
    acc_signal = np.array(data_dict['signal']['wrist']['ACC']).T
    hr_labels  = np.array(data_dict['label'])
    activity_labels = np.array(data_dict['activity']).flatten()

    return {
        "subject": subject_id,
        "ppg": ppg_signal,
        "acc": acc_signal,
        "label": hr_labels,
        "activity": activity_labels
    }

def load_ppg_mat(file_path, bpm_path):
    import scipy.io as io
    sig = io.loadmat(file_path)['sig']
    # 提取信号变量 'sig'

    # 获取各通道信号
    # ecg = sig[0, :]        # 第1行：ECG信号 [cite: 8]
    ppg1 = sig[1, :]       # 第2行：PPG通道1 [cite: 9]
    # ppg2 = sig[2, :]       # 第3行：PPG通道2 [cite: 9]
    acc = sig[3:6, :]      # 第4行：加速度 X轴 [cite: 10]
    label = io.loadmat(bpm_path)['BPM0'].flatten()
    activity = np.concat([np.repeat(1, len(label))])
    return {
        "subject": 'IEEE-SPC-2015',
        "ppg": ppg1,
        "acc": acc,
        "label": label,
        "activity": activity
    }

def load():
    print('Begin reading data...')
    series = 'S1'
    # series = 'S2'
    # series = 'S3'
    # series = 'S4'
    # series = 'S5'
    # series = 'S6'
    data = load_ppg_data(rf"datasets/PPG_FieldStudy/{series}/{series}.pkl")
    # series = '03_TYPE02'
    # data = load_ppg_mat(rf"datasets/IEEE_SPC_2015/Training_data/DATA_{series}.mat", 
    #                     rf"datasets/IEEE_SPC_2015/Training_data/DATA_{series}_BPMTrace.mat")
    print('Finished loading data.')
    import gc; gc.collect()

    return data, ppg_fs, acc_fs, series 