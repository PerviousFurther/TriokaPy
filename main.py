import numpy as np
import matplotlib.pyplot as plt
import misc.load
from scipy import stats  # 用于计算 Pearson 相关系数

import os
from Troika import Troika

T = 8
S = 2
N = 1024
L = 80
low_cut = 0.5
high_cut = 4
low_gate = 0.8
high_gate = 2.5

# kind = 0
kind = 1
# kind = 2
if kind == 0:
    estiminator = Joss(N=N, T=T, S=S, 
                       low_cut=low_cut, hight_cut=high_cut,
                       ssr_iter=5, 
                       spt_init_low_gate_hz=low_gate, spt_init_high_gate_hz=high_gate)
    
elif kind == 1:
    estiminator = Troika(N=N, L=L, delta_hz=0.3, T=T, S=S, 
                         low_cut=low_cut, high_cut=high_cut,
                         spt_theta_hz=0.08, 
                         spt_init_low_gate_hz=low_gate, spt_init_high_gate_hz=high_gate)
else:
    estiminator = RandomForest(T=T, S=S)

data, ppg_fs, acc_fs, series = misc.load.load()

ppg:np.ndarray = data['ppg']
acc:np.ndarray = data['acc']
label:np.ndarray = data['label']

kind_folder = f'cache/{estiminator.__class__.__name__}'
series_folder = f'{kind_folder}/{series}' 
if not os.path.exists(kind_folder):
    os.mkdir(kind_folder)
if not os.path.exists(series_folder):
    os.mkdir(series_folder)


activity = data['activity']
index = 0
group = 0

def _plot_bland_altman(pred, truth, group_id, act_id):
    """绘制 Bland-Altman 图以分析测量一致性"""
    mean = (pred + truth) / 2
    diff = pred - truth
    md = np.mean(diff)
    sd = np.std(diff, axis=0)

    plt.figure(figsize=(10, 6))
    plt.scatter(mean, diff, alpha=0.5, color='royalblue')
    plt.axhline(md, color='red', linestyle='--', label=f'Mean Diff: {md:.2f}')
    plt.axhline(md + 1.96 * sd, color='gray', linestyle=':', label=f'Upper LoA (+1.96SD): {md + 1.96*sd:.2f}')
    plt.axhline(md - 1.96 * sd, color='gray', linestyle=':', label=f'Lower LoA (-1.96SD): {md - 1.96*sd:.2f}')
    
    plt.title(f'Bland-Altman Plot (Act: {act_id})', fontsize=14)
    plt.xlabel('Mean of Pred and Truth (BPM)', fontsize=12)
    plt.ylabel('Difference (Pred - Truth) (BPM)', fontsize=12)
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{series_folder}/bland_altman_{group_id}_{act_id}.png')
    plt.close()

while index < len(activity):
    act = int(np.round(activity[index]))
    if act == 0:
    #if act != 3:
        index += 1
    # elif act == 3:
    else :
        group += 1
        print(f'\n[MESSAGE] Processing Activity: {act}, Group: {group}\n')
        
        # 寻找当前活动的结束边界
        end_index = index + 1
        while end_index < len(activity) and np.round(activity[end_index]) == act: 
            end_index += 1
        
        # 时间转换
        begin_second = index / 4
        end_second = end_index / 4
        ppg_begin, ppg_end = int(begin_second * ppg_fs), int(end_second * ppg_fs)
        acc_begin, acc_end = int(begin_second * acc_fs), int(end_second * acc_fs)
        
        # 计算 Label 的索引范围
        label_begin = int(begin_second // S)
        label_end = int((end_second - T + S) // S)
        
        # np.savetxt('ppg.csv', ppg[ppg_begin:ppg_end], delimiter=',', fmt='%s')
        # np.savetxt('label.csv', label[label_begin:label_end], delimiter=',', fmt='%s')
        # import csv

        # with open('acc.csv', 'w', newline='') as f:
        #   writer = csv.writer(f)
        #       for row in zip(*acc[:, acc_begin:acc_end]):
        #       writer.writerow(row)
        import scipy.signal as ss
        resample_count = int(25 * (end_second - begin_second))
        acc_view = np.array(ss.resample(acc[:, acc_begin:acc_end], resample_count, axis=1))
        ppg_view = np.array(ss.resample(ppg[ppg_begin:ppg_end], resample_count))
        # 执行 Troika 算法
            
        actset = f'act-{group}-{act}'
        prefix = f'{series_folder}/{actset}'
        if not os.path.exists(prefix):
            os.mkdir(prefix)
        bpm = estiminator.execute(ppg_view,
                             acc_view,
                             25,
                             plot=False,
                             folder=prefix,
                             # hint_init_hz=label[label_begin] / 60
                             )
        bpm = np.asarray(bpm) * 60
        hr_label = label[label_begin:label_end]

        # 长度对齐 (防止滑动窗口产生的1-2个样本差异)
        min_len = min(len(bpm), len(hr_label))
        bpm = bpm[:min_len]
        hr_label = hr_label[:min_len]

        if min_len > 1:
            # 1. 计算 Pearson 相关系数
            pearson_corr, _ = stats.pearsonr(bpm, hr_label)
            mae = np.mean(np.abs(bpm - hr_label))
            print(f'>>> Result: Pearson R = {pearson_corr:.4f}, MAE = {mae:.2f}')

            # 2. 绘制常规对比图
            time_axis = np.arange(min_len)
            plt.figure(figsize=(24, 5), dpi=150)
            plt.plot(time_axis, hr_label, label='Ground Truth', color='green', linewidth=2)
            plt.plot(time_axis, bpm, label=f'Troika (R={pearson_corr:.2f})', color='blue', linestyle='--')
            plt.title(f'Activity {act} - Heart Rate Comparison', fontsize=14)
            plt.xlabel('Segments', fontsize=12)
            plt.ylabel('BPM', fontsize=12)
            plt.legend()
            plt.grid(True, linestyle=':', alpha=0.6)
            plt.savefig(f'{series_folder}/result_{actset}.png')
            plt.close()

            # 3. 绘制 Bland-Altman 图
            _plot_bland_altman(bpm, hr_label, group, act)
        
        # 重要：更新 index 到当前活动的末尾，避免死循环
        index = end_index

print(f"\nAll activities processed. Check the '{series_folder}' for results.")