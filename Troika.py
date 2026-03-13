import numpy as np
import scipy.signal as ss
    
# @njit
def _regularized_m_focuss(A, b, x, p, lmbd, max_iter=10, epilson=1e-6):
    x = np.asarray(x)
    I = np.identity(len(b), dtype=np.complex128)
    ita = 2 * lmbd / np.abs(p)
    for ep in range(max_iter):
        W_k = np.diag(np.power(x, 1-p*0.5))
        A_k = A @ W_k
        A_h = A_k.conj().T
        q_k = A_h @ np.linalg.solve(A_k @ A_h + lmbd * I, b)
        x_old = x
        x = W_k @ q_k
        print(f'   [{ep + 1}] C(x): {np.linalg.norm(A @ x - b) ** 2 + ita * np.linalg.norm(x, ord=p)}')
        diff = np.linalg.norm(x - x_old) / np.linalg.norm(x_old)
        print(f'    diff: {diff}')
        if diff < epilson: break
    return np.abs(x) ** 2

def _kurtosis(spt): # excess kurtosis
    mu = np.mean(spt)
    rou = np.std(spt)
    return np.power((spt - mu) / rou, 4).mean() - 3

def _groups(Y, adj_mat):
    n = len(Y)
    m = Y.shape[1]
    visited = np.zeros(n, dtype=bool) # type: ignore
    
    res_buffer = np.zeros((n, m), dtype=float)
    group_count = 0
    
    for i in range(n):
        if visited[i]: continue
        visited[i] = True
        current_sum = Y[i].copy()
        stack = [i]
        while len(stack) > 0:
            u = stack.pop()
            neighbors = np.nonzero(adj_mat[u])[0]
            for v in neighbors:
                if not visited[v]:
                    visited[v] = True
                    current_sum += Y[v]
                    stack.append(v)
        res_buffer[group_count] = current_sum
        group_count += 1
    return res_buffer[:group_count]

try:
    import matplotlib.pyplot as plt
    # 1. 预设全局风格 (在函数外设置更好，这里保留在内但优化调用)
    plt.rcParams['font.sans-serif'] = ['Arial']
    line_color, fill_color = '#2C3E50', '#E74C3C'
    line_style_aux = {'color': '#34495E', 'linestyle': '--', 'linewidth': 1, 'alpha': 0.8}
    grid_style = {'color': 'gray', 'linestyle': '--', 'linewidth': 0.5, 'alpha': 0.3}
    plt_enable = True
except:
    plt_enable = False
    print('[WARNING] Plot is not enabled.')

def _plot_components(components_data, fs, filename=None, low_cut=None, high_cut=None, 
                    title_prefix="Component", figsize_unit=(7, 3), dpi=120,
                    time_vlines=None, time_hlines=None, freqs_input=None,
                    spectrum_vlines=None, spectrum_hlines=None):
    import gc
    import matplotlib.pyplot as plt
    # import matplotlib.gridspec as gridspec

    if not isinstance(components_data, list):
        components_data = [components_data]
    
    num_components = len(components_data)
    total_height = figsize_unit[1] * num_components + 0.6 * (num_components - 1) + 0.4
    
    # 2. 一次性创建子图，避免循环中 fig.add_subplot 的开销
    fig, axes = plt.subplots(num_components, 2, 
                             figsize=(figsize_unit[0] * 2, total_height), 
                             dpi=dpi)
    
    # 兼容只有一个组件的情况
    if num_components == 1:
        axes = np.expand_dims(axes, axis=0)

    # 3. 预计算公共变量
    # 假设所有组件长度一致，减少重复计算
    first_y, first_yf = components_data[0]
    n_pts = len(first_y) if first_y is not None else 0
    
    # 设定显示上限，超过此点数自动降采样（显示优化关键）
    max_pts_to_plot = 10000 
    step = max(1, n_pts // max_pts_to_plot)

    for i, (y, yf) in enumerate(components_data):
        ax_time, ax_freq = axes[i, 0], axes[i, 1]

        # --- 时间域图优化 ---
        if y is not None:
            # 降采样绘制：极大减少绘图压力
            y_plot = y[::step]
            t_plot = (np.arange(len(y))[::step]) / fs
            
            ax_time.plot(t_plot, y_plot, color=line_color, lw=1.2)
            
            if time_vlines is not None:
                for xc in np.atleast_1d(time_vlines): ax_time.axvline(x=xc, **line_style_aux)
            if time_hlines is not None:
                for yc in np.atleast_1d(time_hlines): ax_time.axhline(y=yc, **line_style_aux)

            ax_time.set_title(f"{title_prefix} {i+1} | Time Domain", loc='left', fontsize=11, fontweight='bold', pad=8)
            ax_time.set_ylabel("Amplitude")
            ax_time.grid(True, **grid_style)
            ax_time.spines[['top', 'right']].set_visible(False)

        # --- 频谱域图优化 ---
        if yf is not None:
            if freqs_input is None:
                current_freqs = np.fft.rfftfreq(int((len(yf) - 1) * 2), d=1/fs)
            else:
                current_freqs = freqs_input
            
            # 频谱通常点数较少，若也很大建议同理降采样
            ax_freq.fill_between(current_freqs, yf, color=fill_color, alpha=0.7)
            ax_freq.plot(current_freqs, yf, color=fill_color, lw=0.5, alpha=0.9)

            if spectrum_vlines is not None:
                for xc in np.atleast_1d(spectrum_vlines): ax_freq.axvline(x=xc, **line_style_aux)
            if spectrum_hlines is not None:
                for yc in np.atleast_1d(spectrum_hlines): ax_freq.axhline(y=yc, **line_style_aux)

            ax_freq.set_title(f"{title_prefix} {i+1} | Spectrum", loc='left', fontsize=11, fontweight='bold', pad=8)
            
            # 计算 x 轴限制
            low_ratio = 1.0 if y is not None else 0.5
            high_ratio = 1.0 if y is not None else 2.0
            x_min = low_cut * low_ratio if low_cut is not None else 0
            x_max = high_cut * high_ratio if high_cut is not None else current_freqs.max()
            ax_freq.set_xlim(x_min, x_max)
            
            ax_freq.set_ylabel("Magnitude")
            ax_freq.grid(True, **grid_style)
            ax_freq.spines[['top', 'right']].set_visible(False)

        # 最后一行的横坐标标签
        ax_time.set_xlabel("Time (s)")
        ax_freq.set_xlabel("Frequency (Hz)")

    # 4. 布局微调 (比 constrained_layout 快)
    plt.tight_layout()
    
    if filename:
        # 使用 bbox_inches='tight' 可能会稍慢，但能确保保存完整，
        # 如果追求极致速度，去掉它。
        fig.savefig(filename, dpi=dpi)
    
    plt.close(fig)
    gc.collect()


class Troika:
    def __init__(self
        , N:int=4096
        , T:float=8.0
        , S:float=2.0
        , low_cut:float=0.4
        , high_cut:float=5.0
        , L:int=400
        , delta_hz:float=0.3
        , ssa_percentage:float=0.90
        # , ssa_grouping_thresold:float=0.1
        , ssr_lmbd:float=0.1
        , ssr_p:float=0.8
        , ssr_iter:int=5
        , spt_delta_s:float=0.48
        , spt_delta_w:float=0.61
        , spt_thresold:float=0.3
        , spt_theta_hz:float=0.18
        , spt_tau_hz:float=0.06
        , spt_init_high_gate_hz:float=2.5
        , spt_init_low_gate_hz:float=0.8
        , spt_valid_kurtosis:float=10.):
        """
        `fs`: Signal's sample rate.
        
        `N`: FFT Sample count and the unresolved vector size of the SSR stage.
        
        `T`: Time window of `T` seconds
        
        `S`: Incremental step of `S` seconds (generally S ≤ T / 2)
        
        `bandPassLowHz`, `bandPassHighHz`: Bandpass filtered range.
        
        `L`: Tractory matrix's height. (Or time step).

        `delta_hz`: SSA filter section selection radius, in hz.

        `ssa_percentage`: decide percentage of energy when pre-removed groups.

        `ssr_N`: Indicate the M * N matrix in constructing SSR section.
        
        `spt_delta_s`: Indicate spectrum peak tracking stage's delta_s. For heart rate searching range.4

        `spt_theta`: Decide the thresold indicate HR is largely flucuation.  

        `spt_tau`: Indicate the offset when HR largely flucation.

        `spt_delta_s`: Indicate the search range of base/harmonic frequency in spt.

        `spt_delta_w`: Indicate the wider search range of base/harmonic frequency in spt when failed tracking heart rate.

        Parameter below is metioned in JOSS, they should be same.
        `spt_init_low_gate_hz`, `spt_init_high_gate_hz`: 
            Gate for heart rate initialization. 
            specified negative value and disable the gate operation.
        
        `spt_valid_kurtosis`: 
            Gate kurtosis for initialization, use kurtosis to detect quality of
            sparse spectrum. higher value to set more strictly constraints.  
        """
        self._N = int(N) 
        self._T = float(T) 
        self._S = float(S) # if S > T / 2 else T / 2
        self._low_cut_hz = float(low_cut)
        self._high_cut_hz = float(high_cut)
        self._delta_hz = float(delta_hz)
        # SSA
        self._ssa_L = int(L)
        self._ssa_per = float(ssa_percentage)
        # SSR
        self._ssr_p = ssr_p
        self._ssr_lmbd = ssr_lmbd
        self._ssr_iter = ssr_iter
        # SPT
        self._spt_ds = float(spt_delta_s)
        self._spt_dw = float(spt_delta_w)
        self._spt_ths = float(spt_thresold)
        self._spt_tau = float(spt_tau_hz)
        self._spt_theta = float(spt_theta_hz)
        self._spt_low = float(spt_init_low_gate_hz)
        self._spt_high = float(spt_init_high_gate_hz)
        self._spt_kur = float(spt_valid_kurtosis)


    def _preprocess(self, Y, fs, ft=None):
        # Y = ss.detrend(data)
        Y = np.asarray(Y)
        Y = Y - np.mean(Y) / np.std(Y)
        match ft:
            case _:
                sos = ss.butter(N=4, 
                    Wn=[self._low_cut_hz, self._high_cut_hz], fs=fs,
                    btype='bandpass', output='sos')
                return np.asarray(ss.sosfiltfilt(sos, Y))




    def _ssa(self, Y, acc, fs, acc_hz, last_bpm_hz):
        # Embedding
        M = len(Y)
        N = self._N
        L = self._ssa_L
        L = int(L if L < M // 2 else M // 2 - 1)
        K = int(M - L + 1)
        A = np.asarray([Y[i:i + L] for i in range(K)]).T # Build Hankel matrix. (L, K)
        U, S, Vh = np.linalg.svd(A, full_matrices=False)

        # Grouping
        d_ppg = 1 / fs
        ppg_freqs = np.fft.rfftfreq(N, d=d_ppg)

        noise_index = int(0)
        S_pst = S / S.sum()
        E_acc = 0.0
        for p in S_pst:
            E_acc += p
            noise_index += 1
            if E_acc > self._ssa_per:
                break

        # S_diff = np.diff(S)
        # # noise_gate = -np.sqrt(np.sum(S**2) / len(S)) * 0.1 # RMS as thresold.

        # noise_gate = np.mean(S_diff) * 0.1 # mean as thresold.
        # # noise_gate = -0.1

        # for i in range(len(S_diff)):
        #   if np.all(S_diff[i:] > noise_gate):
        #       noise_index = i
        #       break
        
        S  = S[:noise_index]
        U  = U[:, :noise_index]
        Vh = Vh[:noise_index]
        print(f'  S top {min(len(S), 10)}:\n   {S[:10]}{'...' if len(S) > 10 else ''}')
        
        Y_ugps = []
        for u, s, v in zip(U.T, S, Vh):
            m = np.outer(u * s, v)
            m = np.fliplr(m)
            Y_ugps.append(np.array([m.diagonal(i).mean() for i in range(K-1, -L, -1)]))
        Y_ugps = np.array(Y_ugps)
        print(f'   finish diagnoal avaraging.')
        print(f'    num groups before clustering: {len(Y_ugps)}')
        
        print(f'  start grouping...')

        # Clustering singular value. 
        # (From singular value aspect.)
        S_diff = np.diff(S)
        grp_indices = []
        current_group = []
        for i in range(len(S_diff)):
          if i > 0 and i < len(S_diff) - 1:
              if S_diff[i - 1] < S_diff[i] and S_diff[i + 1] < S_diff[i]:
                  if len(current_group) > 0:
                      grp_indices.append(current_group)
                      current_group = []
          current_group.append(i)
        if len(current_group) > 0:
           grp_indices.append(current_group)
        print(f'   grouping result: {grp_indices[:8]}{'...' if len(grp_indices) > 8 else ''}')
        Y_Sgv = np.asarray([np.sum(Y_ugps[indices], axis=0) for indices in grp_indices])

        # Group by w-correlation. 
        # (This use the correlation between time series for clustering)
        ws = np.concatenate([np.arange(1, L + 1), np.full(max(0, M - 2 * L + 1), L), np.arange(L - 1, 0, -1)])
        W_Y = Y_Sgv * ws
        mat_dot = W_Y @ W_Y.T
        mat_norms = 1 / np.linalg.norm(W_Y, axis=1, keepdims=True)
        mat_norms = mat_norms @ mat_norms.T
        w_rou = mat_dot * mat_norms
        print(f'   finish w-correlation caculation.')

        # Directly group by w-correlation matris.
        # (Same effect with hiarchy clustering)
        thresold = 0.85
        adj_mat = w_rou > thresold
        Y_Wgs = _groups(Y_Sgv, adj_mat)

        # Clustering by hiarchy clustering.
        # cor = 1 - np.abs(w_rou)
        # from scipy.cluster.hierarchy import linkage, fcluster
        # grps = fcluster(linkage(cor, method='average', metric='correlation'), 1 - thresold, 'distance')

        # RSSA Algorithm 2.17
        # (Caculate spectrum coefficients and judge what dominant frequency it locate in.)
        wi = np.array([0.0, self._spt_low, self._spt_high, self._spt_high * 2, fs / 2])
        use_ids = [1, 2]
        bins = [[] for _ in range(len(wi) - 1)]
        for yi, y in enumerate(Y_Wgs):
            M = len(y)
            yf = np.fft.rfft(y, n=N)
            Nm_y = np.abs(yf) ** 2 / 2
            percentage = Nm_y / np.sum(Nm_y)
            max_idx = 0
            max_val = -0.01
            for i in range(len(wi) - 1):
                low, high = wi[i:i+2] * N / fs
                low = int(np.ceil(low))
                high = int(np.floor(high))
                val = np.sum(percentage[low:high])
                if val > max_val:
                    max_idx = i
                    max_val = val
            if max_val > 1e-2:
                bins[max_idx].append(yi)
        Y_Ips = []
        for idx in use_ids:
            for i in bins[idx]:
                Y_Ips.append(Y_Wgs[i])
        Y_Ips = np.asarray(Y_Ips)

        print(f'   finish clustering.')
        print(f'   num groups after clustering: {len(Y_Ips)}')

        # Reconstruct.
        print(f'  start reconstructing...')
        
        # (Remove by indices).
        if acc is not None:
            acc = np.atleast_1d(acc)
            acc_N = int(N // np.floor(fs / acc_hz))
            acc_spts = [np.abs(np.fft.rfft(acc, n=acc_N)) for acc in acc]
            msks = np.zeros_like(acc_spts[0], dtype=bool)
            for ac in acc_spts:
                indices = ss.find_peaks(ac, .5 * np.max(ac))[0]
                msks[indices] = True
                
            exclude_hz = []
            for i, v in enumerate(msks):
                if v: exclude_hz.append(i * acc_hz / acc_N)

            msks = np.zeros_like(ppg_freqs, dtype=bool) # TODO: Maybe notch filtering is better. 
            for hz in exclude_hz:
                index = int(np.round(hz * N / fs))
                msks[index] = True
                for v in range(2):    
                # for v in range(int(np.ceil(0.02 * N / hz))):
                    msks[min(index + v, len(msks) - 1)] = True
                    msks[max(index - v, 0)] = True
        else:
            msks = np.zeros_like(ppg_freqs)
            exclude_hz = []
        
        if last_bpm_hz is not None: # Protect heart rate besides. 
            delta = int(np.floor(self._delta_hz * N / fs))
            index = int(np.round(last_bpm_hz * N / fs))
            for i in range(index - delta, index + delta):
                msks[i] = False

        print(f'   finish mask build.\n'
              f'    signal have these frequencies will be exclude:\n'
              f'     {np.where(msks)[0][:10] * fs / N}{'...' if len(exclude_hz) > 10 else ' '}')

        Y = []
        for i, y in enumerate(Y_Sgv):
            spts = np.abs(np.fft.rfft(y, n=N))
            ids = ss.find_peaks(spts, 0.5 * np.max(spts))[0]
            print(f'    group [{i}]: spectrum have following dominate frequencies:\n'
                  f'     {ids[:min(10, len(ids))] * fs / N}{'...' if len(ids) > 10 else ' '}(hz).')
            if len(ids) == 0: continue # skip all zero.
              
            spts = np.zeros_like(spts, dtype=bool)
            spts[ids] = True
            if np.logical_and(msks, spts).any(): print('   [DISCARD]')
            else: Y.append(y)

        if len(Y) == 0:
            print(f'    [WARNING] No any peak can be found in current time window!')
            Y = Y_Sgv
        print(f'    num of final signal components: {len(Y)}')
        print(f'   finish removing noisy components.')

        return np.sum(np.asarray(Y), axis=0), Y_Sgv, Y_ugps, ppg_freqs





    def _sparse_signal_reconstruction(self, Y, fs):
        M = len(Y)
        N = self._N


        Phi = np.exp(2j * np.pi / N * np.outer(np.arange(M), np.arange(N)))
        low_cut, high_cut = self._low_cut_hz, self._high_cut_hz
        delta_f1 = int(low_cut * N / fs - 1); delta_f2 = int(high_cut // 2 * N / fs + 1)
        selected_indices = np.unique(np.concatenate([
            np.arange(int(np.ceil(low_cut * N // fs - delta_f1)), int(high_cut * N // fs + delta_f2)),
            np.arange(int(np.ceil(N - high_cut * N / fs + 1 - delta_f2)), int(N - low_cut * N / fs + 1 + delta_f1))
        ]))
        # selected_indices = np.arange(N)
        Phi = Phi[:, selected_indices]
        
        print(f'  begin Regularized M-Focuss...')
        partial = _regularized_m_focuss(Phi, Y, np.ones(Phi.shape[1]), self._ssr_p, self._ssr_lmbd, self._ssr_iter)

        full_spectrum = np.zeros(N, dtype=complex)
        full_spectrum[selected_indices] = partial
        
        return np.abs(full_spectrum), np.fft.fftfreq(N, d=1/fs)
        






    def _spectrum_peak_tracking(self, Yf, fs, history, N_prev, h, delta_s):
        N = self._N
        
        if N_prev is None:
            low_idx = int(np.ceil(self._spt_low * N / fs)) if self._spt_low >= 0 else 0
            high_idx = int(self._spt_high * N / fs) if self._spt_high >= 0 else len(Yf)
            if low_idx >= high_idx:
                print(f'  [WARNING] SPT gate is overlapped {low_idx}-{high_idx}, tracking on full spectrum.')
                low_idx = 0
                high_idx = len(Yf)

            rng = Yf[low_idx:high_idx]
            k = _kurtosis(rng)
            if k < self._spt_kur:
                print(f'  Skipping initialization, kurtosis bad: {k:.4f}.')
                history.append(0)
            else: 
                pk_ids = ss.find_peaks(rng)[0]
                if len(pk_ids):
                    N_prev = pk_ids[np.argmax(rng[pk_ids])] + low_idx
                    # Should wrap to positive frequency? 
                    # Never trigger in experiments since signal are real signal.
                    # if N_prev > N // 2 - 1:
                    #     N_prev = N - N_prev 
                    hr_hz = N_prev * fs / N
                    print(f'  Initialize by: {hr_hz:.4f}(hz) (N_prev: {N_prev}).')
                    for i in range(len(history)):
                        history[i] = hr_hz
                    history.append(hr_hz)
                else:
                    print(f'  Skip initialize, no peak found in current window.')
            return N_prev, int(h), int(delta_s), True
        else:
            large_change = False
            R0_beg, R0_end = max(N_prev - delta_s, 0), N_prev + delta_s
            R0 = Yf[R0_beg:R0_end]
            yita = .5 * max(R0) # Hard code percentage? 
            R0_peaks = ss.find_peaks(R0, yita)[0]
            n_R0p = len(R0_peaks)
            hrs = R0_peaks[np.argpartition(R0[R0_peaks], -min(3, n_R0p))[-min(3, n_R0p):]] + R0_beg \
                if n_R0p else np.asarray([]) # Heart rate candidates.

            R1_beg, R1_end = max(2 * (N_prev - delta_s - 1) + 1, 0), 2 * (N_prev + delta_s - 1) + 1
            R1 = Yf[R1_beg:R1_end]
            R1_peaks = ss.find_peaks(R1, yita)[0]
            n_R1p = len(R1_peaks)
            hns = R1_peaks[np.argpartition(R1[R1_peaks], -min(3, n_R1p))[-min(3, n_R1p):]] + R1_beg \
                if len(R1_peaks) else np.asarray([]) # Heart rate hamonric candidates.
            
            # default Case 3.
            N_ba = int(N_prev)
            if len(hrs) or len(hns):
                found_harmonic_related = False
                # Case 1:
                for N_hr in hrs:
                    for N_hn in hns:
                        if 1.95 < N_hn / N_hr < 2.05:
                            found_harmonic_related = True
                            N_ba = int(N_hr)
                            print(f'  find harmonic relation pair: '
                                  f'{N_hn * fs / N:.4f}/{N_hr * fs / N:.4f}(hz) -> {N_hn / N_hr:.4f}(time).'
                                  f'(N_ba: {N_ba})')
                            break # small index of N_hr have greater spectrum.
                    if found_harmonic_related:
                        break
                # Case 2:
                if not found_harmonic_related:
                    hrs = np.concatenate((hrs, (hns - 1) // 2 + 1))
                    idx = np.argmin(np.abs(hrs - N_prev))
                    N_ba = int(hrs[idx])
                    print(f'  find related heart rate: {N_ba * fs / N:.4f}(hz) (N_ba: {N_ba})')


            if N_ba > N // 2 - 1:
                print(f'   [ERROR] Entering negative frequency, however, wrap to positive.')
                N_ba = N - N_ba # Wrap to positive frequency? (Might not trigger if previous operation is correct.)

            # Verification
            tau   = int(max(self._spt_tau * N / fs, 1))
            theta = int(max(self._spt_theta * N / fs, 3))
            
            if N_ba - N_prev >= (theta):
                Nww = N_ba
                N_ba = N_prev + tau
                large_change = 1
            elif N_ba - N_prev <= (-theta):
                Nww = N_ba
                N_ba = N_prev - tau
                large_change = -1
                
            # if abs(N_ba - N_prev) >= theta:
            #     Nww = N_ba
            #     N_ba = N_prev
            #     large_change = np.sign(Nww - N_prev)

            if large_change:
                print(f'  theta: {theta / N * fs}(hz):({theta}), tau: {tau / N * fs}(hz):({tau})')
                print(f'  Heart rate occur large change ({'+' if large_change > 0 else '-'}): '
                      f'{Nww * fs / N} - {N_prev * fs / N} = {(Nww - N_prev) * fs / N}(hz):({Nww - N_prev})')


            if N_ba == N_prev:
                h += 1
                print('  Heart rate estimate remain unchanged.')
            else:
                h = 0

            if h > 3:
                print(f'   Unchanged status remain for multiple time: {h} time.')

                delta_s = int(np.round(self._spt_dw * N // fs)) # set wider hr search range. 

                y = history[-20:]
                ly = min(20, len(y))
                x = np.arange(ly)

                BPM_predict = np.polynomial.polynomial.Polynomial.fit(x, y, deg=3)(ly)
                BPM_prev = history[-1]
                g = int(max(0.01 * N / fs, 1))
                if BPM_predict - BPM_prev >= 0.05: # 3 bpm.
                    N_ba = N_prev + g
                    print(f'    Lose track, greater (+).')
                elif BPM_predict - BPM_prev <= -0.05:
                    N_ba = N_prev - g
                    print(f'    Lose track, smaller (-).')
                # h = 0
            else:
                delta_s = int(np.round(self._spt_ds * N / fs))  # set narrow hr search range. 

            print(f'  Verified heart rate: {N_ba * fs / N:.4f}(hz) (N: {N_ba})')
            history.append(N_ba * fs / N)
            return int(N_ba), int(h), int(delta_s), large_change
            # for i in range(N0_beg, N0_end):
                

                

    def execute(self, ppg:np.ndarray, acc:np.ndarray|None, fs:float, plot:bool=True, folder:str | None=None, hint_init_hz:float|None=None):
        """
        Assume `ppg` with same length of `acc[:]`
        """
        import os
        
        if plot:
            if not os.path.exists(f'{folder}/ssa'):
                os.mkdir(f'{folder}/ssa')
            if not os.path.exists(f'{folder}/ssr'):
                os.mkdir(f'{folder}/ssr')
            if not os.path.exists(f'{folder}/acc'):
                os.mkdir(f'{folder}/acc')
            if not os.path.exists(f'{folder}/grouped'):
                os.mkdir(f'{folder}/grouped')
            if not os.path.exists(f'{folder}/ungrouped'):
                os.mkdir(f'{folder}/ungrouped')
            if not os.path.exists(f'{folder}/estimate'):
                os.mkdir(f'{folder}/estimate')

        ppg = np.asarray(ppg)
        acc = None if acc is None else np.asarray(acc)
        ppg_step = int(self._S * fs)
        acc_step = None if acc is None else int(self._S * fs) # type: ignore 
        data_len = len(ppg)
        
        window_len = int(self._T * fs)

        h = 0
        history_bpm_hz = []        
        N = self._N
        delta_s = int(np.round(self._spt_ds * N / fs))
        last_bpm_hz = hint_init_hz 
        N_prev = int(np.round(last_bpm_hz * N / fs)) if last_bpm_hz is not None else None
            
        for ep in range(0, (data_len - window_len) // ppg_step + 1): 
            try:
                print(f'\nBegin epsiode {ep}:')
                ppg_begin = ep * ppg_step
                ppg_end = min(data_len, ppg_begin + window_len)
                ppg_raw = ppg[ppg_begin:ppg_end]
                ppg_view = np.asarray(self._preprocess(ppg_raw, fs, ft='butter'))
                if acc is not None:
                    acc_begin = ep * acc_step # type: ignore
                    acc_end = min(len(acc[0]), acc_begin + acc_step) # type: ignore
                    acc_view = np.asarray([self._preprocess(ac[acc_begin:acc_end], fs, ft='butter') for ac in acc])
                else:
                    acc_view = None
                
                # A. Signal decomposition.
                print(f' A. Signal decomposition...')
                cleaned, Y_grouped, Y_ungrouped, ppg_freqs = \
                    self._ssa(ppg_view, acc_view, fs, fs, last_bpm_hz)
                cleaned_filtered = self._preprocess(cleaned, fs, ft='butter')
                # cleaned_filtered = cleaned
                # cleaned_filtered = ppg_view
        
                # B. Temporal difference.
                print(f' B. Temporal difference...')
                # diffed = None
                # if last_bpm_hz is not None:
                #     diffed = np.diff(cleaned_filtered, n=2)
                # else:
                #     diffed = None
                diffed = np.diff(cleaned_filtered, n=2)
        
                # C. SSR
                print(f' C. Sparse Signal Reconstruction...')
                r_spectrums, freqs = self._sparse_signal_reconstruction(diffed if diffed is not None else cleaned_filtered, fs)
                
                # D. Spectrum peak tracking.
                print(f' D. Spectrum peak tracking...')
                N_prev, h, delta_s, large_change = self._spectrum_peak_tracking(r_spectrums, fs, history_bpm_hz, N_prev, h, delta_s)
        
        
                # Plot 
                if plt_enable and plot and large_change:
                    print(' plotting...')
                    ids = ss.find_peaks(r_spectrums)[0]
                    hz = (ids[np.argmax(r_spectrums[ids])]) * fs / N
                    _plot_components((None, r_spectrums), fs, 
                                        f"{folder}/ssr/result_{ep}.png", 
                                        low_cut=self._low_cut_hz, high_cut=self._high_cut_hz, 
                                        spectrum_vlines=[hz, last_bpm_hz if last_bpm_hz is not None else 0.0, history_bpm_hz[-1]], 
                                        freqs_input=freqs)
                    _plot_components((history_bpm_hz, None), fs, 
                                        f"{folder}/estimate/history_{ep}.png")
                    
                    if ppg_freqs is not None:
                        # _plot_w_mat(w_mat, None, f"cache/w_mat_{ep}.png")
                        # print('  finish w-mat')
                        if Y_grouped is not None:
                            _plot_components([_plot_data_from_time_series(s, n=N) for s in Y_grouped], fs,
                                                f'{folder}/grouped/component_{ep}.png', low_cut=0.4, high_cut=8.0, 
                                                freqs_input=ppg_freqs, spectrum_vlines=history_bpm_hz[-1])
                        print('  finish grouped.')
        
                        if Y_ungrouped is not None:
                            _plot_components([_plot_data_from_time_series(s, n=N) for s in Y_ungrouped], fs,
                                                f'{folder}/ungrouped/component_{ep}.png', low_cut=0.4, high_cut=8.0, 
                                                freqs_input=ppg_freqs, spectrum_vlines=history_bpm_hz[-1])
                        print('  finish ungrouped.')
        
                        plot_together = []
                        if ppg_raw is not None:
                            plot_together.append(ppg_raw)
                        if ppg_view is not None:
                            plot_together.append(ppg_view)
                        if cleaned_filtered is not None:
                            plot_together.append(cleaned_filtered)
                        if diffed is not None:
                            filled_diff = np.pad(diffed, (0, len(cleaned_filtered) - len(diffed)), mode='constant', constant_values=(0, 0))
                            plot_together.append(filled_diff)
                        if plot_together:
                            _plot_components([_plot_data_from_time_series(s, n=N) for i, s in enumerate(plot_together)], fs,
                                                f"{folder}/ssa/comparation_{ep}.png", 
                                                low_cut=self._low_cut_hz * 0.8, high_cut=self._high_cut_hz * 1.4, 
                                                freqs_input=ppg_freqs, spectrum_vlines=history_bpm_hz[-1])
                            
                        print('  finish ssa result comparation plot.')
        
                    if acc is not None:
                        for i, ac in enumerate(acc_view): # type: ignore
                            # print(f'thresold: {thresold:.4f}')、
                            s = np.abs(np.fft.rfft(ac, n=N))
                            m = np.max(s)
                            ids = ss.find_peaks(s, .5 * m)[0]
                            _plot_components((ac, s), fs,
                                        f"{folder}/acc/bandpass_{i}_{ep}.png",
                                        low_cut=self._low_cut_hz * 0.8, high_cut=self._high_cut_hz * 1.4,
                                        spectrum_hlines=[0.5*m, m],
                                        spectrum_vlines=ids / N * fs)
                        print(f'finish acc.')
        
                last_bpm_hz = None if N_prev is None else N_prev * fs / N 
            except np.linalg.LinAlgError:
                print(' [ERROR] linalg error! fill with last value.')
                history_bpm_hz.append(history_bpm_hz[-1])
        
        return np.asarray(history_bpm_hz)
    



def _plot_w_mat(mat, main:float|None=None, filename=None):
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(8, 6))
    im = plt.imshow(mat, cmap='Blues', origin='upper')
    if main is not None:
        plt.axvline(x=main, color='black', linewidth=1)
        plt.axhline(y=main, color='black', linewidth=1)
    plt.colorbar(im, label='W-Correlation')
    plt.title('W-Correlation Matrix')
    plt.xlabel('Component Index')
    plt.ylabel('Component Index')
    plt.tight_layout()
    if filename is not None:
        fig.savefig(filename)
    plt.close(fig)





# @njit
def _focuss(A, b, x, l=2, max_iter=10, tol=1e-6):
    for _ in range(max_iter):
        W_k = np.diag(x**l)
        q_k = np.linalg.pinv(A @ W_k) * b
        x_old = x.copy()
        x = W_k * q_k
        if x - x_old < tol:
            break
    return x

def _plot_data_from_time_series(component, n=None):
    if n is None:
        return (component, np.abs(np.fft.rfft(component)))
    else:
        return (component, np.abs(np.fft.rfft(component, n=n)))
    
def _plot_data_from_spectrum_series(component, N=None):
    if N is None:
        return (None, component)
    else:
        return (np.fft.fft(component, n=N).real, component)