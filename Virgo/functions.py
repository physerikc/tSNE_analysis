import os
import pandas as pd
import numpy as np
import gc
import glob
import uproot
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.manifold import TSNE

from datetime import datetime, timedelta
from astropy.time import Time

import matplotlib.patheffects as path_effects

import seaborn as sns
import random

import functions as fc


# TRIGGERS

"This function takes the source path (string format) for the triggers and returns a DataFrame (.csv format) containing these triggers"

def read_triggers(source_triggers):
    trigcols = ['time', 'frequency', 'snr']
    
    dtypes = {
        'time': 'float64',
        'frequency': 'float32',
        'snr': 'float32'
    }
    
    # source_triggers = base + "/" + "triggers_total_" + run + ".csv"
    
    chunk_size = 10_000_000
    count = 0
    chunks = []
    
    for chunk in pd.read_csv(source_triggers, usecols=trigcols, dtype=dtypes, chunksize=chunk_size):
        print(f'Reading chunk: {count}')
        chunks.append(chunk)
        count += 1
    
        del chunk
        gc.collect()
    
    triggers = pd.concat(chunks, ignore_index=True)
    triggers = triggers.sort_values('time').reset_index(drop=True)
    
    unclustered_all = triggers.copy()

    return unclustered_all



# CLUSTERING

def clusteringGlitches(gltab, min_triggers, deltat, window_T):
    
    if len(gltab) == 0:
        return pd.DataFrame()

    table = gltab.sort_values(by='time').reset_index(drop=True).copy()
    times = table['time'].values

    deltas = np.diff(times)

    new_cluster_mask = np.concatenate([[False], deltas > deltat])
    table['cluster'] = np.cumsum(new_cluster_mask)

    counts = table['cluster'].value_counts().sort_index()
    
    valid_clusters = counts[counts >= min_triggers].index
    table_filtered = table[table['cluster'].isin(valid_clusters)].copy()

    if table_filtered.empty:
        return pd.DataFrame()

    unique_clusters = table_filtered['cluster'].unique()
    cluster_mapping = {old_id: new_id for new_id, old_id in enumerate(unique_clusters)}
    table_filtered['cluster'] = table_filtered['cluster'].map(cluster_mapping)
    
    summary_list = []
    
    '''df_clustered = table_filtered.copy()
    
    if df_clustered.empty:
        return pd.DataFrame()'''

    for cl, group in table_filtered.groupby('cluster'):
        # Encontra a linha/trigger com o maior SNR do grupo
        max_row = group.loc[group['snr'].idxmax()]
        peak_time = max_row['time']

        window_mask = (group['time'] >= peak_time - window_T/2) & (group['time'] <= peak_time + window_T/2)
        win_group = group[window_mask]
    
        summary_list.append({
            'cluster': cl,
            'num_triggers': len(win_group),
            'time': peak_time,                   # GPS Time oficial (dt=0 no pico SNR)
            'frequency': max_row['frequency'],   # Frequência central no pico
            'snr': max_row['snr'],               # SNR Máximo
            'tstart': win_group['time'].min(),
            'tend': win_group['time'].max(),
            'min_freq': win_group['frequency'].min(),
            'max_freq': win_group['frequency'].max()
        })

    return pd.DataFrame(summary_list)

def filter_intervals(triggers, gps_start, gps_end, intervals):
    
    intervals_crop = intervals[(intervals['int2'] >= gps_start) & (intervals['int1'] <= gps_end)].copy().sort_values('int1')
    intervals_crop['int1'] = intervals_crop['int1'].astype('float64')

    triggers_crop = triggers[(triggers['time'] >= gps_start) & (triggers['time'] <= gps_end)].copy().sort_values('time')

    if triggers_crop.empty or intervals_crop.empty:
        return pd.DataFrame(columns=triggers.columns)

    merged = pd.merge_asof(triggers_crop, intervals_crop, left_on='time', right_on='int1', direction='backward')
    # valid = merged[(merged['time'] >= merged['int1']) & (merged['time'] <= merged['int2'])]
    valid = merged[merged['time'] <= merged['int2']].copy()

    triggers_final = valid.drop(columns=['int1', 'int2'], errors='ignore')

    return triggers_final
    
def routine(current_day, end_day, unclustered, intervals, min_triggers, deltat, window_T,  tbins, fbins, 
            output_dir, global_cluster_ID=0, fmin=10, fmax=2048):

    os.makedirs(output_dir, exist_ok=True)
    trigger_count = []
    glitch_count = []

    all_glitches = []
    
    while current_day <= end_day:
        
        date_str = current_day.strftime('%Y-%m-%d')
        out_file = os.path.join(output_dir, f"glitches_{date_str}.parquet")

        if os.path.exists(out_file):
            print(f"Day {date_str} already processed. Skipping...")

            try:
                df_exist = pd.read_parquet(out_file)
                if not df_exist.empty:
                    
                    global_cluster_ID = df_exist['cluster'].max() + 1
                    
            except Exception:
                pass
            
            current_day += timedelta(days=1)
            continue

        day_start = datetime(current_day.year, current_day.month, current_day.day, 0, 0, 0)
        day_end   = datetime(current_day.year, current_day.month, current_day.day, 23, 59, 59)

        print(f"Processing day: {current_day.date()}")

        gps_start = Time(day_start, scale="utc").gps
        gps_end   = Time(day_end, scale="utc").gps

        # CONSIDER THE INTERVALS OF THE INTERFEROMETER ------------------------------
        gltab = unclustered[(unclustered['time'] >= gps_start) & (unclustered['time'] <= gps_end)].copy()

        gltab = gltab[(gltab['frequency'] >= fmin) & (gltab['frequency'] <= fmax)].copy()
        
        gltab = filter_intervals(gltab, gps_start, gps_end, intervals)
        gltab = gltab.sort_values(by="time").reset_index(drop=True)
        
        # CLUSTERING OF THE CURRENT DAY
        if not gltab.empty:
            clustered = clusteringGlitches(gltab, min_triggers, deltat, window_T)

        if not clustered.empty:
            # CREATE GLITCHGRAMS FOR CURRENT DAY ------------------------------
            clustered['cluster'] += global_cluster_ID
            global_cluster_ID = clustered['cluster'].max() + 1
            
            abs_out_file = os.path.abspath(out_file)
    
            try:
                clustered.to_parquet(abs_out_file, index=False)
                print(f"Successfully saved: {out_file}\n")
            except Exception as e:
                csv_file = abs_out_file.replace('.parquet', '.csv')
                clustered.to_csv(csv_file, index=False)
                print(f"Parquet failed ({e}). SAVED IN CSV: {csv_file}\n")

            all_glitches.append(clustered.copy())
            del clustered
        else:
            print(f"No valid clusters found for day {date_str}.\n")
            gltab = gltab.sort_values(by="time").reset_index(drop=True)

        del gltab
        gc.collect()
        
        current_day += timedelta(days=1)
        
    print(f"Processing complete. Next available global_cluster_ID: {global_cluster_ID}")
    
    if all_glitches:
        return pd.concat(all_glitches, ignore_index=True)
    else:
        return pd.DataFrame()

# VECTORIZATION

def filter_valid_glitches(unclustered, clustered, window_T, min_triggers):
    times_all = unclustered['time'].values
    indices_validos = []

    for i, row in enumerate(clustered.itertuples(index=False)):
        t_center = row.time
    
        tmin = t_center - window_T / 2
        tmax = t_center + window_T / 2

        i0 = np.searchsorted(times_all, tmin, side="left")
        i1 = np.searchsorted(times_all, tmax, side="right")
        
        # Conta quantos triggers caem dentro da janela do glitch
        n_triggers = i1 - i0
        
        # Mantém apenas se tiver 40 ou mais triggers
        if n_triggers >= min_triggers:
            indices_validos.append(i)
    
    # Retorna apenas as linhas do clustered que passaram no filtro
    return clustered.iloc[indices_validos].reset_index(drop=True)

def glitch_to_glitchgram(unclustered, clustered, labels, window_T=0.2, fmin=10, fmax=2048, tbins=41, fbins=30):
    """
    This function create one glitchgram from unclustered Omicron data, for each glitch.

    Parameters:
        df_triggers (dataFrame): A dataFrame of GPStimes of all triggers inside of some window.
        tmin, tmax (numbers): limits of GPStimes that contain all triggers of some glitch.
        fmin, fmax (numbers): frequency range for the glitchgram.
        n_time_bins (int): number of time bins.
        n_freq_bins (int): number of frequency bins.
        norm (boolean): True if you need normalize SNR values.

    Returns:
        array for some glitch: each entry is a SNR value from flattened (binsf × binst) matrix.
    """
    
    times_all = unclustered['time'].values
    freqs_all = unclustered['frequency'].values
    snrs_all  = unclustered['snr'].values
    
    vecs = []
    labs = []
    GPSs = []

    time_edges = np.linspace(-window_T/2, window_T/2, tbins+1)
    freq_edges = np.logspace(np.log10(fmin), np.log10(fmax), fbins+1)
    # target_bin = fbins // 2
    
    for i, row in enumerate(clustered.itertuples(index=False)):

        t_center = row.time
    
        tmin = t_center - window_T/2
        tmax = t_center + window_T/2

        i0 = np.searchsorted(times_all, tmin, side="left")
        i1 = np.searchsorted(times_all, tmax, side="right")
        
        times = times_all[i0:i1] - t_center
        freqs = freqs_all[i0:i1]
        snrs  = snrs_all[i0:i1]
    
        # df_triggers = pd.DataFrame({'time': times,'frequency': freqs,'snr': snrs})
        
        t_idx = np.digitize(times, time_edges) - 1
        f_idx = np.digitize(freqs, freq_edges) - 1
            
        # initial empty matrix
        A = np.zeros((fbins, tbins), dtype=float)
    
        for ti, fi, si in zip(t_idx, f_idx, snrs):
            if 0 <= ti < tbins and 0 <= fi < fbins:
                if si > A[fi, ti]:
                    A[fi, ti] = si

        # Translate A vertically to align row.frequency to the center
        '''f_ref_bin = np.digitize([row.frequency], freq_edges)[0] - 1
        f_ref_bin = np.clip(f_ref_bin, 0, fbins - 1)
        shift_f = target_bin - f_ref_bin
        
        A_shifted = np.zeros_like(A)
        for fi in range(fbins):
            new_fi = fi + shift_f
            if 0 <= new_fi < fbins:
                A_shifted[new_fi, :] = A[fi, :]'''

        '''# normalização do SNR 
        if len(snrs) > 0:
            snr_min = snrs.min()
            snr_max = snrs.max()
            if snr_max > snr_min:
                norm_snrs = (snrs - snr_min) / (snr_max - snr_min)
            else:
                norm_snrs = np.zeros_like(snrs)
        else:
            norm_snrs = snrs'''
        
        vecs.append(A.flatten(order="C"))
        GPSs.append(row.time)
        if labels: labs.append(row.label)

    '''vecs_final = np.array(vecs).astype('float32')
    GPSs_final = np.array(GPSs).astype('float32')
    if labels: labs_final = np.array(labs)'''

    vecs_final = np.array(vecs)
    GPSs_final = np.array(GPSs)
    if labels: labs_final = np.array(labs)
    
    if labels:
        return vecs_final, GPSs_final, labs_final
    else:
        return vecs_final, GPSs_final

# PLOT GLITCHGRAM

def create_glitchgram(unclustered, clustered, window_T, fmin=3, fmax=8192, tbins=41, fbins=30):
    
    all_glitchgrams = []
    rel_times = []
    center_freqs = []

    unclustered = unclustered.sort_values("time")
    
    times_all = unclustered['time'].values
    freqs_all = unclustered['frequency'].values
    snrs_all  = unclustered['snr'].values

    time_edges = np.linspace(-window_T/2, window_T/2, tbins+1)
    freq_edges = np.logspace(np.log10(fmin), np.log10(fmax), fbins+1)
    
    for i, row in enumerate(clustered.itertuples(index=False)):

        t_center = row.time
        f_center = row.frequency
        
        tmin = t_center - window_T/2
        tmax = t_center + window_T/2
    
        i0 = np.searchsorted(times_all, tmin, side="left")
        i1 = np.searchsorted(times_all, tmax, side="right")
    
        times = times_all[i0:i1] - t_center
        freqs = freqs_all[i0:i1]
        snrs  = snrs_all[i0:i1]

        t_idx = np.digitize(times, time_edges) - 1
        f_idx = np.digitize(freqs, freq_edges) - 1
            
        # initial empty matrix
        A = np.zeros((fbins, tbins), dtype=float)
    
        for ti, fi, si in zip(t_idx, f_idx, snrs):
            if 0 <= ti < tbins and 0 <= fi < fbins:
                if si > A[fi, ti]:
                    A[fi, ti] = si
                    
        '''# normalização do SNR 
        if len(snrs) > 0:
            snr_min = snrs.min()
            snr_max = snrs.max()
            if snr_max > snr_min:
                norm_snrs = (snrs - snr_min) / (snr_max - snr_min)
            else:
                norm_snrs = np.zeros_like(snrs)
        else:
            norm_snrs = snrs'''

        all_glitchgrams.append(A)
        rel_times.append(t_center)
        center_freqs.append(f_center)
    
    return all_glitchgrams, rel_times, center_freqs

def plot_grid(arr, times, freqs, title, max_plots=None, t_min=-1.0, t_max=1.0, f_min=10, f_max=1024):

    n_total = len(arr)
    if n_total == 0:
        print(f"Nenhum glitch encontrado em {title}")
        return

    # Limita a quantidade N de plots se max_plots for informado
    if max_plots is not None and max_plots > 0:
        arr = arr[:max_plots]
        times = times[:max_plots]
        freqs = freqs[:max_plots]
    
    n = len(arr)
    
    cols = 5
    rows = int(np.ceil(n / cols))
    
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.0, rows * 2.5))
    axes = np.atleast_1d(axes).flatten()
    
    # Exibe o total plotado em relação ao total existente no título
    fig.suptitle(f"{title} (Exibindo {n} de {n_total})", fontsize=12, fontweight='bold', y=1.02)
    
    # Define as marcas do grid a cada 0.1s
    time_ticks = np.arange(t_min, t_max + 0.1, 0.1)
    
    for i in range(n):
        # O 'extent' mapeia os pixels da matriz para as coordenadas reais [t_min, t_max, f_min, f_max]
        axes[i].imshow(arr[i], origin='lower', aspect='auto', extent=[t_min, t_max, f_min, f_max])

        # Configura as marcas do eixo X a cada 0.1s
        axes[i].set_xticks(time_ticks)
        
        # Adiciona a grade tracejada com transparência
        axes[i].grid(True, which='both', color='white', linestyle='--', linewidth=0.5, alpha=0.5)
        
        # Esconde os números das eixos para não poluir, mantendo apenas as linhas do grid
        axes[i].set_xticklabels([])
        axes[i].set_yticklabels([])
        
        # Remove os risquinhos dos eixos (ticks) deixando só as linhas de grade na imagem
        axes[i].tick_params(left=False, bottom=False)

        t_short = str(int(times[i]))[-7:]
        f_val = freqs[i]
        
        axes[i].set_title(f"#{i} - {t_short} - {f_val:.0f}", fontsize=9, pad=4)
        
    # Desativa os subplots vazios sobrantes na grade
    for j in range(n, len(axes)):
        axes[j].axis('off')
        
    plt.tight_layout()
    plt.show()
    plt.close()

# HDBSCAN*

def correlation_matrix(df_filtered, hdbscan_labels, noise):
    codigos, unicos = pd.factorize(df_filtered['label'])

    rotulos_unicos = list(unicos) + ['----- NO_LABEL']
    indices_seguros = np.where(codigos == -1, len(unicos), codigos)
    classes = pd.Index(rotulos_unicos)[indices_seguros]
    
    clusters_validos = np.asarray(hdbscan_labels)
    mask_no_noise = clusters_validos >= 0
    
    if noise: df_comparacao = pd.DataFrame({'Gravity_Spy': classes, 'HDBSCAN*': clusters_validos})
    else: df_comparacao = pd.DataFrame({'Gravity_Spy': classes[mask_no_noise], 'HDBSCAN*': clusters_validos[mask_no_noise]})
    
    matriz_normalizada = pd.crosstab(df_comparacao['Gravity_Spy'], df_comparacao['HDBSCAN*'], normalize='index') * 100

    return matriz_normalizada
    
def colors(hdbscan_labels):
    max_id_hdbscan = max(hdbscan_labels) if len(hdbscan_labels) > 0 else 0
    cores_base = list(sns.color_palette("tab20", 10))
    while len(cores_base) < max_id_hdbscan + 1:
        cores_base.extend(sns.color_palette("tab20b", 10))
        cores_base.extend(sns.color_palette("tab20c", 10))
    cores_base = cores_base[:max_id_hdbscan + 1]
    random.seed(42)
    random.shuffle(cores_base)
    pal = cores_base

    return pal

def numbers_in_plot(emb_umap, hdbscan_labels, ax=None):

    if ax is None: ax = plt.gca()
    
    for cluster_id in np.unique(hdbscan_labels):
    
        cluster_mask = (hdbscan_labels == cluster_id)
        pontos_do_cluster = emb_umap[cluster_mask]
        
        centro_x, centro_y = np.median(pontos_do_cluster, axis=0)
        
        texto = str(cluster_id) 
        cor_texto = "black"
        peso = "bold"
            
        txt = ax.text(centro_x, centro_y, texto, fontsize=12, fontweight=peso, color=cor_texto, ha='center', va='center')
        
        txt.set_path_effects([path_effects.withStroke(linewidth=2.5, foreground='w')])