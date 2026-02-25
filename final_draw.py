import os
import glob
import re
import datetime
import math #切り上げ計算用（現在はコメントアウト部で使用）

import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# =====================================================================
# 初期設定・定数
# =====================================================================
SAVE_DIR = "./wind_map_figures"
FILE_PATTERN = "gfs*_0p25_*z_*N-*N_*E-*E.npz"

# 描画に関する設定
ARROW_SKIP = 4          # 矢印の描画間隔（数値が小さいほど高密度）
ARROW_LENGTH = 1.0      # 地図上の矢印の基準長
DPI_SETTING = 200       # 出力画像の解像度

# 保存先ディレクトリの作成
os.makedirs(SAVE_DIR, exist_ok=True)

# =====================================================================
# データの読み込み
# =====================================================================
files = glob.glob(FILE_PATTERN)
files.sort()
target_file = files[-1]  # 最新（最後）のファイルを取得

# データを安全に読み込む (with文を使って自動でファイルを閉じる)
with np.load(target_file) as data:
    u = data["u_vel_array"]       # 東西風速
    v = data["v_vel_array"]       # 南北風速
    h_data = data["h_prs_array"]  # 高度データ

# 配列の形状から各サイズを取得
num_times, num_heights, lat_size, lon_size = u.shape

# =====================================================================
# データの抽出と座標系の構築
# =====================================================================
# ファイル名から基本情報（日付、UTC時間、緯度経度の範囲）を抽出
match = re.search(r"gfs(\d{8})_0p25_(\d{2})z_(\d{2})N-(\d{2})N_(\d+)E-(\d+)E", target_file)

base_date_str = match.group(1)
base_hour_utc = int(match.group(2))
min_lats = int(match.group(3))
# max_lats = int(match.group(4)) # 現在未使用です
min_lons = int(match.group(5))
# max_lons = int(match.group(6)) # 現在未使用です

# 緯度・経度の1次元配列作成 (解像度 0.25度)
lats = min_lats + np.arange(lat_size) * 0.25
lons = min_lons + np.arange(lon_size) * 0.25

# 2次元メッシュグリッドの作成（地図へのプロット用）
lon2d, lat2d = np.meshgrid(lons, lats)

# UTCの起点時刻を作成
base_time_utc = datetime.datetime.strptime(base_date_str, "%Y%m%d") + datetime.timedelta(hours=base_hour_utc)

# =====================================================================
# 高度ごとに vmax を固定するための事前計算ロジック
# 現在は固定値で運用しているため現在は未使用
# =====================================================================
'''
vmax_list = [30, 50, 70, 100]
# print("Calculating max wind speed range per height...")
for h in range(num_heights):
    u_h = u[:, h, :, :]
    v_h = v[:, h, :, :]
    speed_h = np.sqrt(u_h**2 + v_h**2)
    
    # その高度での最大風速（99パーセンタイル）を取得
    raw_max = np.percentile(speed_h, 99)
    # カラーバーが見やすくなるように、5の倍数に切り上げる 
    rounded_max = math.ceil(raw_max / 5) * 5
    vmax_list.append(rounded_max)
    
    print(f"Height index {h}: fixed vmax set to {rounded_max} m/s")
'''

# =====================================================================
# 描画ループ
# =====================================================================
for t_index in range(num_times):
    # 日本時間 (JST) 計算 (UTC起点 + ループ時間(3時間毎) + 日本時差(9時間))
    valid_time = base_time_utc + datetime.timedelta(hours=t_index * 3 + 9)
    time_label = valid_time.strftime("TIME : %Y/%m/%d %H:%M JST")
    
    for h_index in range(num_heights):
        # -------------------------------------------------------------
        # 高度ラベルとカラーバーの最大値(vmax)設定
        # -------------------------------------------------------------
        avg_height = np.mean(h_data[t_index, h_index])
        
        # 高度テキストの作成（インデックス0なら10m、それ以外は平均高度）
        h_text = "HEIGHT : 10m" if h_index == 0 else f"HEIGHT : {int(avg_height):,} m"

        # 高度インデックスに応じた vmax の設定
        if 0 <= h_index <= 6:
            current_vmax = 30
        elif 7 <= h_index <= 12:
            current_vmax = 50
        elif 13 <= h_index <= 16:
            current_vmax = 70
        else:
            current_vmax = 100 # インデックス17以降、またはデフォルト値
            
        fixed_levels = np.linspace(0, current_vmax, 21)

        # -------------------------------------------------------------
        # 地図のベース作成
        # -------------------------------------------------------------
        fig, ax = plt.subplots(figsize=(8, 6), subplot_kw={'projection': ccrs.PlateCarree()})
        ax.coastlines(resolution='50m', color='black', linewidth=0.8)
        ax.set_aspect('equal')

        # -------------------------------------------------------------
        # 風速と風向の計算・描画
        # -------------------------------------------------------------
        u_slice = u[t_index, h_index]
        v_slice = v[t_index, h_index]
        speed = np.sqrt(u_slice**2 + v_slice**2)

        # カラーコンター図
        cf = ax.contourf(lon2d, lat2d, speed, levels=fixed_levels,
                         cmap='turbo', vmin=0, vmax=current_vmax, extend='both',
                         transform=ccrs.PlateCarree())
        
        # カラーバー（小数点1桁で揃える）
        cbar = plt.colorbar(cf, ax=ax, orientation='vertical', shrink=0.7, pad=0.05, format='%.1f') 
        cbar.set_label('Wind Speed (m/s)')

        # 風向ベクトルの正規化
        u_dir = np.zeros_like(u_slice)
        v_dir = np.zeros_like(v_slice)
        mask = speed > 0
        u_dir[mask] = u_slice[mask] / speed[mask]
        v_dir[mask] = v_slice[mask] / speed[mask]

        # 矢印を描画用の長さにスケールし、間引きを適用
        u_plot = u_dir[::ARROW_SKIP, ::ARROW_SKIP] * ARROW_LENGTH
        v_plot = v_dir[::ARROW_SKIP, ::ARROW_SKIP] * ARROW_LENGTH

        # 矢印の描画
        Q = ax.quiver(lon2d[::ARROW_SKIP, ::ARROW_SKIP], lat2d[::ARROW_SKIP, ::ARROW_SKIP],
                      u_plot, v_plot,
                      angles='xy', scale=1, scale_units='xy',
                      width=0.005, pivot='middle', alpha=0.9,
                      transform=ccrs.PlateCarree())

        ax.quiverkey(Q, X=0.9, Y=-0.1, U=ARROW_LENGTH, label='direction', labelpos='E')
        
        # -------------------------------------------------------------
        # ラベル設定と画像の保存
        # -------------------------------------------------------------
        ax.set_xlabel("Longitude (deg E)")
        ax.set_ylabel("Latitude (deg N)")
        ax.set_title(f"{h_text}\n{time_label}", fontsize=12, pad=10)

        filename = f"wind_h{h_index:02}_t{t_index:02}.png"
        plt.savefig(os.path.join(SAVE_DIR, filename), bbox_inches='tight', dpi=DPI_SETTING)
        plt.close() # メモリ解放のために必須
    
    print(f"Time {t_index} done.")