# -*- coding: utf-8 -*-
"""
暴露度 (Exposure) 与脆弱度 (Vulnerability) 计算模块 (exposure.py)

该模块用于高效计算每个网格单元内的人群出行暴露度与脆弱度指标。

核心逻辑 (单次处理):
1. 读取包含年龄信息的轨迹数据 (CSV格式)。
2. 将轨迹点转换为带有持续时间和年龄属性的线段。
3. 将轨迹线段与通用网格进行空间交集运算。
4. 按长度比例，将每条线段的时长分配到其穿过的网格中。
5. 按网格ID和人群分类（脆弱/非脆弱）汇总时长。
6. 计算最终的两个指标:
    a. Exposure: 总人次停留时长 (人·小时)。
    b. Vulnerability: 脆弱人群(0-14岁, 65+岁)停留时长占总时长的比例。
"""
import os
import warnings
from typing import List, Dict, Tuple

import geopandas as gpd
import pandas as pd
from shapely.geometry import LineString
from tqdm import tqdm

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)


def _create_trajectory_linestrings(movement_data: pd.DataFrame) -> gpd.GeoDataFrame:
    """
    (内部函数) 将轨迹点DataFrame转换为带有持续时间和年龄的线段GeoDataFrame。
    """
    linestring_data = []
    
    # 按 person_id 分组以处理每个人的轨迹
    for _, group in tqdm(movement_data.groupby('person_id'), desc="  - 创建轨迹线段", leave=False):
        # 确保每个人的数据按时间排序
        group = group.sort_values('unixtime').reset_index(drop=True)
        
        for i in range(len(group) - 1):
            start_point = group.iloc[i]
            end_point = group.iloc[i + 1]
            
            # 检查轨迹的连续性和时间一致性
            if pd.isna(end_point['linkid']) or end_point['linkid'] == '':
                continue
            if start_point['time_period'] != end_point['time_period']:
                continue

            # 计算时间差（秒）
            duration_seconds = (end_point['unixtime'] - start_point['unixtime']) / 1000.0
            
            if not (0 < duration_seconds <= 3600):
                continue

            start_coord = (start_point['longitude'], start_point['latitude'])
            end_coord = (end_point['longitude'], end_point['latitude'])
            
            if start_coord == end_coord:
                continue
            
            linestring = LineString([start_coord, end_coord])
            
            linestring_data.append({
                'geometry': linestring,
                'duration_seconds': duration_seconds,
                'person_age': start_point['person_age'], # 新增: 传递年龄信息
                'purpose': start_point['purpose'] # 新增: 传递出行目的信息
            })
    
    if not linestring_data:
        return gpd.GeoDataFrame(crs="EPSG:4326")
        
    return gpd.GeoDataFrame(linestring_data, crs="EPSG:4326")


def _allocate_duration_to_grid(
    trajectory_lines: gpd.GeoDataFrame,
    common_grid: gpd.GeoDataFrame
) -> pd.DataFrame:
    """
    (内部函数) 将轨迹线段的时长按长度比例和人群分类分配到网格中。
    """
    if trajectory_lines.empty or common_grid.empty:
        return pd.DataFrame()

    # 1. 投影到适合计算长度的坐标系 (修正: 使用适合北海道的日本平面直角坐标系 XI)
    projected_crs = "EPSG:6679" 
    grid_proj = common_grid.to_crs(projected_crs)
    lines_proj = trajectory_lines.to_crs(projected_crs)
    
    # 2. 计算线段总长并定义脆弱人群
    lines_proj['total_length'] = lines_proj.geometry.length
    lines_proj['is_vulnerable'] = ((lines_proj['person_age'] <= 14) | (lines_proj['person_age'] >= 65)).astype(int)
    
    # 3. 计算线段与网格的交集
    lines_proj_valid = lines_proj[lines_proj['total_length'] > 1e-6].copy()
    if lines_proj_valid.empty:
        return pd.DataFrame()
        
    intersection = gpd.overlay(lines_proj_valid, grid_proj, how='intersection', keep_geom_type=True)
    
    if intersection.empty:
        return pd.DataFrame()

    # 4. 按比例分配时长
    intersection['intersect_length'] = intersection.geometry.length
    intersection['length_ratio'] = intersection['intersect_length'] / intersection['total_length']
    intersection['allocated_duration_sec'] = intersection['duration_seconds'] * intersection['length_ratio']
    
    # 5. 按网格ID、出行目的和人群分类汇总时长
    grid_stats = intersection.groupby(['grid_id', 'purpose', 'is_vulnerable'])['allocated_duration_sec'].sum().unstack(fill_value=0)
    
    # 确保两类人群的列都存在
    if 1 not in grid_stats.columns:
        grid_stats[1] = 0
    if 0 not in grid_stats.columns:
        grid_stats[0] = 0
        
    grid_stats.rename(columns={1: 'duration_vulnerable_sec', 0: 'duration_general_sec'}, inplace=True)
    
    # 6. 计算最终指标
    grid_stats['total_sec'] = grid_stats['duration_vulnerable_sec'] + grid_stats['duration_general_sec']
    grid_stats['exposure_hours'] = grid_stats['total_sec'] / 3600.0
    
    # 计算脆弱性比例，处理分母为0的情况
    grid_stats['vulnerability'] = (grid_stats['duration_vulnerable_sec'] / grid_stats['total_sec']).fillna(0)
    
    return grid_stats.reset_index()


def calculate_exposure_and_vulnerability(
    common_grid: gpd.GeoDataFrame,
    trajectory_dir: str,
    city_code_map: Dict[str, str],
    jst_hours: List[int]
) -> gpd.GeoDataFrame:
    """
    为通用网格计算指定时段内的出行暴露度和脆弱性指标,并按出行目的区分。

    Args:
        common_grid (gpd.GeoDataFrame): 从 grid.py 生成的通用网格。
        trajectory_dir (str): 存放轨迹数据CSV文件的目录。
        city_code_map (Dict[str, str]): 城市名到市町村编码的映射字典。
        jst_hours (List[int]): 需要计算的JST小时列表。

    Returns:
        gpd.GeoDataFrame: 包含 'exposure', 'vulnerability', 和 'purpose' 列的GeoDataFrame。
    """
    print("--- 开始计算 Exposure 和 Vulnerability (按出行目的) ---")
    if common_grid.empty:
        print("警告: 输入的 common_grid 为空。")
        return gpd.GeoDataFrame()
        
    all_trajectories = []
    
    period_name = f"{min(jst_hours):02d}-{max(jst_hours)+1:02d}"
    print(f"正在处理时间段: JST {period_name}")

    # 1. 读取轨迹数据
    for city_name, city_codes in city_code_map.items():
        if isinstance(city_codes, str):
            city_codes = [city_codes]

        for city_code in city_codes:
            file_path = os.path.join(trajectory_dir, f"merged_trajectory_{city_code}.csv")
            if not os.path.exists(file_path):
                print(f"  - 警告: 找不到 '{city_name}' (code: {city_code}) 的轨迹文件: {file_path}")
                continue
            
            print(f"  - 正在读取 '{city_name}' (code: {city_code}) 的轨迹数据...")
            
            try:
                # 新增: 读取 person_age, transport 和 purpose 列
                cols = ['person_id', 'longitude', 'latitude', 'unixtime', 'timestamp', 'linkid', 'person_age', 'transport', 'purpose']
                df = pd.read_csv(file_path, usecols=cols)

                # 筛选: 只保留 transport 为 1 (步行) 或 2 (骑行) 的记录
                df = df[df['transport'].isin([1, 2])].copy()

                df.dropna(subset=['person_age'], inplace=True) # 确保年龄数据有效
                df['person_age'] = df['person_age'].astype(int)

                df['hour'] = pd.to_datetime(df['timestamp']).dt.hour
                df['time_period'] = pd.cut(
                    df['hour'], bins=[6, 9, 12, 15, 18], labels=['06-09', '09-12', '12-15', '15-18'], right=False
                ).astype(str)

                period_df = df[df['time_period'] == period_name].copy()
                if period_df.empty:
                    continue

                trajectory_lines = _create_trajectory_linestrings(period_df)
                if not trajectory_lines.empty:
                    all_trajectories.append(trajectory_lines)
                    
            except Exception as e:
                print(f"  - 错误: 处理文件 {file_path} 失败: {e}")
                continue

    if not all_trajectories:
        print("警告: 未加载任何有效轨迹数据。将返回空结果。")
        return gpd.GeoDataFrame()

    # 2. 合并、分配和计算
    print("正在合并轨迹并按目的分配时长...")
    combined_trajectories = pd.concat(all_trajectories, ignore_index=True)
    final_stats = _allocate_duration_to_grid(combined_trajectories, common_grid)

    # 3. 将结果合并回原始网格
    if not final_stats.empty:
        # final_stats 包含 grid_id, purpose, exposure_hours, vulnerability
        merged_grid = common_grid.merge(final_stats, on='grid_id', how='inner') # inner merge 保留有数据的网格
        merged_grid.fillna(0, inplace=True)
    else:
        print("警告: 计算后未生成任何统计数据。")
        return gpd.GeoDataFrame()
    
    # 4. 创建并返回最终的GeoDataFrame
    # 重命名列以匹配 plot.py 中的期望
    merged_grid.rename(columns={'exposure_hours': 'exposure'}, inplace=True)
    
    print("--- Exposure 和 Vulnerability 计算完成 ---")
    return merged_grid[['grid_id', 'geometry', 'exposure', 'vulnerability', 'purpose']]


# --- 使用示例 ---
if __name__ == '__main__':
    from grid import create_common_grid
    import config # 导入配置

    CITIES_TO_PROCESS = {"函館市": "01202", "小樽市": "01203"}
    SHP_PATH = config.SHP_PATH
    TRAJECTORY_DIR = config.TRAJECTORY_DIR
    JST_HOURS = [12, 13, 14]

    try:
        common_grid = create_common_grid(city_list=list(CITIES_TO_PROCESS.keys()), shapefile_path=SHP_PATH)

        if not common_grid.empty:
            # 调用新函数，接收单个返回结果
            ev_map = calculate_exposure_and_vulnerability(
                common_grid=common_grid,
                trajectory_dir=TRAJECTORY_DIR,
                city_code_map=CITIES_TO_PROCESS,
                jst_hours=JST_HOURS
            )

            # 打印结果预览
            if not ev_map.empty:
                print("\n--- Exposure & Vulnerability by Purpose 数据预览 ---")
                print(ev_map.head())
                
                # 示例: 按目的汇总暴露度
                purpose_exposure = ev_map.groupby('purpose')['exposure'].sum()
                print("\n--- 各目的总暴露度 (人·小时) ---")
                print(purpose_exposure)
                
                # 可视化 (示例: 绘制 'free' (400) 出行目的的暴露度)
                purpose_to_plot = 400
                purpose_map = ev_map[ev_map['purpose'] == purpose_to_plot]
                
                if not purpose_map.empty:
                    import matplotlib.pyplot as plt
                    import numpy as np

                    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))
                    period = f"JST {min(JST_HOURS):02d}-{max(JST_HOURS)+1:02d}"
                    fig.suptitle(f"暴露度与脆弱度分析 (目的: {purpose_to_plot}) - {' '.join(CITIES_TO_PROCESS.keys())} - {period}", fontsize=16)

                    # 绘制 Exposure 地图
                    purpose_map.plot(column='exposure', ax=ax1, legend=True, cmap='viridis',
                                     missing_kwds={"color": "lightgrey"})
                    ax1.set_title(f"Exposure (目的: {purpose_to_plot})")

                    # 绘制 Vulnerability 地图
                    purpose_map.plot(column='vulnerability', ax=ax2, legend=True, cmap='coolwarm',
                                      vmin=0, vmax=1, missing_kwds={"color": "lightgrey"})
                    ax2.set_title(f"Vulnerability (目的: {purpose_to_plot})")
                    
                    plt.show()

                else:
                    print(f"\n找不到目的为 {purpose_to_plot} 的数据进行可视化。")
            else:
                print("\n计算结果为空, 无法进行预览。")

    except Exception as e:
        print(f"\n执行过程中发生未知错误: {e}")

