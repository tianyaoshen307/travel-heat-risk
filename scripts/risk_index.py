# -*- coding: utf-8 -*-
"""
出行热风险指数 (THRI) 计算模块 (risk_index.py) - 更新版

该模块整合了危害度(Hazard)、暴露度(Exposure)和脆弱度(Vulnerability)的
计算结果，生成最终的出行热风险指数。

核心逻辑 (已更新):
1. 合并包含H, E, V三个指标的GeoDataFrames。
2. 对每个指标采用指定的归一化方法:
   - 'threshold': 基于官方WBGT阈值 (21-31°C) 进行归一化 (Hazard)。
   - 'log':       先进行 log(1+x) 变换，再进行 Min-Max 归一化，适用于偏态分布的数据 (Exposure)。
   - 'linear':    传统的 Min-Max 归一化 (Vulnerability)。
3. 将归一化后的三个指标相乘，得到最终的THRI得分。
"""
import geopandas as gpd
import pandas as pd
import numpy as np
from typing import Optional, Dict

def _normalize_hazard_with_thresholds(series: pd.Series) -> pd.Series:
    """
    (内部函数) 根据官方WBGT阈值对Hazard指标进行归一化。
    - WBGT < 21.0 (安全): Hazard_norm = 0
    - 21.0 <= WBGT <= 31.0 (警戒): Hazard_norm = (WBGT - 21.0) / (31.0 - 21.0)
    - WBGT > 31.0 (危険): Hazard_norm = 1
    
    Args:
        series (pd.Series): The hazard (WBGT) data series.
        
    Returns:
        pd.Series: The normalized hazard series.
    """
    lower_bound = 21.0
    upper_bound = 31.0
    
    # Scale values linearly between the bounds
    scaled_values = (series - lower_bound) / (upper_bound - lower_bound)
    
    # Clip the values to the [0, 1] range
    normalized_series = scaled_values.clip(lower=0, upper=1)
    
    return normalized_series

def _normalize(series: pd.Series, method: str = 'linear') -> pd.Series:
    """
    (内部函数) 对一个Pandas Series进行归一化。
    
    Args:
        series (pd.Series): The data series to normalize.
        method (str): 'linear' for Min-Max, 'log' for log-transformation then Min-Max.
    
    Returns:
        pd.Series: The normalized series.
    """
    if method == 'log':
        # 使用 log1p (即 log(1+x)) 来处理0值并缓解偏态
        series_transformed = np.log1p(series)
    elif method == 'linear':
        series_transformed = series
    else:
        raise ValueError("Unsupported normalization method. Choose 'linear' or 'log'.")

    min_val = series_transformed.min()
    max_val = series_transformed.max()
    
    if max_val == min_val:
        return pd.Series(np.zeros_like(series_transformed), index=series_transformed.index)
        
    normalized_series = (series_transformed - min_val) / (max_val - min_val)
    return normalized_series


def calculate_thri_map(
    hazard_gdf: gpd.GeoDataFrame,
    exposure_gdf: gpd.GeoDataFrame,
    vulnerability_gdf: gpd.GeoDataFrame,
    normalization_methods: Dict[str, str] = None
) -> gpd.GeoDataFrame:
    """
    计算最终的出行热风险指数 (THRI)。

    Args:
        hazard_gdf (gpd.GeoDataFrame): 包含 'hazard' 列的GeoDataFrame。
        exposure_gdf (gpd.GeoDataFrame): 包含 'exposure' 列的GeoDataFrame。
        vulnerability_gdf (gpd.GeoDataFrame): 包含 'vulnerability' 列的GeoDataFrame。
        normalization_methods (Dict[str, str], optional): 
            为每个指标指定归一化方法 ('linear', 'log', 或 'threshold')。
            - 'linear': Min-Max 归一化
            - 'log': Log(1+x) 变换后进行 Min-Max
            - 'threshold': 仅适用于Hazard, 基于WBGT 21-31°C阈值进行归一化
            默认为 {'hazard': 'threshold', 'exposure': 'log', 'vulnerability': 'log'}。

    Returns:
        gpd.GeoDataFrame: 包含所有原始指标、归一化指标和最终'THRI'列的GeoDataFrame。
    """
    print("--- 开始计算出行热风险指数 (THRI) ---")

    # 设置默认的归一化方法
    if normalization_methods is None:
        normalization_methods = {
            'hazard': 'threshold', # 更新: 默认使用基于阈值的方法
            'exposure': 'log',
            'vulnerability': 'linear'
        }
    print(f"使用的归一化方法: {normalization_methods}")

    # 1. 合并数据
    if 'grid_id' not in hazard_gdf.columns:
        raise ValueError("输入的GeoDataFrame中缺少 'grid_id' 列。")
    
    merged_df = pd.merge(hazard_gdf, exposure_gdf.drop(columns='geometry'), on='grid_id')
    merged_df = pd.merge(merged_df, vulnerability_gdf.drop(columns='geometry'), on='grid_id')
    
    # 2. 对每个指标进行归一化
    print("正在对 Hazard, Exposure, Vulnerability 指标进行归一化...")

    # Hazard Normalization
    hazard_norm_method = normalization_methods.get('hazard', 'threshold')
    if hazard_norm_method == 'threshold':
        print("  - Hazard: 应用基于阈值的归一化 (WBGT 21-31°C)。")
        merged_df['hazard_norm'] = _normalize_hazard_with_thresholds(merged_df['hazard'])
    else:
        print(f"  - Hazard: 应用 '{hazard_norm_method}' 归一化。")
        merged_df['hazard_norm'] = _normalize(merged_df['hazard'], method=hazard_norm_method)

    # Exposure and Vulnerability Normalization
    exposure_norm_method = normalization_methods.get('exposure', 'log')
    vulnerability_norm_method = normalization_methods.get('vulnerability', 'linear')
    
    print(f"  - Exposure: 应用 '{exposure_norm_method}' 归一化。")
    merged_df['exposure_norm'] = _normalize(merged_df['exposure'], method=exposure_norm_method)

    print(f"  - Vulnerability: 应用 '{vulnerability_norm_method}' 归一化。")
    merged_df['vulnerability_norm'] = _normalize(merged_df['vulnerability'], method=vulnerability_norm_method)

    # 3. 计算 THRI
    print("正在计算最终的 THRI...")
    merged_df['THRI'] = (
        merged_df['hazard_norm'] *
        merged_df['exposure_norm'] *
        merged_df['vulnerability_norm']
    )
    
    print("--- THRI 计算完成 ---")
    
    final_columns = [
        'grid_id', 'geometry', 'hazard', 'exposure', 'vulnerability',
        'hazard_norm', 'exposure_norm', 'vulnerability_norm', 'THRI'
    ]
    return merged_df[final_columns]


# --- 使用示例 ---
if __name__ == '__main__':
    # 这是一个完整的端到端示例，展示了如何调用所有模块
    from grid import create_common_grid
    from hazard import calculate_hazard_map
    from exposure import calculate_exposure_and_vulnerability
    import config # 导入配置

    CITIES = {"文京区": "13105", "千代田区": "13101"}
    SHP_PATH = config.SHP_PATH
    GRIB_DIR = config.GRIB_DIR
    TRAJECTORY_DIR = config.LEGACY_TRAJECTORY_DIR
    START_DATE = "20240715"
    END_DATE = "20240721"
    JST_HOURS = [12, 13, 14]

    try:
        common_grid = create_common_grid(city_list=list(CITIES.keys()), shapefile_path=SHP_PATH)
        if not common_grid.empty:
            hazard_map = calculate_hazard_map(
                common_grid=common_grid, grib_data_dir=GRIB_DIR,
                start_date=START_DATE, end_date=END_DATE, jst_hours=JST_HOURS
            )
            exposure_map, vulnerability_map = calculate_exposure_and_vulnerability(
                common_grid=common_grid, trajectory_dir=TRAJECTORY_DIR,
                city_code_map=CITIES, jst_hours=JST_HOURS
            )
            
            print("\n[开始计算最终的 THRI...]")
            
            # 使用默认的、更科学的归一化方法
            # Hazard -> threshold, Exposure -> log, Vulnerability -> linear
            thri_map = calculate_thri_map(
                hazard_gdf=hazard_map,
                exposure_gdf=exposure_map,
                vulnerability_gdf=vulnerability_map,
            )

            print("\n--- 最终风险指数 (THRI) 地图数据预览 ---")
            print(thri_map.drop(columns='geometry').head())
            print(f"\nTHRI 分布摘要:\n{thri_map['THRI'].describe()}")
            
            print("\n测试完成。结果已准备好，可供 plot.py 等脚本使用。")

    except Exception as e:
        print(f"\n执行过程中发生未知错误: {e}")

