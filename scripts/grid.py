# -*- coding: utf-8 -*-
"""
通用网格生成模块 (grid.py)

该模块用于为指定的多个城市区域创建一个标准的、统一的1km栅格。
这个栅格将作为后续所有热风险分析的空间基准，确保Hazard, Exposure,
和Vulnerability数据可以在同一个空间单元上进行整合。
"""

import warnings
from typing import List

import geopandas as gpd
import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

# 忽略在进行CRS转换时可能出现的FutureWarning
warnings.filterwarnings('ignore', category=FutureWarning)

def create_common_grid(
    city_list: List[str],
    shapefile_path: str,
    grid_resolution_meters: int = 500
) -> gpd.GeoDataFrame:
    """
    根据城市列表从Shapefile中提取边界，并在该边界内创建指定分辨率的网格。

    主要步骤:
    1. 读取整个行政区划Shapefile。
    2. 根据 'N03_004' 字段和提供的城市列表筛选出目标区域。
    3. 将所有目标区域的多边形合并成一个统一的几何对象。
    4. 将边界重新投影到一个适合的UTM坐标系，以便进行精确的米制单位计算。
    5. 在投影后的边界范围内生成一个矩形渔网（网格）。
    6. 使用边界裁剪渔网，确保网格精确地落在研究区域内。
    7. 将最终的网格转换回WGS84 (EPSG:4326) 坐标系并返回。

    Args:
        city_list (List[str]): 需要处理的城市名称列表 (例如: ["函館市", "小樽市"])。
        shapefile_path (str): 全国行政区划Shapefile的路径。
        grid_resolution_meters (int, optional): 网格的分辨率（单位：米）。默认为 1000。

    Returns:
        gpd.GeoDataFrame: 一个包含标准1km网格的GeoDataFrame。
                           包含 'grid_id' 和 'geometry' 两列。
                           如果找不到任何指定的城市，则返回一个空的GeoDataFrame。
    """
    print("--- 开始创建通用网格 ---")

    # 1. 读取Shapefile
    try:
        print(f"正在读取行政区划文件: {shapefile_path}")
        japan_gdf = gpd.read_file(shapefile_path)
    except Exception as e:
        print(f"错误: 无法读取Shapefile '{shapefile_path}'. 请检查文件路径。")
        raise e

    # 2. 根据 N03_004 字段筛选城市
    print(f"正在筛选城市: {', '.join(city_list)}")
    target_cities_gdf = japan_gdf[japan_gdf['N03_004'].isin(city_list)]

    if target_cities_gdf.empty:
        print(f"警告: 在Shapefile的'N03_004'列中找不到任何指定的城市。")
        return gpd.GeoDataFrame()

    print(f"已成功找到 {len(target_cities_gdf)} 个行政区域。")

    # 3. 合并所有城市边界为一个统一的几何对象
    # unary_union 比直接循环合并更快
    print("正在合并城市边界...")
    unified_boundary = unary_union(target_cities_gdf.geometry)
    
    study_area = gpd.GeoDataFrame(geometry=[unified_boundary], crs=japan_gdf.crs)

    # 4. 确定合适的投影坐标系 (UTM) 以进行米制单位计算
    # WGS84 (EPSG:4326) 使用度作为单位，不适合创建精确的米制网格
    # 我们将其投影到日本常用的 JGD2011 / Japan Plane Rectangular CS XI (EPSG:6679)
    # 或者一个通用的UTM zone, 例如UTM Zone 54N (EPSG:32654)
    projected_crs = "EPSG:6679" 
    print(f"将边界投影到 {projected_crs} 以进行精确计算...")
    study_area_proj = study_area.to_crs(projected_crs)

    # 5. 在投影后的边界范围内生成渔网
    print(f"正在生成 {grid_resolution_meters}m x {grid_resolution_meters}m 的渔网...")
    # 获取投影后的坐标范围
    xmin, ymin, xmax, ymax = study_area_proj.total_bounds

    # 计算需要的行数和列数
    x_coords = np.arange(np.floor(xmin / grid_resolution_meters) * grid_resolution_meters,
                         np.ceil(xmax / grid_resolution_meters) * grid_resolution_meters,
                         grid_resolution_meters)
    y_coords = np.arange(np.floor(ymin / grid_resolution_meters) * grid_resolution_meters,
                         np.ceil(ymax / grid_resolution_meters) * grid_resolution_meters,
                         grid_resolution_meters)
                         
    grid_cells = []
    for x in x_coords:
        for y in y_coords:
            grid_cells.append(Polygon([
                (x, y),
                (x + grid_resolution_meters, y),
                (x + grid_resolution_meters, y + grid_resolution_meters),
                (x, y + grid_resolution_meters)
            ]))

    full_grid = gpd.GeoDataFrame(geometry=grid_cells, crs=projected_crs)

    # 6. 使用研究区边界裁剪渔网
    print("正在用研究区边界裁剪网格...")
    clipped_grid = gpd.overlay(full_grid, study_area_proj, how='intersection')
    
    # 过滤掉面积过小的碎屑多边形 (例如，小于原始网格面积的1%)
    min_area = (grid_resolution_meters ** 2) * 0.01
    clipped_grid = clipped_grid[clipped_grid.geometry.area > min_area]

    if clipped_grid.empty:
        print("警告: 裁剪后没有生成任何有效的网格单元。")
        return gpd.GeoDataFrame()
        
    print(f"网格创建完成，共生成 {len(clipped_grid)} 个有效单元。")
    
    # 7. 将结果转换回WGS84并添加唯一ID
    print("将网格转换回 WGS84 (EPSG:4326)...")
    final_grid = clipped_grid.to_crs("EPSG:4326")
    final_grid['grid_id'] = range(len(final_grid))

    print("--- 通用网格创建成功 ---")
    return final_grid[['grid_id', 'geometry']]

# --- 使用示例 ---
if __name__ == '__main__':
    import config # 导入配置
    # 定义要研究的城市列表
    CITIES = ["函館市", "小樽市"] # 示例：东京市中心三区
    
    # 定义行政区划Shapefile的路径
    SHP_FILE_PATH = config.SHP_PATH

    # 调用函数创建通用网格
    try:
        common_grid = create_common_grid(city_list=CITIES, shapefile_path=SHP_FILE_PATH)

        if not common_grid.empty:
            # 打印前5行查看结果
            print("\n--- 网格数据预览 (前5行) ---")
            print(common_grid.head())
            
            # 打印基本信息
            print("\n--- 网格信息 ---")
            print(f"坐标参考系统 (CRS): {common_grid.crs}")
            print(f"网格单元总数: {len(common_grid)}")

            # 可选：将生成的网格保存为文件，以便复用
            # output_path = f"processed_data/common_grid_{'_'.join(CITIES)}.gpkg"
            # common_grid.to_file(output_path, driver='GPKG')
            # print(f"\n提示: 可以取消注释将网格保存到 '{output_path}'")
            
            # 可选：简单可视化
            try:
                import matplotlib.pyplot as plt
                fig, ax = plt.subplots(1, 1, figsize=(10, 10))
                common_grid.plot(ax=ax, facecolor="none", edgecolor='blue')
                ax.set_title(f"为 {' '.join(CITIES)} 创建的1km网格")
                plt.show()
            except ImportError:
                print("\n提示: 请安装 matplotlib 以进行可视化 (`pip install matplotlib`)")

    except FileNotFoundError:
        print(f"\n错误: 主程序无法找到文件 '{SHP_FILE_PATH}'。请确保文件路径正确。")
    except Exception as e:
        print(f"\n执行过程中发生未知错误: {e}")
