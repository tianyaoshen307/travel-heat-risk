# -*- coding: utf-8 -*-
"""
危害度 (Hazard) 计算模块 (hazard.py)

该模块用于计算每个通用网格单元内的平均WBGT值。
它接收由 grid.py 创建的网格作为输入，处理指定时间范围内的
GRIB2格式的WBGT数据，将其通过双线性插值降尺度到500m分辨率，
然后将计算结果（hazard）附加到网格上返回。
"""
import os
import warnings
from datetime import datetime, timedelta
from typing import List, Tuple, Optional

import geopandas as gpd
import numpy as np
import rasterio
import xarray as xr
from rasterio.enums import Resampling # MODIFIED: 导入 Resampling 枚举
from rasterstats import zonal_stats
from tqdm import tqdm

# 忽略 xarray 和 geopandas 中常见的警告
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning, module='xarray')


def _process_grib_to_tif(
    base_input_dir: str,
    start_date_str: str,
    end_date_str: str,
    jst_hours: List[int],
    output_tif_path: str,
    crop_bbox: Optional[Tuple[float, float, float, float]] = None,
    upscale_factor: int = 2 # NEW: 新增参数用于定义升尺度因子 (1km -> 500m,因子为2)
) -> bool:
    """
    (内部函数) 读取GRIB2文件，计算多日时段平均值，进行降尺度，并保存为GeoTIFF。
    """
    start_date = datetime.strptime(start_date_str, "%Y%m%d")
    end_date = datetime.strptime(end_date_str, "%Y%m%d")
    date_list = [start_date + timedelta(days=i) for i in range((end_date - start_date).days + 1)]

    daily_average_list = []
    # MODIFIED: 不再手动构建 ref_meta，而是依赖 rioxarray
    
    progress_bar = tqdm(date_list, desc=f"处理 GRIB 数据 (JST {min(jst_hours):02d}-{max(jst_hours)+1:02d})")

    # MODIFICATION START: 改变数据处理方式以保留xarray对象
    all_hourly_arrays = []
    var_name_in_grib = None

    for current_jst_date_obj in progress_bar:
        for jst_hour in jst_hours:
            utc_datetime = datetime(
                current_jst_date_obj.year, current_jst_date_obj.month, current_jst_date_obj.day, jst_hour
            ) - timedelta(hours=9)
            
            utc_date_str_folder = utc_datetime.strftime("%Y%m%d")
            utc_hour_str = f"{utc_datetime.hour:02d}"
            
            file_name = f"SACRA_{utc_date_str_folder}{utc_hour_str}0000_OBS_GPV_Rjp_Ggis1km_Pwbgt_grib2.bin"
            file_path = os.path.join(base_input_dir, utc_date_str_folder, file_name)

            if not os.path.exists(file_path):
                continue

            try:
                with xr.open_dataset(file_path, engine="cfgrib") as ds:
                    if var_name_in_grib is None:
                        var_name_in_grib = list(ds.data_vars.keys())[0]

                    data_array = ds[var_name_in_grib]

                    if crop_bbox:
                        min_lon, min_lat, max_lon, max_lat = crop_bbox
                        data_array = data_array.sel(
                            longitude=slice(min_lon, max_lon),
                            latitude=slice(max_lat, min_lat) # 纬度通常是降序
                        )
                    
                    # 确保正确设置空间维度和CRS
                    data_array.rio.set_spatial_dims(x_dim='longitude', y_dim='latitude', inplace=True)
                    data_array.rio.write_crs("EPSG:4326", inplace=True)

                    all_hourly_arrays.append(data_array)
                    
            except Exception:
                continue

    if not all_hourly_arrays:
        print("错误: 未找到任何有效的GRIB2数据。")
        return False

    # 将所有小时的数据合并为一个 DataArray，然后计算时间平均值
    combined_data = xr.concat(all_hourly_arrays, dim='time')
    mean_data_array = combined_data.mean(dim='time', skipna=True)

    # --- NEW: 双线性插值降尺度 ---
    print(f"正在将栅格降尺度到更高分辨率 (因子: {upscale_factor}x)...")
    target_height = int(mean_data_array.rio.height * upscale_factor)
    target_width = int(mean_data_array.rio.width * upscale_factor)

    # 使用 reproject 方法进行重采样，这是最可靠的方式
    resampled_data_array = mean_data_array.rio.reproject(
        mean_data_array.rio.crs, # 目标CRS保持不变
        shape=(target_height, target_width),
        resampling=Resampling.bilinear # 指定双线性插值
    )
    # --- END NEW ---

    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_tif_path), exist_ok=True)
    
    # 使用 rioxarray 直接保存为 GeoTIFF，更简洁可靠
    resampled_data_array.rio.to_raster(output_tif_path, compress='LZW')
    
    return True
    # MODIFICATION END


def calculate_hazard_map(
    common_grid: gpd.GeoDataFrame,
    grib_data_dir: str,
    start_date: str,
    end_date: str,
    jst_hours: List[int],
    temp_dir: str = "temp/hazard"
) -> gpd.GeoDataFrame:
    """
    为通用网格计算指定时间段内的平均WBGT值（Hazard）。

    Args:
        common_grid (gpd.GeoDataFrame): 从 grid.py 生成的通用网格。
        grib_data_dir (str): 存放GRIB2数据文件夹的根目录 (例如: "data/1kmwbgt")。
        start_date (str): 开始日期 (格式: "YYYYMMDD")。
        end_date (str): 结束日期 (格式: "YYYYMMDD")。
        jst_hours (List[int]): 需要计算的JST小时列表 (例如: [9, 10, 11])。
        temp_dir (str, optional): 存放中间生成的GeoTIFF文件的临时目录。默认为 "temp/hazard"。

    Returns:
        gpd.GeoDataFrame: 带有 'hazard' 列的输入网格GeoDataFrame。
    """
    print("--- 开始计算 Hazard 地图 ---")

    if common_grid.empty:
        print("警告: 输入的 common_grid 为空，无法计算 Hazard。")
        return common_grid
    
    if not os.path.isdir(grib_data_dir):
        print(f"错误: GRIB2 数据目录未找到: '{grib_data_dir}'")
        raise FileNotFoundError(f"Directory not found: {grib_data_dir}")

    # 1. 从输入网格获取边界框，并增加一点缓冲
    print("正在从输入网格确定处理范围...")
    grid_wgs84 = common_grid.to_crs(epsg=4326)
    bounds = grid_wgs84.total_bounds
    buffer = 0.02  # 经纬度缓冲
    grid_bbox = (bounds[0] - buffer, bounds[1] - buffer, bounds[2] + buffer, bounds[3] + buffer)

    # 2. 处理GRIB数据，生成一个临时的平均WBGT GeoTIFF文件
    period_name = f"{min(jst_hours):02d}-{max(jst_hours)+1:02d}"
    # MODIFIED: 文件名中体现出分辨率，便于识别
    processed_tif_path = os.path.join(temp_dir, f"avg_wbgt_500m_{start_date}-{end_date}_jst{period_name}.tif")
    
    print(f"正在处理GRIB数据并生成500m分辨率的临时栅格文件: {processed_tif_path}")
    # MODIFIED: upscale_factor=2 表示从1km->500m
    success = _process_grib_to_tif(
        grib_data_dir, start_date, end_date, jst_hours, processed_tif_path,
        crop_bbox=grid_bbox,
        upscale_factor=2 
    )

    hazard_grid = common_grid.copy()
    if not success:
        print("警告: GRIB数据处理失败，Hazard 值将全部设为 NaN。")
        hazard_grid['hazard'] = np.nan
        return hazard_grid

    # 3. 使用 Zonal Statistics 计算每个网格单元的平均WBGT
    print("正在为每个网格单元计算平均 WBGT 值 (基于500m栅格)...") # MODIFIED: 更新打印信息
    try:
        # Zonal statistics 会在新的 500m 栅格上运行
        stats = zonal_stats(
            grid_wgs84,
            processed_tif_path,
            stats="mean",
            all_touched=True, # 包含所有接触到像元的网格
            geojson_out=False
        )
        
        wbgt_values = [s['mean'] if s and s['mean'] is not None else np.nan for s in stats]
        hazard_grid['hazard'] = wbgt_values
        print("Hazard 值计算成功。")

    except Exception as e:
        print(f"错误: Zonal statistics 计算失败: {e}")
        hazard_grid['hazard'] = np.nan

    finally:
        # 4. (可选) 清理临时文件
        if os.path.exists(processed_tif_path):
            print(f"保留临时文件以供检查: {processed_tif_path}")

    print("--- Hazard 地图计算完成 ---")
    return hazard_grid


# --- 使用示例 (无需修改) ---
if __name__ == '__main__':
    # 假设你已经有了 grid.py 模块，并且它现在创建的是500m网格
    from grid import create_common_grid
    import config # 导入配置

    # 1. 定义研究区域和数据路径
    CITIES = ["文京区", "千代田区"]
    SHP_PATH = config.SHP_PATH
    GRIB_DIR = config.GRIB_DIR

    # 2. 定义分析时段
    START_DATE = "20240715"
    END_DATE = "20240721"
    JST_HOURS_MORNING = [9, 10, 11] # 例如，上午9-12点

    try:
        # 3. 首先，使用 grid.py 创建通用网格 (假设该函数现在会创建500m网格)
        common_grid = create_common_grid(city_list=CITIES, shapefile_path=SHP_PATH, grid_resolution_meters=500)

        if not common_grid.empty:
            # 4. 然后，调用本模块的函数计算 Hazard
            hazard_map_morning = calculate_hazard_map(
                common_grid=common_grid,
                grib_data_dir=GRIB_DIR,
                start_date=START_DATE,
                end_date=END_DATE,
                jst_hours=JST_HOURS_MORNING
            )

            # 5. 打印结果预览
            print("\n--- Hazard 地图数据预览 (上午时段) ---")
            print(hazard_map_morning.head())
            print(f"\n计算出的 Hazard 值 (均值): {hazard_map_morning['hazard'].mean():.2f} °C")
            print(f"空值数量: {hazard_map_morning['hazard'].isnull().sum()}")

            # 6. 可视化结果
            try:
                import matplotlib.pyplot as plt
                fig, ax = plt.subplots(1, 1, figsize=(10, 10))
                hazard_map_morning.plot(
                    column='hazard', ax=ax, legend=True,
                    cmap='YlOrRd', missing_kwds={"color": "lightgrey", "label": "No Data"}
                )
                ax.set_title(f"Hazard (WBGT) Map for {' '.join(CITIES)}\nJST {min(JST_HOURS_MORNING):02d}-{max(JST_HOURS_MORNING)+1:02d} (500m Resolution)")
                plt.show()
            except ImportError:
                print("\n提示: 请安装 matplotlib 以进行可视化 (`pip install matplotlib`)")

    except FileNotFoundError as e:
        print(f"\n错误: 找不到文件或目录，请检查路径配置: {e}")
    except Exception as e:
        print(f"\n执行过程中发生未知错误: {e}")