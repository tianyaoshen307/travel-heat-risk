# -*- coding: utf-8 -*-
"""
Visualization and Reporting Module (plot.py)

This script orchestrates the entire analysis pipeline and generates
visualizations for Hazard, Exposure, Vulnerability, and the final
Travel Heat Risk Index (THRI).

It produces two types of plots:
1. Individual 1x4 maps for each indicator across four time periods.
2. A comprehensive 4x4 summary map showing all indicators and time periods.
"""
import os
import warnings
from typing import Dict, List, Any, Optional

import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import plotly.express as px
from scipy.interpolate import griddata

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

# --- Import project modules ---
from .grid_builtup import create_common_grid
from .hazard import calculate_hazard_map
from .exposure import calculate_exposure_and_vulnerability
from .risk_index import calculate_thri_map
from . import config  # 导入配置模块

# --- New Purpose Mapping ---
PURPOSE_MAP = {
    2: "Office", 3: "School", 100: "Shopping",
    200: "Eating", 300: "Hospital", 400: "Leisure", 500: "Business"
}

# --- Plotting Configuration ---
PLOT_CONFIG = {
    'Hazard': {
        'column': 'hazard',
        'title': 'Hazard',
        'cmap': 'YlOrRd',
        'cbar_label': 'WBGT (°C)'
    },
    'Exposure': {
        'column': 'exposure',
        'title': 'Exposure',
        'cmap': 'viridis',
        'cbar_label': 'Total Travel Duration (person-hours)'
    },
    'Vulnerability': {
        'column': 'vulnerability',
        'title': 'Vulnerability',
        'cmap': 'coolwarm',
        'cbar_label': 'Proportion of Vulnerable Population Travel',
        'vmin': 0, 'vmax': 1 # Fixed range for proportion
    },
    'THRI': {
        'column': 'THRI',
        'title': 'Travel Heat Risk Index',
        'cmap': 'Reds',
        'cbar_label': 'Normalized Risk Index Score',
        'vmin': 0 # Min is always 0 for normalized risk
    }
}

TIME_PERIODS = {
    "06:00-09:00": [6, 7, 8],
    "09:00-12:00": [9, 10, 11],
    "12:00-15:00": [12, 13, 14],
    "15:00-18:00": [15, 16, 17],
}

def _create_output_dir(base_dir: str, city_name_key: str) -> str:
    """Creates a unique subdirectory for the analysis results."""
    output_path = os.path.join(base_dir, city_name_key)
    os.makedirs(output_path, exist_ok=True)
    print(f"Results will be saved in: {output_path}")
    return output_path

def _interpolate_gdf_scipy(
    gdf: gpd.GeoDataFrame,
    column: str,
    study_area_boundary: gpd.GeoDataFrame,
    target_resolution: int = 100
) -> Optional[tuple]:
    """
    Interpolates GeoDataFrame data onto a higher-resolution grid using scipy,
    and masks the result to the study area boundary.
    """
    if gdf.empty or column not in gdf.columns or gdf[column].isnull().all():
        return None

    try:
        # Project to a suitable CRS (UTM) for metric calculations
        projected_crs = gdf.estimate_utm_crs()
        gdf_proj = gdf.to_crs(projected_crs)
        boundary_proj = study_area_boundary.to_crs(projected_crs)

        # Extract source points (centroids) and values
        source_points = np.array([gdf_proj.geometry.centroid.x, gdf_proj.geometry.centroid.y]).T
        source_values = gdf_proj[column].values

        # Remove NaNs from source data, as griddata cannot handle them
        valid_indices = ~np.isnan(source_values)
        source_points = source_points[valid_indices]
        source_values = source_values[valid_indices]

        if len(source_values) < 4:  # Need enough points for interpolation
            print("    - Warning: Not enough valid data points (<4) for interpolation.")
            return None

        # Create target grid coordinates based on the boundary's extent
        xmin, ymin, xmax, ymax = boundary_proj.total_bounds
        x_coords = np.arange(xmin, xmax, target_resolution)
        y_coords = np.arange(ymin, ymax, target_resolution)
        grid_x, grid_y = np.meshgrid(x_coords, y_coords)

        # Perform linear interpolation (bilinear for a grid)
        interpolated_values = griddata(source_points, source_values, (grid_x, grid_y), method='linear')

        # Create a mask to remove data outside the study area boundary
        # Flatten the grid for efficient processing
        target_points = np.vstack((grid_x.ravel(), grid_y.ravel())).T

        # Create a GeoDataFrame from the target grid points
        target_gdf = gpd.GeoDataFrame(
            geometry=gpd.points_from_xy(target_points[:, 0], target_points[:, 1]),
            crs=projected_crs
        )

        # Perform a spatial join to find which points are within the boundary
        points_inside = gpd.sjoin(target_gdf, boundary_proj, predicate='within', how='inner')

        # Create a mask that is True for all points initially (all masked)
        mask = np.ones(len(target_gdf), dtype=bool)

        # Set the mask to False for points that were found to be inside
        mask[points_inside.index] = False

        # Reshape the mask to match the grid shape and apply it
        mask = mask.reshape(grid_x.shape)
        interpolated_values[mask] = np.nan

        return grid_x, grid_y, interpolated_values, projected_crs

    except Exception as e:
        print(f"    - Warning: Could not perform scipy interpolation. Reason: {e}")
        return None

def _get_consistent_norm(data_list: List[gpd.GeoDataFrame], config: Dict[str, Any]):
    """Calculates a consistent color normalization range for a set of maps."""
    if 'vmin' in config and 'vmax' in config:
        return plt.Normalize(vmin=config['vmin'], vmax=config['vmax'])

    valid_values = []
    for gdf in data_list:
        if not gdf.empty and config['column'] in gdf.columns:
            valid_values.extend(gdf[config['column']].dropna().tolist())

    if not valid_values:
        return plt.Normalize(vmin=0, vmax=1)

    vmin = config.get('vmin', np.min(valid_values))
    # Use 98th percentile for vmax to avoid extreme outliers skewing the color scale
    vmax = config.get('vmax', np.percentile(valid_values, 98))

    if vmin == vmax:
        vmax = vmin + 0.1 # Avoid zero range

    return plt.Normalize(vmin=vmin, vmax=vmax)


def plot_indicator_maps(
    indicator_data: Dict[str, gpd.GeoDataFrame],
    indicator_name: str,
    output_dir: str,
    city_name_key: str,
    study_area_boundary: Optional[gpd.GeoDataFrame] = None
):
    """Generates and saves a 1x4 map for a single indicator."""
    print(f"  - Plotting 1x4 map for {indicator_name}...")
    config = PLOT_CONFIG[indicator_name]
    fig, axes = plt.subplots(1, 4, figsize=(24, 6), constrained_layout=True)

    norm = _get_consistent_norm(list(indicator_data.values()), config)

    for i, (period_name, gdf) in enumerate(indicator_data.items()):
        ax = axes[i]
        if not gdf.empty:
            if indicator_name == 'THRI' and study_area_boundary is not None:
                print(f"    - Applying smoothing to {indicator_name} map ({period_name})...")
                interp_result = _interpolate_gdf_scipy(gdf, config['column'], study_area_boundary)
                if interp_result:
                    grid_x, grid_y, interp_values, proj_crs = interp_result
                    
                    # Plot the interpolated data
                    ax.pcolormesh(grid_x, grid_y, interp_values, cmap=config['cmap'], norm=norm, shading='auto')
                    
                    if study_area_boundary is not None:
                        boundary_proj = study_area_boundary.to_crs(proj_crs)
                        boundary_proj.plot(ax=ax, edgecolor='black', facecolor='none', linewidth=1.0)
                    
                    # Set axes properties for projected coordinates
                    ax.set_aspect('equal', adjustable='box')
                    ax.set_xticks([])
                    ax.set_yticks([])

                else: # Fallback if interpolation fails
                    ax.set_facecolor('lightgrey')
                    if study_area_boundary is not None:
                         study_area_boundary.plot(ax=ax, edgecolor='black', facecolor='none', linewidth=1.0)

            else:
                gdf.plot(column=config['column'], cmap=config['cmap'], norm=norm,
                         ax=ax, legend=False, missing_kwds={"color": "lightgrey"})
                if study_area_boundary is not None:
                    study_area_boundary.plot(ax=ax, edgecolor='black', facecolor='none', linewidth=1.0)
        else:
            ax.set_facecolor('lightgrey')

        ax.set_title(f"JST {period_name}", fontsize=14)
        if indicator_name != 'THRI':
            ax.set_xticks([])
            ax.set_yticks([])
        ax.set_frame_on(False)

    fig.suptitle(f"{config['title']}", fontsize=20, weight='bold')

    # Add a single, shared colorbar
    sm = plt.cm.ScalarMappable(cmap=config['cmap'], norm=norm)
    cbar = fig.colorbar(sm, ax=axes, orientation='horizontal', shrink=0.7, aspect=40, pad=0.1)
    cbar.set_label(config['cbar_label'], fontsize=12)

    filename = f"{indicator_name.lower()}_map.png"
    plt.savefig(os.path.join(output_dir, filename), dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_summary_map(
    all_data: Dict[str, Dict[str, gpd.GeoDataFrame]],
    output_dir: str,
    city_name_key: str,
    study_area_boundary: Optional[gpd.GeoDataFrame] = None
):
    """Generates and saves a 4x4 summary map of all indicators."""
    print("  - Plotting 4x4 summary map...")
    fig, axes = plt.subplots(4, 4, figsize=(20, 20), constrained_layout=True)
    fig.set_constrained_layout_pads(hspace=0.01)

    for row, indicator_name in enumerate(PLOT_CONFIG.keys()):
        config = PLOT_CONFIG[indicator_name]
        indicator_data = all_data[indicator_name]
        norm = _get_consistent_norm(list(indicator_data.values()), config)

        for col, period_name in enumerate(TIME_PERIODS.keys()):
            ax = axes[row, col]
            gdf = indicator_data.get(period_name)

            if gdf is not None and not gdf.empty:
                if indicator_name == 'THRI' and study_area_boundary is not None:
                    interp_result = _interpolate_gdf_scipy(gdf, config['column'], study_area_boundary)
                    if interp_result:
                        grid_x, grid_y, interp_values, proj_crs = interp_result
                        ax.pcolormesh(grid_x, grid_y, interp_values, cmap=config['cmap'], norm=norm, shading='auto')
                        if study_area_boundary is not None:
                            boundary_proj = study_area_boundary.to_crs(proj_crs)
                            boundary_proj.plot(ax=ax, edgecolor='black', facecolor='none', linewidth=1.0)
                        ax.set_aspect('equal', adjustable='box')
                    else:
                        ax.set_facecolor('lightgrey')
                        if study_area_boundary is not None:
                            study_area_boundary.plot(ax=ax, edgecolor='black', facecolor='none', linewidth=1.0)
                else:
                    gdf.plot(column=config['column'], cmap=config['cmap'], norm=norm,
                             ax=ax, legend=False, missing_kwds={"color": "lightgrey"})
                    if study_area_boundary is not None:
                        study_area_boundary.plot(ax=ax, edgecolor='black', facecolor='none', linewidth=1.0)
            else:
                ax.set_facecolor('lightgrey')

            # Set column titles (time periods) on the first row
            if row == 0:
                ax.set_title(f"JST {period_name}", fontsize=16, weight='bold')
            
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_frame_on(False)

        # Set row titles (indicators) as y-labels on the first column
        axes[row, 0].set_ylabel(config['title'], fontsize=16, weight='bold', labelpad=20)

        # Add a colorbar for each row
        sm = plt.cm.ScalarMappable(cmap=config['cmap'], norm=norm)
        cbar = fig.colorbar(sm, ax=axes[row, :], orientation='horizontal',
                            shrink=0.7, aspect=40, pad=0.08)
        cbar.set_label(config['cbar_label'], fontsize=12)

    filename = "summary_risk_map.png"
    plt.savefig(os.path.join(output_dir, filename), dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_thri_by_purpose_map(
    all_data: Dict[str, Dict[str, gpd.GeoDataFrame]],
    output_dir: str,
    city_name_key: str,
    study_area_boundary: Optional[gpd.GeoDataFrame] = None
):
    """Generates and saves a map of THRI for each travel purpose."""
    print("  - Plotting THRI by purpose map...")
    
    # Check which purposes have actual data to avoid creating empty rows
    active_purposes = [p for p, data in all_data.items() if any(v is not None and not v.empty for v in data.values())]
    
    if not active_purposes:
        print("    - No THRI data found for any purpose. Skipping plot.")
        return
        
    num_active_purposes = len(active_purposes)
    
    fig, axes = plt.subplots(
        num_active_purposes, 4, 
        figsize=(20, 5 * num_active_purposes), 
        constrained_layout=True,
        squeeze=False  # Always return a 2D array for axes
    )
    fig.set_constrained_layout_pads(w_pad=0.02, h_pad=0.02, hspace=0.02)

    thri_config = PLOT_CONFIG['THRI']

    # Create a list of all THRI GeoDataFrames to find a consistent normalization range
    all_thri_gdfs = []
    for purpose_name in active_purposes:
        for gdf in all_data[purpose_name].values():
            if gdf is not None and not gdf.empty:
                all_thri_gdfs.append(gdf)
    
    norm = _get_consistent_norm(all_thri_gdfs, thri_config)

    for row, purpose_name in enumerate(active_purposes):
        for col, period_name in enumerate(TIME_PERIODS.keys()):
            ax = axes[row, col]
            gdf = all_data.get(purpose_name, {}).get(period_name)

            if gdf is not None and not gdf.empty and study_area_boundary is not None:
                interp_result = _interpolate_gdf_scipy(gdf, thri_config['column'], study_area_boundary)
                if interp_result:
                    grid_x, grid_y, interp_values, proj_crs = interp_result
                    ax.pcolormesh(grid_x, grid_y, interp_values, cmap=thri_config['cmap'], norm=norm, shading='auto')
                    if study_area_boundary is not None:
                        boundary_proj = study_area_boundary.to_crs(proj_crs)
                        boundary_proj.plot(ax=ax, edgecolor='black', facecolor='none', linewidth=1.0)
                    ax.set_aspect('equal', adjustable='box')
                else:
                    ax.set_facecolor('lightgrey')
                    if study_area_boundary is not None:
                        study_area_boundary.plot(ax=ax, edgecolor='black', facecolor='none', linewidth=1.0)

            else:
                ax.set_facecolor('lightgrey')

            if row == 0:
                ax.set_title(f"JST {period_name}", fontsize=16, weight='bold')
            
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_frame_on(False)
        
        # Set row titles for purpose
        axes[row, 0].set_ylabel(purpose_name, fontsize=16, weight='bold', labelpad=20)

    # Add a single colorbar for the whole plot
    sm = plt.cm.ScalarMappable(cmap=thri_config['cmap'], norm=norm)
    cbar_ax = fig.add_axes([0.25, 0, 0.5, 0.015]) # [left, bottom, width, height]
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation='horizontal')
    cbar.set_label(thri_config['cbar_label'], fontsize=12)

    fig.suptitle(f"Travel Heat Risk Index (THRI) by Purpose - {city_name_key.replace('_builtup', '')}", fontsize=20, weight='bold', y=1.02)

    filename = "thri_by_purpose_map.png"
    plt.savefig(os.path.join(output_dir, filename), dpi=300, bbox_inches='tight')
    plt.close(fig)

"""
def plot_average_thri_by_purpose_chart(
    all_thri_by_purpose: Dict[str, Dict[str, gpd.GeoDataFrame]],
    output_dir: str,
    city_name_key: str
):
    # Generates a grouped bar chart of average THRI by purpose and time.
    print("  - Plotting average THRI by purpose chart...")

    chart_data = []
    for purpose_name, period_data in all_thri_by_purpose.items():
        for period_name, gdf in period_data.items():
            avg_thri = 0
            if gdf is not None and not gdf.empty and 'THRI' in gdf.columns:
                # Calculate the mean THRI for the valid data
                avg_thri = gdf['THRI'].mean()
            
            chart_data.append({
                'purpose': purpose_name,
                'period': period_name,
                'avg_thri': avg_thri
            })

    if not chart_data:
        print("    - No data available to generate the average THRI chart. Skipping.")
        return

    df = pd.DataFrame(chart_data)

    # Ensure periods are sorted chronologically
    period_order = list(TIME_PERIODS.keys())
    df['period'] = pd.Categorical(df['period'], categories=period_order, ordered=True)

    # Pivot the data to get periods as index and purposes as columns
    try:
        pivot_df = df.pivot(index='period', columns='purpose', values='avg_thri').fillna(0)
    except Exception as e:
        print(f"    - Could not pivot data for chart: {e}. Skipping.")
        return
        
    # Filter out purposes that have no data across all time periods
    pivot_df = pivot_df.loc[:, (pivot_df != 0).any(axis=0)]

    if pivot_df.empty:
        print("    - All average THRI values are zero. Skipping chart generation.")
        return

    # Plotting
    fig, ax = plt.subplots(figsize=(16, 9))
    pivot_df.plot(kind='bar', ax=ax, width=0.8, colormap='viridis')

    ax.set_title(
        f"Average Travel Heat Risk by Purpose and Time - {city_name_key.replace('_builtup', '')}",
        fontsize=18, weight='bold', pad=20
    )
    ax.set_xlabel("Time Period (JST)", fontsize=14, labelpad=10)
    ax.set_ylabel("Average THRI Score", fontsize=14, labelpad=10)
    ax.tick_params(axis='x', rotation=45, labelsize=12)
    ax.tick_params(axis='y', labelsize=12)
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Improve legend positioning
    ax.legend(title='Travel Purpose', bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=10)

    fig.tight_layout(rect=[0, 0, 0.9, 1]) # Adjust layout to make space for legend

    filename = "average_thri_by_purpose_chart.png"
    plt.savefig(os.path.join(output_dir, filename), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"    - Saved average THRI chart to {filename}")
"""

def plot_thri_distribution_histogram(
    thri_data: Dict[str, gpd.GeoDataFrame],
    output_dir: str,
    city_name_key: str
):
    """Generates and saves a 1x4 horizontal histogram of THRI distribution."""
    print("  - Plotting THRI distribution histogram...")

    # Rotated subplots (height is twice width), arranged 1x4, sharing y-axis
    fig, axes = plt.subplots(1, 4, figsize=(16, 8), constrained_layout=True, sharey=True)

    # Find a consistent y-axis range (THRI score) across all periods
    max_thri = 0
    all_thri_values = []
    for gdf in thri_data.values():
        if gdf is not None and not gdf.empty and 'THRI' in gdf.columns:
            thri_values = gdf[gdf['THRI'] > 0]['THRI'].dropna()
            if not thri_values.empty:
                all_thri_values.extend(thri_values)

    if all_thri_values:
        max_thri = np.percentile(all_thri_values, 99)

    if max_thri == 0:
        max_thri = 1

    # Define y-ticks before the loop to ensure they are consistent
    yticks = np.arange(0, np.ceil(max_thri) + 0.05, 0.05)

    bins = np.linspace(0, max_thri, 20) # Reduced bins from 50 to 20 for wider bars
    bin_centers = (bins[:-1] + bins[1:]) / 2
    bar_height = bins[1] - bins[0]

    for i, period_name in enumerate(TIME_PERIODS.keys()):
        ax = axes[i]
        gdf = thri_data.get(period_name)

        if gdf is not None and not gdf.empty and 'THRI' in gdf.columns:
            thri_values = gdf[gdf['THRI'] > 0]['THRI'].dropna()

            if not thri_values.empty:
                # Calculate histogram counts
                counts, _ = np.histogram(thri_values, bins=bins)

                # Create a colormap and a normalization instance
                cmap = plt.cm.Reds
                norm = plt.Normalize(vmin=0, vmax=max_thri)
                colors = cmap(norm(bin_centers))

                # Plot horizontal bars
                ax.barh(bin_centers, counts, height=bar_height, color=colors, align='center')

                ax.set_xscale('log')  # Set x-axis (frequency) to logarithmic scale
                ax.set_title(f"JST {period_name}", fontsize=14)
                ax.set_xlabel("Number of Grids (log scale)", fontsize=12)
                ax.grid(axis='x', linestyle='--', alpha=0.7)
                ax.set_ylim(0, max_thri)
            else:
                ax.text(0.5, 0.5, 'No THRI > 0', horizontalalignment='center', verticalalignment='center', transform=ax.transAxes)
                ax.set_title(f"JST {period_name}", fontsize=14)
                ax.set_ylim(0, max_thri)
        else:
            ax.text(0.5, 0.5, 'No Data', horizontalalignment='center', verticalalignment='center', transform=ax.transAxes)
            ax.set_title(f"JST {period_name}", fontsize=14)
            ax.set_ylim(0, max_thri)

        # Enlarge x-axis tick labels for all subplots
        ax.tick_params(axis='x', labelsize=24)

        if i == 0:
            ax.set_ylabel("THRI Score", fontsize=12)

    # Apply y-axis customizations to the shared axis (axes[0])
    axes[0].set_yticks(yticks)
    axes[0].yaxis.set_major_formatter(mticker.FormatStrFormatter('%.2f'))
    axes[0].tick_params(axis='y', labelsize=24)

    filename = "thri_distribution_histogram.png"
    plt.savefig(os.path.join(output_dir, filename), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"    - Saved THRI distribution histogram to {filename}")

"""
def plot_ternary_risk_drivers(gdf, city_name_key, period_name, output_dir):

    print(f"  - Plotting ternary risk drivers for {period_name}...")

    # Check for valid travel data
    if gdf.empty or 'exposure' not in gdf.columns or gdf['exposure'].sum() == 0:
        print(f"    - No valid travel data for {period_name}, skipping ternary plot.")
        return

    # Analyze from grids with travel data
    active_gdf = gdf[gdf['exposure'] > 0].copy()

    if active_gdf.empty:
        print(f"    - No grids with travel data after filtering for {period_name}, skipping.")
        return

    # --- DEBUG STEP 1: Plot histograms for raw indicator distributions ---
    print("    - DEBUG: Generating distribution histograms for H, E, V...")
    try:
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        fig.suptitle(f'Indicator Distributions for {city_name_key} ({period_name})', fontsize=16)

        active_gdf['hazard'].plot(kind='hist', ax=axes[0], title='Hazard Distribution', bins=50, logy=True)
        axes[0].set_xlabel("Hazard (WBGT)")
        
        active_gdf['exposure'].plot(kind='hist', ax=axes[1], title='Exposure Distribution', bins=50, logy=True)
        axes[1].set_xlabel("Exposure (person-hours)")

        active_gdf['vulnerability'].plot(kind='hist', ax=axes[2], title='Vulnerability Distribution', bins=50, logy=True)
        axes[2].set_xlabel("Vulnerability (proportion)")

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        hist_filename = f"debug_distributions_{period_name.replace(':', '-')}.png"
        plt.savefig(os.path.join(output_dir, hist_filename))
        plt.close(fig)
        print(f"    - DEBUG: Saved distribution histograms to {hist_filename}")
    except Exception as e:
        print(f"    - DEBUG: Could not generate histograms: {e}")
    # --- END DEBUG STEP 1 ---

    # 1. Filter high-risk grids (top 10%) from those with travel data
    threshold = active_gdf['THRI'].quantile(0.9)
    high_risk_df = active_gdf[active_gdf['THRI'] >= threshold].copy()

    if high_risk_df.empty:
        print(f"    - No high-risk grids found for {period_name}, skipping ternary plot.")
        return

    # 2. Calculate median H, E, V from grids with travel data
    # Handle median=0 cases more robustly
    # Note: median_exposure cannot be 0 because we filtered active_gdf['exposure'] > 0

    # Hazard
    median_hazard = active_gdf['hazard'].median()
    if median_hazard == 0:
        non_zero_hazard = active_gdf[active_gdf['hazard'] > 0]['hazard']
        if not non_zero_hazard.empty:
            median_hazard = non_zero_hazard.median()

    # Vulnerability
    median_vulnerability = active_gdf['vulnerability'].median()
    if median_vulnerability == 0:
        non_zero_vulnerability = active_gdf[active_gdf['vulnerability'] > 0]['vulnerability']
        if not non_zero_vulnerability.empty:
            median_vulnerability = non_zero_vulnerability.median()

    # Exposure median is calculated directly
    median_exposure = active_gdf['exposure'].median()

    # Avoid division by zero as a final safeguard
    median_hazard = median_hazard if median_hazard > 0 else 1e-9
    median_exposure = median_exposure if median_exposure > 0 else 1e-9
    median_vulnerability = median_vulnerability if median_vulnerability > 0 else 1e-9

    # 3. Calculate ratio of high-risk grids to median
    high_risk_df['D_hazard'] = high_risk_df['hazard'] / median_hazard
    high_risk_df['D_exposure'] = high_risk_df['exposure'] / median_exposure
    high_risk_df['D_vulnerability'] = high_risk_df['vulnerability'] / median_vulnerability

    # --- DEBUG STEP 2: Descriptive statistics for D-values ---
    print(f"\n--- DEBUG: Descriptive Stats for High-Risk Drivers ({period_name}) ---")
    print(high_risk_df[['D_hazard', 'D_exposure', 'D_vulnerability']].describe())
    print("--------------------------------------------------------------------\n")
    # --- END DEBUG STEP 2 ---

    # 4. Normalize contributions for ternary plot
    # Replace 0 with a small number to avoid log(0)
    d_cols = ['D_hazard', 'D_exposure', 'D_vulnerability']
    for col in d_cols:
        high_risk_df[col] = high_risk_df[col].replace(0, 1e-9)

    log_hazard = np.log(high_risk_df['D_hazard'])
    log_exposure = np.log(high_risk_df['D_exposure'])
    log_vulnerability = np.log(high_risk_df['D_vulnerability'])

    log_sum = log_hazard + log_exposure + log_vulnerability
    
    # Avoid division by zero if log sum is zero
    log_sum[log_sum == 0] = 1e-9

    high_risk_df['share_hazard'] = log_hazard / log_sum
    high_risk_df['share_exposure'] = log_exposure / log_sum
    high_risk_df['share_vulnerability'] = log_vulnerability / log_sum

    # 5. Generate ternary plot
    fig = px.scatter_ternary(
        high_risk_df,
        a='share_hazard',
        b='share_exposure',
        c='share_vulnerability',
        title=f"High-Risk Drivers ({city_name_key.replace('_builtup', '')} - {period_name})",
        labels={
            'share_hazard': 'Hazard',
            'share_exposure': 'Exposure',
            'share_vulnerability': 'Vulnerability'
        }
    )

    # 6. Save the plot
    filename = f"ternary_risk_drivers_{period_name.replace(':', '-')}.png"
    output_path = os.path.join(output_dir, filename)
    try:
        fig.write_image(output_path, scale=2)
        print(f"    - Saved ternary plot: {filename}")
    except Exception as e:
        print(f"    - Could not save ternary plot: {e}")
        print("    - Please ensure 'kaleido' is installed (`pip install kaleido`)")
"""

def main():
    """Main function to run the full analysis and plotting pipeline."""
    # --- 1. Configuration ---
    CITIES = {
        #"札幌市": ["01101", "01102", "01103", "01104", "01105", "01106", "01107", "01108", "01109", "01110"],
        #"函館市": ["01202"], 
        "小樽市": ["01203"], 
        #"旭川市": ["01204"], 
        #"帯広市": ["01207"]
    }
    # 使用来自 config 模块的路径
    BUILTUP_SHP_DIR = config.BUILTUP_SHP_DIR
    GRIB_DIR = config.GRIB_DIR
    TRAJECTORY_DIR = config.TRAJECTORY_DIR
    
    START_DATE = "20240715"
    END_DATE = "20240721"

    # Loop through each city and process it sequentially
    for city_name, city_codes in CITIES.items():
        print(f"\n{'='*20} Processing city: {city_name} {'='*20}\n")
        
        # --- 2. Setup for the current city ---
        city_name_key = f"{city_name}_builtup"
        output_dir = _create_output_dir(config.RESULTS_DIR, city_name_key)
        
        current_city_config = {city_name: city_codes}

        # --- 3. Data Calculation ---
        print(f"[{city_name}] Step 1/2: Calculating all indicators for all time periods...")
        
        # Create the common grid for the current city
        common_grid, study_area_boundary = create_common_grid(
            city_name=city_name, shapefile_dir=BUILTUP_SHP_DIR
        )
        if common_grid.empty:
            print(f"Error: Could not create the grid for {city_name}. Skipping.")
            continue

        # Dictionary to store all calculated GeoDataFrames for the current city
        all_results = {name: {} for name in PLOT_CONFIG.keys()}
        all_thri_by_purpose = {p_name: {} for p_name in PURPOSE_MAP.values()}

        for period_name, jst_hours in TIME_PERIODS.items():
            print(f"  - Processing JST {period_name}...")
            
            # Calculate H, E, V
            h_map = calculate_hazard_map(
                common_grid, GRIB_DIR, START_DATE, END_DATE, jst_hours)
            
            # This now returns a single GDF with a 'purpose' column
            ev_map = calculate_exposure_and_vulnerability(
                common_grid, TRAJECTORY_DIR, current_city_config, jst_hours)
            
            # --- Create aggregated E/V maps for summary plot ---
            if not ev_map.empty:
                # Aggregate exposure by summing up person-hours
                e_map_agg = ev_map[['grid_id', 'geometry', 'exposure']].dissolve(by='grid_id', aggfunc='sum').reset_index()
                # Aggregate vulnerability by taking the mean (approximation)
                v_map_agg = ev_map[['grid_id', 'geometry', 'vulnerability']].dissolve(by='grid_id', aggfunc='mean').reset_index()
                
                # Merge back to common grid to include all grid cells
                e_map = common_grid.merge(e_map_agg.drop(columns='geometry'), on='grid_id', how='left').fillna({'exposure': 0})
                v_map = common_grid.merge(v_map_agg.drop(columns='geometry'), on='grid_id', how='left').fillna({'vulnerability': 0})
            else:
                # If no trajectory data, create empty maps
                e_map = common_grid.copy(); e_map['exposure'] = 0
                v_map = common_grid.copy(); v_map['vulnerability'] = 0

            # Calculate aggregated THRI for the summary map
            thri_map = calculate_thri_map(h_map, e_map, v_map)

            # Store aggregated results for summary plots
            all_results['Hazard'][period_name] = h_map
            all_results['Exposure'][period_name] = e_map
            all_results['Vulnerability'][period_name] = v_map
            all_results['THRI'][period_name] = thri_map
            
            # --- Plot ternary risk drivers for the current time period ---
            # plot_ternary_risk_drivers(thri_map, city_name_key, period_name, output_dir)
            
            # --- Calculate THRI for each travel purpose ---
            if not ev_map.empty:
                print(f"    - Calculating THRI for {len(ev_map['purpose'].unique())} unique travel purposes...")
                for purpose_code, purpose_name in PURPOSE_MAP.items():
                    purpose_gdf = ev_map[ev_map['purpose'] == purpose_code]
                    if not purpose_gdf.empty:
                        # calculate_thri_map performs an inner merge, so no need to pre-filter h_map
                        thri_map_p = calculate_thri_map(
                            h_map,
                            purpose_gdf[['grid_id', 'geometry', 'exposure']],
                            purpose_gdf[['grid_id', 'geometry', 'vulnerability']]
                        )
                        all_thri_by_purpose[purpose_name][period_name] = thri_map_p

        # --- 4. Visualization ---
        print(f"\n[{city_name}] Step 2/2: Generating all plots...")
        
        # Plot individual 1x4 maps (using aggregated data for E, V, THRI)
        for indicator_name, indicator_data in all_results.items():
            plot_indicator_maps(indicator_data, indicator_name, output_dir, city_name_key, study_area_boundary)
            
        # Plot 4x4 summary map (using aggregated data)
        plot_summary_map(all_results, output_dir, city_name_key, study_area_boundary)
        
        # NEW: Plot THRI by purpose
        plot_thri_by_purpose_map(all_thri_by_purpose, output_dir, city_name_key, study_area_boundary)
        
        # NEW: Plot average THRI by purpose chart
        # plot_average_thri_by_purpose_chart(all_thri_by_purpose, output_dir, city_name_key)
        
        # NEW: Plot THRI distribution histogram
        plot_thri_distribution_histogram(all_results['THRI'], output_dir, city_name_key)

        print(f"\n--- Pipeline for {city_name} finished successfully! Maps saved in '{output_dir}'. ---")

    print(f"\n{'='*20} All cities processed successfully. {'='*20}")


if __name__ == '__main__':
    main()
