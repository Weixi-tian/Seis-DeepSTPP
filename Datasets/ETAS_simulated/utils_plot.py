import json
import pandas as pd
import numpy as np
import urllib.request
import os
from datetime import datetime

from catalog_utils import (
    combine_csv_files,
    fmd,
    maxc,
    deg2rad,
    rad2deg,
    azimuthal_equidistant_projection,
    new_azimuthal_equidistant_projection,
    azimuthal_equidistant_inverse,
)



# # Dataset Section
def download_USGS_data(start_year, start_month,end_year,end_month, max_lat, min_lat, max_lon, min_lon, minimum_magnitude):
	start_time = datetime(start_year,start_month,1) # 转换时间
	end_time = datetime(end_year,end_month,1)
	url = (
		"https://earthquake.usgs.gov/fdsnws/event/1/query.csv?"
		f"starttime={start_time.strftime('%Y-%m-%dT%H:%M:%S')}&endtime={end_time.strftime('%Y-%m-%dT%H:%M:%S')}"
		f"&maxlatitude={max_lat}&minlatitude={min_lat}&maxlongitude={max_lon}"
		f"&minlongitude={min_lon}&minmagnitude={minimum_magnitude}&eventtype=earthquake&orderby=time-asc"
	)

	filename = f"原始目录/{start_time.strftime('%Y%m%d')}_{end_time.strftime('%Y%m%d')}.csv"
	os.makedirs("原始目录", exist_ok=True)
	urllib.request.urlretrieve(url, filename)
	return filename


					    # print(f"Skipping invalid point with length: {len(point)}")


# Plot borders/绘制国界、省界、十段线、海南诸岛数据
		# print(f"Skipping invalid line with length: {len(line)}")


# # Plotting Section

def load_json_data(filepath):
    with open(filepath, 'r') as f:
        return json.load(f)

# 修改后的提取函数，增加类型检查
def extract_parameters(data, parameter):
    """
    从 JSON 数据中提取指定参数的值，并将它们合并为一个列表。
    
    参数:
        data (list): 包含字典的列表，每个字典可能包含特定的参数键。
        parameter (str): 要提取的参数键名称。
    
    返回:
        list: 合并的指定参数数据列表。
    """
    output = []
    for results in data:
        if parameter in results:
            value = results[parameter]
            if isinstance(value, (list, tuple)):  # 检查是否为可迭代对象
                output.extend(value)
            else:
                output.append(value)  # 直接将非迭代对象添加到列表
    return output

def combined_parameters_and_catalog(parameters,catalog,length):
    """
Input:
    parameters : list of dict
        - `parameters` 是一个包含多个字典的列表，每个字典表示一次模拟的 ETAS 模型参数

    catalog : pandas.DataFrame
        - `catalog` is Pandas DataFrame

    length : int
        - `length` represents the length of NaN column

Output:
    pandas.DataFrame"
    "Return a df including catalog with their parameters information
    """
    # 查看参数名
    print('Parameters name are:', parameters[0].keys())
    all_parameters_df = pd.DataFrame()  # 用于存储所有参数的 DataFrame

    for key in parameters[0].keys():
        output = extract_parameters(parameters, key)

        # 处理二维数组 (N, M)
        if isinstance(output, list) and isinstance(output[0], (list, np.ndarray)):
            output = np.array(output)  # 转为 NumPy 数组
            # 创建二维 NaN 填充 (20, 列数)，每个元素是一个长度为 M 的 NaN 列表
            nan_padding = [[np.nan] * output.shape[1]] * length
            output_padded = nan_padding + output.tolist()  # 拼接 NaN 和原始数据
            # 为每个参数创建 DataFrame，每一行是一个列表
            output_df = pd.DataFrame({key: output_padded})

            # 合并到总的参数 DataFrame 中
            all_parameters_df = pd.concat([all_parameters_df, output_df], axis=1)
    return pd.concat([catalog, all_parameters_df],axis=1)


#rescale values from normalization to original coordinate
def rescale_from_normalization_to_actual_distance(normazation_value,scales,bias):
    rescale_value = normazation_value * scales + bias
    return rescale_value

#Gaussian pdf calculation(# 定义一维高斯分布的概率密度函数 (PDF))
def gaussian_1d_pdf(distances_km,sigma):
    return np.exp(-distances_km**2 / (2 * sigma**2)) / (np.sqrt(2 * np.pi) * sigma)

#Gaussian pdf calculation(# 定义二维高斯分布的概率密度函数 (PDF))
def gaussian_2d_pdf(x, y, mu, sigma_x, sigma_y, rho=0):
    """计算二维高斯分布的概率密度值"""
    x_mu = x - mu[0]
    y_mu = y - mu[1]
    
    z = (1.0 / (2.0 * np.pi * sigma_x * sigma_y * np.sqrt(1 - rho**2))) * \
        np.exp(- (1.0 / (2 * (1 - rho**2))) * 
               ( (x_mu**2 / sigma_x**2) + 
                 (y_mu**2 / sigma_y**2) - 
                 (2 * rho * x_mu * y_mu) / (sigma_x * sigma_y) ))
    return z

def simulate_aftershock_place(log10_d, gamma, rho, mi, mc,sample_point =300000):
    # x and y offset in km
    d = np.power(10, log10_d)
    d_g = d * np.exp(gamma * (mi - mc))
    y_r = np.random.uniform(size=sample_point)
    r = np.sqrt(np.power(1 - y_r, -1 / rho) * d_g - d_g)
    phi = np.random.uniform(0, 2 * np.pi, size=sample_point)

    x = r * np.sin(phi)
    y = r * np.cos(phi)

    return x, y


#  **定义地震空间核函数**
def space_decay(spatial_distance_squared, mc, m, d, gamma, rho):
	d = np.power(10,d)
	return 1 / np.power((spatial_distance_squared + d * np.exp(gamma * (m - mc))), (1 + rho))

def hav(theta):
    return np.square(np.sin(theta / 2))

def haversine(lat_rad_1, lat_rad_2, lon_rad_1, lon_rad_2, earth_radius=6.3781e3):
    """
    Calculates the distance on a sphere.
    """
    d = (
        2
        * earth_radius
        * np.arcsin(
            np.sqrt(
                hav(lat_rad_1 - lat_rad_2)
                + np.cos(lat_rad_1) * np.cos(lat_rad_2)
                * hav(lon_rad_1 - lon_rad_2)
            )
        )
    )
    return d

def compute_dist_squared_from_history_events(history_events, lat_rads: np.ndarray, long_rads: np.ndarray, earth_radius=6.3781e3):
    """
    Computes squared distance between historical earthquake event and all grid points.
    """
    lat_ref = np.full(lat_rads.shape, history_events[0])  # 确保形状一致
    lon_ref = np.full(long_rads.shape, history_events[1])  # 确保形状一致
    return np.square(haversine(lat_ref, lat_rads, lon_ref, long_rads, earth_radius))


