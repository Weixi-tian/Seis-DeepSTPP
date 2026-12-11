
# ===== 01. Runtime setup =====
# Set the random seed and GPU visibility before importing TensorFlow.
import argparse
import hashlib
import json
import os
import sys
import random
from pathlib import Path


parser = argparse.ArgumentParser(description="Train or evaluate the finite-history baselines.")
parser.add_argument("mode", choices=("empirical", "neural"))
parser.add_argument("history_length", type=int)
parser.add_argument("catalog", choices=("ComCat", "SCEDC", "SanJac", "SaltonSea", "WHITE"))
parser.add_argument("seed", type=int)
parser.add_argument("--eval-only", action="store_true", help="Score a saved checkpoint without training.")
parser.add_argument("--checkpoint", type=Path, help="Directory containing weights.h5 and metadata.json.")
args = parser.parse_args()
if args.eval_only != (args.checkpoint is not None):
    parser.error("--eval-only and --checkpoint must be supplied together")
SEED = args.seed


os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ["TF_CUDNN_DETERMINISTIC"] = "1"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
# 设置环境变量
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
np.random.seed(SEED)

import tensorflow as tf
tf.compat.v1.set_random_seed(SEED)
random.seed(SEED)

import pandas as pd
import time
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

import tensorflow.keras as keras
from tensorflow.keras import layers, constraints
from tensorflow.keras import backend as K
from tensorflow.keras.models import Model
from tensorflow.keras import regularizers
from tensorflow.keras.callbacks import Callback
from scipy.spatial.distance import cdist


import pyproj
from shapely.geometry import Polygon
from shapely.ops import transform
    
tf.compat.v1.disable_eager_execution()

import logging
import warnings




# 调整 TensorFlow 日志等级
logging.getLogger("tensorflow").setLevel(logging.ERROR)

# 忽略所有警告
warnings.filterwarnings("ignore")



# os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[1]

# def quadrilateral_area(coords):
#     """
#     计算四边形面积，输入为按顺时针或逆时针顺序的顶点坐标。
#     coords: [(x1, y1), (x2, y2), (x3, y3), (x4, y4)]
#     """
#     x1, y1 = coords[0]
#     x2, y2 = coords[1]
#     x3, y3 = coords[2]
#     x4, y4 = coords[3]
    
#     area = abs(
#         x1 * y2 + x2 * y3 + x3 * y4 + x4 * y1 - (y1 * x2 + y2 * x3 + y3 * x4 + y4 * x1)
#     ) / 2
#     return area

# ===== 02. Study region and coordinates =====
# The boundary defines the area in km^2; event x and y come from the catalog.
def etas_area(shape_file):
    coords = np.load(shape_file, allow_pickle=True)
    polygon = Polygon(coords)  # ETAS stores points as [latitude, longitude]
    wgs84 = pyproj.CRS('EPSG:4326')
    aea = pyproj.CRS(proj='aea', lat_1=polygon.bounds[0], lat_2=polygon.bounds[2])
    transformer = pyproj.Transformer.from_crs(wgs84, aea)
    return transform(transformer.transform, polygon).area / 1e6


def azimuthal_equidistant_projection(latitude, longitude, center_latitude, center_longitude):
    R = 6371  # Earth's radius in kilometers
    phi1 = np.radians(center_latitude)
    phi2 = np.radians(latitude)
    delta_lambda = np.radians(longitude - center_longitude)

    delta_sigma = np.arccos(np.sin(phi1) * np.sin(phi2) + np.cos(phi1) * np.cos(phi2) * np.cos(delta_lambda))
    azimuth = np.arctan2(np.sin(delta_lambda), np.cos(phi1) * np.tan(phi2) - np.sin(phi1) * np.cos(delta_lambda))

    x = R * delta_sigma * np.cos(azimuth)
    y = R * delta_sigma * np.sin(azimuth)
    return x, y



# ===== 03. Background and parametric kernels =====
# Define the constant background and the ETAS productivity and triggering kernels.
class Background_function(layers.Layer):
    def __init__(self):
        super(Background_function, self).__init__()

        self.mu = tf.Variable(
                            initial_value = [[[1.0]]],  # 随机初始化
                            constraint=lambda x: tf.maximum(x, 1e-9),  # 约束值的下限
                            trainable=True
                            )
    
    def call(self, obj_area, d_time):
        
        return self.mu * obj_area * d_time  


class Production_function(layers.Layer):
    def __init__(self, input_m0):
        super(Production_function, self).__init__()
        self.mag_A = tf.Variable(
            initial_value=0.5,
            constraint=lambda x: tf.maximum(x, 1e-5),
            trainable=True
        )
        self.mag_alpha = tf.Variable(
            initial_value=1.0,
            constraint=lambda x: tf.maximum(x, 1e-5),
            trainable=True
        )
        self.mag_m0 = tf.constant(input_m0)

    def call(self, ht_mag):
        return self.mag_A * tf.exp(self.mag_alpha * (ht_mag - self.mag_m0))



# Omori function
class Omori_function(layers.Layer):
    def __init__(self):
        super(Omori_function, self).__init__()
        self.omori_c = tf.Variable(
            initial_value=0.01,
            constraint=lambda x: tf.maximum(x, 1e-5),
            trainable=True
        )
        self.omori_p = tf.Variable(
            initial_value=1.02,
            constraint=lambda x: tf.maximum(x, 1 + 1e-5),
            trainable=True
        )

    def call(self, interval_time):
        return 1 - tf.pow(1 + interval_time / self.omori_c, - self.omori_p + 1)

# Spatial function
class Spatial_function(layers.Layer):
    def __init__(self, input_m0):
        super(Spatial_function, self).__init__()
        self.spatial_q = tf.Variable(
            initial_value=1.2,
            constraint=lambda x: tf.maximum(x, 1 + 1e-5),
            trainable=True
        )
        self.spatial_D2 = tf.Variable(
            initial_value=0.001,
            constraint=lambda x: tf.maximum(x, 1e-5),
            trainable=True
        )
        self.spatial_gamma = tf.Variable(
            initial_value=0.01,
            constraint=lambda x: tf.maximum(x, 1e-5),
            trainable=True
        )
        self.spatial_m0 = tf.constant(input_m0)

    def call(self, dist_2, hist_m):
        return (self.spatial_q - 1) / (3.1415926 * self.spatial_D2 * tf.exp(self.spatial_gamma * (hist_m - self.spatial_m0))) * \
               (1 + dist_2 / (self.spatial_D2 * tf.exp(self.spatial_gamma * (hist_m - self.spatial_m0)))) ** (- self.spatial_q)



# ===== 04. Finite-history windows =====
# For each target, compute time lags and distances to the preceding L events.
def process_data(time_step, times, mags, locs_x, locs_y):

    n = mags.shape[0]

    hist_t = np.array( [ times[i:i+time_step] for i in range(n-time_step) ]).reshape(n-time_step,time_step,1)
    hist_m = np.array( [ mags[i:i+time_step] for i in range(n-time_step)] ).reshape(n-time_step,time_step,1)
    hist_x = np.array( [ locs_x[i:i+time_step] for i in range(n-time_step) ]).reshape(n-time_step,time_step,1)
    hist_y = np.array( [ locs_y[i:i+time_step] for i in range(n-time_step) ]).reshape(n-time_step,time_step,1)   
    
    cur_t = times[-n+time_step:].reshape(n-time_step,1,1)    
    cur_x = locs_x[-n+time_step:].reshape(n-time_step,1,1) 
    cur_y = locs_y[-n+time_step:].reshape(n-time_step,1,1) 
    
    dis_xy = ((cur_x - hist_x) ** 2 + (cur_y - hist_y) ** 2) ** (0.5) 
    dis_t1 = cur_t - hist_t
    dis_t2 = hist_t[:, -1:, :] - hist_t[:, :-1, :]
    
    elapsed_time = np.ediff1d(times[-n+time_step-1:]).reshape(n-time_step,1,1)

    
    return hist_t, hist_m, hist_x, hist_y, cur_t, cur_x, cur_y, dis_xy, dis_t1, dis_t2, elapsed_time


# ===== 05. Background-rate update =====
# Re-estimate the constant background rate from training events after each epoch.
class UpdateMuCallback(Callback):
    def __init__(self, npp_model, session):
        super(UpdateMuCallback, self).__init__()
        self.npp_model = npp_model
        self.session = session

    def on_epoch_end(self, epoch, logs=None):
        # print(f"Epoch {epoch + 1}: Callback started")
        # print(f"Epoch {epoch + 1}: mu variable ID in callback = {id(self.npp_model.bac_func.mu)}")

        # Total number of earthquakes
        # total_events = len(self.npp_model.hist_t_train) + self.npp_model.time_step
        # print(f"Epoch {epoch + 1}: total_events = {total_events}")

        # Predict intensities
        predictions = self.npp_model.model.predict(
            [self.npp_model.dis_t1_train, self.npp_model.dis_t2_train,
             self.npp_model.hist_m_train, self.npp_model.dis_xy_train],
            batch_size=512
        )
        lam_ts = predictions[0]  # Total intensity (lam_tri_ts_sum + mu)
        # print(f"Epoch {epoch + 1}: lam_ts mean = {np.mean(lam_ts)}")
        # Get current mu value
        mu_value = self.session.run(self.npp_model.bac_func.mu)[0, 0, 0]
        # Ensure lam_ts is at least mu_value
        # lam_ts = np.maximum(lam_ts, mu_value)
        # lam_tri_ts_sum = lam_ts - mu_value  # Triggered intensity
        # Normalize to prevent large values
        # lam_tri_ts_sum = lam_tri_ts_sum / np.max(lam_tri_ts_sum + 1e-10)
        # print(f"Epoch {epoch + 1}: lam_tri_ts_sum mean = {np.mean(lam_tri_ts_sum)}")
        # print(f"Epoch {epoch + 1}: Current mu = {mu_value}")

        # Compute background probability
        ind_p = mu_value / lam_ts
        background_events = np.sum(ind_p)
        # print(f"Epoch {epoch + 1}: ind_p min={np.min(ind_p)}, max={np.max(ind_p)}, mean={np.mean(ind_p)}")
        # print(f"Epoch {epoch + 1}: background_events = {background_events}")

        # Compute total observation time
        elapsed_time = self.npp_model.elapsed_t_train
        total_time = np.sum(elapsed_time)
        # print(f"Epoch {epoch + 1}: total_time = {total_time}")

        # Compute mu
        area = self.npp_model.area_scalar
        mu_new = background_events / (total_time * area)
        mu_new = max(mu_new, 1e-9)
        print(f"           Epoch {epoch + 1}: area = {area}, mu_new = {mu_new}")

        # Update mu
        with tf.compat.v1.get_default_graph().as_default():
            assign_op = self.npp_model.bac_func.mu.assign([[[mu_new]]])
            self.session.run(assign_op)
            # Also update Keras backend
            tf.keras.backend.set_value(self.npp_model.bac_func.mu, [[[mu_new]]])
            

# ===== 06. Shared point-process model =====
# Both baselines use the same training objective and split-wise scoring.
class NPP():
    
    def __init__(self, time_step_train, time_step_val, time_step_test, temporal_id, spatial_id, kappa_id, global_m0, area, size_layer, size_nn):

        super(NPP, self).__init__()

        self.time_step_train = time_step_train
        self.time_step_val = time_step_val
        self.time_step_test = time_step_test
        self.area = tf.constant([[[area]]])
        self.area_scalar = area
        self.size_layer = size_layer
        self.size_nn = size_nn
        
        self.temporal_id = temporal_id
        self.spatial_id = spatial_id
        self.kappa_id = kappa_id

        self.bac_func = Background_function()
        self.produc_func = Production_function(global_m0)
        self.omori_func = Omori_function()
        self.spatial_func = Spatial_function(global_m0)

    def set_train_data(self, times, mags, locs_x, locs_y):
        
        self.hist_t_train, self.hist_m_train, self.hist_x_train, self.hist_y_train, self.cur_t_train, self.cur_x_train, self.cur_y_train, self.dis_xy_train, self.dis_t1_train, self.dis_t2_train, self.elapsed_t_train = process_data(self.time_step_train, times, mags, locs_x, locs_y)
        # print(np.min(self.dis_xy_train))
        # input("!")

        return self


    def set_val_data(self, times, mags, locs_x, locs_y):

        self.hist_t_val, self.hist_m_val, self.hist_x_val, self.hist_y_val, self.cur_t_val, self.cur_x_val, self.cur_y_val, self.dis_xy_val, self.dis_t1_val, self.dis_t2_val, self.elapsed_t_val = process_data(self.time_step_val, times, mags, locs_x, locs_y)
        # print(np.min(self.dis_xy_val))
        # input("!")
        return self        
    

    def set_test_data(self, times, mags, locs_x, locs_y):

        self.hist_t_test, self.hist_m_test, self.hist_x_test, self.hist_y_test, self.cur_t_test, self.cur_x_test, self.cur_y_test, self.dis_xy_test, self.dis_t1_test, self.dis_t2_test, self.elapsed_t_test = process_data(self.time_step_test, times, mags, locs_x, locs_y)
        # print(np.min(self.dis_xy_test))
        # input("!")
        return self 



    # Assemble the TensorFlow graph for the selected kernels and likelihood.
    def set_model(self, normalization=None):
        
        ## kernel initializer for positive weights
        def abs_glorot_uniform(shape, dtype=None, partition_info=None): 
            return K.abs(keras.initializers.glorot_uniform(seed=None)(shape,dtype=dtype)) 

        def positive_he_normal(shape, dtype=None):
            weights = keras.initializers.HeNormal(seed=None)(shape, dtype=dtype)
            return tf.abs(weights)  # Ensure non-negative weights
        
        
        if normalization is None:
            normalization = {
                "max_time": np.max(self.dis_t1_train),
                "max_mag": np.max(self.hist_m_train),
                "max_dis": np.max(self.dis_xy_train),
            }
        self.normalization = {name: float(value) for name, value in normalization.items()}
        max_time = normalization["max_time"]
        max_mag = normalization["max_mag"]
        max_dis = normalization["max_dis"]

        
        ## Inputs 
        time_in_1 = layers.Input(shape=(None, 1)) 
        time_in_2 = layers.Input(shape=(None, 1))

        mags_in_1 = layers.Input(shape=(None, 1))
        mags_in_2 = layers.Lambda(lambda x: x[:, :-1, :])(mags_in_1)

        dis_in = layers.Input(shape=(None, 1))

        time_in_1_nmlz = layers.Lambda(lambda x: x/max_time )(time_in_1) 
        time_in_2_nmlz = layers.Lambda(lambda x: x/max_time )(time_in_2) 

        mags_in_1_nmlz = layers.Lambda(lambda x: x/max_mag )(mags_in_1) 
        mags_in_2_nmlz = layers.Lambda(lambda x: x/max_mag )(mags_in_2) 

        dis_in_nmlz = layers.Lambda(lambda x: x/max_dis )(dis_in) 




        # Neural branches learn cumulative triggering kernels and productivity.
        def shared_network_for_temporal_kernel():

            input_shared_time = layers.Input(shape=(None, 1))
            
            ## the first hidden layer
            hidden_time = layers.Dense(self.size_nn, activation='tanh', use_bias=False,kernel_initializer=abs_glorot_uniform,kernel_constraint=keras.constraints.NonNeg())(input_shared_time) # positive weights

            ## the second and higher hidden layers
            for i in range(self.size_layer - 1):
                hidden_time = layers.Dense(self.size_nn, activation='tanh', use_bias=False,kernel_initializer=abs_glorot_uniform,kernel_constraint=keras.constraints.NonNeg())(hidden_time) # positive weights

            Int_l_time = layers.Dense(1, activation='tanh', use_bias=False,kernel_initializer=abs_glorot_uniform, kernel_constraint=keras.constraints.NonNeg() )(hidden_time)

            return Model(input_shared_time, Int_l_time)

        
        def shared_network_for_spatial_kernel():

            input_shared_spatial = layers.Input(shape=(None, 1))
            
            ## the first hidden layer
            hidden_spatial = layers.Dense(self.size_nn, activation='tanh', use_bias=False,kernel_initializer=abs_glorot_uniform,kernel_constraint=keras.constraints.NonNeg())(input_shared_spatial) # positive weights

            ## the second and higher hidden layers
            for i in range(self.size_layer - 1):
                hidden_spatial = layers.Dense(self.size_nn, activation='tanh', use_bias=False,kernel_initializer=abs_glorot_uniform,kernel_constraint=keras.constraints.NonNeg())(hidden_spatial) # positive weights

            Int_l_spatial = layers.Dense(1, activation='tanh', use_bias=False,kernel_initializer=abs_glorot_uniform, kernel_constraint=keras.constraints.NonNeg() )(hidden_spatial)

            return Model(input_shared_spatial, Int_l_spatial)


        def shared_network_for_spatial_kernel_modulation():

            input_shared_spatial = layers.Input(shape=(None, 1))
            input_shared_mags = layers.Input(shape=(None, 1))
            
            ## the first hidden layer
            hidden_spatial = layers.Dense(self.size_nn, activation='tanh', use_bias=False,kernel_initializer=abs_glorot_uniform,kernel_constraint=keras.constraints.NonNeg())(input_shared_spatial) # positive weights
            hidden_mags = layers.Dense(self.size_nn, activation='tanh')(input_shared_mags) # positive weights

            ## the second and higher hidden layers
            for i in range(self.size_layer - 1):
                hidden_spatial = layers.Dense(self.size_nn, activation='tanh', use_bias=False,kernel_initializer=abs_glorot_uniform,kernel_constraint=keras.constraints.NonNeg())(hidden_spatial) # positive weights
                
            for i in range(self.size_layer - 1):
                if i == self.size_layer - 2:
                    hidden_mags = layers.Dense(self.size_nn, activation='softplus')(hidden_mags) # positive weights
                else:
                    hidden_mags = layers.Dense(self.size_nn, activation='tanh')(hidden_mags) # positive weights
            
            hidden_modulation = layers.Multiply()([hidden_spatial, hidden_mags])
            Int_l_spatial = layers.Dense(1, activation='tanh', use_bias=False,kernel_initializer=abs_glorot_uniform, kernel_constraint=keras.constraints.NonNeg() )(hidden_modulation)

            return Model([input_shared_spatial, input_shared_mags], Int_l_spatial)

        
        def share_network_kappa():
            input_shared_mags = layers.Input(shape=(None, 1))
            ## the first hidden layer
            hidden_mags = layers.Dense(self.size_nn, activation='tanh',kernel_initializer=abs_glorot_uniform,kernel_constraint=keras.constraints.NonNeg())(input_shared_mags) # positive weights

            ## the second and higher hidden layers
            for i in range(self.size_layer - 1):
                hidden_mags = layers.Dense(self.size_nn, activation='tanh',kernel_initializer=abs_glorot_uniform,kernel_constraint=keras.constraints.NonNeg())(hidden_mags) # positive weights

            kappa_mags = layers.Dense(1, activation='softplus', kernel_initializer=abs_glorot_uniform, kernel_constraint=keras.constraints.NonNeg() )(hidden_mags)

            return Model(input_shared_mags, kappa_mags)


        
        
        # Select the analytic ETAS or neural form for each component.
        if self.spatial_id == "neural":
            Int_spatial_calculation = shared_network_for_spatial_kernel()
            cdf_spatial = Int_spatial_calculation(dis_in_nmlz)

            # Int_spatial_calculation = shared_network_for_spatial_kernel_modulation()
            # cdf_spatial = Int_spatial_calculation([dis_in_nmlz, mags_in_1_nmlz])
                
            d_v_r = K.gradients(cdf_spatial, dis_in)[0]
            pdf_spatial = layers.Multiply()([d_v_r, 1.0 / (2 * 3.1415926 * dis_in )])
        elif self.spatial_id == "empirical":
            dis_in_square = layers.Lambda(lambda x: x ** 2)(dis_in)
            pdf_spatial = self.spatial_func(dis_in_square, mags_in_1)            

        if self.temporal_id == "neural":
            Int_temporal_calculation = shared_network_for_temporal_kernel()
            cdf_temporal_1 = Int_temporal_calculation(time_in_1_nmlz)
            cdf_temporal_2 = Int_temporal_calculation(time_in_2_nmlz)
        elif self.temporal_id == "empirical":
            cdf_temporal_1 = self.omori_func(time_in_1)
            cdf_temporal_2 = self.omori_func(time_in_2)            

        if self.kappa_id == "neural":
            kappa_calculation = share_network_kappa()
            kappa_1 = kappa_calculation(mags_in_1_nmlz)
            kappa_2 = kappa_calculation(mags_in_2_nmlz)
        elif self.kappa_id == "empirical":
            kappa_1 = self.produc_func(mags_in_1)
            kappa_2 = self.produc_func(mags_in_2)            
        
        # Integrate the triggering and background rates between consecutive events.
        Int_tri_1 = layers.Multiply()([cdf_temporal_1, kappa_1])
        Int_tri_2 = layers.Multiply()([cdf_temporal_2, kappa_2])
        
        Int_tri_1_sum = K.sum(Int_tri_1, axis=1, keepdims=True) # cumulative hazard function, positive weights
        Int_tri_2_sum = K.sum(Int_tri_2, axis=1, keepdims=True) # cumulative hazard function, positive weights
        
        Int_tri = layers.Subtract()([Int_tri_1_sum, Int_tri_2_sum])

        Int_l = Int_tri + self.bac_func.mu * self.area * time_in_1[:, -1:, :]

        # Evaluate the joint and marginal temporal intensities at the target event.
        pdf_temporal_1 = K.gradients(cdf_temporal_1, time_in_1)[0]

        lam_tri_ts = layers.Multiply()([kappa_1, pdf_temporal_1, pdf_spatial])
        lam_tri_t = layers.Multiply()([kappa_1, pdf_temporal_1])

        lam_tri_ts_sum = K.sum(lam_tri_ts, axis=1, keepdims=True)
        lam_tri_t_sum = K.sum(lam_tri_t, axis=1, keepdims=True)

        l_ts = lam_tri_ts_sum + self.bac_func.mu
        l_t = lam_tri_t_sum + self.bac_func.mu * self.area  
        
        ## define model
        self.model = Model(inputs=[time_in_1, time_in_2, mags_in_1, dis_in], outputs=[l_ts, l_t, Int_l, pdf_temporal_1, cdf_temporal_1, pdf_spatial, kappa_1])

        self.model.add_loss( -K.mean( (K.log( l_ts ) - Int_l)) ) # set loss function to be the negative log-likelihood function
        
        # Initialize session and variables
        self.session = tf.compat.v1.Session()
        with tf.compat.v1.get_default_graph().as_default():
            self.session.run(tf.compat.v1.global_variables_initializer())
        print(f"Session initialized with variables")

        
        return self



    def compile(self, lr=0.005):
        optimizer = tf.compat.v1.train.AdamOptimizer(learning_rate=lr)
        with tf.compat.v1.get_default_graph().as_default():
            self.model.compile(optimizer=optimizer)
        return self
 
            

    # Save the same state used for scoring, including mu outside Keras weights.
    def save_checkpoint(self, directory, run_config):
        directory.mkdir(parents=True, exist_ok=True)
        weights = directory / "weights.h5"
        self.model.save_weights(str(weights))
        metadata = {
            "format_version": 1,
            "run": run_config,
            "area_km2": float(self.area_scalar),
            "normalization": self.normalization,
            "background_mu": float(K.get_value(self.bac_func.mu).item()),
            "weights_sha256": file_sha256(weights),
        }
        with (directory / "metadata.json").open("w", encoding="utf-8") as stream:
            json.dump(metadata, stream, indent=2, allow_nan=False)
            stream.write("\n")

    def load_checkpoint(self, directory, metadata):
        weights = directory / "weights.h5"
        if file_sha256(weights) != metadata["weights_sha256"]:
            raise ValueError(f"Checkpoint weights do not match metadata: {directory}")
        self.model.load_weights(str(weights))
        # Keras predict reads this backend session, not the callback's own session.
        K.set_value(self.bac_func.mu, [[[metadata["background_mu"]]]])


    def summary(self):
        return self.model.summary()


    # Fit using the training split and monitor validation loss for early stopping.
    def fit_eval(self, epochs=1000, batch_size=256, validation_split=0):
        
        es = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=20,restore_best_weights=True)
        mu_callback = UpdateMuCallback(self, self.session)

        history = self.model.fit(
                                [self.dis_t1_train, self.dis_t2_train, self.hist_m_train, self.dis_xy_train],
                                 epochs=epochs,
                                 batch_size=batch_size, 
                                 validation_data=([self.dis_t1_val, self.dis_t2_val, self.hist_m_val, self.dis_xy_val], []),
                                 callbacks=[mu_callback, es],
                                 shuffle=True,
                                 verbose=2
                                 )

        return self



      
    # Score each split. Conditional spatial LL is joint LL minus temporal LL.
    def eval_train(self,batch_size=128):

        [self.lam_ts_train, self.lam_t_train, self.Int_lam_train, self.pdf_temporal_train, self.cdf_temporal_train, self.pdf_spatial_train,  self.kappa_train] = self.model.predict([self.dis_t1_train, self.dis_t2_train, self.hist_m_train, self.dis_xy_train], batch_size = batch_size)

        self.LL_ts_train = (np.log(self.lam_ts_train) - self.Int_lam_train) 
        self.LL_t_train = (np.log(self.lam_t_train) - self.Int_lam_train)
        self.LL_s_train = self.LL_ts_train - self.LL_t_train

        self.LL_ts_average_train = np.mean(self.LL_ts_train)
        self.LL_t_average_train = np.mean(self.LL_t_train)
        self.LL_s_average_train = np.mean(self.LL_s_train)

        return self
        
    
    def eval_val(self,batch_size=128):

        [self.lam_ts_val, self.lam_t_val, self.Int_lam_val, self.pdf_temporal_val, self.cdf_temporal_val, self.pdf_spatial_val, self.kappa_val] = self.model.predict([self.dis_t1_val, self.dis_t2_val, self.hist_m_val, self.dis_xy_val], batch_size = batch_size)

        self.LL_ts_val = (np.log(self.lam_ts_val) - self.Int_lam_val) 
        self.LL_t_val = (np.log(self.lam_t_val) - self.Int_lam_val)
        self.LL_s_val = self.LL_ts_val - self.LL_t_val

        self.LL_ts_average_val = np.mean(self.LL_ts_val)
        self.LL_t_average_val = np.mean(self.LL_t_val)
        self.LL_s_average_val = np.mean(self.LL_s_val)

        return self
        

    def eval_test(self,batch_size=128):

        [self.lam_ts_test, self.lam_t_test, self.Int_lam_test, self.pdf_temporal_test, self.cdf_temporal_test, self.pdf_spatial_test, self.kappa_test] = self.model.predict([self.dis_t1_test, self.dis_t2_test, self.hist_m_test, self.dis_xy_test], batch_size = batch_size)

        self.LL_ts_test = (np.log(self.lam_ts_test) - self.Int_lam_test) 
        self.LL_t_test = (np.log(self.lam_t_test) - self.Int_lam_test)
        self.LL_s_test = self.LL_ts_test - self.LL_t_test

        self.LL_ts_average_test = np.mean(self.LL_ts_test)
        self.LL_t_average_test = np.mean(self.LL_t_test)
        self.LL_s_average_test = np.mean(self.LL_s_test)

        return self




# ===== 07. Experiment arguments and shared catalog =====
# empirical selects ETAS-Truncated; neural selects ST-NKF.
temporal_id = spatial_id = kappa_id = args.mode

input_dim = args.history_length

datasets_id = args.catalog

MODULE_DIR = Path(__file__).resolve().parents[1]
DATASETS = MODULE_DIR.parent / "Datasets"
OUTPUTS = MODULE_DIR / "outputs"
model_name = {"empirical": "ETAS-Truncated", "neural": "ST-NKF"}[args.mode]
output_stem = f"{datasets_id}_{model_name}_L{input_dim}_seed{SEED}"

def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

# Set the catalog-specific split dates, magnitude threshold, and study area.
if datasets_id == "ComCat":
    catalog_path = DATASETS / "Comcat/data/Preprocessed_catalog/ComCat_catalog.csv"
    raw_catalog = pd.read_csv(catalog_path)
    raw_catalog['time_days'] = pd.to_datetime(raw_catalog['time']).apply(lambda x: x.timestamp() / 86400)
    auxiliary_start = pd.Timestamp('1980-01-01 00:00:00').timestamp() / 86400
    training_start = pd.Timestamp('1985-01-01 00:00:00').timestamp() / 86400
    validation_start = pd.Timestamp('2005-01-01 00:00:00').timestamp() / 86400
    testing_start = pd.Timestamp('2014-01-01 00:00:00').timestamp() / 86400
    testing_end = pd.Timestamp('2020-01-17 00:00:00').timestamp() / 86400
    obj_area = etas_area(DATASETS / "Comcat/data/california_shape.npy")
    global_m0 = 2.5
    
elif datasets_id == "SaltonSea":
    catalog_path = DATASETS / "QTM/SaltonSea_catalog.csv"
    raw_catalog = pd.read_csv(catalog_path)
    auxiliary_start = pd.Timestamp('2008-01-01 00:00:00').timestamp() / 86400
    training_start = pd.Timestamp('2009-01-01 00:00:00').timestamp() / 86400
    validation_start = pd.Timestamp('2014-01-01 00:00:00').timestamp() / 86400
    testing_start = pd.Timestamp('2016-01-01 00:00:00').timestamp() / 86400
    testing_end = pd.Timestamp('2018-01-01 00:00:00').timestamp() / 86400
    obj_area = etas_area(DATASETS / "QTM/SaltonSea_shape.npy")
    global_m0 = 1.0
    
    
elif datasets_id == "SanJac":
    catalog_path = DATASETS / "QTM/SanJac_catalog.csv"
    raw_catalog = pd.read_csv(catalog_path)
    auxiliary_start = pd.Timestamp('2008-01-01 00:00:00').timestamp() / 86400
    training_start = pd.Timestamp('2009-01-01 00:00:00').timestamp() / 86400
    validation_start = pd.Timestamp('2014-01-01 00:00:00').timestamp() / 86400
    testing_start = pd.Timestamp('2016-01-01 00:00:00').timestamp() / 86400
    testing_end = pd.Timestamp('2018-01-01 00:00:00').timestamp() / 86400
    obj_area = etas_area(DATASETS / "QTM/SanJac_shape.npy")
    global_m0 = 1.0
    
elif datasets_id == "WHITE":
    catalog_path = DATASETS / "WHITE/WHITE_catalog.csv"
    raw_catalog = pd.read_csv(catalog_path)
    auxiliary_start = pd.Timestamp('2008-01-01 00:00:00').timestamp() / 86400
    training_start = pd.Timestamp('2009-01-01 00:00:00').timestamp() / 86400
    validation_start = pd.Timestamp('2014-01-01 00:00:00').timestamp() / 86400
    testing_start = pd.Timestamp('2017-01-01 00:00:00').timestamp() / 86400
    testing_end = pd.Timestamp('2021-01-01 00:00:00').timestamp() / 86400
    obj_area = etas_area(DATASETS / "WHITE/WHITE_shape.npy")
    global_m0 = 0.6
    

    
elif datasets_id == "SCEDC":
    catalog_path = DATASETS / "SCEDC/data/processed_catalog/SCEDC_catalog.csv"
    raw_catalog = pd.read_csv(catalog_path)
    raw_catalog['time_days'] = pd.to_datetime(raw_catalog['time']).apply(lambda x: x.timestamp() / 86400)
    raw_catalog = raw_catalog[raw_catalog['magnitude'] >= 2.5]
    raw_catalog = raw_catalog.reset_index(drop=True)
    # raw_catalog['time_days'] = pd.to_datetime(raw_catalog['time']).apply(lambda x: x.timestamp() / 86400)
    auxiliary_start = pd.Timestamp('1981-01-01 00:00:00').timestamp() / 86400
    training_start = pd.Timestamp('1985-01-01 00:00:00').timestamp() / 86400
    validation_start = pd.Timestamp('2005-01-01 00:00:00').timestamp() / 86400
    testing_start = pd.Timestamp('2014-01-01 00:00:00').timestamp() / 86400
    testing_end = pd.Timestamp('2020-01-01 00:00:00').timestamp() / 86400
    obj_area = etas_area(DATASETS / "SCEDC/data/SCEDC_shape.npy")
    global_m0 = 2.5
    


    
    

# ===== 08. Chronological splits =====
# Count the auxiliary, training, validation, and test events.
auxiliary_num = len(raw_catalog[(raw_catalog['time_days'] >= auxiliary_start) & (raw_catalog['time_days'] < training_start)])
training_num = len(raw_catalog[(raw_catalog['time_days'] >= training_start) & (raw_catalog['time_days'] < validation_start)])
validation_num = len(raw_catalog[(raw_catalog['time_days'] >= validation_start) & (raw_catalog['time_days'] < testing_start)])
testing_num = len(raw_catalog[(raw_catalog['time_days'] >= testing_start) & (raw_catalog['time_days'] <= testing_end)])



print(auxiliary_num ,training_num, validation_num, testing_num)

# Include L preceding events as context for each split without scoring that prefix.
input_dim_train = input_dim
input_dim_val = input_dim
input_dim_test = input_dim

data_t_train = raw_catalog['time_days'].values[auxiliary_num - input_dim_train: auxiliary_num + training_num]
data_m_train = raw_catalog['magnitude'].values[auxiliary_num - input_dim_train: auxiliary_num + training_num]
data_x_train = raw_catalog['x'].values[auxiliary_num - input_dim_train: auxiliary_num + training_num]
data_y_train = raw_catalog['y'].values[auxiliary_num - input_dim_train: auxiliary_num + training_num]


# data_t_train = raw_catalog['time_days'].values[1000: auxiliary_num + training_num]
# data_m_train = raw_catalog['magnitude'].values[1000: auxiliary_num + training_num]
# data_x_train = raw_catalog['x'].values[1000: auxiliary_num + training_num]
# data_y_train = raw_catalog['y'].values[1000: auxiliary_num + training_num]


data_t_val = raw_catalog['time_days'].values[auxiliary_num  + training_num - input_dim_val: auxiliary_num + training_num + validation_num]
data_m_val = raw_catalog['magnitude'].values[auxiliary_num  + training_num - input_dim_val: auxiliary_num + training_num + validation_num]
data_x_val = raw_catalog['x'].values[auxiliary_num  + training_num - input_dim_val: auxiliary_num + training_num + validation_num]
data_y_val = raw_catalog['y'].values[auxiliary_num  + training_num - input_dim_val: auxiliary_num + training_num + validation_num]


data_t_test = raw_catalog['time_days'].values[auxiliary_num + training_num + validation_num - input_dim_test: auxiliary_num + training_num + validation_num + testing_num]
data_m_test = raw_catalog['magnitude'].values[auxiliary_num + training_num + validation_num - input_dim_test: auxiliary_num + training_num + validation_num + testing_num]
data_x_test = raw_catalog['x'].values[auxiliary_num + training_num + validation_num - input_dim_test: auxiliary_num + training_num + validation_num + testing_num]
data_y_test = raw_catalog['y'].values[auxiliary_num + training_num + validation_num - input_dim_test: auxiliary_num + training_num + validation_num + testing_num]



# ===== 09. Train or restore a checkpoint, then score each split =====
# Check the experiment and event data before restoring a trained model.
network = {"size_layer": 5, "size_nn": 32}
run_config = {
    "mode": args.mode,
    "catalog": datasets_id,
    "history_length": input_dim,
    "seed": SEED,
    "magnitude_cutoff": global_m0,
    "network": network,
    "catalog_sha256": file_sha256(catalog_path),
    "split_days": {
        "auxiliary_start": auxiliary_start,
        "training_start": training_start,
        "validation_start": validation_start,
        "testing_start": testing_start,
        "testing_end": testing_end,
    },
}
normalization = None
if args.eval_only:
    with (args.checkpoint / "metadata.json").open(encoding="utf-8") as stream:
        checkpoint_metadata = json.load(stream)
    if checkpoint_metadata["format_version"] != 1:
        raise ValueError(f"Unsupported checkpoint format: {args.checkpoint}")
    saved_run = checkpoint_metadata["run"]
    mismatches = [key for key, value in run_config.items() if saved_run.get(key) != value]
    if mismatches:
        raise ValueError("Checkpoint does not match this run: " + ", ".join(mismatches))
    obj_area = checkpoint_metadata["area_km2"]
    normalization = checkpoint_metadata["normalization"]

npp = NPP(
    time_step_train=input_dim_train, time_step_val=input_dim_val, time_step_test=input_dim_test,
    temporal_id=temporal_id, spatial_id=spatial_id, kappa_id=kappa_id,
    global_m0=global_m0, area=obj_area, **network,
)
npp.set_train_data(data_t_train, data_m_train, data_x_train, data_y_train)
npp.set_val_data(data_t_val, data_m_val, data_x_val, data_y_val)
npp.set_test_data(data_t_test, data_m_test, data_x_test, data_y_test)
npp.set_model(normalization=normalization)
if args.eval_only:
    npp.load_checkpoint(args.checkpoint, checkpoint_metadata)
    print(f"Loaded checkpoint for evaluation only: {args.checkpoint}")
else:
    npp.compile().fit_eval(epochs=1000, batch_size=128)
    checkpoint_dir = OUTPUTS / "checkpoints" / output_stem
    npp.save_checkpoint(checkpoint_dir, run_config)
    print(f"Saved checkpoint: {checkpoint_dir}")

npp.eval_train().eval_val().eval_test()
print(npp.LL_ts_average_test, npp.LL_t_average_test, npp.LL_s_average_test)


# ===== 10. Output names and directories =====
# Keep checkpoint-based evaluation separate from the original training scores.
output_dir = OUTPUTS / "evaluation" / model_name if args.eval_only else OUTPUTS
kernel_dir = output_dir / "kernel_diagnostics"
csv_dir = output_dir / "loglikelihood"
mean_dir = output_dir / "loglikelihood_mean"
# kernel_dir.mkdir(parents=True, exist_ok=True)
csv_dir.mkdir(parents=True, exist_ok=True)
mean_dir.mkdir(parents=True, exist_ok=True)

# ===== 11. Mean log-likelihood JSON =====
# Save event counts and mean temporal, spatial, and joint scores by split.
mean_scores = {
    "catalog": datasets_id,
    "model": model_name,
    "history_length": input_dim,
    "seed": SEED,
    "area_km2": float(obj_area),
    "auxiliary_events": auxiliary_num,
    "scores": {},
}
for split, n_events in (
    ("train", training_num), ("val", validation_num), ("test", testing_num)
):
    mean_scores["scores"][split] = {
        "n_events": n_events,
        "mean_total_ll": float(getattr(npp, f"LL_ts_average_{split}")),
        "mean_temporal_ll": float(getattr(npp, f"LL_t_average_{split}")),
        "mean_spatial_ll": float(getattr(npp, f"LL_s_average_{split}")),
    }

with (mean_dir / f"{output_stem}_mean.json").open("w", encoding="utf-8") as mean_file:
    json.dump(mean_scores, mean_file, indent=2, allow_nan=False)
    mean_file.write("\n")




# # ===== 12. Kernel diagnostic arrays =====
# # Save paired distances and spatial densities, lags and temporal densities,
# # and historical magnitudes and productivity values for plotting.
# sorted_indices = np.argsort(npp.dis_xy_train[:-1].flatten())
# np.save(kernel_dir / f"{output_stem}_dis_xy_train.npy", npp.dis_xy_train[:-1].flatten()[sorted_indices])
# np.save(kernel_dir / f"{output_stem}_pdf_spatial_train.npy", npp.pdf_spatial_train[:-1].flatten()[sorted_indices])

# sorted_indices = np.argsort(npp.dis_t1_train[:-1].flatten())
# np.save(kernel_dir / f"{output_stem}_dis_t_train.npy", npp.dis_t1_train[:-1].flatten()[sorted_indices])
# np.save(kernel_dir / f"{output_stem}_pdf_temporal_train.npy", npp.pdf_temporal_train[:-1].flatten()[sorted_indices])

# sorted_indices = np.argsort(npp.hist_m_train[:-1].flatten())
# np.save(kernel_dir / f"{output_stem}_hist_m_train.npy", npp.hist_m_train[:-1].flatten()[sorted_indices])
# np.save(kernel_dir / f"{output_stem}_kappa_train.npy", npp.kappa_train[:-1].flatten()[sorted_indices])




# ===== 13. Event-wise log-likelihood CSV =====
# Attach the split, scores, and intensity terms to each evaluated catalog row.
results_catalog = raw_catalog.copy()

results_catalog.loc[auxiliary_num: auxiliary_num + training_num - 1, 'step'] = 'train'
results_catalog.loc[auxiliary_num + training_num: auxiliary_num + training_num + validation_num - 1, 'step'] = 'val'
results_catalog.loc[auxiliary_num + training_num + validation_num: auxiliary_num + training_num + validation_num + testing_num - 1, 'step'] = 'test'

results_catalog.loc[auxiliary_num: auxiliary_num + training_num - 1, 'logli_t'] = npp.LL_t_train.flatten()
results_catalog.loc[auxiliary_num + training_num: auxiliary_num + training_num + validation_num - 1, 'logli_t'] = npp.LL_t_val.flatten()
results_catalog.loc[auxiliary_num + training_num + validation_num: auxiliary_num + training_num + validation_num + testing_num - 1, 'logli_t'] = npp.LL_t_test.flatten()

results_catalog.loc[auxiliary_num: auxiliary_num + training_num - 1, 'logli_s'] = npp.LL_s_train.flatten()
results_catalog.loc[auxiliary_num + training_num: auxiliary_num + training_num + validation_num - 1, 'logli_s'] = npp.LL_s_val.flatten()
results_catalog.loc[auxiliary_num + training_num + validation_num: auxiliary_num + training_num + validation_num + testing_num - 1, 'logli_s'] = npp.LL_s_test.flatten()

results_catalog.loc[auxiliary_num: auxiliary_num + training_num - 1, 'logli_ts'] = npp.LL_ts_train.flatten()
results_catalog.loc[auxiliary_num + training_num: auxiliary_num + training_num + validation_num - 1, 'logli_ts'] = npp.LL_ts_val.flatten()
results_catalog.loc[auxiliary_num + training_num + validation_num: auxiliary_num + training_num + validation_num + testing_num - 1, 'logli_ts'] = npp.LL_ts_test.flatten()

results_catalog.loc[auxiliary_num: auxiliary_num + training_num - 1, 'loglam_t'] = np.log(npp.lam_t_train.flatten())
results_catalog.loc[auxiliary_num + training_num: auxiliary_num + training_num + validation_num - 1, 'loglam_t'] = np.log(npp.lam_t_val.flatten())
results_catalog.loc[auxiliary_num + training_num + validation_num: auxiliary_num + training_num + validation_num + testing_num - 1, 'loglam_t'] = np.log(npp.lam_t_test.flatten())

results_catalog.loc[auxiliary_num: auxiliary_num + training_num - 1, 'loglam_ts'] = np.log(npp.lam_ts_train.flatten())
results_catalog.loc[auxiliary_num + training_num: auxiliary_num + training_num + validation_num - 1, 'loglam_ts'] = np.log(npp.lam_ts_val.flatten())
results_catalog.loc[auxiliary_num + training_num + validation_num: auxiliary_num + training_num + validation_num + testing_num - 1, 'loglam_ts'] = np.log(npp.lam_ts_test.flatten())

results_catalog.loc[auxiliary_num: auxiliary_num + training_num - 1, 'intlam'] = npp.Int_lam_train.flatten()
results_catalog.loc[auxiliary_num + training_num: auxiliary_num + training_num + validation_num - 1, 'intlam'] = npp.Int_lam_val.flatten()
results_catalog.loc[auxiliary_num + training_num + validation_num: auxiliary_num + training_num + validation_num + testing_num - 1, 'intlam'] = npp.Int_lam_test.flatten()

results_catalog.to_csv(csv_dir / f"{output_stem}.csv", index=False, encoding="utf-8")
