import openfoamparser as ofpp
import numpy as np
from sklearn.preprocessing import StandardScaler
import tiledb
import torch

class IndexSampler:
    def __init__(self, n, batch_size, seed=0):
        self.n = n
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)
        self.exclude = self.rng.choice(n, size=batch_size * 10, replace=False)
        self.valid = np.setdiff1d(np.arange(n), self.exclude)

        self.perm = self.rng.permutation(self.valid).astype(np.int32)
        self.pos = 0
        self.epoch = 0

    def next(self):

        if self.pos + self.batch_size > self.n - len(self.exclude):
            self.perm = self.rng.permutation(self.valid).astype(np.int32)
            self.pos = 0
            self.epoch += 1
        batch = self.perm[self.pos:self.pos+self.batch_size]
        self.pos += self.batch_size
        return batch

def getData(device,case=1,x_range=(-0.5,0.5),y_range=(-0.5,0.5),z_range=(-0.5,0.5),angle=55.0,blowing_ratio=0.5,sample_type='range',output_features=["Ux", "Uy", "Uz","p","T","nut","k","omega"],input_features=["x","y","z","angle","blowing_ratio"],batch_idx=None):
# sampletypes = range,random,weightedrandom, none option for a dimension, x range, y range, above first, below second
  
    batch_idx = np.ascontiguousarray(batch_idx, dtype=np.int32)
    with tiledb.SparseArray("LES_sparse.tdb", mode="r") as A:
        
        # 2. Fetch data directly into a Python Dictionary of NumPy arrays
        #    NO .df accessor here!
        '''data = A.query(attrs=["Ux", "Uy", "Uz"])[case,batch,angle:angle,blowing_ratio:blowing_ratio,:,x_range[0]:x_range[1],y_range[0]:y_range[1],z_range[0]:z_range[1]]'''
        data = A.query(attrs=output_features)[case,batch_idx,:,:,:,:,:]

        '''raw_target_data = np.column_stack([data[key] for key in output_features])
        raw_input_data = np.column_stack([data[key] for key in input_features])
        target_means = np.array([A.meta[f"case_{case}_{key}_mean"] for key in output_features])
        target_stds = np.array([A.meta[f"case_{case}_{key}_std"] for key in output_features])      
        input_means = np.array([A.meta[f"case_{case}_{key}_mean"] for key in input_features])
        input_stds = np.array([A.meta[f"case_{case}_{key}_std"] for key in input_features])'''

                # Preallocate arrays
        n_samples = len(batch_idx)
        n_input = len(input_features)
        n_output = len(output_features)

        # 1. Fill raw target data
        raw_target_data = np.empty((n_samples, n_output), dtype=np.float32)
        for i, key in enumerate(output_features):
            raw_target_data[:, i] = data[key]

        # 2. Fill raw input data
        raw_input_data = np.empty((n_samples, n_input), dtype=np.float32)
        for i, key in enumerate(input_features):
            raw_input_data[:, i] = data[key]

        # 3. Fetch mean/std for outputs
        target_means = np.empty(n_output, dtype=np.float32)
        target_stds = np.empty(n_output, dtype=np.float32)
        for i, key in enumerate(output_features):
            target_means[i] = A.meta[f"case_{case}_{key}_mean"]
            target_stds[i] = A.meta[f"case_{case}_{key}_std"]

        # 4. Fetch mean/std for inputs
        input_means = np.empty(n_input, dtype=np.float32)
        input_stds = np.empty(n_input, dtype=np.float32)
        for i, key in enumerate(input_features):
            input_means[i] = A.meta[f"case_{case}_{key}_mean"]
            input_stds[i] = A.meta[f"case_{case}_{key}_std"]
        eps = 1e-6
        scaled_target_data = (raw_target_data - target_means) / target_stds.clamp_min(eps)
        scaled_input_data = (raw_input_data - input_means) / input_stds.clamp_min(eps)
        
        '''target_data[:, 5] = np.log10(target_data[:, 5] + 1e-9) # nut
        target_data[:, 6] = np.log10(target_data[:, 6] + 1e-9) # k
        target_data[:, 7] = np.log10(target_data[:, 7] + 1e-9)'''

        '''scaler_target = StandardScaler()
        scaler_target.fit(target_data)
        # After scaler_input.fit(input_data)
        bad = (scaler_target.scale_ == 0) | np.isnan(scaler_target.scale_) | np.isinf(scaler_target.scale_)
        scaler_target.scale_[bad] = 1.0'''


        '''scaled_output = torch.tensor(scaler_target.transform(target_data),
            dtype=torch.float32,requires_grad=True,device=device)
        target_data = torch.tensor(target_data,dtype=torch.float32,requires_grad=True,device=device)
        input_data = np.column_stack([datab[key] for key in datab.keys()])
        input_data[:,3] = input_data[:,3] * np.pi / 180
        scaler_input = StandardScaler()
        scaler_input.fit(input_data)
        bad = (scaler_input.scale_ == 0) | np.isnan(scaler_input.scale_) | np.isinf(scaler_input.scale_)
        scaler_input.scale_[bad] = 1.0   # prevent division by zero
        scaled_input = torch.tensor(scaler_input.transform(input_data),dtype=torch.float32,requires_grad=True,device=device)'''

        raw_target_data = torch.tensor(raw_target_data.astype(np.float32),device=device)
        scaled_target_data = torch.tensor(scaled_target_data.astype(np.float32),device=device)
        raw_input_data = torch.tensor(raw_input_data.astype(np.float32),device=device)
        scaled_input_data = torch.tensor(scaled_input_data.astype(np.float32),device=device)
        input_stds = torch.tensor(input_stds.astype(np.float32),device=device)
        input_means = torch.tensor(input_means.astype(np.float32),device=device)
        target_stds = torch.tensor(target_stds.astype(np.float32),device=device).requires_grad_(False)
        target_means = torch.tensor(target_means.astype(np.float32),device=device).requires_grad_(False)

        return raw_target_data, scaled_target_data, raw_input_data, scaled_input_data, target_means, target_stds, input_means, input_stds