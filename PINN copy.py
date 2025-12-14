import openfoamparser as ofpp
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
from contextlib import contextmanager
import time
import tiledb
import numpy as np
from torch.func import jacfwd



class H(nn.Module):
    def __init__(self,architecture: tuple):
        super(H, self).__init__()

        layers = []
        for i in range(len(architecture)):
            layer_type = architecture[i][0]
            
            

            if layer_type == 'linear':
                current_size = architecture[i][1]
                next_size = architecture[i][2]
                layers.append(nn.Linear(current_size, next_size))
            elif layer_type == 'relu':
                # Note: ReLU doesn't change dimensions, so we just append it
                # But we must ensure the NEXT linear layer expects the same input size
                layers.append(nn.ReLU())
         
        self.model = nn.Sequential(*layers)
        self.criterion = nn.MSELoss()

    def forward(self,x):
        
        return self.model(x)
        
    def compute_loss(self,prediction,scaled_input,density,eddy_viscosity,scaled_output,scaler_input,scaler_target):
        loss = self.criterion(prediction, scaled_output)
        target_std = torch.tensor(scaler_target.scale_, dtype=torch.float32, device=prediction.device)
        target_mean = torch.tensor(scaler_target.mean_, dtype=torch.float32, device=prediction.device)
        
        # 3. Un-normalize to get REAL physical values
        prediction_real = (prediction * target_std) + target_mean
        mass_flow_loss, total_momentum_loss = self.compute_physics_loss(prediction_real,scaled_input,density,eddy_viscosity,scaler_input) 
        print(loss,mass_flow_loss,total_momentum_loss)
        return loss + mass_flow_loss + total_momentum_loss
    def compute_physics_loss(self,prediction,input_data,density,eddy_viscosity,scaler_input):
        if not torch.is_tensor(density):
            density = torch.tensor(density, dtype=torch.float32, device=prediction.device)
        input_std = torch.tensor(scaler_input.scale_, dtype=torch.float32, device=prediction.device)
        # We only need the spatial stds (x,y,z are usually the first 3 columns)
        spatial_std = input_std[:3].view(1, 3)
        nu_molecular = 1.5e-5
        nueff = eddy_viscosity + nu_molecular
        mu = density * nueff
        density = density.view(-1, 1)
        mass_flux = prediction[:, :3] * density
        pressure = prediction[:,6:7]
        #alpha = prediction[:,5 ]
        def mass_flux_fn(self, x):
            return self.forward(x) 
        def f_single(x):
            return mass_flux_fn(x.unsqueeze(0)).squeeze(0)

        jac = vmap(jacrev(f_single))(input_data) 
        jacobian_rows = []
        for i in range(3):
            # 1. Create a "grad_output" vector that isolates the i-th component
            #    If i=0 (u), v looks like [[1,0,0], [1,0,0], ...] for the whole batch
            v = torch.zeros_like(mass_flux)
            v[:, i] = 1.0
            
            # 2. Compute gradients for the WHOLE batch at once
            #    This returns (Batch, Input_Dim) -> (128, 3)
            grad_norm = torch.autograd.grad(
                outputs=mass_flux,    # The full batch
                inputs=input_data,      # The full batch
                grad_outputs=v,     # The mask vector
                create_graph=True,
                retain_graph=True,
                only_inputs=True
            )[0]
            grad_real = grad_norm[:, :3] / spatial_std
            jacobian_rows.append(grad_real)

            # 3. Stack them to get shape (Batch, Out_Dim, In_Dim) -> (128, 3, 3)
        jacobian = torch.stack(jacobian_rows, dim=1)
        diag = jacobian.diagonal(dim1=1, dim2=2)   # shape: (batch, 3)
        drhoUx_dx = diag[:, 0]
        drhoUy_dy = diag[:, 1]
        drhoUz_dz = diag[:, 2]
        mass_flow_conservation = drhoUx_dx + drhoUy_dy + drhoUz_dz
        mass_flow_loss = torch.mean(mass_flow_conservation**2)
        
        jacobian_rows = []
        for i in range(3):
            # 1. Create a "grad_output" vector that isolates the i-th component
            #    If i=0 (u), v looks like [[1,0,0], [1,0,0], ...] for the whole batch
            v = torch.zeros_like(prediction[:,:3])
            v[:, i] = 1.0
            
            # 2. Compute gradients for the WHOLE batch at once
            #    This returns (Batch, Input_Dim) -> (128, 3)
            grad_norm = torch.autograd.grad(
                outputs=prediction[:,:3],    # The full batch
                inputs=input_data,      # The full batch
                grad_outputs=v,     # The mask vector
                create_graph=True,
                retain_graph=True,
                only_inputs=True
            )[0][:,:3]
            grad_real = grad_norm / spatial_std
            jacobian_rows.append(grad_real)

            # 3. Stack them to get shape (Batch, Out_Dim, In_Dim) -> (128, 3, 3)
        jacobian = torch.stack(jacobian_rows, dim=1)
        sym_grad = jacobian + jacobian.transpose(1, 2)
        divergence = jacobian.diagonal(dim1=1, dim2=2).sum(dim=1).view(-1, 1, 1)
        delta_ij = torch.eye(3, device=jacobian.device).unsqueeze(0)
        shears = mu.view(-1, 1, 1) * (sym_grad - (2/3 * delta_ij * divergence))
        mf_col = mass_flux.unsqueeze(2)

        # 2. Turn Velocity into a ROW vector (Batch, 1, 3)
        vel_row = prediction[:, :3].unsqueeze(1)

        # 3. Multiply (Broadcasting automatically creates the 3x3 matrix)
        # (Batch, 3, 1) * (Batch, 1, 3) = (Batch, 3, 3)
        travelling_momentum = mf_col * vel_row
        total_flux = travelling_momentum + (pressure[:,0].view(-1, 1, 1) * torch.eye(travelling_momentum.shape[1], device=travelling_momentum.device)) - shears
        momentum_residuals = []
    
        # 2. Iterate through the 3 Momentum Equations (Rows 0, 1, 2)
        for i in range(3):
            # Extract the Flux Vector for this specific momentum component
            # Shape becomes (Batch, 3) -> [Flux_x, Flux_y, Flux_z]
            flux_vector = total_flux[:, i, :] 
            
            # 3. Calculate Divergence: d(Flux_x)/dx + d(Flux_y)/dy + d(Flux_z)/dz
            # We use a helper vector 'v' to isolate the columns for the gradient
            div = 0.0
            for j in range(3): # x, y, z dimensions
                v = torch.zeros_like(flux_vector)
                v[:, j] = 1.0 
                
                # Gradients of the Flux Vector w.r.t Input (x,y,z)
                grads_norm = torch.autograd.grad(
                    outputs=flux_vector, 
                    inputs=input_data,
                    grad_outputs=v,
                    create_graph=True, 
                    retain_graph=True, 
                    only_inputs=True
                )[0]
                
                # Add the diagonal term (dF_x/dx, dF_y/dy, or dF_z/dz)
                div += grads_norm[:, j] / spatial_std[0, j]
                
            momentum_residuals.append(div)

        # 4. Final Physics Loss
        # Stack them to get (Batch, 3) -> [Res_X, Res_Y, Res_Z]
        residuals = torch.stack(momentum_residuals, dim=1)
        
        loss_x = torch.mean(residuals[:, 0]**2)
        loss_y = torch.mean(residuals[:, 1]**2)
        loss_z = torch.mean(residuals[:, 2]**2)
        
        total_momentum_loss = loss_x + loss_y + loss_z


        # --- 4. COMBINE LOSSES ---
        # You may need to weight these if the magnitudes are very different
        return mass_flow_loss, total_momentum_loss


if __name__ =='__main__':

    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print(f"✅ Success: Using Apple M2 GPU (Metal Performance Shaders)")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("✅ Using NVIDIA GPU")
    else:
        device = torch.device("cpu")
        print("⚠️ Using CPU (Slower)")



    with tiledb.DenseArray("LES_cases_attrs.tdb", mode="r") as A:
        domain = A.nonempty_domain()
        

        #size = 1_280_00
        #idx = np.sort(np.random.choice( size=size, replace=False))

        data = A.query(attrs=["Ux", "Uy", "Uz","L","p","nut","rho"])[0,:]
        #,"alphat","UPrime2Mean_xx","UPrime2Mean_xy","UPrime2Mean_xz","UPrime2Mean_yy","UPrime2Mean_yz","UPrime2Mean_zz","UTMean_x","UTMean_y","UTMean_z","T","k","omega"
        eddy_viscosity = dict(data).pop("nut")
        L = dict(data).pop("L")
        density = dict(data).pop("rho")
        target_data = np.column_stack([data[key] for key in data.keys()])

        scaler_target = StandardScaler()
        scaler_target.fit(target_data)
        scaled_output = torch.tensor(scaler_target.transform(target_data),
            dtype=torch.float32,requires_grad=True)
        target_data = torch.tensor(target_data,dtype=torch.float32,requires_grad=True)
        
        data = A.query(attrs=["x", "y", "z","angle","blowing_ratio"])[0,:]


        input_data = np.column_stack([data[key] for key in data.keys()])
        scaler_input = StandardScaler()
        scaler_input.fit(input_data)
        scaled_input = torch.tensor(scaler_input.transform(input_data),dtype=torch.float32,requires_grad=True)
        input_data = torch.tensor(input_data,dtype=torch.float32,requires_grad=True)


    config = [
    ( 'linear',input_data.shape[1],8),
    ('relu',),    # Activation (Output 50 -> Input 50)
    ( 'linear',8,8),
    ('relu',),  # Hidden 1 -> Output
    
    ('linear',8,target_data.shape[1])    # Final Output node
    ]
    model = H(config)
    optim = torch.optim.Adam(model.parameters(), lr=1e-4)
    for i in range(100000):
        optim.zero_grad()
        prediction = model.forward(scaled_input)
        loss = model.compute_loss(prediction,scaled_input,density,eddy_viscosity,scaled_output,scaler_input,scaler_target)
        if i % 100 == 0:
            print(loss)
        loss.backward()
        optim.step()
