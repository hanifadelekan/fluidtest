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
        
    def compute_loss(self,prediction,target,input_data,density,eddy_viscosity):
        loss = self.criterion(prediction, target)
        mass_flow_loss, total_momentum_loss = self.compute_physics_loss(prediction,input_data,density,eddy_viscosity) 
        print(loss,mass_flow_loss,total_momentum_loss)
        return loss + mass_flow_loss + total_momentum_loss
    def compute_physics_loss(self,prediction,input_data,density,eddy_viscosity):
        if not torch.is_tensor(density):
            density = torch.tensor(density, dtype=torch.float32, device=prediction.device)
        nu_molecular = 1.5e-5
        nueff = eddy_viscosity + nu_molecular
        mu = density * nueff
        density = density.view(-1, 1)
        mass_flux = prediction[:, :3] * density
        pressure = prediction[:,6:7]
        #alpha = prediction[:,5 ]
        jacobian_rows = []
        for i in range(3):
            # 1. Create a "grad_output" vector that isolates the i-th component
            #    If i=0 (u), v looks like [[1,0,0], [1,0,0], ...] for the whole batch
            v = torch.zeros_like(mass_flux)
            v[:, i] = 1.0
            
            # 2. Compute gradients for the WHOLE batch at once
            #    This returns (Batch, Input_Dim) -> (128, 3)
            grad = torch.autograd.grad(
                outputs=mass_flux,    # The full batch
                inputs=input_data,      # The full batch
                grad_outputs=v,     # The mask vector
                create_graph=True,
                retain_graph=True,
                only_inputs=True
            )[0]
            
            jacobian_rows.append(grad)

            # 3. Stack them to get shape (Batch, Out_Dim, In_Dim) -> (128, 3, 3)
        jacobian = torch.stack(jacobian_rows, dim=1)
        diag = jacobian.diagonal(dim1=1, dim2=2)   # shape: (batch, 3)
        drhoUx_dx = diag[:, 0]
        drhoUy_dy = diag[:, 1]
        drhoUz_dz = diag[:, 2]
        mass_flow_conservation = drhoUx_dx + drhoUy_dy + drhoUz_dz
        mass_flow_loss = torch.mean(mass_flow_conservation**2)

        

        '''P_grad = torch.autograd.grad(
                outputs=pressure,    # The full batch
                inputs=input,      # The full batch
                create_graph=True,
                retain_graph=True,
                only_inputs=True
            )[0][:,:3]'''
        rho_u = mass_flux[:, 0:1] 
        
        # Broadcast multiply: (N,1) * (N,3) -> Results in (rho*uu, rho*uv, rho*uw)
        momentum_flux_x = rho_u * prediction[:,:3] 
        
        # Compute divergence for X-momentum
        div_x = self.compute_divergence(momentum_flux_x, input)

        rho_v = mass_flux[:, 1:2] 
        
        # Broadcast multiply: Results in (rho*vu, rho*vv, rho*vw)
        momentum_flux_y = rho_v * prediction[:,:3] 
        
        div_y = self.compute_divergence(momentum_flux_y, input)

        rho_w = mass_flux[:, 2:3] 
        
        # Broadcast multiply: Results in (rho*wu, rho*wv, rho*ww)
        momentum_flux_z = rho_w * prediction[:,:3] 
        
        div_z = self.compute_divergence(momentum_flux_z, input)

        
        jacobian_rows = []
        for i in range(3):
            # 1. Create a "grad_output" vector that isolates the i-th component
            #    If i=0 (u), v looks like [[1,0,0], [1,0,0], ...] for the whole batch
            v = torch.zeros_like(prediction[:,:3])
            v[:, i] = 1.0
            
            # 2. Compute gradients for the WHOLE batch at once
            #    This returns (Batch, Input_Dim) -> (128, 3)
            grad = torch.autograd.grad(
                outputs=prediction[:,:3],    # The full batch
                inputs=input,      # The full batch
                grad_outputs=v,     # The mask vector
                create_graph=True,
                retain_graph=True,
                only_inputs=True
            )[0][:,:3]
            
            jacobian_rows.append(grad)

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
                grads = torch.autograd.grad(
                    outputs=flux_vector, 
                    inputs=input_data,
                    grad_outputs=v,
                    create_graph=True, 
                    retain_graph=True, 
                    only_inputs=True
                )[0]
                
                # Add the diagonal term (dF_x/dx, dF_y/dy, or dF_z/dz)
                div += grads[:, j]
                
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

    def compute_divergence(self, tensor_field, input_coords):
        # Helper to take divergence of a (N, 3) vector field w.r.t (x, y, z)
        # tensor_field is shape (N, 3) representing [F_x, F_y, F_z]
        
        div_sum = 0.0
        for i in range(3):
            v = torch.zeros_like(tensor_field)
            v[:, i] = 1.0 # Mask for component i
            
            grads = torch.autograd.grad(
                outputs=tensor_field,
                inputs=input_coords,
                grad_outputs=v,
                create_graph=True,
                retain_graph=True,
                only_inputs=True
            )[0]
            #print(grads)
            # Grads is (N, 5) -> [dF/dx, dF/dy, dF/dz, ...]
            # We want diagonal: component 0 w.r.t x (0), component 1 w.r.t y (1), etc.
            div_sum += grads[:, i]
            #print('inputs ',input_coords,'rho uu,uv,uw ',tensor_field,'vector ',v,'grads ',grads,'div_sum ',div_sum)
            
        return div_sum


if __name__ =='__main__':




    with tiledb.DenseArray("LES_cases_attrs.tdb", mode="r") as A:
        domain = A.nonempty_domain()
        

        #size = 1_280_00
        #idx = np.sort(np.random.choice( size=size, replace=False))

        data = A.query(attrs=["Ux", "Uy", "Uz","L","p","nut","rho"])[0,:]
        #,"alphat","UPrime2Mean_xx","UPrime2Mean_xy","UPrime2Mean_xz","UPrime2Mean_yy","UPrime2Mean_yz","UPrime2Mean_zz","UTMean_x","UTMean_y","UTMean_z","T","k","omega"
        target_data = torch.tensor(np.column_stack([data[key] for key in data.keys()]),
            dtype=torch.float32,requires_grad=True)
        eddy_viscosity = dict(data).pop("nut")
        L = dict(data).pop("L")
        density = dict(data).pop("rho")
        data = A.query(attrs=["x", "y", "z","angle","blowing_ratio"])[0,:]
        input_data = torch.tensor(np.column_stack([data[key] for key in data.keys()]),
            dtype=torch.float32,requires_grad=True)

    config = [
    ( 'linear',input_data.shape[1],64),
    ('relu',),    # Activation (Output 50 -> Input 50)
    ( 'linear',64,64),
    ('relu',),  # Hidden 1 -> Output
    
    ('linear',64,target_data.shape[1])    # Final Output node
    ]
    model = H(config)
    optim = torch.optim.SGD(model.parameters(), lr=1e-5, momentum=0.09)
    for i in range(10):
        optim.zero_grad()
        prediction = model.forward(input_data)
        loss = model.compute_loss(prediction,target_data,input_data,density,eddy_viscosity)
        if i % 100 == 0:
            print(loss)
        loss.backward()
        optim.step()
