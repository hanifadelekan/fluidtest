import numpy as np
import torch
import torch.nn as nn
from torch.func import vmap, jacrev, functional_call
from sklearn.preprocessing import StandardScaler
import os
import tiledb

# --- 1. DEVICE SETUP (M2 Mac Optimized) ---
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print(f"✅ Success: Using Apple M2 GPU (Metal Performance Shaders)")
elif torch.cuda.is_available():
    device = torch.device("cuda")
    print("✅ Using NVIDIA GPU")
else:
    device = torch.device("cpu")
    print("⚠️ Using CPU (Slower)")

# --- 2. MODEL DEFINITION ---
class H(nn.Module):
    def __init__(self, architecture: tuple):
        super(H, self).__init__()
        layers = []
        for i in range(len(architecture)):
            layer_type = architecture[i][0]
            if layer_type == 'linear':
                layers.append(nn.Linear(architecture[i][1], architecture[i][2]))
            elif layer_type == 'relu':
                layers.append(nn.ReLU())
        self.model = nn.Sequential(*layers)
        self.criterion = nn.MSELoss()

    def forward(self, x):
        return self.model(x)
    def compute_loss(self, params, buffers, scaled_input, density, eddy_viscosity, scaled_output, scaler_input, scaler_target):
        # 1. Prepare Constants
        target_std = torch.tensor(scaler_target.scale_, dtype=torch.float32, device=scaled_input.device)
        target_mean = torch.tensor(scaler_target.mean_, dtype=torch.float32, device=scaled_input.device)
        input_std = torch.tensor(scaler_input.scale_, dtype=torch.float32, device=scaled_input.device)
        
        spatial_std_inv = 1.0 / input_std[:3] 

        # 2. Define Single-Sample Physics Function
        def get_physics_residuals(x_norm, rho, nu, target_std, target_mean, spatial_std_inv):
            
            # --- A. Define Differentiable Model Wrapper ---
            def predict_real(x):
                # FIX IS HERE: Use 'self', not 'self.model'
                # The 'params' keys are like "model.0.weight", so we must apply them to the parent class H (self)
                out_norm = functional_call(self, (params, buffers), (x.unsqueeze(0),)).squeeze(0)
                return out_norm * target_std + target_mean

            # --- B. Mass Conservation (Continuity) ---
            def mass_flux_fn(x):
                u = predict_real(x)[:3] 
                return u * rho

            J_mass_norm = jacrev(mass_flux_fn)(x_norm)
            div_mass = torch.sum(J_mass_norm.diag()[:3] * spatial_std_inv)

            # --- C. Momentum Conservation ---
            def momentum_flux_fn(x):
                pred = predict_real(x)
                u = pred[:3]
                p = pred[6] 
                
                # 1. Compute Velocity Gradients
                J_u_norm = jacrev(lambda x_in: predict_real(x_in)[:3])(x)
                J_u_real = J_u_norm[:, :3] * spatial_std_inv 
                
                nu_molecular = 1.5e-5
                mu = rho * (nu + nu_molecular)
                
                sym_grad = J_u_real + J_u_real.T
                divergence = J_u_real.trace()
                delta_ij = torch.eye(3, device=x.device)
                
                shear_stress = mu * (sym_grad - (2/3 * delta_ij * divergence))
                
                convective = torch.outer(u * rho, u) 
                pressure_term = p * delta_ij
                
                total_flux = convective + pressure_term - shear_stress
                return total_flux

            J_flux_norm = jacrev(momentum_flux_fn)(x_norm)
            
            momentum_residuals = []
            for i in range(3): 
                grad_F_i = J_flux_norm[i, :3, :3] 
                div = torch.sum(grad_F_i.diag() * spatial_std_inv)
                momentum_residuals.append(div)
            
            return div_mass, torch.stack(momentum_residuals)

        # 3. Vectorize with vmap
        batch_residuals_fn = vmap(get_physics_residuals, in_dims=(0, 0, 0, None, None, None))
        
        mass_res_batch, mom_res_batch = batch_residuals_fn(
            scaled_input, density, eddy_viscosity, target_std, target_mean, spatial_std_inv
        )

        # 4. Aggregate Losses
        mass_flow_loss = torch.mean(mass_res_batch**2)
        total_momentum_loss = torch.mean(torch.sum(mom_res_batch**2, dim=1))
        
        # 5. Data Loss
        pred_batch = self.forward(scaled_input)
        data_loss = self.criterion(pred_batch, scaled_output)
        
        # Print for debugging
        # print(f"Data: {data_loss.item():.2e} | Mass: {mass_flow_loss.item():.2e} | Mom: {total_momentum_loss.item():.2e}")
        
        return data_loss + mass_flow_loss + total_momentum_loss
    # --- 3. MAIN EXECUTION ---
if __name__ == '__main__':
    
    # A. Data Loading Strategy
    use_mock_data = not os.path.exists("LES_cases_attrs.tdb")
    
    if not use_mock_data:
        print("Loading Real Data from TileDB...")
        with tiledb.DenseArray("LES_cases_attrs.tdb", mode="r") as A:
            # Memory Safety Slice
            LIMIT = 2000 
            
            data_dict = A.query(attrs=["Ux", "Uy", "Uz", "L", "p", "nut", "rho"])[0:LIMIT]
            input_dict = A.query(attrs=["x", "y", "z", "angle", "blowing_ratio"])[0:LIMIT]

            target_data_cpu = np.column_stack([data_dict[key] for key in ["Ux", "Uy", "Uz", "L", "p", "nut", "rho"]])
            input_data_cpu = np.column_stack([input_dict[key] for key in ["x", "y", "z", "angle", "blowing_ratio"]])
            
            # Handle dictionary vs numpy array return types from TileDB
            nut_val = data_dict["nut"] if isinstance(data_dict["nut"], np.ndarray) else np.array(data_dict["nut"])
            rho_val = data_dict["rho"] if isinstance(data_dict["rho"], np.ndarray) else np.array(data_dict["rho"])
            
            eddy_viscosity_cpu = nut_val
            density_cpu = rho_val
    else:
        print("⚠️ TileDB file not found. Generating MOCK DATA for verification.")
        N = 1000
        input_data_cpu = np.random.rand(N, 5).astype(np.float32) 
        target_data_cpu = np.random.rand(N, 7).astype(np.float32) 
        eddy_viscosity_cpu = np.random.rand(N).astype(np.float32)
        density_cpu = np.random.rand(N).astype(np.float32)

    # B. Scaling (StandardScaler)
    print("Scaling Data...")
    scaler_input = StandardScaler()
    input_scaled_cpu = scaler_input.fit_transform(input_data_cpu)

    scaler_target = StandardScaler()
    target_scaled_cpu = scaler_target.fit_transform(target_data_cpu)

    # C. Move to M2 GPU
    scaled_input = torch.tensor(input_scaled_cpu, dtype=torch.float32, device=device, requires_grad=True)
    scaled_output = torch.tensor(target_scaled_cpu, dtype=torch.float32, device=device)
    density = torch.tensor(density_cpu, dtype=torch.float32, device=device)
    eddy_viscosity = torch.tensor(eddy_viscosity_cpu, dtype=torch.float32, device=device)

    # D. Model & Optimizer
    config = [
        ('linear', scaled_input.shape[1], 8),
        ('relu',), 
        ('linear', 8, 8),
        ('relu',),
        ('linear', 8, scaled_output.shape[1])
    ]
    
    model = H(config).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=1e-4)

    # E. Training Loop
    print(f"Starting Vectorized Training on {device}...")
    start_time = torch.cuda.Event(enable_timing=True) if device.type == 'cuda' else None
    
    for i in range(101):
        optim.zero_grad()
        
        # EXTRACT PARAMS FOR VMAP
        # functional_call requires us to pass parameters explicitly to track gradients
        params = dict(model.named_parameters())
        buffers = dict(model.named_buffers())
        
        loss = model.compute_loss(
            params, buffers,
            scaled_input, 
            density, 
            eddy_viscosity, 
            scaled_output, 
            scaler_input, 
            scaler_target
        )
        
        loss.backward()
        optim.step()
        
        if i % 10 == 0:
            print(f"Step {i}: Total Loss = {loss.item():.6f}")

    print("Training Complete.")