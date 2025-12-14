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
from torch.func import jacrev, vmap, functional_call, jacfwd
import time
import pandas as pd
import os

if torch.backends.mps.is_available():
    device = torch.device("mps")
    print(f"✅ Success: Using Apple M2 GPU (Metal Performance Shaders)")
elif torch.cuda.is_available():
    device = torch.device("cuda")
    print("✅ Using NVIDIA GPU")
else:
    device = torch.device("cpu")
    print("⚠️ Using CPU (Slower)")



class AdaptiveFeatureLoss(nn.Module):
    def __init__(self, n_features=13, momentum=0.75, min_weight=1e-10, max_weight=10.0, warmup_epochs=50):
        super(AdaptiveFeatureLoss, self).__init__()
        self.register_buffer('running_errors', torch.ones(n_features))
        self.register_buffer('epoch_count', torch.zeros(1))
        self.momentum = momentum
        self.min_weight = min_weight
        self.max_weight = max_weight
        self.warmup_epochs = warmup_epochs
        self.per_feature_errors = torch.zeros(n_features)
        
    def forward(self, predictions, targets,cont,mom,eng,k,w, base_weights=None):
        data_errors = ((predictions - targets) ** 2).mean(dim=0)  # (8,)
        all_errors = torch.cat([
            data_errors,  # 8 values
            torch.stack([cont, mom, eng, k, w])  # 5 values
        ]) 
        
        with torch.no_grad():
            self.running_errors = (
                self.momentum * self.running_errors + 
                (1 - self.momentum) * all_errors.detach()
            )
        
        adaptive_weights = 1.0 / (self.running_errors + 1e-6)
        adaptive_weights = adaptive_weights / adaptive_weights.mean()
        adaptive_weights = torch.clamp(adaptive_weights, self.min_weight, self.max_weight)
        
        if self.epoch_count < self.warmup_epochs:
            alpha = min(1.0, self.epoch_count.item() / self.warmup_epochs)
            uniform_weights = torch.ones_like(adaptive_weights)
            adaptive_weights = alpha * adaptive_weights + (1 - alpha) * uniform_weights
        
        if base_weights is not None:
            final_weights = adaptive_weights * base_weights
        else:
            final_weights = adaptive_weights
        
        weighted_loss = (final_weights * all_errors).mean()
        return weighted_loss, adaptive_weights.detach()
    
    def step_epoch(self):
        self.epoch_count += 1

class H(nn.Module):
    def __init__(self,architecture: tuple,fourier_scale=25):
        super(H, self).__init__()

        layers = []
        is_first_layer = True
        self.use_fourier = False
        for i in range(len(architecture)):
            layer_type = architecture[i][0]
            
            
            if layer_type == 'fourier':
                self.use_fourier = True
                input_dim = architecture[i][1]
                embed_dim = architecture[i][2]
                
                # Create the random B matrix directly in H
                # We divide by 2 because we will output both Sin and Cos
                # register_buffer ensures it is saved with the model but not trained
                self.register_buffer('B', torch.randn(input_dim, embed_dim // 2) * fourier_scale)
                
                # We do NOT add this to 'layers' list because it's not a standard layer
                # The next linear layer must expect 'embed_dim' inputs
                continue


            if layer_type == 'linear':
                current_size = architecture[i][1]
                next_size = architecture[i][2]
                layers.append(nn.Linear(current_size, next_size))
            elif layer_type == 'relu':
                # Note: ReLU doesn't change dimensions, so we just append it
                # But we must ensure the NEXT linear layer expects the same input size
                layers.append(nn.ReLU())
         
        self.model = nn.Sequential(*layers)
        self.adaptive_loss = AdaptiveFeatureLoss(
            n_features=13,
            momentum=0.75,
            min_weight=1e-7,
            max_weight=10.0,
            warmup_epochs=50
        )

    def forward(self,x):

        if self.use_fourier:
            # 1. Project inputs (x) using the B matrix from buffers
            x_proj = (2 * np.pi * x) @ self.B
            
            # 2. Convert to Sin/Cos (Fourier Features)
            x_fourier = torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)
            x = torch.cat([x, x_fourier], dim=-1)
        
        return self.model(x)
        
    def compute_loss(self, params, buffers,unscaled_output, scaled_input, scaled_output, scaler_input, scaler_target,w_data,w_phys_mass,w_phys_mom,w_phys_eng,w_phys_k,w_phys_w):
        # 1. Constants (Move to GPU)
        target_std = torch.tensor(scaler_target.scale_, dtype=torch.float32, device=scaled_input.device)
        target_mean = torch.tensor(scaler_target.mean_, dtype=torch.float32, device=scaled_input.device)
        input_std = torch.tensor(scaler_input.scale_, dtype=torch.float32, device=scaled_input.device)
        
        # We only need derivatives w.r.t spatial coords (x, y, z)
        spatial_std_inv = 1.0 / input_std[:3] 
        R_specific = 287.058
   
        # --- THE FUNCTIONAL CALL WRAPPER ---
        # This function treats the model as F(params, input) -> output
        def functional_prediction(x_in):
            # CRITICAL FIX: We pass 'self' (the parent module), not 'self.model'
            # This matches the keys in 'params' (which look like "model.0.weight")
            return functional_call(self, (params, buffers), (x_in.unsqueeze(0),)).squeeze(0)

        # --- SINGLE SAMPLE PHYSICS LOGIC ---
        def get_losses(scaled_input, target_std, target_mean, spatial_std_inv):

            def model_fn(x_in):
                return functional_prediction(x_in)
            def step1_fn(x_in):
                pred = model_fn(x_in)
                real = pred 
                #* target_std + target_mean
                '''velocity = real_raw[0:3]                 # Indexes 0,1,2 (Can be negative)
                scalars  = F.softplus(real_raw[3:])      # Indexes 3,4,5,6,7 (Forced Positive)
                
                # 4. Concatenate them into the final 'real' vector
                real = torch.cat([velocity, scalars], dim=0)'''


                # 1. Extract the raw variables
                temperature = real[4:5]
                pressure = real[3:4]
                
                # 2. Compute Density HERE (Before differentiation)
                density = pressure / (R_specific * temperature)
                return (real, density), (real,pred, density)  # Return (Target, Aux)
            jacobian_step = jacrev(step1_fn, has_aux=True)
            def step2_fn(x_in):
                (jac_1, d_density ), (real,pred, density)  = jacobian_step(x_in)
                jac_1 = jac_1[:,:3]
                d_density = d_density[:,:3]
                #real = pred * target_std + target_mean SCALED TWICE??
                jac_1 = jac_1 * spatial_std_inv # DOUBLE CHECK THAT YOU ARE SCALING CORRECTLY, IT SEEMS I HAVE UNSCALED PREDICTIONS AND AM TAKING DERIVFROM SCALED INPUTS
                d_pressure = jac_1[3:4,0:3]
                d_temperature = jac_1[4:5,0:3]
                d_velocity = jac_1[0:3,0:3]
                d_k = jac_1[6:7,0:3]
                d_omega = jac_1[7:8,0:3]
                temperature = real[4:5]
                pressure = real[3:4]
                velocity = real[0:3]
                k = real[6:7]
                omega = real[7:8] + 1e-7 #safety
                eddy_viscosity = k/omega
                #density = pressure / (R_specific * temperature)
                #d_density = ((d_pressure * temperature) - (pressure * d_temperature)) * 1 / (R_specific * (temperature**2))
                div_u = d_velocity.trace()  
       
                div_mass = density * div_u + torch.dot(velocity.squeeze(), d_density.squeeze())
                '''k_coupling = k * div_mass
                advection_k = torch.dot(density * velocity.squeeze(), d_k.squeeze())
                
                D_eff = (((d_density*k/omega) + (d_k*density/omega) + (d_omega*density*-k/(omega**2))) * sigma)
                grad_k_diffusivity_order1 = torch.dot(D_eff,d_k)'''
                sigma_k = torch.tensor(0.5, device=scaled_input.device)
                sigma_w = torch.tensor(0.5, device=scaled_input.device)
                beta_w  = torch.tensor(0.075, device=scaled_input.device)
                alpha_w = torch.tensor(0.52, device=scaled_input.device)
                beta_k  = torch.tensor(0.09, device=scaled_input.device)
                Pr_t    = torch.tensor(0.85, device=scaled_input.device)
                nu_molecular = 1.5e-5
                k_flux_vector = (density * velocity * k) - ((nu_molecular+(sigma_k*eddy_viscosity*density))*d_k)
                omega_flux_vector = (density * velocity * omega) - ((nu_molecular+(sigma_w*eddy_viscosity*density))*d_omega)

                convective = density * torch.outer(velocity.squeeze(), velocity.squeeze())
                delta_ij = torch.eye(3, device=device)
                pressure_term = pressure * delta_ij
                
                mu = density * (eddy_viscosity + nu_molecular)
                sym_grad = d_velocity + d_velocity.T
                divergence_u = d_velocity.trace()
                shear_stress = mu * (sym_grad - (2/3 * delta_ij * divergence_u))
                total_flux = convective + pressure_term - shear_stress

                shear_strain_energy =  ((density * eddy_viscosity *sym_grad) - (density * k *(2/3 * delta_ij * divergence_u)))

                #P_omega = 2.0 * alpha_w * density * S_sq

                # Dissipation
                
                Y_omega = beta_w * density * (omega**2)

                P_k = torch.sum(shear_strain_energy * d_velocity)


                #Y_k = P_k * alpha_w * omega/k
                                # 1. Define Gravity Vector
                g_vec = torch.tensor([0.0, -9.81, 0.0], device=device)

                # 2. Simplify Coefficient
                # density cancels out in the numerator/denominator: (rho * nut) / (rho * Pr) = nut / Pr
                coeff = -1.0 * (eddy_viscosity / Pr_t)

                # 3. Dot Product (g . grad_rho)
                # This calculates how much density changes ALONG the direction of gravity
                g_dot_grad = torch.dot(g_vec, d_density.squeeze())

                # 4. Final Scalar
                k_bouyancy = coeff * g_dot_grad
                k_dissipation = beta_k * density * k * omega
               # --- 2. ENERGY FLUX (Row 3) ---
                # Formula: F_E = (rho * E_tot + P) * u - alpha_eff * grad(T)
                
                # A. Total Energy
                Cv = 718.0
                kinetic_energy = torch.sum(velocity**2)
            
                kinetic_energy = kinetic_energy / 2
                E_total = (Cv * temperature) + kinetic_energy
                
                # B. Enthalpy Term: (rho * E + P) * u
                # Scalar * Vector -> Vector (3)
                enthalpy_flux = (density * E_total + pressure) * velocity
                
                # C. Heat Diffusion Term: - alpha * grad(T)
                Pr = 0.7
                Pr_t = 0.85
                alpha_eff = density * ((nu_molecular / Pr) + (eddy_viscosity / Pr_t))
                
                heat_flux = -1.0 * alpha_eff * d_temperature # Vector (3)
                
                # Total Energy Flux Vector
                F_energy = enthalpy_flux + heat_flux # Shape (3)

                # --- 3. STACK THEM ---
                # F_momentum is (3, 3)
                # F_energy is (3). We unsqueeze to (1, 3) to stack.
                
                W_K = P_k*alpha_w*omega/k
                
                return (total_flux, F_energy,k_flux_vector, omega_flux_vector), (div_mass,k_bouyancy,k_dissipation,P_k,W_K,Y_omega, real,pred)  # Return (Target, Aux)
                    # Helper to get Real World Values from Normalized Input
            
            # Level 2: Hessian Step (Second Derivative - Forward Mode)
            hessian_step = jacfwd(step2_fn, has_aux=True)
            (J_mom, J_ene, j_k,j_w), (div_mass,k_bouyancy,k_dissipation,P_k,W_K,Y_omega, real,pred) = hessian_step(scaled_input)
            #dFlux_dx = dFlux_dx[:, :3]
        

            
            
            
            return div_mass,J_mom, J_ene,j_k,j_w,real, pred,k_bouyancy,k_dissipation,P_k,W_K,Y_omega

        # --- VECTORIZATION (VMAP) ---
        # Map over batch dimension (0) for inputs, but keep constants (None)
        batch_fn = vmap(get_losses, in_dims=(0, None, None, None))
        
        mass_flow, dFlux_dx,J_ene,dj_k,dj_w,real, pred,k_bouyancy,k_dissipation,P_k,W_K,Y_omega = batch_fn(
            scaled_input, target_std, target_mean, spatial_std_inv
        )

        mom_residuals = torch.einsum('bijj, j -> bi', dFlux_dx[:, :, :, :3], spatial_std_inv)
        energy_residual = torch.einsum('bii, i -> b', J_ene.squeeze()[:, :, :3], spatial_std_inv)
        div_k_scaled = torch.einsum('bii, i -> b', dj_k.squeeze()[:, :, :3], spatial_std_inv)
        div_w_scaled = torch.einsum('bii, i -> b', dj_w.squeeze()[:, :, :3], spatial_std_inv)
        k_diffusion = div_k_scaled - k_bouyancy - P_k + k_dissipation
        w_diffusion = div_w_scaled  - W_K + Y_omega

        w_diffusion_loss = torch.mean(w_diffusion**2)
        k_diffusion_loss = torch.mean(k_diffusion**2)
        mass_flow_loss = torch.mean(mass_flow**2)
        total_momentum_loss = torch.mean(torch.sum(mom_residuals**2, dim=1))
        loss_energy = torch.mean(energy_residual**2)

        # Compute data loss for logging
        data_loss = torch.mean((pred - unscaled_output)**2)
        base_weights = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,1.0,1.0,1.0,1.0,1.0],
                            device=scaled_input.device)
        total_loss, adaptive_weights = self.adaptive_loss(pred, scaled_output,mass_flow_loss,total_momentum_loss,loss_energy,k_diffusion_loss,w_diffusion_loss,base_weights)
        # Normalize by standard deviation (std is shape [8])
        # We use indices [:6] to match the slicing
        '''normalized_diff = diff / (target_std + 1e-6)

        # Now square and mean
        data_loss = torch.mean(normalized_diff**2)'''
        

        kdiff = torch.mean(pred[:,6:7] - scaled_output[:,6:7])
        wdiff = torch.mean(pred[:,7:8] - scaled_output[:,7:8])
        # Aggregate Losses

        #print(data_loss,mass_flow_loss,total_momentum_loss,loss_energy)


       
        '''dlsc = w_data * data_loss
        mlsc = w_phys_mass * mass_flow_loss
        molsc = w_phys_mom * total_momentum_loss
        elsc = w_phys_eng * loss_energy
        klsc = w_phys_k * k_diffusion_loss
        wlsc = w_phys_w * w_diffusion_loss
        #fixx
        total_loss = (dlsc) + \
                     (mlsc) + \
                     (molsc) + \
                     (elsc) + \
                     (klsc) + \
                     (wlsc)'''
        return total_loss, torch.stack([data_loss, mass_flow_loss, loss_energy, total_momentum_loss, k_diffusion_loss,w_diffusion_loss, total_loss]),kdiff,wdiff, adaptive_weights



if __name__ =='__main__':
    
    file_path = "training_log.csv"
    
    

    #device = torch.device("cpu")
    config = [
        #('fourier', 5, 256), 
    
    # 2. Deep & Constant Width Backbone
    # 6 layers of 256 neurons is a strong standard for 3D turbulence
    ('linear', 5, 256),
    ('linear', 256, 256), ('SiLU',),
    ('linear', 256, 256), ('SiLU',),
    ('linear', 256, 256), ('SiLU',),
    ('linear', 256, 256), ('SiLU',),
    ('linear', 256, 8)
    ]

    
    
    with tiledb.DenseArray("LES_cases_attrs.tdb", mode="r") as A:
            domain = A.nonempty_domain()
            
            data = A.query(attrs=["Ux", "Uy", "Uz","p","T","nut","k","omega"])[1,:50000]
            datab = A.query(attrs=["x", "y", "z","angle","blowing_ratio"])[1,:50000]
            #eddy_viscosity = torch.tensor(data.pop("nut"),device=device)
            #L = dict(data).pop("L")
            #density = torch.tensor(data.pop("rho"),device=device)
            target_data = np.column_stack([data[key] for key in data.keys()])
            
            target_data[:, 5] = np.log10(target_data[:, 5] + 1e-9) # nut
            target_data[:, 6] = np.log10(target_data[:, 6] + 1e-9) # k
            target_data[:, 7] = np.log10(target_data[:, 7] + 1e-9)

            scaler_target = StandardScaler()
            scaler_target.fit(target_data)
            # After scaler_input.fit(input_data)
            bad = (scaler_target.scale_ == 0) | np.isnan(scaler_target.scale_) | np.isinf(scaler_target.scale_)
            scaler_target.scale_[bad] = 1.0


            scaled_output = torch.tensor(scaler_target.transform(target_data),
                dtype=torch.float32,requires_grad=True,device=device)
            target_data = torch.tensor(target_data,dtype=torch.float32,requires_grad=True,device=device)
            input_data = np.column_stack([datab[key] for key in datab.keys()])
            input_data[:,3] = input_data[:,3] * np.pi / 180
            scaler_input = StandardScaler()
            scaler_input.fit(input_data)
            bad = (scaler_input.scale_ == 0) | np.isnan(scaler_input.scale_) | np.isinf(scaler_input.scale_)
            scaler_input.scale_[bad] = 1.0   # prevent division by zero
            scaled_input = torch.tensor(scaler_input.transform(input_data),dtype=torch.float32,requires_grad=True,device=device)
            #input_data = torch.tensor(input_data,dtype=torch.float32,requires_grad=True)
            N = len(target_data)
            batch_size = 1024
    
    cases = []
    '''lower = 0
    upper = 1'''
    '''for c in range(lower,upper):
        for m in range(lower+3,upper+3):
            for e in range(lower+4,upper+4):
                for d in range(lower-1,upper-1):
                    for k in range(lower+5,upper+5):
                    #for l in range(lower+1,upper+1):
                        for w in range(lower+7,upper+7):
                            cases.append((-c,-m,-e,-d,-3,-k,-w))'''
    cases = [(0,0,0,0,-4,0,0)]
    #train on just data first, then move on to residuals, gradually introduce residuals after
    #break up abit more, perhaps on certain volume - talk about how it was broken up to simplify the process in methodology, make sure you review kathy guidelines and rubrics,review feedback from p and p
    df_global = None
    physics_weights = False
    for case in cases:        
        model = H(config).to(device)
        c = case[0]
        m = case[1]
        e = case[2]
        d = case[3]
        l = case[4]
        k = case[5]
        w = case[6]
        if physics_weights:
            w_continuity = torch.tensor(10**c, device=device) 
            w_energy     = torch.tensor(10**e, device=device)
            w_momentum   = torch.tensor(10**m, device=device)
            learn_rate   = 10**l
            w_phys_k = torch.tensor(10**k, device=device)
            w_phys_w = torch.tensor(10**w, device=device)
        else:
            w_continuity = torch.tensor(10**c, device=device) * 0
            w_energy     = torch.tensor(10**e, device=device) * 0
            w_momentum   = torch.tensor(10**m, device=device) * 0
            learn_rate   = 10**l
            w_phys_k = torch.tensor(10**k, device=device)* 0 
            w_phys_w = torch.tensor(10**w, device=device)* 0 
        w_data   = torch.tensor(10**d, device=device)
        optim = torch.optim.Adam(model.parameters(), lr=learn_rate)  
        # = pd.DataFrame(columns=['training 0 or test 1','epoch','runtime','data loss','continuity loss','energy loss','momentum loss','total loss','data loss weight','continuity loss weight','energy loss weight','momentum loss weight','learn rate'])
        log_buffer = []
        times = []
        epochs = []
        rounds = []
        accuracy =[]
        solution_times = []
        k_diffs = []
        w_diffs = []
        pct_data_loss = []
        avg_data_loss = torch.zeros(1,device=device)
        epoch_range = 1000
        for epoch in range(epoch_range):
            ids = torch.randperm(N)  # shuffled indices
            mid = N // 2
            train_idx = ids[:mid]
            test_idx = ids[mid:]
            train_batches = [train_idx[i:i+batch_size] for i in range(0, len(train_idx), batch_size)]
            test_batches = [test_idx[i:i+batch_size] for i in range(0, len(test_idx), batch_size)]
            torch.mps.synchronize()
            start = time.time()
            current_position = 1
            running_loss_means = torch.zeros(7, device=device)
            for batch in train_batches:
                round = 0
                optim.zero_grad()
                params = dict(model.named_parameters())
                buffers = dict(model.named_buffers())      
                loss,composition,kdiff,wdiff,adaptive_weights = model.compute_loss(params, buffers,target_data[batch],scaled_input[batch],scaled_output[batch],scaler_input,scaler_target,w_data,w_continuity,w_momentum,w_energy,w_phys_k,w_phys_w)
                loss.backward()
                optim.step()   
                running_loss_means  = ((running_loss_means*(current_position-1))+composition.detach())/current_position
                current_position = current_position + 1   
                
            torch.mps.synchronize()
            end = time.time()
            times.append(end-start)
            epochs.append(epoch)
            log_buffer.append(running_loss_means)
            torch.mps.synchronize()
            start = time.time()
            current_position = 1
            running_loss_means = torch.zeros(7, device=device)
            k_running_loss_means = torch.zeros(1, device=device)
            w_running_loss_means = torch.zeros(1, device=device)
            for batch in test_batches:   
                round = 1
                params = dict(model.named_parameters())
                buffers = dict(model.named_buffers())
                loss,error,kdiff,wdiff,adaptive_weights = model.compute_loss(params, buffers,target_data[batch],scaled_input[batch],scaled_output[batch],scaler_input,scaler_target,w_data,w_continuity,w_momentum,w_energy,w_phys_k,w_phys_w)    
                running_loss_means  = ((running_loss_means*(current_position-1))+error.detach())/current_position
                k_running_loss_means  = ((k_running_loss_means*(current_position-1))+kdiff.detach())/current_position
                w_running_loss_means  = ((w_running_loss_means*(current_position-1))+wdiff.detach())/current_position
                current_position = current_position + 1  
            
            avg_data_loss_pct = (1 - ( running_loss_means[0] / avg_data_loss )) * 100
            avg_data_loss = running_loss_means[0]

            torch.mps.synchronize()
            end = time.time()                   
            solution_times.append((end-start)/len(batch))
            pct_data_loss.append(avg_data_loss_pct)
            accuracy.append(running_loss_means)
            k_diffs.append(k_running_loss_means)
            w_diffs.append(w_running_loss_means)
            print(f'epoch: {epoch}, {case} done,accuracy: {error[0]} loss: {loss}, adaptive weights: {adaptive_weights}')
            model.adaptive_loss.step_epoch()
            #print(loss)
        times_arr = np.array(times)
        
        solution_times_arr = np.array(solution_times)
        epochs_arr = np.array(epochs)
        accuracy_arr = torch.stack(accuracy).detach().cpu().numpy()
        losses = torch.stack(log_buffer).detach().cpu().numpy()
        k_diff_arr = torch.stack(k_diffs).detach().cpu().numpy()
        w_diff_arr = torch.stack(w_diffs).detach().cpu().numpy()
        pct_data_loss_arr = torch.stack(w_diffs).detach().cpu().numpy()
        dlw = np.array([d] * epoch_range )
        clw = np.array([c] * epoch_range )
        mlw = np.array([m] * epoch_range)
        elw = np.array([e] * epoch_range)
        klw = np.array([k] * epoch_range)
        wlw = np.array([w] * epoch_range)
        physics_weights_arr = np.array([physics_weights] * epoch_range)

        learningrates = np.array([l] * epoch_range) 
        all_data = np.column_stack([epochs_arr, times_arr, losses, dlw, clw,elw, mlw,klw,wlw, learningrates,accuracy_arr,solution_times_arr,k_diff_arr,w_diff_arr,pct_data_loss_arr,physics_weights_arr])
        columns = ['epoch', 'runtime', 'data_loss', 'continuity_loss', 'energy_loss', 'momentum_loss','k loss','w loss', 'total_loss','data loss weight','continuity loss weight','energy loss weight','momentum loss weight','k loss weight','omega loss weight','learning rate', 'data_accuracy', 'continuity_accuracy', 'energy_accuracy', 'momentum_accuracy','k_accuracy','w_accuracy', 'total_accuracy','avg solution time','k_diffs','w_diffs','pct_data_loss','physics weights']
        #print(case)
        if df_global is None:
            df_global = pd.DataFrame(all_data, columns=columns)
        else:
            df = pd.DataFrame(all_data, columns=columns)
            df_global = pd.concat([df_global,df])
            df = None
        '''if (epoch % 100 == 0) and not physics_weights:
            if (avg_data_loss < 0.01) and (df_global.loc[epoch-100:epoch,'pct_data_loss'].mean() < 5):
                physics_weights = True'''

        
    if not os.path.exists(file_path):
        # File doesn't exist → write with header
        df_global.to_csv('training_log.csv',mode='w',header=True ,index=False)
    else:
        # File exists → append without header
        df_global.to_csv('training_log.csv',mode='a',header=False ,index=False)

        
    
        
        
