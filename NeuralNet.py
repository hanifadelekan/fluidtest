import torch
import torch.nn as nn
import torch.nn.functional as F
from contextlib import contextmanager
import numpy as np
from torch.func import jacrev, vmap, functional_call, jacfwd
import pandas as pd


class H(nn.Module):
    def __init__(self,device,architecture: tuple,fourier_scale=25):
        super(H, self).__init__()
        self.device = device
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
            elif layer_type == 'tanh':
                layers.append(nn.Tanh())
         
        self.model = nn.Sequential(*layers)
        self.adaptive_loss = None
        
        if self.use_fourier:
            # 1. Project inputs (x) using the B matrix from buffers
            x_proj = (2 * np.pi * x) @ self.B
            
            # 2. Convert to Sin/Cos (Fourier Features)
            x_fourier = torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)
            x = torch.cat([x, x_fourier], dim=-1)
        self.register_buffer("sigma_k", torch.tensor(0.5))
        self.register_buffer("sigma_w", torch.tensor(0.5))
        self.register_buffer("beta_w", torch.tensor(0.075))
        self.register_buffer("alpha_w", torch.tensor(0.52))
        self.register_buffer("beta_k", torch.tensor(0.09))
        self.register_buffer("Pr_t", torch.tensor(0.85))
        self.register_buffer("nu_molecular", torch.tensor(1.5e-5))



        
    def forward(self,x):        
        return self.model(x)
    
    
    
    def compute_loss(self,raw_target_data,scaled_input_data,scaled_target_data, target_means, target_stds, input_means, input_stds):
        target_means = target_means.detach()
        target_stds  = target_stds.detach()
        input_stds   = input_stds.detach()
        device = self.device
        spatial_std_inv = 1.0 / input_stds[:3] 
        R_specific = 287.058
        params = dict(self.named_parameters())
        buffers = dict(self.named_buffers())  

        def get_physics_losses(scaled_input, target_std, target_mean, spatial_std_inv):
        
            def physics_run(x_in):
                pred = functional_call(self, (params, buffers), (x_in.unsqueeze(0),)).squeeze(0)
                real = (pred * target_std) + target_mean
                # 1. Extract the raw variables
                temperature = real[4:5]
                pressure = real[3:4]
                
                # 2. Compute Density HERE (Before differentiation)
                density = pressure / (R_specific * temperature)
                return (real, density), (real,pred, density)  # Return (Target, Aux)

            def first_derivitives(x_in,jacobian_step):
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
                eps = 1e-6
                k = torch.clamp(k, min=eps)
                omega = torch.clamp(omega, min=eps)
                eddy_viscosity = k/omega
                #density = pressure / (R_specific * temperature)
                #d_density = ((d_pressure * temperature) - (pressure * d_temperature)) * 1 / (R_specific * (temperature**2))
                div_u = d_velocity.trace()  

                div_mass = density * div_u + torch.dot(velocity.squeeze(), d_density.squeeze())
    
                nu_molecular = 1.5e-5
                k_flux_vector = (density * velocity * k) - ((nu_molecular+(self.sigma_k*eddy_viscosity*density))*d_k)
                omega_flux_vector = (density * velocity * omega) - ((nu_molecular+(self.sigma_w*eddy_viscosity*density))*d_omega)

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
                
                Y_omega = self.beta_w * density * (omega**2)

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
                k_dissipation = self.beta_k * density * k * omega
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
                
                W_K = P_k*self.alpha_w*omega/k
                
                return (total_flux, F_energy,k_flux_vector, omega_flux_vector), (div_mass,k_bouyancy,k_dissipation,P_k,W_K,Y_omega, real,pred)  # Return (Target, Aux)
                    # Helper to get Real World Values from Normalized Input
                
                


            #return total_loss, torch.stack([data_loss, mass_flow_loss, loss_energy, total_momentum_loss, k_diffusion_loss,w_diffusion_loss, total_loss]),kdiff,wdiff, adaptive_weights

                

            jacobian_step = jacrev(physics_run, has_aux=True)
            hessian_step = jacfwd(first_derivitives, has_aux=True)
            (J_mom, J_ene, j_k,j_w), (div_mass,k_bouyancy,k_dissipation,P_k,W_K,Y_omega, real,pred) = hessian_step(scaled_input,jacobian_step)
            
            mom_residuals = torch.einsum('bij, j -> bi', J_mom[:, :, :3], spatial_std_inv)
            energy_residual = torch.einsum('bj, j -> b', J_ene.squeeze()[ :, :3], spatial_std_inv)
            div_k_scaled = torch.einsum('bj, j -> b', j_k.squeeze()[ :, :3], spatial_std_inv)
            div_w_scaled = torch.einsum('bj, j -> b', j_w.squeeze()[ :, :3], spatial_std_inv)
            k_diffusion = div_k_scaled - k_bouyancy - P_k + k_dissipation
            w_diffusion = div_w_scaled  - W_K + Y_omega
            
            
            return div_mass,mom_residuals, energy_residual,k_diffusion,w_diffusion,real, pred

        batch_fn = vmap(get_physics_losses, in_dims=(0, None, None, None))
        div_mass,mom_residuals, energy_residual,k_diffusion,w_diffusion,real, pred = batch_fn(
        scaled_input_data, target_stds, target_means, spatial_std_inv)
        
        data_loss = torch.mean((scaled_target_data - pred)**2, dim=0)

        composition = torch.cat([
        torch.stack([
            torch.mean(div_mass),
            torch.mean(mom_residuals),
            torch.mean(energy_residual),
            torch.mean(k_diffusion),
            torch.mean(w_diffusion),
        ]),
        data_loss])
        if not torch.isfinite(composition).all():
            raise RuntimeError("NaN detected in loss composition")
        
        return composition

    
        



        
    
        
        
