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




,w_data,w_continuity,w_momentum,w_energy,w_phys_k,w_phys_w