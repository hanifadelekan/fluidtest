import torch
from NeuralNet import H
from Sampling import getData,IndexSampler
import time
import numpy as np
import os
import pandas as pd
from LossWeighting import AdaptiveFeatureLoss

if torch.backends.mps.is_available():
    device = torch.device("mps")
    print(f"✅ Success: Using Apple M2 GPU (Metal Performance Shaders)")
elif torch.cuda.is_available():
    device = torch.device("cuda")
    print("✅ Using NVIDIA GPU")
else:
    device = torch.device("cpu")
    print("⚠️ Using CPU (Slower)")


if __name__ =='__main__':
    
    #file_path = "training_log.csv"
    torch.set_default_dtype(torch.float32)

    

    #device = torch.device("cpu")
    config = [
        #('fourier', 5, 256), 
    
    # 2. Deep & Constant Width Backbone
    # 6 layers of 256 neurons is a strong standard for 3D turbulence
    ('linear', 5, 256),
    ('linear', 256, 256), ('tanh',),
    ('linear', 256, 256), ('tanh',),
    ('linear', 256, 256), ('tanh',),
    ('linear', 256, 256), ('tanh',),
    ('linear', 256, 256), ('tanh',),
    ('linear', 256, 256), ('tanh',),
    ('linear', 256, 256), ('tanh',),
    ('linear', 256, 256), ('tanh',),
    ('linear', 256, 256), ('tanh',),
    ('linear', 256, 256), ('tanh',),
    ('linear', 256, 8)
    ]


    

            #input_data = torch.tensor(input_data,dtype=torch.float32,requires_grad=True)
            
    batch_size = 1024
    
    sampler = IndexSampler(
    n=2616496,
    batch_size=batch_size,
    seed=42
)
    
    

    cases = [(0,0,0,0,-3,0,0)]
    #train on just data first, then move on to residuals, gradually introduce residuals after
    #break up abit more, perhaps on certain volume - talk about how it was broken up to simplify the process in methodology, make sure you review kathy guidelines and rubrics,review feedback from p and p
    df_global = None
    physics_weights = False
    for case in cases:        
        model = H(device,config).to(device)
        adaptive_loss = AdaptiveFeatureLoss(device,
                n_features=13,
                momentum=0.75,
                min_weight=1e-7,
                max_weight=10.0,
                warmup_epochs=50
            )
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
        epoch_range = 10
        running_loss_means = torch.zeros(7, device=device)
        for epoch in range(epoch_range):

            start_epoch = sampler.epoch
            torch.mps.synchronize()
            start = time.time()
            while sampler.epoch == start_epoch:
                batch_idx = sampler.next()
                raw_target_data, scaled_target_data, raw_input_data, scaled_input_data, target_means, target_stds, input_means, input_stds = getData(batch_idx=batch_idx,device=device)              
                
                optim.zero_grad()
                composition = model.compute_loss(raw_target_data,scaled_input_data,scaled_target_data, target_means, target_stds, input_means, input_stds)

                mean, std = adaptive_loss.running_statistics(composition.detach())
                loss = adaptive_loss.weighted_sum(composition[5:]) 
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

                if not torch.isfinite(grad_norm):
                    print("⚠️ NON-FINITE GRADIENT DETECTED:", grad_norm)
                    break
                optim.step()  
                
                print(f'epoch: {epoch} pos: {sampler.pos} total loss: {loss} all losses: {composition[5:]}')
            torch.mps.synchronize()
            end = time.time()
            running_loss_means  = mean
                
            
            times.append(end-start)
            epochs.append(epoch)
            log_buffer.append(running_loss_means)
            torch.mps.synchronize()
            start = time.time()

            current_position = 1
            running_loss_means = torch.zeros(13, device=device)
            k_running_loss_means = torch.zeros(1, device=device)
            w_running_loss_means = torch.zeros(1, device=device)
            start_epoch = sampler.epoch
            for n in range(1,11):
                raw_target_data, scaled_target_data, raw_input_data, scaled_input_data, target_means, target_stds, input_means, input_stds = getData(batch_idx=sampler.valid[((n-1)*batch_size):(n*batch_size)],device=device)              
                


                composition = model.compute_loss(raw_target_data,scaled_input_data,scaled_target_data, target_means, target_stds, input_means, input_stds)

                #mean, std = adaptive_loss.running_statistics(composition)
                loss = adaptive_loss.weighted_sum(composition[5:]) 
                running_loss_means  = ((running_loss_means*(current_position-1))+composition.detach())/current_position
                k_running_loss_means  = ((k_running_loss_means*(current_position-1))+composition.detach())/current_position
                w_running_loss_means  = ((w_running_loss_means*(current_position-1))+composition.detach())/current_position
                current_position = current_position + 1  
                print(f'epoch: {epoch} accuracy: {loss}')
            
            avg_data_loss_pct = (1 - ( running_loss_means[0] / avg_data_loss )) * 100
            avg_data_loss = running_loss_means[0]

            torch.mps.synchronize()
            end = time.time()                   
            solution_times.append((end-start)/batch_size)
            pct_data_loss.append(avg_data_loss_pct)
            accuracy.append(running_loss_means)
            k_diffs.append(k_running_loss_means)
            w_diffs.append(w_running_loss_means)

           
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

        file_path = 'training_log.csv'
        if not os.path.exists(file_path):
            # File doesn't exist → write with header
            df_global.to_csv('training_log.csv',mode='w',header=True ,index=False)
        else:
            # File exists → append without header
            df_global.to_csv('training_log.csv',mode='a',header=False ,index=False)