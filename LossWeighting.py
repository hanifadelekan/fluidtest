import torch
import torch.nn as nn
class AdaptiveFeatureLoss(nn.Module):
    def __init__(self,device, n_features=13, momentum=0.75, min_weight=1e-10, max_weight=10.0, warmup_epochs=50):
        super(AdaptiveFeatureLoss, self).__init__()
        self.register_buffer('running_errors', torch.ones(n_features))
        self.register_buffer('epoch_count', torch.zeros(1))
        self.momentum = momentum
        self.min_weight = min_weight
        self.max_weight = max_weight
        self.warmup_epochs = warmup_epochs
        self.per_feature_errors = torch.zeros(n_features)
        self.composition_running_mean = torch.zeros(n_features,device=device)
        self.composition_running_m2= torch.zeros(n_features,device=device)
        self.counter = 0
        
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
    def weighted_sum(self,data_loss):
        return torch.mean(data_loss)
    
    def running_statistics(self, composition):
        alpha = 0.6
        eps = 1e-8

        with torch.no_grad():
            self.composition_running_mean = (
                (1 - alpha) * self.composition_running_mean
                + alpha * composition
            )

            # Update second moment
            self.composition_running_m2 = (
                (1 - alpha) * self.composition_running_m2
                + alpha * (composition ** 2)
            )

            # Variance (numerically safe)
            var = torch.clamp(
                self.composition_running_m2 - self.composition_running_mean**2,
                min=0.0
            )

            std = torch.sqrt(var + eps)
            std = std.clamp_min(1e-6)
        return self.composition_running_mean, std

    def step_epoch(self):
        self.epoch_count += 1



