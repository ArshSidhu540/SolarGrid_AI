import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv

class SpatioTemporalGNN(nn.Module):
    def __init__(self, node_features_in: int, hidden_dim: int, forecast_steps_out: int):
        """
        Spatio-Temporal Graph Neural Network (STGNN) for Solar Grid Forecasting.
        - Spatial Layer: Graph Convolutional Network (GCN) maps local geographic relationships.
        - Temporal Layer: Gated Recurrent Unit (GRU) processes time-series weather sequences.
        """
        super(SpatioTemporalGNN, self).__init__()
        
        # Spatial Graph Convolutional Layers
        self.spatial_conv1 = GCNConv(node_features_in, hidden_dim)
        self.spatial_conv2 = GCNConv(hidden_dim, hidden_dim)
        self.relu = nn.ReLU()
        
        # Temporal Recurrent Layer
        # batch_first=True expects input dimensions: (num_nodes, sequence_length, hidden_dim)
        self.temporal_gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        
        # Fully Connected Output Projection Layer (Predicts future generation parameters)
        self.regression_head = nn.Linear(hidden_dim, forecast_steps_out)

    def forward(self, x_seq: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Forward propagation logic.
        x_seq size: (num_nodes, sequence_length, node_features_in)
        edge_index size: (2, num_edges)
        """
        num_nodes, seq_len, num_features = x_seq.shape
        
        # Container to hold spatial representations across each individual time-step
        spatial_history = []
        
        # Loop through the time sequence dimension
        for t in range(seq_len):
            x_t = x_seq[:, t, :] # Snapshot features of all nodes at time step 't' (num_nodes, num_features)
            
            # Pass through spatial graph convolutions
            h_spatial = self.spatial_conv1(x_t, edge_index)
            h_spatial = self.relu(h_spatial)
            h_spatial = self.spatial_conv2(h_spatial, edge_index)
            h_spatial = self.relu(h_spatial)
            
            spatial_history.append(h_spatial.unsqueeze(1)) # Append with an explicit time-dimension slot
            
        # Concatenate back into a unified spatio-temporal tensor sequence
        # Target shape: (num_nodes, sequence_length, hidden_dim)
        x_spatial_seq = torch.cat(spatial_history, dim=1)
        
        # Feed the spatially enriched sequences into the GRU temporal memory layer
        # gru_out shape: (num_nodes, sequence_length, hidden_dim)
        gru_out, _ = self.temporal_gru(x_spatial_seq)
        
        # Isolate the final historical time step's output to project into the future
        final_time_step_features = gru_out[:, -1, :] # Shape: (num_nodes, hidden_dim)
        
        # Output prediction map: (num_nodes, forecast_steps_out)
        predictions = self.regression_head(final_time_step_features)
        return predictions


def train_epoch(model: nn.Module, x_data: torch.Tensor, edge_index: torch.Tensor, 
                y_target: torch.Tensor, optimizer: torch.optim.Optimizer, criterion: nn.Module) -> float:
    """
    Executes a single structural MLOps training loop iteration.
    """
    model.train()
    optimizer.zero_grad()
    
    # Forward Pass
    predictions = model(x_data, edge_index)
    
    # Loss Calculation
    loss = criterion(predictions, y_target)
    
    # Backward Pass & Weights Optimization
    loss.backward()
    optimizer.step()
    
    return loss.item()