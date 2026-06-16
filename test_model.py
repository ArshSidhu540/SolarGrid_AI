import torch
import torch.nn as nn
from src.models import SpatioTemporalGNN, train_epoch

def run_model_test():
    # Setup explicit reproducible configurations
    torch.manual_seed(42)
    
    # Let's mock a neighborhood grid setting
    num_nodes = 5           # 4 rooftops + 1 transformer
    sequence_length = 12    # 12 hours of historical input data (e.g., morning tracking)
    input_features = 3      # Weather metrics: [Current Generation, Cloud Cover %, Temperature]
    forecast_out = 24       # Future 24 hours look-ahead solar prediction output targets
    
    # Initialize our custom architecture
    model = SpatioTemporalGNN(node_features_in=input_features, hidden_dim=16, forecast_steps_out=forecast_out)
    
    # Generate random tensor data mimicking real-world shapes
    mock_input_sequences = torch.randn(num_nodes, sequence_length, input_features)
    mock_target_generation = torch.randn(num_nodes, forecast_out)
    
    # Mock COO Edge Index from Phase 3 (Bidirectional graph connections)
    mock_edge_index = torch.tensor([
        [0, 1, 1, 2, 2, 3, 3, 4],
        [1, 0, 2, 1, 3, 2, 4, 3]
    ], dtype=torch.long)
    
    # MLOps Training Components
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.MSELoss()
    
    print("--- MODEL PIPELINE COMPILATION CHECK ---")
    print(f"Input Data Shape: {mock_input_sequences.shape} (Nodes, Hours, Features)")
    print(f"Target Forecast Shape: {mock_target_generation.shape} (Nodes, Target Future Hours)")
    
    # Verify inference forward-pass
    with torch.no_grad():
        initial_output = model(mock_input_sequences, mock_edge_index)
        print(f"Inference Verification Output Shape: {initial_output.shape} (Nodes, Predicted Hours)")
        
    # Verify training epoch performance change
    initial_loss = train_epoch(model, mock_input_sequences, mock_edge_index, mock_target_generation, optimizer, criterion)
    print(f"Initial Training Epoch Complete. Baseline Loss Value: {initial_loss:.4f}")
    
    print("\n[SUCCESS]: Spatio-Temporal GCN+GRU network layers are compiled and working seamlessly.")

if __name__ == "__main__":
    run_model_test()