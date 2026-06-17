from src.grid_graph import SpatialGridGraphBuilder

def run_graph_test():
    builder = SpatialGridGraphBuilder()

    # Mock geographic coordinates simulating a small neighborhood center in India
    # Let's say center point is roughly around 30.15 Lat, 74.94 Lon (Bathinda region)
    mock_transformers = [
        {"id": "trans_0", "lat": 30.1500, "lon": 74.9400}
    ]

    mock_rooftops = [
        {"id": "roof_0", "lat": 30.1504, "lon": 74.9402, "area_m2": 120.0}, # Nearby (~50m)
        {"id": "roof_1", "lat": 30.1508, "lon": 74.9405, "area_m2": 85.0},  # Nearby (~100m)
        {"id": "roof_2", "lat": 30.1650, "lon": 74.9550, "area_m2": 200.0}  # Far away (> 1km)
    ]

    # Load entities into structural memory
    builder.add_grid_nodes(mock_transformers, node_type="transformer")
    builder.add_grid_nodes(mock_rooftops, node_type="rooftop")

    # Connect grid within a 150-meter cable operational threshold
    builder.connect_topology_by_distance(max_distance_meters=150.0)

    # Export mathematical format
    edge_index, mapping = builder.export_coo_edge_index()

    print("--- TOPOLOGY VERIFICATION METRICS ---")
    print(f"Total Nodes Ingested: {len(builder.G.nodes())}")
    print(f"Active Electrical Connections (Edges): {len(builder.G.edges())}")
    print(f"Node Mapping Registry: {mapping}")
    print(f"PyTorch Geometric Edge Index (COO Format):\n {edge_index}")
    print(f"Successfully filtered isolated nodes (roof_2 far distance edge check): {'roof_2' not in builder.G['trans_0']}")

if __name__ == "__main__":
    run_graph_test()