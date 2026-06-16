import math
import networkx as np
import networkx as nx
import pandas as pd

class SpatialGridGraphBuilder:
    def __init__(self, earth_radius_km: float = 6371.0):
        """
        Initializes the spatial graph builder.
        Uses NetworkX to construct neighborhood electrical topologies.
        """
        self.G = nx.Graph()
        self.R = earth_radius_km

    def haversine_distance_meters(self, lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """
        Computes the great-circle distance between two geographic points in meters.
        Essential for setting realistic physical constraints on localized grid networks.
        """
        # Convert degrees to radians
        phi1, phi2 = math.radians(lat1), math.radians(lat2)
        delta_phi = math.radians(lat2 - lat1)
        delta_lambda = math.radians(lon2 - lon1)

        a = (math.sin(delta_phi / 2.0) ** 2 +
             math.cos(phi1) * math.cos(phi2) * (math.sin(delta_lambda / 2.0) ** 2))
        
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
        return self.R * c * 1000.0  # Convert kilometers to meters

    def add_grid_nodes(self, nodes_data: list, node_type: str = "rooftop"):
        """
        Populates the graph with specialized nodes.
        nodes_data: List of dictionaries containing 'id', 'lat', 'lon', and attributes
        node_type: 'rooftop' (prosumers) or 'transformer' (substations)
        """
        for node in nodes_data:
            node_id = node["id"]
            # Extract attributes dynamically, dropping the ID string itself
            attrs = {k: v for k, v in node.items() if k != "id"}
            attrs["type"] = node_type
            
            self.G.add_node(node_id, **attrs)

    def connect_topology_by_distance(self, max_distance_meters: float = 150.0):
        """
        Connects rooftops to their nearest local transformer based on proximity.
        Ensures nodes do not connect across unfeasible distances.
        """
        nodes = self.G.nodes(data=True)
        rooftops = [n for n, attr in nodes if attr["type"] == "rooftop"]
        transformers = [n for n, attr in nodes if attr["type"] == "transformer"]

        for roof in rooftops:
            roof_lat = self.G.nodes[roof]["lat"]
            roof_lon = self.G.nodes[roof]["lon"]
            
            closest_transformer = None
            min_dist = float("inf")

            for trans in transformers:
                trans_lat = self.G.nodes[trans]["lat"]
                trans_lon = self.G.nodes[trans]["lon"]
                
                dist = self.haversine_distance_meters(roof_lat, roof_lon, trans_lat, trans_lon)
                
                if dist < min_dist and dist <= max_distance_meters:
                    min_dist = dist
                    closest_transformer = trans

            # If a valid nearby grid connection point exists, forge the edge
            if closest_transformer is not None:
                self.G.add_edge(roof, closest_transformer, weight=round(min_dist, 2))

    def export_coo_edge_index(self) -> tuple:
        """
        Converts the NetworkX structural graph edges into an MLOps production-ready 
        COO Edge Index format for PyTorch Geometric GNN models.
        Returns: (edge_index_list, node_mapping_dict)
        """
        node_list = list(self.G.nodes())
        # Map alphanumeric strings (e.g., 'roof_0') to pure zero-indexed integers for PyTorch tensors
        node_mapping = {node: idx for idx, node in enumerate(node_list)}
        
        source_nodes = []
        target_nodes = []

        for u, v in self.G.edges():
            source_nodes.append(node_mapping[u])
            target_nodes.append(node_mapping[v])
            # Since the physical power line is bi-directional (undirected graph), add reciprocal edge
            source_nodes.append(node_mapping[v])
            target_nodes.append(node_mapping[u])

        edge_index = [source_nodes, target_nodes]
        return edge_index, node_mapping