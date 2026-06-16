import cv2
import numpy as np
from ultralytics import YOLO

class RooftopSegmentationPipeline:
    def __init__(self, model_weights: str = "yolov8n-seg.pt"):
        """
        Initializes the segmentation pipeline using a YOLOv8 Instance Segmentation model.
        Using a pre-trained small model (yolov8n-seg) for prototyping/inference.
        """
        # In a real research scenario, you would fine-tune this model on overhead data (like WHU Building Dataset)
        self.model = YOLO(model_weights)

    def calculate_polygon_pixel_area(self, contour_points: np.ndarray) -> float:
        """
        Calculates the internal pixel area of a polygon using the Shoelace Formula (Green's Theorem).
        Contour points shape expected: (N, 2) representing x, y coordinates.
        """
        # cv2.contourArea uses the exact Shoelace formula under the hood
        return float(cv2.contourArea(contour_points.astype(np.float32)))

    def estimate_solar_potential(self, physical_area_m2: float, ghi_index: float = 1800.0) -> dict:
        """
        Estimates solar potential yield based on physical roof footprint.
        Formula: E = A * r * H * PR
        Assumptions:
            - Usable roof space factor = 70% (0.7)
            - Panel efficiency (r) = 20% (0.2)
            - Performance Ratio (PR) = 75% (0.75)
            - GHI Index (H) default = 1800 kWh/m^2/year (Standard baseline for India)
        """
        usable_area = physical_area_m2 * 0.70
        panel_efficiency = 0.20
        performance_ratio = 0.75
        
        annual_generation_kwh = usable_area * panel_efficiency * ghi_index * performance_ratio
        
        return {
            "usable_area_m2": round(usable_area, 2),
            "annual_generation_kwh": round(annual_generation_kwh, 2),
            "daily_average_kwh": round(annual_generation_kwh / 365.25, 2)
        }

    def process_satellite_image(self, image_path: str, scale_factor: float) -> list:
        """
        Runs segmentation model on an image and extracts geographic and electrical metrics for each roof.
        scale_factor: How many meters 1 pixel represents (GSD).
        """
        # Run model inference
        results = self.model(image_path)
        processed_rooftops = []

        # Parse individual instances
        for result in results:
            if result.masks is None:
                continue
                
            # Iterate over each individual detected polygon roof instance
            for i, mask in enumerate(result.masks.xy):
                # 'mask' is an array of shape (N, 2) with pixel coordinates tracing the boundary
                pixel_area = self.calculate_polygon_pixel_area(mask)
                
                # Transform pixel space to real-world metric space (Area metric scaling)
                physical_area_m2 = pixel_area * (scale_factor ** 2)
                
                # Run solar potential metrics calculations
                solar_metrics = self.estimate_solar_potential(physical_area_m2)
                
                # Format building metadata for grid graph ingestion in Phase 3
                building_data = {
                    "building_id": f"building_{i}",
                    "pixel_polygon": mask.tolist(),
                    "centroid_pixel": np.mean(mask, axis=0).tolist(),
                    "total_area_m2": round(physical_area_m2, 2),
                    **solar_metrics
                }
                processed_rooftops.append(building_data)
                
        return processed_rooftops

# Simple verification block to ensure module compilation works properly
if __name__ == "__main__":
    print("SolarGrid-AI Segmentation Pipeline initialized successfully!")
    pipeline = RooftopSegmentationPipeline()