import numpy as np
from src.segmentation import RooftopSegmentationPipeline

def run_mock_test():
    pipeline = RooftopSegmentationPipeline()
    
    # Let's mock a square rooftop with pixel vertices tracking 0 to 40 pixels
    # A 40x40 pixel perfect square = 1600 pixel area
    mock_square_roof = np.array([
        [0, 0],
        [40, 0],
        [40, 40],
        [0, 40]
    ])
    
    # Assume 1 pixel = 0.5 meters (High-res imagery scale)
    scale_factor = 0.5 
    
    pixel_area = pipeline.calculate_polygon_pixel_area(mock_square_roof)
    physical_area = pixel_area * (scale_factor ** 2)
    solar = pipeline.estimate_solar_potential(physical_area)
    
    print("--- PIPELINE VERIFICATION METRICS ---")
    print(f"Calculated Pixel Area: {pixel_area} px")
    print(f"Physical Scaled Area (GSD = {scale_factor}m/px): {physical_area} m²")
    print(f"Calculated Solar Generation: {solar['annual_generation_kwh']} kWh/year")

if __name__ == "__main__":
    run_mock_test()