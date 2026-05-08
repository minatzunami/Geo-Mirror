import zipfile
import os
import geopandas as gpd
import matplotlib.pyplot as plt

class ShapeFileProcessor:
    def __init__(self, zip_path, extract_folder="extracted"):
        self.zip_path = zip_path
        self.extract_folder = extract_folder
        self.gdf = None

    def unzip(self):
        with zipfile.ZipFile(self.zip_path, 'r') as zip_ref:
            zip_ref.extractall(self.extract_folder)

    def load_shapefile(self):
        shp_files = []

        for root, _, files in os.walk(self.extract_folder):
            # Skip macOS metadata directories
            if "__MACOSX" in root:
                continue
            for file in files:
                # Skip macOS resource fork files (._*)
                if file.startswith("._"):
                    continue
                if file.endswith(".shp"):
                    shp_files.append(os.path.join(root, file))

        if not shp_files:
            raise FileNotFoundError("No .shp file found")

        if len(shp_files) > 1:
            print("Warning: Multiple shapefiles found. Loading the first one.")

        self.gdf = gpd.read_file(shp_files[0], encoding="ISO-8859-1")
        
        print("Loaded:", shp_files[0])
        return self.gdf

    def get_geometries(self):
        if self.gdf is None:
            raise ValueError("Shapefile not loaded")
        return self.gdf.geometry
