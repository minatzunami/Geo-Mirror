import geopandas as gpd
import matplotlib.pyplot as plt
from shapely.geometry import Point
from matplotlib import ticker
from matplotlib.ticker import MaxNLocator


class Visualizer:
    def __init__(self, geo_df):
        self.geo_df = geo_df.to_crs(epsg=4326)

    def view_building_coord(self, long, lat, output_path="building_coord.png"):
        click_point = Point(long, lat)
        matched = self.geo_df[self.geo_df.contains(click_point)]
        if not matched.empty:
            ax=matched.plot()
            ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.4f'))
            ax.xaxis.set_major_locator(MaxNLocator(5))
            plt.savefig(output_path)
            plt.close()
            print("Building found and saved.")
        else:
            print("No building found at that location.")

    def view_building_id(self, id, output_path="building_id.png"):
        matched = self.geo_df[self.geo_df["unique_id"] == id]
        if not matched.empty:
            ax = matched.plot()
            ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.4f'))
            ax.xaxis.set_major_locator(MaxNLocator(5))
            plt.savefig(output_path)
            plt.close()
            print("Building found and saved.")
        else:
            print("No building found.")

    def visualize_all(self, output_path="all_buildings.png"):
        ax=self.geo_df.plot()
        ax.ticklabel_format(style='plain', axis='x')
        plt.savefig(output_path)
        plt.close()