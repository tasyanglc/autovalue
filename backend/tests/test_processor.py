import unittest
from unittest.mock import patch

import numpy as np

from app import processor


class ConstantPipeline:
    def predict(self, frame):
        return np.full(len(frame), 15_420.5)


def model_bundle():
    columns = processor.SIMULATION_FEATURES + ["state", "lat", "long"]
    numeric = {
        "car_age", "odometer", "image_count", "delivery_available",
        "odometer_broken", "odometer_rolled_over", "lat", "long",
    }
    return {
        "pipeline": ConstantPipeline(),
        "columns": columns,
        "num_cols": sorted(numeric),
        "medians": {column: 0 for column in numeric},
        "options": {column: ["unknown"] for column in columns if column not in numeric},
        "mae": 1_325,
    }


class ProcessorTests(unittest.TestCase):
    def test_metadata_uses_sorted_dataset_options(self):
        metadata = processor.get_metadata()

        self.assertEqual(metadata["manufacturers"], sorted(metadata["manufacturers"]))
        self.assertEqual(metadata["states"], sorted(metadata["states"]))
        self.assertIn("models_by_manufacturer", metadata)
        self.assertIn("condition", metadata["categorical_options"])

    def test_market_filters_and_simulation_curves(self):
        market = processor.get_market_overview(
            manufacturer="toyota", state="ca", min_year=2015, max_year=2024
        )
        self.assertTrue(all(item["state"] == "ca" for item in market["state_summary"]))
        self.assertGreater(market["kpis"]["total_clean_listings"], 0)

        with patch.object(processor, "_load_bundle", return_value=model_bundle()):
            result = processor.simulate({
                "manufacturer": "toyota",
                "model": "camry",
                "year": 2019,
                "odometer": 55_000,
                "condition": "good",
                "cylinders": "4 cylinders",
                "fuel": "gas",
                "title_status": "clean",
                "transmission": "automatic",
                "drive": "fwd",
                "type": "sedan",
                "paint_color": "silver",
                "seller_type": "dealer",
                "image_count": 10,
                "delivery_available": 0,
                "odometer_broken": 0,
                "odometer_rolled_over": 0,
            })

        self.assertEqual(result["valuation"]["estimated_price"], 15_420.5)
        self.assertEqual(len(result["simulation_curves"]["age_depreciation"]), 16)
        self.assertEqual(len(result["simulation_curves"]["odometer_sensitivity"]), 11)
        self.assertTrue(result["market_recommendations"]["available"])
        self.assertLessEqual(len(result["market_recommendations"]["listings"]), 10)
        listing_keys = {
            (item["state"], item["year"], item["odometer"], item["actual_price"])
            for item in result["market_recommendations"]["listings"]
        }
        self.assertEqual(len(listing_keys), len(result["market_recommendations"]["listings"]))


if __name__ == "__main__":
    unittest.main()
