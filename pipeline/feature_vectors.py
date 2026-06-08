import pandas as pd

def build_feature_vectors():
    print("Leyendo observaciones...")
    df = pd.read_parquet("data/observations.parquet")
    print(f"Total observaciones cargadas: {len(df)}")
    
    features = df.groupby("tile_id").apply(
        lambda g: pd.Series({
            "total_obs": len(g),
            "avg_exposure_ms": g["exposure_ms"].mean(),
            "optical_fraction": (g["instrument"] == "optical").mean(),
            "radio_fraction": (g["instrument"] == "radio").mean(),
            "avg_visits_per_night": g.groupby("night").size().mean()
        })
    ).reset_index()

    features.to_parquet("data/feature_vectors.parquet", index=False)
    print(f"Listo. {len(features)} tiles procesados.")
    print(features.head(5))

if __name__ == "__main__":
    build_feature_vectors()