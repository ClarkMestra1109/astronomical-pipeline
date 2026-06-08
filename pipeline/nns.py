import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize
from pathlib import Path
import pickle

DATA_DIR = Path("data")

FEATURE_VECTORS_PATH = DATA_DIR / "feature_vectors.parquet"
NNS_RESULTS_PATH = DATA_DIR / "nns_results.parquet"
INDEX_PATH = DATA_DIR / "nns_index.pkl"

FEATURE_COLS = [
    "total_obs",
    "avg_exposure_ms",
    "optical_fraction",
    "radio_fraction",
    "avg_visits_per_night",
]


def load_feature_vectors():
    if not FEATURE_VECTORS_PATH.exists():
        raise FileNotFoundError(
            f"No se encontró {FEATURE_VECTORS_PATH}. "
            "Primero debe ejecutarse feature_vectors.py."
        )

    df = pd.read_parquet(FEATURE_VECTORS_PATH)

    print(f"Se cargaron {len(df)} tiles correctamente.")

    return df


def build_index(df):
    X = df[FEATURE_COLS].astype(float).values

    X_normalized = normalize(X, norm="l2")

    index = NearestNeighbors(
    n_neighbors=6,
    metric="cosine",
    algorithm="brute"
    )

    index.fit(X_normalized)

    print(f"Índice de similitud construido para {len(df)} tiles.")

    return index, X_normalized


def query(tile_id, df, index, X_normalized, k=5):
    if tile_id not in df["tile_id"].values:
        raise ValueError(f"El tile '{tile_id}' no existe.")

    row_idx = df.index[df["tile_id"] == tile_id][0]
    query_vector = X_normalized[row_idx].reshape(1, -1)

    distances, indices = index.kneighbors(query_vector, n_neighbors=k + 1)

    neighbors = []
    for distance, idx in zip(distances[0], indices[0]):
        neighbor_id = df.iloc[idx]["tile_id"]
        if neighbor_id == tile_id:
            continue
        similarity = round(1 - float(distance), 4)
        neighbors.append({"tile_id": neighbor_id, "similarity": similarity})

    return neighbors[:k]


def precompute_all_neighbors(df, index, X_normalized):
    print(f"Calculando vecinos para {len(df)} tiles...")

    rows = []

    for tile_id in df["tile_id"]:

        neighbors = query(
            tile_id,
            df,
            index,
            X_normalized,  
        )

        for rank, neighbor in enumerate(neighbors, start=1):

            rows.append({
                "query_tile_id": tile_id,
                "neighbor_tile_id": neighbor["tile_id"],
                "rank": rank,
                "similarity": neighbor["similarity"]
            })

    results_df = pd.DataFrame(rows)

    results_df.to_parquet(
        NNS_RESULTS_PATH,
        index=False
    )

    print(
        f"Resultados guardados correctamente "
        f"({len(results_df)} registros)."
    )

    return results_df


def save_index(index, X_normalized):
    with open(INDEX_PATH, "wb") as file:

        pickle.dump(
            {
                "index": index,
                "X_normalized": X_normalized
            },
            file
        )

    print("Índice guardado correctamente.")


def load_index():
    with open(INDEX_PATH, "rb") as file:

        data = pickle.load(file)

    return data["index"], data["X_normalized"]


if __name__ == "__main__":

    print("Iniciando búsqueda de similitud...\n")

    df = load_feature_vectors()

    index, X_normalized = build_index(df)

    save_index(
        index,
        X_normalized
    )

    precompute_all_neighbors(
        df,
        index,
        X_normalized
    )

    sample_tile = df["tile_id"].iloc[0]

    print(f"\nEjemplo de búsqueda para {sample_tile}:\n")

    neighbors = query(
        sample_tile,
        df,
        index,
        X_normalized,
        k=5
    )

    for neighbor in neighbors:

        print(
            f"- {neighbor['tile_id']} "
            f"(similitud: {neighbor['similarity']})"
        )

    print(
        "\nProceso finalizado. "
        "El dashboard ya puede utilizar estos resultados."
    )