from fastapi import FastAPI, Query
import pandas as pd
import numpy as np
import random
import uuid
from datetime import datetime, timedelta
import asyncio

app = FastAPI(title="Telescope Stream Server")

# ─── CARGAR DATOS BASE ────────────────────────────────────────────────────────
tiles_df        = pd.read_parquet("data/tiles.parquet")
observations_df = pd.read_parquet("data/observations.parquet")
edges_df        = pd.read_parquet("data/edges.parquet")

popular_tiles = tiles_df["tile_id"].sample(80, random_state=42).tolist()
instruments   = ["optical", "radio"]

def generate_observation():
    """Genera una observación nueva en tiempo real"""
    if random.random() < 0.70:
        tile_id = random.choice(popular_tiles)
    else:
        tile_id = tiles_df["tile_id"].sample(1).values[0]

    tile_row   = tiles_df[tiles_df["tile_id"] == tile_id].iloc[0]
    instrument = random.choices(instruments, weights=[0.65, 0.35])[0]
    flux       = round(abs(np.random.normal(2.5, 1.2)), 4)
    exposure   = int(np.clip(np.random.normal(3500, 800), 500, 8000))

    return {
        "obs_id":      str(uuid.uuid4()),
        "timestamp":   datetime.now().isoformat(),
        "tile_id":     tile_id,
        "ra":          float(tile_row["ra"]),
        "dec":         float(tile_row["dec"]),
        "flux":        flux,
        "instrument":  instrument,
        "exposure_ms": exposure
    }

# ─── ENDPOINTS ────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "server":   "Telescope Stream Server",
        "status":   "online",
        "endpoints": ["/tiles", "/observations", "/edges", "/stream", "/stats"]
    }

@app.get("/tiles")
def get_tiles():
    """Catálogo completo de tiles del cielo"""
    return tiles_df.to_dict(orient="records")

@app.get("/observations")
def get_observations(partition: int = Query(None, ge=1, le=5)):
    """Dataset de observaciones, opcionalmente filtrado por partición"""
    if partition:
        df = observations_df[observations_df["partition"] == partition]
    else:
        df = observations_df
    return {
        "total":   len(df),
        "records": df.head(1000).to_dict(orient="records")
    }

@app.get("/edges")
def get_edges(partition: int = Query(None, ge=1, le=5), limit: int = Query(None)):
    """Edge records del grafo de transiciones (Unidad 3)"""
    if partition:
        df = edges_df[edges_df["partition"] == partition]
    else:
        df = edges_df
    if limit:
        df = df.head(limit)
    return {
        "total":   len(df),
        "records": df.to_dict(orient="records")
    }

@app.get("/stream")
def stream_live(n: int = Query(10, ge=1, le=100)):
    """Emite n observaciones en tiempo real simulando el telescopio"""
    return {
        "timestamp":    datetime.now().isoformat(),
        "observations": [generate_observation() for _ in range(n)]
    }

@app.get("/stats")
def get_stats():
    """Estadísticas generales del dataset"""
    top10 = (observations_df.groupby("tile_id")
             .size()
             .reset_index(name="total_obs")
             .sort_values("total_obs", ascending=False)
             .head(10))
    return {
        "total_observations": len(observations_df),
        "total_tiles":        len(tiles_df),
        "total_edges":        len(edges_df),
        "partitions":         5,
        "top10_tiles":        top10.to_dict(orient="records")
    }