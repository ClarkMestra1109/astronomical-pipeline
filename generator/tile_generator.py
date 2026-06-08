import numpy as np
import pandas as pd
from faker import Faker
import random
import os
import uuid
from datetime import datetime, timedelta

fake = Faker()
random.seed(42)
np.random.seed(42)

# ─── 1. GRILLA DE TILES ───────────────────────────────────────────────────────
# Divide el cielo en coordenadas RA (0-360°) y Dec (-90 a 90°)
# Con pasos de 12° en RA y 5° en Dec → 1080 tiles únicos

ra_steps  = np.arange(0, 360, 12)
dec_steps = np.arange(-90, 90, 5)

tiles = []
for ra in ra_steps:
    for dec in dec_steps:
        tile_id = f"T{int(ra):03d}{int(dec+90):03d}"
        tiles.append({
            "tile_id": tile_id,
            "ra":      round(float(ra), 2),
            "dec":     round(float(dec), 2)
        })

tiles_df = pd.DataFrame(tiles)
print(f"Tiles generados: {len(tiles_df)}")

# ─── 2. OBSERVACIONES — 50,000 registros ──────────────────────────────────────
# Extiende el dataset base de la Unidad 2
# Campos originales: obs_id, timestamp, ra, dec, flux, instrument
# Campos nuevos: tile_id, exposure_ms, night, partition

instruments = ["optical", "radio"]

# 80 tiles populares simulan surveys de largo plazo
popular_tiles = tiles_df["tile_id"].sample(80, random_state=42).tolist()

start_date = datetime(2024, 1, 1)
records = []

for i in range(50000):
    # Elegir tile — 70% popular, 30% aleatorio
    if random.random() < 0.70:
        tile_id = random.choice(popular_tiles)
    else:
        tile_id = tiles_df["tile_id"].sample(1).values[0]

    tile_row   = tiles_df[tiles_df["tile_id"] == tile_id].iloc[0]
    instrument = random.choices(instruments, weights=[0.65, 0.35])[0]
    flux       = round(abs(np.random.normal(2.5, 1.2)), 4)   # brillo medido
    exposure   = int(np.random.normal(3500, 800))
    exposure   = max(500, min(exposure, 8000))
    timestamp  = start_date + timedelta(
                     days=random.randint(0, 364),
                     hours=random.randint(0, 7),
                     minutes=random.randint(0, 59)
                 )
    night      = (timestamp - start_date).days + 1
    partition  = (i % 5) + 1   # 5 particiones balanceadas

    records.append({
        "obs_id":      str(uuid.uuid4()),
        "timestamp":   timestamp,
        "ra":          tile_row["ra"],
        "dec":         tile_row["dec"],
        "flux":        flux,
        "instrument":  instrument,
        "tile_id":     tile_id,
        "exposure_ms": exposure,
        "night":       night,
        "partition":   partition
    })

observations_df = pd.DataFrame(records)
print(f"Observaciones generadas: {len(observations_df)}")
print(f"Tiles únicos observados: {observations_df['tile_id'].nunique()}")
print(f"Distribución por partición:\n{observations_df['partition'].value_counts().sort_index()}")

# ─── 3. EDGE RECORDS — grafo de transiciones (Unidad 3) ───────────────────────
# Cada vez que el telescopio pasa de un tile a otro en la misma noche
# eso es un "edge" en el grafo de observaciones
# Estos son los que usa MapReduce

edges = []
grouped = observations_df.sort_values("timestamp").groupby("night")

for night, group in grouped:
    tile_seq = group["tile_id"].tolist()
    for j in range(len(tile_seq) - 1):
        edges.append({
            "night":    night,
            "src":      tile_seq[j],
            "dst":      tile_seq[j + 1],
            "partition": (night % 5) + 1
        })

edges_df = pd.DataFrame(edges)
print(f"Edge records generados: {len(edges_df)}")

# ─── 4. GUARDAR ARCHIVOS ──────────────────────────────────────────────────────
os.makedirs("data/partitions", exist_ok=True)

# Catálogo de tiles
tiles_df.to_parquet("data/tiles.parquet", index=False)

# Dataset completo de observaciones
observations_df.to_parquet("data/observations.parquet", index=False)

# 5 archivos de partición separados (requerimiento del enunciado)
for p in range(1, 6):
    part = observations_df[observations_df["partition"] == p]
    part.to_parquet(f"data/partitions/partition_{p}.parquet", index=False)
    print(f"  partition_{p}.parquet → {len(part)} registros")

# Edge records completos
edges_df.to_parquet("data/edges.parquet", index=False)

print("\nArchivos guardados:")
print("  data/tiles.parquet")
print("  data/observations.parquet")
print("  data/edges.parquet")
print("  data/partitions/partition_1..5.parquet")