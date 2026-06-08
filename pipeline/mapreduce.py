import requests
import pandas as pd
from concurrent.futures import ThreadPoolExecutor

def fetch_partition(partition_number):
    url = f"http://127.0.0.1:8000/edges?partition={partition_number}&limit=99999"
    response = requests.get(url)
    return response.json()["records"]
def map_function(partition_number):
    edges = fetch_partition(partition_number)
    resultado = []
    for edge in edges:
        resultado.append((edge["src"], 1))
        resultado.append((edge["dst"], 1))
    return resultado
def reduce_function(mapped_results):
    conteos = {}
    for lista in mapped_results:
        for tile_id, valor in lista:
            if tile_id not in conteos:
                conteos[tile_id] = 0
            conteos[tile_id] += valor
    return conteos
if __name__ == "__main__":
    print("Iniciando MapReduce...")

    # Paso 1: Fetch paralelo de las 5 particiones
    with ThreadPoolExecutor(max_workers=5) as executor:
        mapped_results = list(executor.map(map_function, [1, 2, 3, 4, 5]))

    print("Fetch y Map completados.")

    # Paso 2: Reduce
    conteos = reduce_function(mapped_results)

    print("Reduce completado.")

    # Paso 3: Convertir a DataFrame y ordenar
    df = pd.DataFrame(
        list(conteos.items()),
        columns=["tile_id", "total_obs"]
    )
    df = df.sort_values("total_obs", ascending=False).reset_index(drop=True)

    # Paso 4: Guardar
    df.to_parquet("data/mapreduce_result.parquet", index=False)

    print(f"Listo. {len(df)} tiles procesados.")
    print(df.head(10))