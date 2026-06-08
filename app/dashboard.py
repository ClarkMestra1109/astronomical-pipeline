import streamlit as st
import pandas as pd
from pathlib import Path
import plotly.express as px

DATA_DIR = Path("data")

st.title("Astronomical Data Processing")
st.markdown("## Astronomical Pipeline")

tab1, tab2, tab3 = st.tabs([
    "MapReduce Ranking",
    " Similarity Search", 
    " Survey Clustering",
])

with tab1:
    st.markdown("Ranking Del MapReduce")
    mr_df = pd.read_parquet(DATA_DIR / "mapreduce_result.parquet")
    mr_df = mr_df.sort_values("total_obs", ascending=False).reset_index(drop=True)
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total tiles", len(mr_df))
    col2.metric("Total observaciones", int(mr_df["total_obs"].sum()))
    col3.metric("Tile más observado", mr_df.iloc[0]["tile_id"])
    col4.metric("Particiones procesadas", 5)

    col_tabla, col_grafica = st.columns([1, 1.5])

    with col_tabla:
        st.markdown("#### Top 20 tiles más observados")
        st.dataframe(
            mr_df.head(20).rename(columns={
                "tile_id": "Tile ID",
                "total_obs": "Observaciones"
            }),
            hide_index=True,
            use_container_width=True
        )

    with col_grafica:
        st.markdown("#### Ranking por frecuencia de observación")
        fig_bar = px.bar(
            mr_df.head(20),
            x="tile_id",
            y="total_obs",
            labels={"tile_id": "Tile ID", "total_obs": "Total observaciones"},
            title="Top 20 tiles más observados (MapReduce output)"
        )
        fig_bar.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig_bar, use_container_width=True)


with tab2:
    st.markdown("## Búsqueda de vecinos similares")

    fv_df  = pd.read_parquet(DATA_DIR / "feature_vectors.parquet")
    nns_df = pd.read_parquet(DATA_DIR / "nns_results.parquet")

    tile_ids = sorted(fv_df["tile_id"].tolist())
    selected_tile = st.selectbox("Selecciona un tile:", tile_ids)

    tile_row = fv_df[fv_df["tile_id"] == selected_tile].iloc[0]

    FEATURE_COLS = ["total_obs", "avg_exposure_ms", "optical_fraction", "radio_fraction", "avg_visits_per_night"]

    st.markdown(f"#### Feature vector de `{selected_tile}`")
    fv_display = pd.DataFrame({
        "Feature": FEATURE_COLS,
        "Valor": [round(tile_row[c], 4) for c in FEATURE_COLS],
    })
    st.dataframe(fv_display, hide_index=True, use_container_width=True)

    st.markdown(f"#### 5 vecinos más similares a `{selected_tile}`")
    neighbors = nns_df[nns_df["query_tile_id"] == selected_tile].sort_values("rank")
    st.dataframe(
        neighbors[["rank", "neighbor_tile_id", "similarity"]].rename(columns={
            "rank": "Posición",
            "neighbor_tile_id": "Tile vecino",
            "similarity": "Similitud"
        }),
        hide_index=True,
        use_container_width=True
    )

    st.markdown(f"#### Comparación de features: `{selected_tile}` vs sus vecinos")

    neighbor_ids = neighbors["neighbor_tile_id"].tolist()
    compare_ids  = [selected_tile] + neighbor_ids
    compare_df   = fv_df[fv_df["tile_id"].isin(compare_ids)].copy()

    melted = compare_df.melt(
        id_vars="tile_id",
        value_vars=FEATURE_COLS,
        var_name="feature",
        value_name="valor"
    )

    fig_compare = px.bar(
        melted,
        x="feature",
        y="valor",
        color="tile_id",
        barmode="group",
        labels={
            "feature": "Feature",
            "valor": "Valor",
            "tile_id": "Tile"
        },
        title="Perfil de features: tile seleccionado vs vecinos"
    )
    st.plotly_chart(fig_compare, use_container_width=True)



with tab3:
    st.write("Analisis de los datos")
    st.markdown("## ¿Los tiles más observados son similares entre sí?")

    mr_df  = pd.read_parquet(DATA_DIR / "mapreduce_result.parquet")
    fv_df  = pd.read_parquet(DATA_DIR / "feature_vectors.parquet")

    from sklearn.metrics.pairwise import cosine_similarity
    from sklearn.preprocessing import normalize as sk_normalize
    import numpy as np

    top10_ids = mr_df.sort_values("total_obs", ascending=False).head(10)["tile_id"].tolist()
    top10_fv  = fv_df[fv_df["tile_id"].isin(top10_ids)].set_index("tile_id").loc[top10_ids]

    FEATURE_COLS = ["total_obs", "avg_exposure_ms", "optical_fraction", "radio_fraction", "avg_visits_per_night"]

    X = sk_normalize(top10_fv[FEATURE_COLS].values.astype(float), norm="l2")
    sim_matrix = cosine_similarity(X)

    rows = []
    for i, tid in enumerate(top10_ids):
        sims = [sim_matrix[i][j] for j in range(10) if i != j]
        tile_obs = int(mr_df[mr_df["tile_id"] == tid]["total_obs"].values[0])
        rows.append({
            "tile_id": tid,
            "total_obs": tile_obs,
            "avg_sim": round(float(np.mean(sims)), 4),
        })

    analysis_df = pd.DataFrame(rows)

    col_izq, col_der = st.columns(2)

    with col_izq:
        st.markdown("#### Scatter — Observaciones vs similitud intra-top10")
        fig_scatter = px.scatter(
            analysis_df,
            x="total_obs",
            y="avg_sim",
            text="tile_id",
            size="total_obs",
            labels={
                "total_obs": "Total observaciones",
                "avg_sim": "Similitud promedio con el grupo"
            }
        )
        fig_scatter.update_traces(textposition="top center")
        st.plotly_chart(fig_scatter, use_container_width=True)

    with col_der:
        st.markdown("#### Heatmap de similitud entre el top-10")
        fig_heat = px.imshow(
            sim_matrix,
            x=top10_ids,
            y=top10_ids,
            color_continuous_scale="Blues",
            zmin=0, zmax=1,
            labels=dict(color="Similitud")
        )
        fig_heat.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig_heat, use_container_width=True)

    st.markdown("#### Conclusión")
    avg_global = analysis_df["avg_sim"].mean()
    st.info(
        f"La similitud coseno promedio entre los 10 tiles más observados es **{avg_global:.3f}**. "
        f"{'Esto indica perfiles muy homogéneos — el survey concentra esfuerzo en regiones con características instrumentales similares.' if avg_global > 0.85 else 'Esto indica que los tiles más observados no comparten el mismo perfil instrumental — el survey cubre regiones con estrategias distintas, lo que sugiere un diseño de cobertura multi-instrumento deliberado.'}"
    )


# comando para correr el dashboard : streamlit run app/dashboard.py