# Astronomical Data Processing Pipeline
**Lógica y Representación 3 — Group 6**

## What we built and why

We built a two-engine analysis pipeline over a synthetic telescope observation dataset
of 50,000 records and 1,080 distinct sky tiles. The MapReduce engine partitions the
nightly tile-transition graph into 5 parallel fragments to rank the most frequently
observed tiles across the sky. The Nearest Neighbor Search engine represents each tile
as a 5-dimensional feature vector and uses an approximate cosine similarity index to
find observationally similar tiles without brute-force comparison. MapReduce and NNS
are a natural fit here because the domain generates massive, parallelizable edge data
(tile transitions) and requires fast similarity queries over thousands of entities —
exactly the problems these two paradigms solve.

## How to run it

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Generate the dataset**
```bash
python generator/tile_generator.py
```

**3. Launch the data server (Terminal 1)**
```bash
uvicorn generator.stream_server:app --reload --port 8000
```

**4. Launch the dashboard (Terminal 2)**
```bash
streamlit run app/dashboard.py
```

Open your browser at `http://localhost:8501`

## What we found

## What we found

Running the similarity analysis on our actual data revealed that the top-10 most 
observed tiles have an average cosine similarity of 1.000 among themselves, forming 
a perfectly tight cluster in the feature space. This indicates that the most frequently 
observed tiles share identical observational profiles — same optical/radio instrument 
balance and exposure times — confirming they belong to the same long-running systematic 
survey program. This is a direct consequence of the survey strategy: the telescope 
repeatedly targets the same high-priority regions under identical instrumental conditions, 
maximizing data consistency for the survey's scientific goals.

## Project structure

astronomical_pipeline/
├── data/                        # Generated datasets (Parquet format)
│   ├── tiles.parquet            # 1,080 unique sky tiles
│   ├── observations.parquet     # 50,000 observation records
│   ├── edges.parquet            # 49,635 tile-transition edge records
│   └── partitions/              # 5 partition files (10,000 records each)
├── generator/
│   ├── tile_generator.py        # Synthetic data generator
│   └── stream_server.py         # Live FastAPI data server
├── pipeline/
│   ├── mapreduce.py             # Component A — parallel MapReduce
│   ├── feature_vectors.py       # Feature engineering for NNS
│   └── nns.py                   # Component B — approximate k-NN
├── app/
│   └── dashboard.py             # Component C — Streamlit dashboard
└── requirements.txt