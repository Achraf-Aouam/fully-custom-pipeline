# `confidence_v2/data/` — dataset placeholder

The raw and labeled datasets used by the confidence-modeling experiments are
**not included** in this public repository. They were derived from private
source documents and cannot be redistributed.

Only the data-preparation **code** is kept here so the methodology is fully
reproducible on your own data:

| File | Purpose |
|------|---------|
| `initial_dataset_creator.py` | Build the initial extraction dataset by running the pipeline over a document corpus and collecting per-field predictions. |
| `enrich_labeled_data.py` | Join model predictions with ground-truth labels and compute correctness flags. |
| `data_formating.py` | Reshape the enriched records into the flat feature table consumed by the XGBoost / MLP training notebooks. |

## Expected layout (recreate locally)

To re-run the experiments, place your own data here following this structure:

```
data/
├── kie_payload_messages/      # one folder per document; OCR/markdown payload text per page
│   └── <corpus>/<doc_id>/<page>.txt
├── <corpus>_GT/               # ground-truth JSON, one file per document
│   └── <doc_id>.json
├── labeled_data.json          # produced by initial_dataset_creator.py
└── labeled_data_enriched.json # produced by enrich_labeled_data.py
```

Each `*_GT/<doc_id>.json` file maps the field names defined by the relevant
preset (see `configs/presets/`) to their correct values. The corpus names are
arbitrary labels for whichever document sets you use.

No sample documents are shipped; substitute any document collection you have
the right to process.
