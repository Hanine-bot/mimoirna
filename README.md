# Stable Meta-Analysis Project

This project combines two workflows in one app:
- `Direct effect-size mode` for datasets that already contain `es`, `lci`, `hci`, and an effect type column.
- `Abstract mode` for datasets that contain `title` and `abstract`, or `abstract_text`.

## Highlights
- One interface for direct effect-size analysis and title/abstract screening.
- Large direct datasets are cleaned in chunks to reduce memory pressure.
- Dataset preview before execution, including usable-row counts in direct mode.
- Abstract screening supports either topic keywords or a manual PICO configuration.
- Ranked study selection with confidence scores and extraction confidence.
- Safe fallback behavior when Ollama is unavailable, so the app can continue with rule-based extraction.
- Output files are written to disk instead of keeping large DataFrames inside the UI state.

## Run The App
```bash
streamlit run app.py
```

## CLI Examples
### Direct effect-size mode
```bash
python orchestrator.py --dataset PMC_database.csv --effect-size-dataset --max-studies 300 --output-dir outputs
```

### Abstract mode with topic keywords
```bash
python orchestrator.py --dataset your_titles_abstracts.csv --topic-terms "heart failure,liver function" --max-studies 50 --output-dir outputs
```

### Abstract mode with PICO
```bash
python orchestrator.py --dataset your_titles_abstracts.csv --pico pico_config.example.json --max-studies 50 --decision-filter include+uncertain --output-dir outputs
```

## Notes
- If the dataset contains only `abstract_text`, the loader maps it automatically to `Abstract`.
- If `langchain_ollama` or the Ollama service is unavailable, the pipeline continues with rule-based extraction instead of blocking.
- Start with a small number such as `50` or `100` studies when testing abstract mode.
