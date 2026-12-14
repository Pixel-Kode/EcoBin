# Real-World Own Photos (`data/own_photos/`)

Place 50–100 photos you took yourself (on desks, floors, tables, outdoors, in different lighting) into the matching class subfolder below:

- `cardboard/`
- `glass/`
- `metal/`
- `paper/`
- `plastic/`
- `trash/`

Supported extensions: `.jpg`, `.jpeg`, `.png`, `.webp`.

Once you add photos here, re-run:

```bash
python ml/evaluate.py
```

The evaluation script checks this folder separately and records the **real-world domain-shift metrics** in `reports/results.json` (which automatically appear in the **Model & Results** tab of the web app).
