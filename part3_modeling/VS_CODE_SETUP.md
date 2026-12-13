# Run Part 3 in VS Code

Open the repository folder in VS Code, then open **Terminal → New Terminal**.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-part3.txt
python -m unittest discover -s tests -p 'test_*.py' -v
```

Install the **Python** and **Jupyter** extensions from Microsoft. Select the `.venv`
interpreter, then open `part3_modeling/01_frozen_eval.ipynb` and choose the `.venv`
kernel.

The notebook currently uses a demo dataset to verify the workflow. When EMSCAD is
downloaded, replace the demo-loading cell with the real data-loading cell and keep
the target names `fraud_label` and `yearly_salary`.
