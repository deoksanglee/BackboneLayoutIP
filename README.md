
## 1. Run

### Generate Layout
python main.py \
  --input_file input.json \
  --filter_ratio 10 \
  --our_method True

### Generate Layout + Evaluation
python main.py \
  --input_file input.json \
  --filter_ratio 10 \
  --our_method True \
  --evaluate True


## 2. Arguments

| Argument | Description |
|----------|-------------|
| --input_file | Path to input JSON |
| --filter_ratio | Percentage of low-frequency variants to ignore (e.g. 10 = use top 90%) |
| --our_method | Use backbone-based layout (True / False) |
| --evaluate | Run evaluation (True / False) |


## 3. Output

After running:

- layout.json → generated layout
- evaluation_result.json → (optional) evaluation results


## 4. Example

python main.py --input_file demo.json --filter_ratio 20 --our_method True --evaluate True
