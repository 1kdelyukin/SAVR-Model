## What It Does

Searches `extended_products.c.json` for a query term and uses the info in `extended_products.c.json` and `product_index.xlsx` to output the best results for that query.

The model reads a list of product candidates and assigns each row:

- a `score` from `0.0` to `1.0`
- a `confidence` from `0.0` to `1.0`
- a `rejected` flag for obvious mismatches
- a `send_to_llm` flag for uncertain cases --> Will not send to LLM, will use user info to refactor instead

## Files In This Repo

- `filter_demo.py`: main ranking and filtering script
- `extended_products.c.json`: input dataset with product candidates
- `product_index.xlsx`: product index with ranks, tags, sizes, and exclusions
- `README.md`: usage guide

## How The Search Model Works

For each candidate row, the model combines several signals:

- `relevance`: how well `search_term` matches `product_name`
- `popularity`: rank-based boost from an optional product index
- `size`: whether the product size matches the typical size for that query
- `format`: whether the product form is correct, for example yogurt drink vs yogurt tub
- `store_order`: slight boost for items already appearing earlier in store results
- `personalization`: matches between the product and user preferences or list context
- `price`: whether the item price is close to the typical price for that query

It also rejects obvious mismatches, such as products that share one token but are clearly the wrong format or category.

## Requirements

- Python 3.9+
- No external packages are required

The script uses only the Python standard library.

## Input Format

The main input file must be a JSON array of product rows.

Example row:

```json
{
	"search_term": "Milk",
	"store_name": "walmart::Black Ash Trail, Collingwood, ON L9Y 4S8",
	"brand": "Natrel",
	"product_name": "Fine-filtered 2% Milk",
	"price": "$3.88",
	"size": "1 L",
	"order_index": 7,
	"list_items": "[{\"meal\": \"General Groceries\", \"name\": \"Milk\", \"category\": \"Dairy\"}]",
	"preferences": "2% milk, vanilla yogurt, olive oil, brown sugar"
}
```

### Important Fields

- `search_term`: the user query or normalized search group
- `product_name`: the candidate product title being ranked
- `brand`: optional brand name
- `size`: optional size string such as `750 g`, `1 L`, or `12 ct`
- `price`: optional price string such as `$6.99`
- `order_index`: optional original position from the store result list
- `preferences`: optional user preference summary
- `list_items`: optional shopping-list context
- `store_name`: optional store identifier

## Search For One Product

To search for a single product group, use `--query`.

```powershell
python .\filter_demo.py .\extended_products.c.json --query "Milk" --limit 15 --product-index .\product_index.xlsx
```

Another example:

```powershell
python .\filter_demo.py .\extended_products.c.json --query "Vanilla Yogurt" --limit 15 --product-index .\product_index.xlsx
```

`--query` matches the row field `search_term` after normalization. In practice, this means it is best used with the same query labels already present in your dataset.

## Save Ranked Results To JSON

To write the scored output to a file:

```powershell
python .\filter_demo.py .\extended_products.c.json --query "Milk" --limit 20 --product-index .\product_index.xlsx --output-json .\milk_results.json
```

The output file contains:

- a `summary` object
- a `results` array with the ranked rows
- per-row `score`, `confidence`, `rejected`, `signals`, and `send_to_llm`

## Optional Product Index

The model can use an additional product index file to improve ranking.

Pass it with:

```powershell
python .\filter_demo.py .\extended_products.c.json --query "Milk" --product-index .\product_index.xlsx
```

The product index is optional. If provided, it can contribute:

- popularity rank
- acceptable variants or tags
- exclusions
- canonical sizes
- category metadata

### Supported Product Index Formats

The script accepts either a JSON file or an XLSX file.

#### XLSX Format

The included `product_index.xlsx` uses these columns:

| Column | Description |
|---|---|
| `Group_ID` | Numeric group identifier |
| `Category` | Product category such as Dairy, Produce |
| `Brand` | Brand name (Generic if not brand-specific) |
| `Product` | Product name used as the index key (e.g. Milk, Cheese) |
| `Variant` | Variant description (e.g. 2% M.F., Unsalted) |
| `Format` | Physical format (e.g. Jug, Block, Carton) |
| `Size_Amount` | Numeric size value |
| `Size_Unit` | Unit for the size (g, L, mL, ct) |
| `Rank` | Popularity rank within the product group |
| `Tags` | Comma-separated tags for matching |
| `Exclusions` | Comma-separated terms that should penalize a match |

Multiple rows for the same `Product` are merged automatically.

#### JSON Object Form

```json
{
	"milk": {
		"popularity_rank": 2,
		"canonical_sizes": ["1 L", "2 L", "4 L"],
		"acceptable_variants": ["2%", "whole", "skim", "fine-filtered"],
		"exclusions": ["milkshake"],
		"category": "dairy"
	}
}
```

#### JSON Array Form

```json
[
	{
		"search_term": "Milk",
		"popularity_rank": 2,
		"canonical_sizes": ["1 L", "2 L", "4 L"],
		"acceptable_variants": ["2%", "whole", "skim"],
		"exclusions": ["milkshake"],
		"category": "dairy",
		"aliases": ["2 percent milk", "white milk"]
	}
]
```

## Command Options

`filter_demo.py` supports these arguments:

- `input_json`: path to the input JSON array
- `--query`: filter to one exact `search_term`
- `--limit`: number of results to print
- `--product-index`: optional product index JSON or XLSX
- `--keep-per-query`: max candidates retained before LLM gating
- `--llm-topk`: max uncertain candidates flagged for LLM review
- `--score-threshold`: threshold for automatic high-confidence acceptance
- `--margin-threshold`: required gap between rank 1 and rank 2 for high-confidence acceptance
- `--output-json`: optional path to write ranked results

## Example Workflows

### 1. Rank everything in the sample file

```powershell
python .\filter_demo.py .\extended_products.c.json --limit 20 --product-index .\product_index.xlsx
```

### 2. Rank only milk candidates with product index

```powershell
python .\filter_demo.py .\extended_products.c.json --query "Milk" --limit 20 --product-index .\product_index.xlsx
```

### 3. Rank and save output

```powershell
python .\filter_demo.py .\extended_products.c.json --query "Milk" --limit 20 --product-index .\product_index.xlsx --output-json .\milk_results.json
```

## How To Interpret Output

Printed rows look like this conceptually:

```text
1. 0.9132 | conf=0.8840 | llm=N | rej=N | rel=0.921 | fmt=0.900 | Milk | Fine-filtered 2% Milk | walmart::... | $3.88
```

Meaning:

- `0.9132`: final weighted score
- `conf=0.8840`: model confidence
- `llm=N`: this result does not need LLM review
- `rej=N`: this row was not rejected
- `rel=...`: relevance contribution
- `fmt=...`: format-match contribution

