# Tool calling: xLAM function calling 60k, split for training

Requests to an assistant, the tools it may call, and the calls that answer each one, split into train, val and test. It is the data of the LLM example in [Kaio Examples](https://github.com/Kaio-Compute/kaio-examples), where Qwen4-35B-A3B learns to call tools with LoRA.

**Source:** [Salesforce/xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k), made with APIGen (Liu et al., 2024) and checked by its authors. CC BY 4.0.

**Rows:** one per request.

| Column | Type | What |
| --- | --- | --- |
| `id` | int | The source's id |
| `query` | string | What the user asked |
| `tools` | string | JSON: the tools on offer, each with a name, description and parameters |
| `answers` | string | JSON: the calls that answer the query, each a name and its arguments |

**Splits:**

| Split | Requests |
| --- | --- |
| train | 45,600 |
| val | 11,400 |
| test | 3,000 |

- **Test** is 3,000 requests drawn at random first (seed 0).
- **Train and val** are the rest, split 80/20 at random.

**Built by** `prepare.py` in the example's folder.

**Cite:** Liu, Z., et al. (2024). APIGen: Automated Pipeline for Generating Verifiable and Diverse Function-Calling Datasets. arXiv:2406.18518.
