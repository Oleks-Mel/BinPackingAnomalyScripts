# Bin Packing Anomaly Scripts

Code for a deletion anomaly in online bin packing. There are two sequences, $\tau = \langle \tfrac12, P^T \rangle$ and $\tau' = P^T$. The second is the first with one item deleted. First Fit and Best Fit use

$$
(3K+1)T + 1 \text{ bins on } \tau \qquad\text{and}\qquad (4K+1)T \text{ bins on } \tau',
$$

so deleting a single item can increase the number of bins by a factor that tends to $4/3$.

## Files

| file | contents |
|---|---|
| [`verify_lower_bound.py`](verify_lower_bound.py) | Checks the bin counts for First Fit and Best Fit with exact arithmetic (`check`). Proves them by computer for each $K$, for every $\varepsilon \in (0, 1/40)$ and every $T$ (`prove`). Prints the packings (`trace`). |
| [`compare_algorithms.py`](compare_algorithms.py) | Runs the same sequences through Worst Fit, Almost Worst Fit, Last Fit, Random Fit, Next-$k$ Fit, FFD and BFD. |

## Usage

The scripts need Python 3.9 or later and only the standard library.

```sh
python3 verify_lower_bound.py                    # short check and proof for K = 1-10
python3 verify_lower_bound.py check -K 1-10 -T 1,10,100 --eps 1/100 1/1000
python3 verify_lower_bound.py prove -K 1-30
python3 verify_lower_bound.py trace -K 2 -T 2
python3 compare_algorithms.py                    # ratio for every algorithm, several K
python3 compare_algorithms.py counts -K 10 -T 1,10,100 --alg all
```

Add `--help` to any command for all options.
