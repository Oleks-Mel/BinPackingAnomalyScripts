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
| [`bf_deletion_anomaly.py`](bf_deletion_anomaly.py) | An independent Best Fit simulator, checked against a simple reference implementation. Runs Best Fit on $\tau$ and $\tau'$ over a grid of $K$, $T$ and $\varepsilon$ and compares the counts with the formulas. Also tries random first items in place of $\tfrac12$. |
| [`ff_deletion_anomaly.py`](ff_deletion_anomaly.py) | The same tests as `bf_deletion_anomaly.py`, for First Fit. Uses `bf_deletion_anomaly.py` to build the sequences, so keep the two files in the same folder. |
| [`kt_sweep4.py`](kt_sweep4.py) | Generates the data for the report's results figure: Best Fit on $\tau$ and $\tau'$ for $K = 1, 2, 5, 10, 100$ and $T = 1, \dots, 100$, with $\varepsilon = 1/100$. Writes a CSV with columns `K,T,items,bf,bfp,ratio`, where `bf` and `bfp` are the bin counts on $\tau$ and $\tau'$. Uses `bf_deletion_anomaly.py`, so keep the two files in the same folder. |

## Usage

The scripts need Python 3.9 or later and only the standard library.

```sh
python3 verify_lower_bound.py                    # short check and proof for K = 1-10
python3 verify_lower_bound.py check -K 1-10 -T 1,10,100 --eps 1/100 1/1000
python3 verify_lower_bound.py prove -K 1-30
python3 verify_lower_bound.py trace -K 2 -T 2
python3 compare_algorithms.py                    # ratio for every algorithm, several K
python3 compare_algorithms.py counts -K 10 -T 1,10,100 --alg all
python3 bf_deletion_anomaly.py --quick           # small Best Fit sweep (drop --quick for the full one)
python3 bf_deletion_anomaly.py --K 10 --T 100    # a single case
python3 ff_deletion_anomaly.py --quick           # the same, for First Fit
python3 kt_sweep4.py ratio_K4.csv                # figure data; the output file name is required
```

Add `--help` to any command of the first four scripts for all options.
