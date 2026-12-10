# Same KV Utilization, Different Latency in a Toy LLM Server

A toy continuous-batching simulator on synthetic data shows that one KV cache utilization level can mean very different TTFT and ITL depending on prompt and output lengths.

Inspired by Ramani et al., An Approximate Queueing Model of LLM Inference Serving for SLO-Driven Autoscaling (arXiv:2609.20957). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/kv-utilization-latency-toy-0957/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Shared KV utilization level used for comparison (%) | 6.34 |
| Mean inter-token latency, short prompts (ms) | 9.67 |
| Mean time to first token, short prompts (ms) | 17.2 |
| Mean inter-token latency, balanced mix (ms) | 10.36 |
| Mean time to first token, balanced mix (ms) | 26.5 |
| Mean inter-token latency, long prompts (ms) | 11.96 |
| Mean time to first token, long prompts (ms) | 78.1 |
| Highest KV use meeting toy targets, short prompts (%) | 8.45 |
| Highest KV use meeting toy targets, balanced mix (%) | 22.8 |
| Highest KV use meeting toy targets, long prompts (%) | 20.18 |
| Largest share of requests left unfinished | 0.0 |

- In this toy run, all three workload mixes were compared at the same KV utilization of 6.34%, and their mean inter-token latency still differed: 9.67 ms for short prompts, 10.36 ms for the balanced mix and 11.96 ms for long prompts.
- Mean time to first token at that same utilization differed more: 17.2 ms for short prompts, 26.5 ms for the balanced mix and 78.1 ms for long prompts.
- The highest KV utilization at which each mix still met the toy latency targets was different for each mix: 8.45% for short prompts, 22.80% for the balanced mix and 20.18% for long prompts.
- For the short-prompt mix, mean time to first token jumped to 1228.3 ms at full load while KV utilization stayed near 10.57%, so in this toy, low utilization did not rule out long queueing delays.
- Within the measurement window, no requests were left unfinished (the maximum unfinished fraction was 0.0).

## Limits

- The workloads, costs and latency targets are toy values made up for this simulation. They do not come from any real server or from the paper's data.
- Each setting was simulated once, so the results show no spread across random seeds and have no error bars.
- This is a small illustration of one idea, not a test of the paper's model or method. It confirms or refutes nothing in the paper.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
