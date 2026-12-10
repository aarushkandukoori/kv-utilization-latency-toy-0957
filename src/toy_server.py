"""Toy continuous-batching LLM server, for illustration on synthetic data only.

Each simulated iteration costs
    T = ALPHA + BETA * (tokens processed) + GAMMA * (KV cache tokens read)
in milliseconds. The three terms mirror the three cost parameters named in the
abstract of Ramani et al. (arXiv:2609.20957): a per-iteration overhead, a
per-token compute cost and a per-token KV cache access cost. Every other choice
here (parameter values, scheduler, token budget, KV capacity, length
distributions) belongs to this toy and is not taken from the paper.

Standard library only (no numpy), so it runs on a bare Python 3 install.
"""

import collections
import math
import random

# Toy cost parameters in milliseconds. Round illustrative values.
ALPHA_MS = 8.0      # fixed cost of one iteration
BETA_MS = 0.02      # cost per token processed (prefill or decode)
GAMMA_MS = 5e-5     # cost per KV cache token read in one iteration

# Toy scheduler limits.
MAX_BATCH = 64          # max concurrent requests in the batch
TOKEN_BUDGET = 2048     # max tokens per iteration (prompts are chunked to fit)
KV_CAPACITY = 160_000   # KV cache size in tokens (admission and utilization)


def sample_requests(seed, rate_per_s, horizon_s, mean_in, mean_out):
    """Draw a synthetic Poisson arrival stream with uniform lengths.

    Arrivals use exponential inter-arrival gaps from a seeded generator.
    Input and output lengths are uniform integers on [0.5, 1.5] times the
    mean (a toy choice). Returns arrival times in ms and integer lengths.
    """
    rng = random.Random(seed)
    horizon_ms = horizon_s * 1000.0
    rate_per_ms = rate_per_s / 1000.0
    in_lo, in_hi = max(1, mean_in // 2), (3 * mean_in) // 2
    out_lo, out_hi = max(2, mean_out // 2), (3 * mean_out) // 2
    arrivals, n_in, n_out = [], [], []
    t = rng.expovariate(rate_per_ms)
    while t < horizon_ms:
        arrivals.append(t)
        n_in.append(rng.randint(in_lo, in_hi))
        n_out.append(rng.randint(out_lo, out_hi))
        t += rng.expovariate(rate_per_ms)
    return arrivals, n_in, n_out


def capacity_estimate(mean_in, mean_out):
    """Rough request rate (req/s) at which the toy server is fully busy.

    Adds up per-request token and KV work and shares the fixed iteration
    cost across a full batch. Used only to place the arrival-rate sweep.
    """
    n, m = float(mean_in), float(mean_out)
    chunks = math.ceil(n / TOKEN_BUDGET)
    # Toy accounting: the prompt is read about once during prefill, then
    # every decode step reads the whole current context.
    kv_reads = n + m * (n + m / 2.0)
    work_ms = BETA_MS * (n + m) + GAMMA_MS * kv_reads
    overhead_ms = ALPHA_MS * (chunks + m - 1) / MAX_BATCH
    return 1000.0 / (work_ms + overhead_ms)


def simulate(arrivals, n_in, n_out, warm_ms, end_ms, max_iters=40000):
    """Run the toy server on one synthetic request stream.

    Scheduling (toy): FCFS admission while a batch slot is free and the
    reserved KV tokens (input plus output) fit in KV_CAPACITY. Each iteration
    gives one token to every decoding request and spends the rest of the
    token budget on prompt chunks in admission order. A request emits its
    first token at the end of the iteration that finishes its prompt.

    Returns mean TTFT and mean ITL (ms) for requests arriving in
    [warm_ms, end_ms], and the time-averaged KV utilization in that window.
    """
    n_req = len(arrivals)
    first_tok = [None] * n_req
    finish = [None] * n_req

    # Running batch in admission order. Each entry is a list:
    # [request id, KV tokens held, prompt tokens left, output tokens left
    #  after the first one, prompt chunk scheduled this iteration]
    running = []
    waiting = collections.deque()
    reserved, nxt, iters = 0, 0, 0
    t, kv_area = 0.0, 0.0

    while iters < max_iters:
        # Move arrivals that have happened into the waiting queue.
        while nxt < n_req and arrivals[nxt] <= t:
            waiting.append(nxt)
            nxt += 1
        if not running and not waiting:
            if nxt >= n_req:
                break
            t = arrivals[nxt]  # idle: jump to the next arrival
            continue

        # FCFS admission into free slots, limited by reserved KV tokens.
        while waiting and len(running) < MAX_BATCH:
            j = waiting[0]
            need = n_in[j] + n_out[j]
            if reserved + need > KV_CAPACITY:
                break
            waiting.popleft()
            running.append([j, 0, n_in[j], n_out[j] - 1, 0])
            reserved += need

        # Decoding requests get one token each; the leftover budget goes to
        # prompt chunks, oldest admission first.
        n_dec = 0
        for r in running:
            if r[2] == 0:
                n_dec += 1
        budget = TOKEN_BUDGET - n_dec
        n_pre, kv_read, ctx_total = 0, 0, 0
        for r in running:
            ctx_total += r[1]
            if r[2] == 0:
                kv_read += r[1]
                r[4] = 0
            else:
                c = r[2] if r[2] < budget else max(budget, 0)
                r[4] = c
                budget -= c
                if c > 0:
                    n_pre += c
                    kv_read += r[1] + c

        # Iteration cost: overhead + compute per token + KV tokens read.
        dt = ALPHA_MS + BETA_MS * (n_dec + n_pre) + GAMMA_MS * kv_read

        # Time-weighted KV occupancy inside the measurement window.
        lo, hi = max(t, warm_ms), min(t + dt, end_ms)
        if hi > lo:
            kv_area += ctx_total * (hi - lo)
        t += dt

        # Apply the work done in this iteration.
        still = []
        for r in running:
            if r[2] == 0:
                r[1] += 1
                r[3] -= 1
                if r[3] == 0:
                    j = r[0]
                    finish[j] = t
                    reserved -= n_in[j] + n_out[j]
                    continue
            elif r[4] > 0:
                r[1] += r[4]
                r[2] -= r[4]
                if r[2] == 0:
                    first_tok[r[0]] = t
            still.append(r)
        running = still
        iters += 1

    win = [i for i in range(n_req) if warm_ms <= arrivals[i] <= end_ms]
    ok = [i for i in win if finish[i] is not None]
    if ok:
        ttft = sum(first_tok[i] - arrivals[i] for i in ok) / len(ok)
        itl = sum((finish[i] - first_tok[i]) / (n_out[i] - 1)
                  for i in ok) / len(ok)
    else:
        ttft, itl = float("nan"), float("nan")
    return {
        "ttft_ms": float(ttft),
        "itl_ms": float(itl),
        "kv_util": kv_area / ((end_ms - warm_ms) * KV_CAPACITY),
        "unfinished": 1.0 - len(ok) / max(1, len(win)),
        "iters": iters,
    }
