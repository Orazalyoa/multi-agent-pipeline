# Hyper-parameter sweeps (dev split only)

Regenerate with `make tune`. Every hyper-parameter is chosen here, on the 8 dev
jobs. The 16 test jobs the README reports were never used to pick a value.

## scripts/tune_retries.py
```
max_retries sweep on 8 dev jobs x 8 seeds

retries  p      success (95% CI)          calls/job   recovery  
------------------------------------------------------------------
0        0.1    0.625 [0.500, 0.734]      4.12        0.000     
0        0.2    0.297 [0.188, 0.406]      4.12        0.000     
0        0.4    0.078 [0.016, 0.156]      4.12        0.000     

1        0.1    0.781 [0.672, 0.875]      4.55        0.444     
1        0.2    0.609 [0.484, 0.719]      5.09        0.532     
1        0.4    0.328 [0.219, 0.453]      6.22        0.515     

2        0.1    0.891 [0.812, 0.953]      4.78        0.741     
2        0.2    0.750 [0.641, 0.844]      5.55        0.710     
2        0.4    0.500 [0.375, 0.625]      7.23        0.731     

3        0.1    0.891 [0.812, 0.953]      4.89        0.741     
3        0.2    0.781 [0.672, 0.875]      5.83        0.742     
3        0.4    0.578 [0.453, 0.703]      7.80        0.769     

4        0.1    0.891 [0.812, 0.953]      5.00        0.741     
4        0.2    0.812 [0.719, 0.906]      6.08        0.774     
4        0.4    0.625 [0.500, 0.750]      8.28        0.791     

Paired tests against max_retries = 2 (dev split):

comparison            p      delta     paired bootstrap  
---------------------------------------------------------
0 vs 2                0.1    -0.266    0.0001
0 vs 2                0.2    -0.453    0.0001
0 vs 2                0.4    -0.422    0.0001

1 vs 2                0.1    -0.109    0.0089
1 vs 2                0.2    -0.141    0.0021
1 vs 2                0.4    -0.172    0.0009

3 vs 2                0.1    +0.000    1.0000 (n.s.)
3 vs 2                0.2    +0.031    0.2728 (n.s.)
3 vs 2                0.4    +0.078    0.0327

4 vs 2                0.1    +0.000    1.0000 (n.s.)
4 vs 2                0.2    +0.062    0.0628 (n.s.)
4 vs 2                0.4    +0.125    0.0051

Chosen: max_retries_per_subtask = 2.

The first retry is worth a great deal: at p=0.2 it takes success from 0.30 to
0.61. The second is worth a little more again, and is significant at all three
fault rates (paired p = 0.009, 0.002, 0.001).

Past two the picture splits, and the honest version is not "diminishing returns":

  At p=0.1 and p=0.2, three and four retries are NOT distinguishable from two
  (paired p = 1.000 and 0.273 for three, 1.000 and 0.063 for four).

  At p=0.4 they ARE. Four retries beat two by +0.125 at p = 0.005. When two
  fifths of subtasks fault, a deeper budget measurably pays.

So the right retry budget depends on the fault rate, which is not an answer a
single tuned constant can give. Two is chosen because the fault rates the README
headlines are 0.1 and 0.2, where the extra depth buys nothing the dev split can
resolve and each retry costs roughly 5% more model calls. A fleet that really
fails two fifths of the time should raise it -- and now has a number to raise it
by.
```

## scripts/tune_timeout.py
```
worker timeout sweep on 8 dev jobs x 4 seeds, healthy call latency 50 ms

timeout               p      success (95% CI)          timeouts/job  wall ms  
------------------------------------------------------------------------------
0.5x latency (25 ms)  0      0.000 [0.000, 0.000]      12.38         95.6     
0.5x latency (25 ms)  0.2    0.000 [0.000, 0.000]      10.78         97.7     

1x latency (50 ms)    0      1.000 [1.000, 1.000]      0.69          69.9     
1x latency (50 ms)    0.2    0.812 [0.656, 0.938]      0.78          107.3    

1.5x latency (75 ms)  0      1.000 [1.000, 1.000]      0.00          53.8     
1.5x latency (75 ms)  0.2    0.812 [0.656, 0.938]      0.31          110.6    

2x latency (100 ms)   0      1.000 [1.000, 1.000]      0.00          54.0     
2x latency (100 ms)   0.2    0.812 [0.656, 0.938]      0.31          119.1    

4x latency (200 ms)   0      1.000 [1.000, 1.000]      0.00          55.3     
4x latency (200 ms)   0.2    0.812 [0.656, 0.938]      0.31          150.1    

Chosen: worker_timeout_s = 1.5x the healthy call latency.

Three things in this sweep, and only the first is obvious.

At 0.5x the timeout fires on healthy calls and success is 0.000 even with no
faults injected at all. The guardrail becomes the fault. That is the failure
mode worth having a sweep for.

At 1x it still clips. With nothing injected, the timeouts/job column is non-zero
at 1x and exactly 0.00 at 1.5x and above -- a pool thread does not always get
the CPU the instant the call is made, so a timeout set to the mean latency fires
on the slow half. How many it clips depends on machine load, so read the column
in this run rather than a number quoted from another; the sign is what is stable.

Above 1.5x success stops moving entirely -- 1.000 with no faults and 0.812 at
p=0.2, identically, at 1.5x, 2x and 4x. The only thing a looser timeout buys is
a longer wait on a worker that was never going to answer, and the wall-clock
column shows that cost rising monotonically with the multiple for no accuracy
in return.

So the right choice is the tightest value that does not clip healthy calls, and
that is 1.5x.
```
