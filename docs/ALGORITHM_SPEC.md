# Deterministic dispatch and informed encoding

The encoder and decoder construct the same menu from the current aggregate target and the vehicles present at slot $t$. For vehicle $i$, they know its charging rate $c_i>0$, remaining demand $d_i$ and last available slot, expressed as an offset $T_i$ from $t$. A vehicle with $T_i=0$ leaves after the current slot. Both sides use the same floating-point arithmetic and the same row order. A vehicle’s row index serves as its stable ID.

## Physical box and silent anchors

Set $\ell_i=\max(0,d_i-T_i c_i)$ and $u_i=\min(c_i,d_i)$. The implementation repairs a roundoff-sized inversion by taking $\ell_i\gets\min(\ell_i,u_i)$ after checking $\max(\ell-u)<10^{-11}$. Set $\tilde p_t=\operatorname{clip}(p_t,\sum\ell_i,\sum u_i)$. Starting at $\ell$, fill $u_i-\ell_i$ greedily in ascending key order until the remaining budget is exhausted. A stable sort breaks ties by vehicle ID.

| Public anchor | Ascending key | Units |
|---|---|---|
| LLF-E (`LLF-Energy` or `LLF` in the results) | $(T_i+1)c_i-d_i$ | energy (one-slot time step) |
| LLF-T (`LLF-Time`) | $(T_i+1)-d_i/c_i$ | slots |

The replay applies the same rule in energy units using the energy limit for each slot. It measures rolling error against the original reference $p_t$, before clipping. Only public inputs determine the row order. [Priority dispatch and water filling](../src/common/control.py) · [Anchor selection and public menus](../src/fleet_and_dispatch/round3/menus.py)

## A4C candidate generation

1. For each EV, compute $m_i=\min(T_i+1,\lfloor d_i/c_i+10^{-12}\rfloor)$ and $r_i=\operatorname{clip}(d_i-m_i c_i,0,c_i)$. Form virtual rates $(c_i-r_i,r_i)$ and durations $(m_i,m_i+1)$, with $h_j=T_j+1-m_j$. Virtual IDs run through all first pieces, then all second pieces, in vehicle order. Remove zero-rate pieces and zero durations. A positive-duration task with $h_j=0$ contributes its full rate to the fixed first action.
2. For each free piece $v_j>0,m_j>0,h_j>0$, compute its short and long sides $\min(m_j,h_j),\max(m_j,h_j)$. Set $K_0=\max(2,\min(6,\lfloor\max_i T_i/3\rfloor))$. Where the short side is at most 3 and the long side is at least 4, cap $K_0$ at the smallest such long side minus one. With an empty qualifying set use $K_0$. The proof's separate exhaustive construction uses $K=\lceil1/\epsilon\rceil$.
3. Label the four classes in index order $S=(m\le K,h\le K)$, $L=(m\le K,h>K)$, $H=(m>K,h\le K)$ and $M=(m>K,h>K)$. Compute $V_g=\sum_{j\in g}v_j$ and $P=\operatorname{clip}(\tilde p_t-\sum a_{\rm fixed},0,\sum V_g)$. If a box endpoint is within $10^{-12}$, return the anchor alone. With negligible total free rate, the structured pool contains only the corrected fixed vector.
4. In each permutation, fill the class capacities in order with the remaining $P$. For class $g$ at position $h$, the class allocation is $\operatorname{clip}(P-\sum_{l<h}V_{\pi_l},0,V_g)$. The implementation prepends the two analytic orders to all lexicographic permutations on $(S,L,H,M)$ and then keeps the first distinct allocation. The resulting order of **permutations** before coincidences of allocations is

<!-- orders -->

| Order | Classes | Order | Classes | Order | Classes |
| --- | --- | --- | --- | --- | --- |
| 1 | H S M L | 9 | L S H M | 17 | H M S L |
| 2 | L S M H | 10 | L H S M | 18 | H M L S |
| 3 | S L H M | 11 | L H M S | 19 | M S L H |
| 4 | S L M H | 12 | L M S H | 20 | M S H L |
| 5 | S H L M | 13 | L M H S | 21 | M L S H |
| 6 | S H M L | 14 | H S L M | 22 | M L H S |
| 7 | S M L H | 15 | H L S M | 23 | M H S L |
| 8 | S M H L | 16 | H L M S | 24 | M H L S |

<!-- end orders -->

5. Let the distinct class vertices be $v^0,\ldots,v^{s-1}$ and the proportional center $z=PV/\sum V_g$. Pick the first $v^j$ maximizing $\|v^j-v^0\|_2^2$. Append the vertices, then $z$, then $v^0+(q/16)(v^j-v^0)$ in order for $q=1,\ldots,15$, then $(v^i+z)/2$ in vertex order. The segment is selected from the first vertex. This computation does not search all pairs of vertices.
6. Append a center copy for each tilt below. All preceding entries have zero tilt. If exactly one macro-vertex remains and $L$ or $H$ has positive capacity, append 33 further center copies with $(u,-u)$ and $u=-1+j/16$ for $j=0,\ldots,32$.

<!-- tilts -->

| Generation order | L tilt | H tilt |
| --- | --- | --- |
| 1 | 1 | 1 |
| 2 | -1 | -1 |
| 3 | -1 | 1 |
| 4 | 1 | -1 |
| 5 | 0.5 | -0.5 |
| 6 | -0.5 | 0.5 |
| 7 | 1 | 0 |
| 8 | -1 | 0 |
| 9 | 0 | 1 |
| 10 | 0 | -1 |

<!-- end tilts -->

For $S$ and $M$, each virtual piece receives its class total in proportion to $v_j$. Split $L$ by integer duration $m$, and $H$ by idle slack $h$, in ascending bucket key order. For a class total $x$, proportional bucket totals are $w_i=xV_i/\sum V_i$. Forward and backward greedy fills are $f_i=\operatorname{clip}(x-\sum_{j<i}V_j,0,V_i)$ and $b_i=\operatorname{clip}(x-\sum_{j>i}V_j,0,V_i)$. Tilt $\alpha$ gives $(1-|\alpha|)w_i+|\alpha|f_i$ for $\alpha\ge0$ and $(1-|\alpha|)w_i+|\alpha|b_i$ for $\alpha<0$. Fill each $L$ bucket by increasing deadline, each $H$ bucket by decreasing deadline. Ties retain virtual row order. Sum the two pieces of each EV and restore fixed contributions. [Construction, tilts and farthest-point selection](../src/fleet_and_dispatch/exp5b_anchored_controller/anchored.py) · [Bucket fills](../src/common/control.py)

## Projection, pruning and advice

For each decoded row $y$, set $x=\operatorname{clip}(y,\ell,u)$ and $\delta=\tilde p_t-\sum x_i$. Use margins $w=u-x$ for $\delta\ge0$ and $w=x-\ell$ otherwise. If $\sum w_i>0$, add $w\,\operatorname{clip}(\delta/\sum w_i,-1,1)$. Recompute the signed residual and assign as much as possible to the first coordinate having maximal margin in its direction. The public feasibility tolerance is $10^{-11}$ in the working units. Single baseline actions use the one-pivot `fix_total` correction after clipping. Finite-precision summation depends on the arithmetic environment.

Prepend the unmodified anchor $a^{(0)}$. Round each coordinate of $10^{10}x$ to the nearest integer with ties to even (`numpy.rint`). Keep the original unrounded row at the first occurrence of each key. Enumerate the retained rows in generation order. Seed the menu with $a^{(0)}$, then repeatedly take the first available row maximizing its minimum squared distance to the selected rows, $\min_a\sum_i[(x_i-a_i)/c_i]^2$. Stop at $2^b$ rows or exhaustion. A decoder uses the row index ordered by selection. An index occupies $b$ payload bits at the stipulated fixed budget.

Given candidate scores $s_j$, send zero whenever $s_0\le\min_j s_j+10^{-4}$. Otherwise retain indices with $s_j\le\min s+10^{-4}$, minimize $\|(a_j-a_0)/\max(\|a_0\|_2,10^{-12})\|_2^2$, then take the lowest index. Distance for this tie-break uses one scalar normalization. During rolling replay an anchor known to meet the silent threshold can bypass pool construction. If each numerical score has error at most $\delta_s$, the selected true one-step score is at most $s_0+10^{-4}+2\delta_s$. Each subsequent state has its own optimization problem. [Rolling protocol](../src/fleet_and_dispatch/round3/protocol.py)

## Equal-budget Portfolio and Convex menus

The E and T variants place LLF-E and LLF-T, respectively, in row zero. Within each menu family, both variants draw the remaining candidates from the same ordered list. Portfolio and Convex use the same projection, rounding grid, rate-normalized pruning and encoder as A4C.

| Candidate | Construction |
|---|---|
| EDF and LDF | Fill the box by ascending or descending $T_i$, using stable IDs. |
| Proportional urgency and proportional rate | Find $\lambda$ with $\sum_i\operatorname{clip}(\lambda w_i,\ell_i,u_i)=\tilde p_t$. Weights are $d_i/(T_i+1)$ and $c_i$, respectively. |
| Uniform fraction | Set $x_i=\ell_i+(u_i-\ell_i)(\tilde p_t-\sum\ell)/\sum(u-\ell)$ with the endpoint guards in the code. |
| Mid-slack EDF and LDF | Compute the inclusive first and third NumPy linear quartiles of time laxity. Serve middle-quartile vehicles first, sorting both blocks by deadline in the chosen sense and then by ID. |
| Water filling by energy or slack | Use $\max(0,d_i-\ell_i)$ or $\max(0,(T_i+1)c_i-d_i)$ as weights. The routine floors weights at $10^{-15}$, walks sorted box breakpoints and corrects the final sum. |

**Port.-E/T.** Append LLF-E, LLF-T, EDF, LDF, proportional urgency, proportional rate, uniform fraction, the two mid-slack actions and the two remaining-energy/slack actions in that order. Then append the midpoint of every unordered pair among the first five, in combination order.

**Cvx.-E/T.** Append LLF-E, EDF, LDF, proportional urgency and proportional rate, followed by their arithmetic mean. For each unordered pair $(a,b)$ in that order append $(1-w)a+wb$ for $w=1/4,1/2,3/4$. LLF-T enters via row zero for the T variant. [Equal-budget implementations](../src/fleet_and_dispatch/round3/menus.py)

## Dinkelbach count dynamic program

For future slots with total capacity $C_t>0$, define $z_i=d_i-a_i$, $Z=\sum z_i$ and $\phi_t(k)=\sum_{i:T_i=t}\min(z_i,c_i k)$. Then $R(J)=\sum_t\phi_t(|J\cap[1,t]|)$. Write $P(J)=\sum_{t\in J}p_t$ and $W(J)=\sum_{t\in J}C_t$. The required band is the maximum of zero and $(P(J)-R(J))/W(J)$ and $(Z-R(J^c)-P(J))/W(J)$ over nonempty positive-weight $J$. Zero-capacity trailing slots have zero feasible aggregate and, for these feasible target families, zero reference. Remove them in the mathematical ratio. With an empty tail return zero.

```text
Initialize both ratios to zero for every candidate.
While candidates remain active:
    For each direction d, start D[0] = 0 and all other entries at negative infinity.
    Carry a denominator W with each maximizing path; start it at zero.
    For each slot t and count k from 0 through t:
        Direction 0 counts elements of J. Compare
            skip: Dold[k]                       with unchanged W
            take: Dold[k-1] + p[t] - e0*C[t]    with W increased by C[t].
        Direction 1 counts elements of the complement of J. Compare
            skip: Dold[k] - p[t] - e1*C[t]      with W increased by C[t]
            take: Dold[k-1]                     with unchanged W.
        In either direction discard invalid predecessors. Choose take only
        if strictly better than skip, then subtract phi[t,k] from the winner.
    At the last slot choose the lowest count attaining the maximum in each direction.
    Let v0 be that first maximum and v1 the second maximum plus Z.
    For each direction with v > eta and W > 0, increase its ratio by v/W.
    If neither direction improves, emit the larger current ratio and retire that candidate.
```

The two zero-count recurrences are $D_t^0(0)=0$ and $D_t^1(0)=D_{t-1}^1(0)-p_t-e_1C_t$. The guard raises an error for a deficit above $10^{-9}$ on zero weight. With $\eta=10^{-10}$ and an exact DP maximum at most $\eta$, every remaining positive-weight ratio can exceed the current value by at most $\eta/\min_{t:C_t>0}C_t$, up to floating-point error. Precomputing $\phi$ costs $O(nT)$ per candidate, with $O(T^2)$ per fractional pass. [Rank computation, score and denominator recurrences](../src/common/transport.py)

The timing runs recorded elapsed times and candidate scores. To count the passes below, the diagnostic reruns the same targets and checks every candidate score against its recorded value. One joint pass evaluates both directions for an active candidate, including its stopping pass. Directional tests count improving updates in each direction plus one terminal test per direction. The instrumentation runs outside the timing measurements. [Diagnostic replay](../src/fleet_and_dispatch/round3/iteration_statistics.py) · [Replay measurements](../results/iteration_statistics.json)

<!-- iterations -->

| EVs | Candidate scores | Joint passes mean / max | Direction 0 updates mean / max | Direction 1 updates mean / max | Directional tests mean / max |
| --- | --- | --- | --- | --- | --- |
| 100 | 480 | 3.0750 / 5 | 1.7167 / 4 | 1.7708 / 4 | 5.4875 / 8 |
| 500 | 480 | 3.0458 / 5 | 1.6729 / 4 | 1.6542 / 4 | 5.3271 / 8 |
| 1000 | 480 | 3.1167 / 5 | 1.6750 / 4 | 1.8333 / 4 | 5.5083 / 8 |
| all | 1440 | 3.0792 / 5 | 1.6882 / 4 | 1.7528 / 4 | 5.4410 / 8 |

<!-- end iterations -->

## Sparse WindowLP with dynamic arrivals

For a staggered replay let $h_{it}$ be the available energy for the observed fraction of the future half-hour, including zero before arrival and after unplugging. Allocate one variable per positive $(i,t)$ and one nonnegative $\epsilon$. Enforce $0\le x_{it}\le h_{it}$, vehicle equalities $\sum_t x_{it}=z_i$, and the two inequalities $|\sum_i x_{it}-p_t|\le\epsilon\sum_i h_{it}$. Minimize $\epsilon$ with sparse HiGHS. The code checks primal residuals below $10^{-9}$ and handles a physically empty tail explicitly. The informed encoder uses the replayed future availability, while the decoder constructs actions from current public inputs. The LP for forming the reference shape uses a separate absolute-deviation objective. [WindowLP](../src/real_trace_replay/exp6_real_trace/window.py)
