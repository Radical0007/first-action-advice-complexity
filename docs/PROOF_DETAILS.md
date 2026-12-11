# Proof details and boundary cases

Fix a fleet and its current aggregate target $p_0$. For a given feasible aggregate trajectory, the exact fiber is the set of first actions that extend to a schedule tracking the entire trajectory exactly. A menu suffices if it contains at least one action in every such fiber. The theorem and proposition numbers follow the ten-page manuscript. [Extended technical report, Appendices A and B](EXTENDED_TECHNICAL_REPORT.pdf)

## Theorem 1. Ordered skeleton equivalence

Order vehicles by nondecreasing last slot $T_i$. Write $G_i=\{0,r_i,c_i\}$ with duplicate values removed. On an edge with exceptional coordinate $j$, coordinates before $j$ belong to $G_i$, and coordinates after $j$ belong to $\{0,c_i\}$. A fully marked vector is a vertex. Sufficiency follows by preserving a pair's entire aggregate trajectory and both vehicle energies while applying the two-vehicle interval lemma. Use the lexicographic potential consisting of the number of off-mark coordinates, $n$ minus the last off-mark index, and the number of strictly interior suffix coordinates. Each exchange reduces one component while preserving the earlier components. On termination, the first action lies on the ordered skeleton.

For necessity take one fleet for the whole section, $m_i=4i$, $T_i=8i$, $d_i=m_i c_i+r_i$ with one-based indices. Rank future slots relative to slot zero with common weights. Let $k_i$ be the number of strictly higher-weight future slots available to vehicle $i$.

| Case | Construction and check |
|---|---|
| Vertex with $a_i=0$ | Choose $k_i=m_i+1$. Those slots absorb all $d_i$ even when $r_i=0$. |
| Vertex with $a_i=c_i$ | Choose $k_i=m_i-1$. Remaining demand $c_i+r_i$ fills slot zero before later slots. |
| Strict interior mark $a_i=r_i$ | For $0<r_i<c_i$, choose $k_i=m_i$. Exactly $r_i$ remains for slot zero. |
| Coincident marks $r_i=0$ | Use the endpoint rules for marked coordinates. A strictly exceptional $0<a_j<c_j$ uses $k_j=m_j-1$, leaving $c_j$ to divide between tied slots. |
| Exceptional $j$ | Tie only slots $0$ and $8j$. For $0<a_j<r_j$, take $k_j=m_j$, leaving $r_j$ across the tie. For $r_j<a_j<c_j$, take $k_j=m_j-1$, leaving $c_j+r_j$. The two portions are strictly inside their individual caps. |
| Prefix and suffix | Earlier vehicles cannot use $8j$ and obey the vertex rule. A later full endpoint has $k_i=m_i-2$ so both tied slots fill. A later zero endpoint has $k_i=m_i+1$ so neither tied slot carries energy. |
| $j=1$ or $j=n$ | At $j=1$ the tied block has seven untied slots and only the exception and suffix rules operate. At $j=n$, all earlier vehicles use the prefix rule and no later vehicle sees the tie. |
| $p_0=0$ or $p_0=\sum_i c_i$ | Component bounds force respectively $a=0$ or $a=c$. Both use the vertex construction and yield a singleton. |

The first block needs three to five higher slots. Later increments $k_i-k_{i-1}$ lie between one and seven, with at most five needed in the tied block. Taking that many earliest untied slots in each block realizes all prefix counts simultaneously. In any decomposition of the resulting aggregate, the sum of vehicle objectives attains the sum of their separate maxima. Each vehicle therefore attains its own maximum. Every first coordinate except the possible tied coordinate is fixed by that order, and the first-slot total fixes the last one. This proves singleton necessity including all endpoint cases. [Exact construction](../src/exact_certificates/skeleton/construct.py) · [Zero-tolerance witnesses](../certificates/skeleton/curves.jsonl)

## Proposition 1. Intermittent availability

With windows $\{0,1\}$ and $\{0,2\}$ and unit energy and capacity, $p(a)=(1,1-a,a)$ forces $(a,1-a)$ at time zero. Slot two fixes the second vehicle's future energy and slot one fixes the first vehicle's future energy. Varying $a$ over the unit interval gives infinitely many singleton fibers. This example requires intermittent availability.

## Theorem 2. Exact extrema and the prefix recurrence

All fleet parameters in the table use physical units. The underlying certificate files store integers in twentieths. Within each row the denominator is shared only by the certificate representation. For every witness $r_i=c_i/2$, $T_i=8i$, and $d_i=4ic_i+r_i$.

<!-- fleets -->

| Family | Rates c | Residues r | Latest slots T | Energies d | p0 | Section size |
| --- | --- | --- | --- | --- | --- | --- |
| E3 | (1, 1, 3/2) | (1/2, 1/2, 3/4) | (8, 16, 24) | (9/2, 17/2, 75/4) | 9/5 | 11 |
| E4 | (1, 1, 2, 5/2) | (1/2, 1/2, 1, 5/4) | (8, 16, 24, 32) | (9/2, 17/2, 25, 165/4) | 33/10 | 33 |
| E5 | (1, 1, 3/2, 4, 39/10) | (1/2, 1/2, 3/4, 2, 39/20) | (8, 16, 24, 32, 40) | (9/2, 17/2, 75/4, 66, 1599/20) | 57/10 | 103 |
| E5 alternate | (1, 1, 3/2, 4, 39/10) | (1/2, 1/2, 3/4, 2, 39/20) | (8, 16, 24, 32, 40) | (9/2, 17/2, 75/4, 66, 1599/20) | 29/5 | 103 |

<!-- end fleets -->

Let $V_m(x)$ count marked prefix vertices with sum strictly less than $x$. At a general-position slice, old edges at last-coordinate endpoints contribute $f_m(p)$ and $f_m(p-c_{m+1})$. Each prefix vertex strictly between these two slice values contributes one crossing along the new coordinate. Thus $f_{m+1}(p)=f_m(p)+f_m(p-c_{m+1})+V_m(p)-V_m(p-c_{m+1})$. The following integer counts are obtained by enumerating marked prefix vertices and open edges using the displayed rational capacities.

<!-- recurrence -->

| Family | p | p minus last rate | f_m(p) | f_m(p-c) | V_m(p) | V_m(p-c) | f_(m+1)(p) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E3 | 9/5 | 3/10 | 2 | 2 | 8 | 1 | 11 |
| E4 | 33/10 | 4/5 | 6 | 6 | 24 | 3 | 33 |
| E5 alternate | 29/5 | 19/10 | 23 | 26 | 69 | 15 | 103 |

<!-- end recurrence -->

At the primary E5 slice there are vertex coincidences. The public enumerator counts each vertex once and counts only strict edge interiors. The general-position recurrence is used at the alternate slice. In the divergence bound the positive binary-suffix divergence of length $j$ sums to $A_j=j\binom{j-1}{\lfloor(j-1)/2\rfloor}$. Sum over last-residue positions to obtain $D_n=A_n+\sum_{j=1}^{n-1}3^{n-j-1}A_j$. For $n\ge5$, comparable vertices with divergences of opposite sign, and their complements, force two units of loss. Prepending a sufficiently small early vehicle produces three copies of each strictly crossed edge. Together these give the upper and lower bounds used in the exact extrema table. [Integer bound functions](../src/common/counts.py) · [E5 integer audit](../src/exact_certificates/exp1_e5/audit.py)

## Theorem 3. Public finite menu for positive tolerance

Let $K=\lceil1/\epsilon\rceil$. Virtual split tasks preserve every feasible aggregate, since an individual polytope vertex fills $m$ slots and has at most one fractional slot. Splitting each such vertex between the two rates $c-r$ and $r$, then taking convex combinations, gives the same individual feasibility polytope after recombination. Write $P$ for the first-slot budget after deducting fixed tasks. For free tasks, group $S$ by both duration and slack, $L$ by duration and $H$ by slack. Use $L$-bucket unused headroom and $H$-bucket allocated power as the respective $\rho_g$ coordinates.

| Boundary or degeneracy | Public choice and quantitative check |
|---|---|
| $K=1$ in $0<\epsilon\le1$ | Here $\epsilon=1$. Any point of the physical first-slot box with total $p_0$ extends vehicle by vehicle. Both possible aggregates lie in $[0,C_t]$, so one action suffices. For $\epsilon>1$ use monotonicity. |
| Fixed tasks, $P=0$, or all tasks fixed | Duration zero forces first power zero and slack zero forces the full virtual rate. If the residual budget is zero all free actions are zero. If there are no free tasks, feasibility already fixes the entire first action. |
| Empty class or bucket | Its total equals zero. Omit its grid coordinate, normalization and division by $V_g$. Empty $M$ has the singleton allowable total zero. |
| Branch construction | For an $S$-box $B$ and $x_M\in[0,V_M]$, the possible $D=V_L-P+\sum_S x_g+x_M$ form a closed interval $I_B$. In the $L$-saturated branch take $D_*=\min(I_B\cap[V_L-V_H,V_L])$, set all $\rho'_L=V_g$ and $Q=V_L-D_*$. In the $H$-saturated branch take $D_*=\max(I_B\cap[-V_H,V_L-V_H])$, set all $\rho'_H=V_g$ and $Q=V_H+D_*$. Create each branch only for a nonempty intersection. |
| $D=V_L-V_H$ | Both branches are valid for the reference box. The $L$ branch selects the boundary value, giving $Q=V_H$. The $H$ branch selects the same value, giving $Q=V_L$. Both sides can saturate and duplicate actions may be removed. |
| Unsaturated side with $g=0$ or $g=1$ | With no bucket, $Q=0$ by capacity. With one bucket, $\rho'_1=Q\in[0,V_1]$ dominates its reference coordinate. |
| $Q=0$ | Since $0\le\sum\rho_i\le Q$, every reference coordinate and every decoded one equals zero. Skip the grid-step division. |
| $g\ge2$, $Q>0$, including cap truncation | Lift reference coordinates within $[\rho_i,V_i]$ to sum $Q$. Take a largest lifted coordinate as proof pivot $j$. With $\eta=Q/(2Kg^2)$, round the others upward and clamp $\rho'_i=\min(V_i,\eta\lceil\widehat\rho_i/\eta\rceil)$. The cap is at least $\widehat\rho_i$, so it preserves domination and adds less than $\eta$. Set $\rho'_j=Q-\sum_{i\ne j}\rho'_i$. |
| Pivot feasibility | The sum of upward changes is less than $(g-1)\eta<\widehat\rho_j/(2K)$ since $\widehat\rho_j\ge Q/g$. Therefore $0<\rho'_j\le V_j$ and $(\rho_j-\rho'_j)_+\le\rho'_j/(2K-1)\le\rho'_j/K$. Public enumeration tries every pivot and grid tuple, independently of the proof lift. |
| Capacity shield at a partially filled boundary task $b$ | After an EDF fill in $L$, retained headroom includes the unfilled part of $b$ and the suffix. After an LDF fill in $H$, retained charge includes the filled part of $b$ and the prefix. In either case every carrier departs at or after each perturbed task. Whenever a perturbation is active, retained mass sums to $\rho'_g$, counting at most $v_b$ for $b$, so $C_{g,t}\ge\rho'_g$. Tied deadlines give the same availability. |

An easy-direction shift distributes a task's change over at least $Kv_j$ future headroom or charge, bounding the per-slot effect by $v_j/K$. A hard-direction decrement is at most $\rho'_g/K$, protected by the shield. Proportional $S$ allocations move by at most one grid cell per task and $M$ has both forms of future slack. Applying the changes once to the exact reference gives $|q'_t-p_t|\le C_t/K\le\epsilon C_t$ while preserving energy and $p_0$. The public count is at most $2K^{K^2+1}(2K^3+1)^{K-1}$. Algorithm 1 uses a sampled engineering menu. [Complete constructive proof](EXTENDED_TECHNICAL_REPORT.pdf) · [Implemented candidate pool](ALGORITHM_SPEC.md)

## Theorem 4. Two regimes and the clone threshold

For the two unit-rate vehicles with $T=(1,3)$, $d=(1,2)$ and $p_0=1$, write $a$ for the first vehicle's initial action. Under $p^A=(1,0,1,1)$ its remaining energy in slot one requires $a\ge1-2\epsilon$. Under $p^B=(1,2,0,0)$ the second EV's slot-one rate imposes $a\le2\epsilon$. The two inequalities are incompatible below $1/4$. At equality use first action $(1/2,1/2)$. For A the future vehicle rows are $(1/2,0,0)$ and $(0,3/4,3/4)$. For B they are $(1/2,0,0)$ and $(1,1/4,1/4)$. Both have deviations within $(1/2,1/4,1/4)$ and meet the exact energy targets.

| Regime | Lower-bound argument |
|---|---|
| $1/16<\epsilon<1/4$, $n\ge2$ | The two-EV witness requires one bit and $\min(n,1/\epsilon)<16$, giving a uniform constant in the stated asymptotic lower bound. A vehicle can be replaced by proportional clones with identical windows. |
| $0<\epsilon\le1/16$ | Choose the largest even $k\le\min(n,\lfloor1/(8\epsilon)\rfloor)$. Balanced words have weight $k/2$. For a common first action the ON/OFF energy inequalities imply $d_H\le 2\epsilon k(k+1)$. Greedy constant-weight packing outside radius $d=\lfloor2\epsilon k(k+1)\rfloor$ leaves at least $\binom{k}{k/2}/2^{k h_2(d/k)}$ words, with $d/k\le1/4$. This gives linear-in-$k$ bits for large $k$. The two-EV bound supplies the finite small-$k$ constant. |
| $\epsilon=1/4$ and cloned fleets | Splitting a vehicle's cap, demand and any feasible schedule in the same proportions preserves both the band and feasible aggregates. Summing a common clone action back to its parent preserves compatibility. In the integer certificates each of two parent types has $m=n/2$ unit clones, with the target scaled by $m$. A common half action per clone witnesses equality. The positive result at equality concerns this witness family. |
| $\epsilon\ge1$ | For a physically extendible first action, all future aggregate differences are at most $C_t$, and zero advice suffices. |

For a balanced word $s$, set the first bit $s_0=0$ as an auxiliary initial value and use $1+s_{i-1}-s_i$ ON slots in the pair $(2i-1,2i)$. The prefix to $2i$ then contains exactly $i-s_i$ ON slots. With initial power $s_i$ every vehicle meets energy $i$. Across slots the total ON capacity is $k^2/2$ and OFF capacity is $k^2/2+k$. For two words, summing energy over the differing one-to-zero coordinates yields precisely the separation inequality in the table. [Staircase and clone audit](../src/exact_certificates/exp3_coding_lb/audit.py) · [Integer clone witnesses](../certificates/exp3_coding_lb/clones.jsonl)

## Proposition 2. Shared codebook and score bound

The encoder and decoder use the same public inputs to build the ordered codebook. If every candidate score has absolute error at most $\delta$, the encoder's tie band $\tau$ gives $s_{\rm selected}\le s_{\rm anchor}+\tau+2\delta$. The inequality compares actions at the same state. [Encoder and tie rule](ALGORITHM_SPEC.md)
