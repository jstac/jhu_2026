Lecture 1: HPC with JAX

A quick demo a la 'fun with jax' showing automatic speed gains.

Maybe mention CBC outcome

Then discuss how not all parallelization is automatic -- algos might need to be
adjusted.

- Show Schelling vs parallel Schelling
- Show simulation to obtain unemployment rate as in the McCall lecture.  

(In both cases, we end up computing more than seems logical in order to
parallelize efficiently.  Note that you seem to avoid it with jax.lax.cond but
actually the JAX compiler executes both branches.)


Lecture 2: ADP intro

Work through some of the examples in DP2 Ch 1

- Point out various failures of contraction properties (incl no discount opt stop, state-dep discounting)
- Discuss non-recursive cases
- Discuss cases that fall outside of Bertsekas' abstract dynamic programming
- Discuss policy gradient methods
- Maybe discuss distributional DP
- Set up ADP theory --- one theory to rule them all

Lecture 3: ADP theory

- Some pospace results and their applications
- Maybe RL?

