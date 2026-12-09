# Notebook 19: the review (2026-12-07)

The notebook as committed in bec88f1 was reviewed by two agents working apart: a premise reviewer (Claude Opus), which
asked whether each claim survives the other plausible reading, with a rule that any result far from its source be
reproduced from raw data; and an audit (Claude Sonnet), which traced every number, read the code, checked the freeze and
re-ran the notebook. Neither changed the repository. Their scripts and outputs are kept outside it, beside the
notebook's cell files (`next_scratch/nb19/review_2026_12_07/`), because they read Nasdaq's files.

## What was reproduced

- **Every figure, from Nasdaq's raw messages.** The premise reviewer decoded the raw ITCH extracts of the four stocks
  with a decoder of its own (not `lob.itch`), rebuilt the book, batched the executions as the book does, and computed
  every figure of the two tables on all eight stock-days, with its own counts of market orders: they equal the
  notebook's.
- **Every figure, from the frames, by other code.** The audit re-implemented the measurement in plain loops (three
  groupings, the seeded bootstrap, the half hours, the counts) and matched the notebook bit for bit on all eight
  stock-days. The hand-made day's expected values were worked out again by hand.
- **The book's values.** All 44 of the notebook's book values equal Tables 11.1 (page 214) and 11.2 (page 221); the
  premise reviewer transcribed both tables for all ten stocks.
- **The freeze and the run.** Every cell hash in `FREEZE.txt` and its combined hash reproduce; only `04_functions.py`
  changed after the freeze, as listed, and the frozen and changed code give the same figures wherever the frozen one
  ran. A re-run differs from the committed outputs only in the seconds each stock-day took; without the data the
  notebook finishes with no error.

## What was wrong, and what was done

1. **A false sentence in the freeze record.** `FREEZE.txt` and the limitations said no figure of the four stocks had
   been printed or read when the assertion was replaced. The stopped first run's figure cell had drawn INTC's first-day
   panel (without axis labels), though no number had been printed. Corrected in both, with the time the added cell was
   first run (14:05, not 14:20). `FREEZE.txt` keeps its first text and states the corrections below it.
2. **Expectation 7 was judged too harshly.** CSCO's second-day $f$ is 0.9997, below 1, so by its text the expectation
   held there. The identity cell now prints four decimals, and the conclusions say so.
3. **AMZN in cents is not like for like.** Its price was 3.90 and 4.20 times its 2015 mean (the book's Table A.1); in
   basis points of price its $R(1)$ is 0.61 and 0.33 times the book's. A cell was added that prints the prices and
   AMZN's figures in basis points, and the readings and conclusions now say this.
4. **The book's $f$.** The claim that Table 11.2's $f$ does not follow from its own other columns survives: on all ten
   rows the printed $f$ is 0.14 to 0.60 below the $f$ the row's $C(1)$ and $R_\pm(1)$ imply, far outside rounding. But
   the notebook had said the book's text describes no other computation, and its footnote 9 does point to one for
   large-tick stocks: the modified mid-price of footnote 6. Measured by the premise reviewer on these days (the next
   move's chance by volume imbalance at the touch, in bins of 0.05, estimated on the same day), $f$ wholly on that mid
   is 1.052 and 1.076 on INTC, whose $R_+(1)$ stays above $R_-(1)$ on it, 0.806 and 0.811 on CSCO, 0.888 and 0.846 on
   MSFT, and 0.775 and 0.804 on AMZN, where that mid is nearly the plain one. With the chances estimated only at the
   states just before market orders, INTC's is 0.9999 and 1.0001 ($R_+(1)$ and $R_-(1)$ equal) and the others' 0.70 to
   0.82, so INTC's excess over 1 depends on the estimator. Only with $C(1)\,R(1)$ left on the plain mid is it below 1
   everywhere: 0.760, 0.515, 0.697 and 0.770 on the first day (INTC, CSCO, MSFT, AMZN) and 0.882, 0.615, 0.698 and 0.789
   on the second, because $R(1)$ on that mid is 0.64 to 0.83 times the plain mid's on the large-tick stocks (on INTC
   that alone takes $f$ below 1); a microprice in its place gives 0.45 to 0.79 as well. So these days give the
   footnote's reading only partial support. The book does not list its large-tick stocks (it names INTC and CSCO as
   such, and Table 11.1's caption speaks of "small- and large-tick stocks"); its page 221 pairs $R_+(1)$ below $R_-(1)$
   with small ticks and the "inverted" case with large ones, which fits the five rows where $R_+(1)$ is above $R_-(1)$.
   The reading cannot reach TSLA, AMZN, GOOG and PCLN, at 13 to 95 cents a spread, whose gaps are 0.33 to 0.43; FB (1.21
   cents, gap 0.59) is not classed. And the book says it keeps the plain mid throughout. The notebook names the footnote
   and its limits; the reviewer's measurements are recorded here only. The premise reviewer also found PCLN's $R(1)$ in
   Table 11.1, 15.30, below both of its $R_\pm(1)$ in Table 11.2 (15.67 and 16.99), which one average over one set of
   orders cannot give, and the second review found more: on six of the ten rows Table 11.1's $R(1)$ is not what Table
   11.2's columns give, even allowing for the rounding of both (beyond the rounding, by 0.0002 and 0.0012 cents on INTC
   and TSLA, and by 1.3% to 6.2% of Table 11.1's value on SIRI, AMZN, GOOG and PCLN). So the two tables are not one
   computation over one set of orders: other orders, the year's days averaged another way, or a misprint would each do
   it (on this notebook's two days, pooling the orders against averaging the days gives gaps of 1.6% to 6.9%, and on
   CSCO an $R(1)$ outside both $R_\pm(1)$). At the printed digits Table 11.2's columns still give Table 11.1's $R(1)$ to
   within about 8% (SIRI's 0.0627 against 0.058), where $f$ is 0.14 to 0.60 off. Section 4 now says this, and that its
   reading with Table 11.1's $R(1)$ mixes the two tables. The premise reviewer's point that Table 4.1's share of market
   orders meeting a hidden order inside the spread (0.031 and 0.034 on CSCO and INTC in 2015) suggests that the book's
   $N_{\mathrm{MO}}$ leaves out the orders that traded only with hidden ones was noted and not adopted: it compares 2015
   with 2019, and the notebook leaves the question open.
5. **Hidden shares.** The book's Appendix A.1 sums the volumes of every execution it batches, and does not set hidden
   ones apart, so its order size most likely counts them; the notebook had called this open. The notebook's figures keep
   the frozen visible-shares definition, and its text now says which variant matches the book (the difference to
   $P[\mathrm{MO1}]$ is 0.039 at most).
6. **What the checks can show was overstated.** A quote read one row late (after the order's first execution) moves most
   figures nearer the book's in cents: $R(1)$, $\Sigma_R$ and $R_+(1)$ on all 8 stock-days, $R_1(1)$ on 7,
   $P[\mathrm{MO1}]$ and $R_-(1)$ on 6. It moves $R_0(1)$ away on all 8, to 3.1 to 8.3 times the book's (1.2 to 2.5
   times with the row used here), and the spread on 5 (INTC's first day, MSFT's and AMZN's two; on the large-tick stocks
   it goes from 1.005 to 1.031 cents to 1.13 to 1.33). With AMZN in basis points of its price, $R(1)$ and $\Sigma_R$
   move nearer on 6 of 8 and $R_1(1)$ on 5, and the spread away on 3. So the comparison with the book would not show
   such a quote plainly, and it cannot show that each quote is right. (A quote read after the order's last execution
   would show: $R_1(1)$ and $P[\mathrm{MO1}]$ fall to about half the book's on the large-tick stocks.) And the second
   computation through `lob.feeds` reads the same frames, with their grouping and sides, and shares the arithmetic, so
   it checks the notebook's reading of the frames, not the frames. The title, section 4 and the conclusions now say so,
   and point to notebook 18's decoder check and to this review.
7. **Smaller corrections.** "The first half hour is the busiest" held on 3 of 8 stock-days (now: the busiest has more
   than twice the orders of the quietest, printed by the new cell); the within-day standard errors are not smaller than
   the gap between the days for every figure (now said of INTC's $R(1)$ only); "0.94 to 1.21 times" applies to the
   large-tick stocks; $\Sigma_R$'s root is the table caption's, not the equation's on page 215; "exactly when" needs
   $0 < C(1) < 1$ and $R(1) > 0$; the table and figure no longer set $f$ over the book's; and the notebook does not
   print "one line a cell" without its data.
8. **A detail, no measured value moved.** For 178 aggressive orders over the eight whole days (135 of them MSFT's first
   day, none AMZN's), the row before the first execution is a paired reduction at the same nanosecond (the non-printable
   half of a trade, which `lob.itch` writes as a reduction), so the opposite queue read there is already smaller by its
   shares, where `lob.feeds` reads the queue before it (on MSFT's first day, 300 shares where `lob.feeds` has 400). The
   two computations still agree on every figure to the last digit. The notebook's code is unchanged; its checks now say
   only that the orders, their signs and the comparison of each order's size with the queue agree, not that every quote
   does. A wider choice lies behind this: the book does not say which row of its order book is the one just before a
   market order. Reading the book as it stood before anything else at the order's nanosecond, instead of in the row
   before its first execution, changes the quotes of 59, 48, 198 and 6 orders in the window on the first day (INTC,
   CSCO, MSFT, AMZN) and 24, 25, 45 and 1 on the second (measured by the premise reviewer from the raw messages, and
   again by the second review from the frames). It raises $R_0(1)$ by 3% to 20% on the large-tick stocks (CSCO's second
   day from 0.0276 to 0.0331) and by under 1% on AMZN, lowers $P[\mathrm{MO1}]$ by 0.004 at most, leaves $R(1)$ as it is
   and changes no verdict, though the ranges the conclusions quote move a little ($R_0(1)$ over the book's 1.4 to 2.5
   rather than 1.2 to 2.5). The limitations now list it.
9. **Outside the notebook.** Notebook 08's recipe for writing an ITCH day as LOBSTER's files lacked
   `from lob import itch` and the folder it writes to (`save_lobster` does not make it); both lines were added and the
   recipe was run on CMCSA. The docs gained notebook 19 in their contents and corrected its run time (about half a
   minute with the kernel's start) and its behavior without data; `make notebooks` now runs it only where all three
   frames files of all eight of its stock-days are present.

## A second review (2026-12-09)

The revised notebook and these records were reviewed again before being committed, by two fresh agents working apart: an
audit (Claude Sonnet), which rebuilt the notebook from its cell files, re-ran it, recomputed every hash in `FREEZE.txt`
and traced each of the 812 numbers in the changed text to an output, the book or the first review's recorded outputs;
and a premise reviewer (Claude Opus), which recomputed every figure from the frames with its own code, derived the
identity for $f$ from the book's definitions, and asked whether each revised claim says more than its evidence. Each
finding was then given to another agent told to refute it; all thirteen survived, some with a corrected fix, and none
moved a measured value. What was corrected:

- Items 4, 6, 8 and 9 above, as they now read: a quote read a row late moves the spread away too, and the comparison
  would not show it plainly, rather than cannot catch it; $f$ wholly on the modified mid stays above 1 on INTC; the book
  does not class FB; its two tables are not one computation; the choice of the row before a market order.
- The notebook's title, section 4, conclusions and limitations, the same way. Expectation 7 now says that MSFT's $f$,
  like CSCO's on the second day, is within a standard error of 1; the effect of hidden shares on AMZN's
  $P[\mathrm{MO1}]$ is 0.038 to 0.039.
- "No figure changed", said of the changes after the review in `FREEZE.txt`, the limitations, the docs and HANDOFF: the
  plot did change, so it now reads "no measured value changed".
- The docs and HANDOFF: "in cents" where they say the figures are nearer the book's on the second day, and one count of
  the changes after the freeze.
- The Makefile: `make notebooks` counted only the eight messages files, where the notebook needs the messages, book and
  hidden files of each stock-day; with some missing it would have replaced the stored outputs with a run that skipped
  its measurements. It now counts all 24.

Their scripts and outputs are kept beside the first review's, outside the repository
(`next_scratch/nb19/review_2026_12_09/`).

A last check of these corrections (the same day; again a Sonnet audit and an Opus premise reviewer, each finding put to
an agent told to refute it) found every one applied wherever it belonged and no measured value or verdict moved, and ten
smaller points in the new sentences, all real and all applied: the two tables are shown not to be one computation over
one set of orders, which is less than "not over the same orders"; the six rows' gaps are now on one basis, beyond the
rounding; INTC's $f$ on the modified mid depends on how its chances are estimated; the other choice of row changes no
verdict, though some ranges move a little; the counts of orders are in the window; expectation 7's distances from 1 are
rounded more loosely; and two wordings in HANDOFF and one long line. Its scripts and outputs are in
`next_scratch/nb19/review_2026_12_09/last_check/`.
