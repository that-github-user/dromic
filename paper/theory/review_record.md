# Review record

Both papers went through adversarial review rounds. The reviewers were AI assistants that worked
independently of each other, with new ones in every round. They could run code but not change the papers.
In rounds 1 and 2, reviewer A took the position of the author of GeographicLib, reviewer B that of a
mathematician, and reviewer C that of an editor. Every objection was checked before it was accepted or
refuted. "Alg." is the algorithm manuscript, and "Th." is the theory paper. Numbers of theorems are those
of the current versions.

## Round 1

### Reviewer A (numerics, fairness of the comparisons)

A tested the solver with 626,000 own comparisons and found no missed crossing and no wrong formula.
The objections concern what the papers said about it.

| | Objection | Decision | What changed |
|---|---|---|---|
| A1 | "264,000 tests" of completeness were mostly tests of the gap to both curves, which cannot reveal a missed crossing | accepted | New reference that uses none of our theorems, and a new test with 1.2 million pairs. It is now the evidence in the abstract, in Table 1 and in Section 6.1. Tests of the gap are reported separately |
| A2 | "A search within one revolution fails in almost half of the cases" and "Newton's method returns surplus points below a millimeter" are false | accepted | Both sentences came from the original manuscript. A script now counts the cases (about 5 percent), and the surplus points are reported where they occur, below 0.1 millimeters |
| A3 | The factor 608 compared compiled code with a loop in Python, and times of lists were set against times of single calls | accepted | Factor deleted. All tables show times in a list and alone, and the methods are also compared in the same compiled code |
| A4 | "Without iteration" was not defined, and with our coordinate and function Y a few Newton steps would do as well | partly accepted | The term is defined, all evaluations are counted, and the test of Newton's method on Y is reported. The title stays, because no query on the Earth iterates |
| A5 | The crossing of two geodesics does not come from the quotient of two sums | accepted | Corrected in both papers |
| A6 | The bound of 0.21 nanometers was given without "in exact arithmetic" and without "oblique" | accepted | Added wherever the number appears. The truncation of Karney's series is stated |
| A7 | The quotient itself is known | accepted | Luck and Stevens, Ioakimidis, Austin, Kravanja and Trefethen, Berrut and Trefethen, and Boyd are cited. The papers claim the function Y, the coordinate, and the uniform bound |
| A8 | PyGeodesy already solves one mixed problem, after a program by Karney | accepted | Named in both papers. Sodano is cited for the inverse problem |
| A9 | Accuracy and time came from two different builds of GeographicLib, with 2,000 problems per kind and without the categories of Karney's test set | accepted | One build for both, 10,000 problems per kind, and all nine categories. This test revealed a defect of our solver, see below |
| A10 | The papers used different letters and cited each other without theorem numbers | accepted | Same letters, a dictionary, and numbers |
| A11 | 44 pieces in the theorem, 72 in the solver | accepted | Both numbers are given |
| A12 | The tolerance of 20 nanometers holds only up to rounding errors, and the final check was not explained | accepted | Both are explained |
| A13 | Restrictions were missing in the table of related problems | accepted | Added |
| A14 | Two tables showed different times for the same problem | accepted | All tables are written from one run |

**A defect that A9 brought to light.** For points of exactly opposite latitudes whose longitudes differ
like those of two consecutive vertices of a geodesic, all samples have the same value to rounding errors.
The compiled solver then fell back to Karney's method, the interpreted version returned no result, and the
version for JAX returned a wrong one. All three now recognize the case without iteration, and new tests
cover it.

### Reviewer B (mathematics)

B followed or tested all proofs and found no false theorem and no failing proof.

| | Objection | Decision | What changed |
|---|---|---|---|
| B1 | The abstract and the introduction of Th. had lost the hypothesis "oblique" | accepted | Restored, with one sentence that defines it |
| B2 | Same as A5 | accepted | Corrected |
| B3 | Zeros of dG are not only tangencies | accepted | Corrected in two places |
| B4 | References broken by the new order of the sections | accepted | Repaired |
| B5 | Same as A13 | accepted | Added |
| B6 | The flattening adds singular points inside the unit disc | accepted | Stated in both papers, checked numerically |
| B7 | "Every crossing is a quotient" should say "up to an error" | accepted | Corrected |
| B8 | The shape of the pair does not enter only through H | accepted | Corrected |
| B9 | Theorem 8 needs a disc that exists only for short windows | accepted | Condition added |
| B10 | Two short steps were missing in the proof for ρ = 1 | accepted | Added |
| B11 | The meridian case in the proof of Alg. Theorem 2 was described wrongly | accepted | Corrected, the bound is unchanged |
| B12 | "The only case with infinitely many crossings" was too strong | accepted | Restricted to curves of finite length |
| B13 | A fourth bound rests on a computation | accepted | Named, with its script |
| B14 | Jaoui and Kirby treat only the eccentricity one | accepted | Corrected after reading the source |
| B15 | "We tested every result" was not true | accepted | Now "the quantitative results", with a list |

One suggestion was refuted: to move the related problems into a third paper. They stay as a supplement at
the end of Th., because they support the main results and cost the reader nothing.

### Reviewer C (editor)

| | Objection | Decision | What changed |
|---|---|---|---|
| C1, C2, C10 | Same as A1, A6, A3 and A9 | accepted | See above |
| C3 | The abstract promised all crossings with work known in advance | accepted | It now names the two queries and speaks of bounded work |
| C4 | "Formula" and "closed form" contradicted each other | accepted | New titles, and "approximates" where it is an approximation |
| C5 | Figure and table of Th. showed windows that the theorem does not cover | accepted | Both computed again with short windows |
| C6 | The first answer hid that complete curves cross infinitely often | accepted | Said at once |
| C7 | The figure of the first-integer rule marked a wrong candidate | accepted | Redrawn |
| C8, C9 | Notation and division of labor between the papers | accepted | See A10, and a paragraph in both introductions |
| C11 | No reason was given for fixed samples | accepted | New paragraph in the introduction |
| C12 | Section 4 of Alg. was hard to follow | accepted | Rewritten, and an example from Cape Town to Tokyo |
| C13 | Th. repeated itself and hid its four answers | accepted | Shorter front, series moved to an appendix. The order of the four questions stays, because each answer uses the one before |
| C14 to C18 | Missing formulas, double meanings, hidden results, language | accepted | Corrected. The order of Section 3 of Alg. stays, with a signpost for readers who want only the main rule |

## Round 2

Three new reviewers read the corrected papers and the record above. None of them found a fatal flaw, a
false theorem, or a failing proof. Two asked for a minor revision of both papers. The third asked for a minor
revision of Alg. and accepted Th. All three wrote that a third round is not necessary if their objections are
settled, so there was none. The corrections were checked with the scripts named below.

### Reviewer A (numerics)

A compared the solver in both directions with an own reference in 80-bit arithmetic, for about 600,000
queries that included exact meridians, parallels, shared end points, and points next to vertices or to the
antipode. One rare defect was found.

| | Objection | Decision | What changed |
|---|---|---|---|
| A1 | For two lines the new completeness test could not see a false crossing with a smaller cost | accepted | The test now compares in both directions, checks the place and both lengths to a micrometer across the curves, and notices all 13,115 results that were falsified on purpose. The full run found no error in 1,196,218 pairs |
| A2 | "The smaller error in every pair of numbers" depends on the random numbers for the direct problem | accepted | Both direct problems were repeated with eight other sets. Medians and 99% quantiles stayed smaller in all 64 cases, and the largest errors in 60. The text says so |
| A3 | "3.0 to 15 times as fast in the same code" compared vector code with scalar code at two distances | accepted | Times at six distances. The papers now claim 2.5–4.6, and a table shows the other factors with their reason |
| A4 | Next to a pole the query for the next crossing could return the crossing behind the start again | accepted | Corrected in the compiled version, with tests in both languages. The interpreted version was right |
| A5 | "A gap of at most 2.3 nanometers" at contacts rested on two examples | accepted | New test with 20,000 random contacts. It revealed a second weakness, see below |
| A6 | The derivatives are less accurate for short segments | accepted | All four medians are given |
| A7 | "At most 26 pieces" was counted in the interpreted version | accepted | Said, and the compiled version is described |
| A8 | Different version numbers, and 20 against 22 ns for the same problem | partly accepted | The text explains both. The version number changes with the release, which is the author's step |

**A weakness that A5 brought to light.** If a geodesic stays close to the equator, the solver found its
crossings with a parallel next to the vertex from a difference of two numbers close to one. The gap between
the curves reached 4 micrometers in the new test, for a geodesic within 0.01 degrees of the equator. Both
versions now use the smaller terms, the gap stays below 2.2 nanometers, and new tests cover the case.

### Reviewer B (mathematics)

B followed the proofs of both papers and tested the hand estimates on about 10,000 configurations.

| | Objection | Decision | What changed |
|---|---|---|---|
| B1 | Two sentences in Section 6.2 of Th. were false as worded (the class of functions, and what a small loop permutes) | accepted | Corrected. Appendix G had the right definition |
| B2 | The bound of 0.21 nanometers "on the Earth" was proved for flattenings up to 1/298 only | accepted | Proved up to 1/290, which covers all reference ellipsoids in use for the Earth |
| B3 | "Oblique" was missing in three places and not defined in Alg. | accepted | Defined and added. The case of a meridian is explained |
| B4 | "Is there an exact formula? No." contradicts the exact series of the paper | accepted | The question now asks for a closed form |
| B5 | The bound with the solver's polynomials was not proved in print for points next to the antipode | accepted | Proved. The samples are exact values of a second function, to which the same proof applies. The script no longer contains an estimated factor |
| B6 | The statement on bearings is false if one place is a pole | accepted | Condition added |
| B7 | Between two vertices the azimuth depends on the latitudes like a cube root, not like a square root | accepted | Corrected, with the formula |

### Reviewer C (editor)

| | Objection | Decision | What changed |
|---|---|---|---|
| C1 | Same as A1, and the second scan of the reference was not mentioned in the main text | accepted | Section 6.1 reports the 22 repeated scans |
| C2 | An editor needs a citable companion, a release behind the version number, and a person who takes responsibility | open | Only the author can do this. See the open decisions |
| C3 | "No closed form, so only an approximation is possible" does not follow | accepted | Corrected in both papers |
| C4 | Five sentences on times and comparisons were unclear or too favorable | accepted | Corrected. The accuracy against GeographicLib stays in the abstract, next to the proved bound and the factor in time |
| C5 | A sign was missing between the formula and the example | accepted | One sentence and a reference to the table |
| C6 | Th. had no table of contents, and its abstract was too long | accepted | Added, and shortened to 249 words |
| C7 | Fourteen changes of wording | accepted | Made |

C also asked whether Stuart (Journal of Navigation, 2017) treats this crossing. It does not. The paper covers
great circles that cross a meridian or a parallel, and sailing along a rhumb line.

## New material after round 2

On December 25 and 26, 2026, three things were added.

1. **Shorter proofs of Theorems 7 to 9 of Th.** (Appendices C to E). They need no script any more, and one function Y,
   the solution τ of the cubic equation, serves every oblique loxodrome.
2. **More general statements.** Theorem 8(b) now covers every ellipsoid, and Theorem 9(a) covers every flattening f < 1 with
   windows whose length depends on f. The bound for the Earth fell from 0.21 to 0.16 nanometers.
3. **A machine check.** The proof assistant AnTT has verified Proposition 1 to Theorem 9 of Th. for every f < 1 and the central
   parts of four results of Alg. Appendix M of Th., Appendix B.7 of Alg., and the README of the formal proofs say what
   the check covers and what it does not.

This material went through three more rounds.

## Round 3 (new material)

Three reviewers read the new material, A the new proofs, B the formal statements, and C the numbers, the scripts, and all
changed sentences. A fourth reviewer, D, read both papers as a whole. None of them found a wrong theorem or a wrong step
in a proof. A and C tested Theorem 9 with about 55,000 crossings of their own and found no violation. D asked for a major revision of
both papers, because of the scope of Th., the missing address of the companion, and the missing comparison of sixteen
samples with a few Newton steps. A few entries of the tables were completed only in round 4, which the tables say.

### Reviewer A (new proofs)

| | Objection | Decision | What changed |
|---|---|---|---|
| A1 | The proof of Theorem 8 does not say why all six coordinates are analytic | accepted | Appendix D.2 gives their derivatives, and the machine check now covers all six |
| A2 | The introduction leaves out that 16 points serve one short window | accepted | Added, together with the remark that the windows of an oblate ellipsoid become shorter as it becomes flatter |
| A3 | Four numbers of samples come from a search over geodesics, not from the written estimate | accepted | Said in Appendix D |
| A4 | The smallest height at Re σ = 0 was stated without a reason | accepted | A formula shows it |
| A5 | Two printed roundings do not support the inequality next to them | accepted | More digits |

### Reviewer B (formal proofs)

| | Objection | Decision | What changed |
|---|---|---|---|
| B1 | The instructions to repeat the check fail at the first command | accepted | Corrected, and tested from an empty cache |
| B2, B3 | The check covered only part (b) of Theorem 9 for f ≥ 0, and three of six coordinates in Theorem 8 | settled | The check covers all parts and all coordinates. Part (b) of Theorem 8 has its printed form since round 4 (E1) |
| B4 | Compiled arithmetic and the reading of the source text are trusted parts that were not named | accepted | The README names both. The papers name the first one, and say since round 4 that a reader has to judge the formal statements |
| B5 | The list of definitions that a reader has to read was incomplete | accepted | Longer list, completed in round 4 (E6) |
| B6 | Seven of the ten false statements only showed that a proof belongs to its statement | accepted | Replaced by three false versions of Theorem 9 that were carried into all lemmas. Each was refused at an inequality |
| B7 | The papers did not say where the check begins | accepted | For Th. it begins with the rates of the geodesic and the crossing equation, for Alg. with the equations of the two curves. Clairaut's relation and the reductions by symmetry are not part of it |
| B8, B9 | Old comments and inexact phrases | accepted | Corrected |

### Reviewer C (numbers, scripts, changed sentences)

| | Objection | Decision | What changed |
|---|---|---|---|
| C1 | One largest error in the table of tests was true on WGS84 only, and one row counted quotients as crossings | accepted | Both numbers are given, and the script prints them |
| C2 | The explanation of Theorem 7 never used the strip that the theorem needs | accepted | Rewritten |
| C3 | Same as A2 | accepted | See above |
| C4 | A sentence on functions that are real only at real points is false next to the circle | accepted | Restricted to a slightly smaller disc |
| C5 | "Below 0.21 nanometers" did not follow from the printed bound | settled | The new bound is 0.1595 nanometers, printed as 0.16 |
| C6 | Two sentences of Alg. did not fit the companion | accepted | Corrected |
| C7 | The papers said less about the limits of AnTT than the README | accepted | Both papers now call it unmaintained and name the known gaps |
| C8 | The original source of the sharp bound (Remizova 1963) was missing | accepted | Cited |
| C9 | Two letters had two meanings | accepted | New letters |
| C10 | Old labels in the scripts, and two results that no script printed | accepted | Corrected, and the script now prints Table 1 and the numbers of Figure 4(b), the largest error of all four windows since round 4 |

### Reviewer D (both papers as a whole)

| | Objection | Decision | What changed |
|---|---|---|---|
| D1 | The companion that carries the main bounds of Alg. has no public address | open | Only the author can give it one. The heading of Theorem 8 of Alg. now names its source |
| D2 | Alg. has no comparison with a fixed number of Newton steps | partly accepted | Alg. now says that a few such steps would need fewer evaluations and could be faster in long lists, and that they lack a proved bound. We did not build this variant, so there is no timing |
| D3 | Appendices J and K of Th. solve five other problems that neither title nor abstract names | partly accepted | Abstract and introduction name them as a supplement. Whether they become a third paper is a decision for the author |
| D4 | "The argument does not need the poles at infinity" is true for part (a) of Theorem 10 only | accepted | Corrected |
| D5 | The statement on exact counting holds only for a loxodrome given by a point and a bearing | accepted | Condition added |
| D6 | The bound of Alg. assumes exact samples, and the truncated series can shift a contact by some tenths of a millimeter | accepted | Said next to the theorem, with better numbers since round 4 (G4) |
| D7 | The test of Theorem 12(b) did not include great circles through two points | accepted | Added, 30.5 million pairs without a tangency |
| D8 | Rounded factors, "in lists", and "none of our theorems" | accepted | Corrected in abstract and tables |
| D9 | A definition stood only in an appendix | accepted | Moved to Section 4.1 |
| D10 | Theorem 1 of Alg. had no owner, and Theorem 2 was cited beyond its range | accepted | Source named, and range extended to f < 1, in the table of symbols and the web pages since round 4 |
| D11 | A loxodrome along the equator was missing in the proof of Theorem 2 of Alg. | accepted | Covered |
| D12 | Author name, tables inside the bibliography, one letter with two meanings | accepted | Tables and letter corrected. The name is open |

## Round 4 (new material, revised)

Three new reviewers read the revised material, E the formal statements, F the printed proofs of Lemma 6 and Theorems 5, 7,
8, and 9, and G the numbers, the scripts, and the changed text. A fourth new reviewer, H, read both papers as a whole.
None of them found a wrong theorem or a wrong step in a proof. They tested the results with programs of their own. F computed 988,023 quotients for
Theorem 9 and 3.5 million points for Theorem 7, G 475,000 quotients, and H, among other things, the exact number of
crossings of 64,900 pairs and 40,228 pairs of shortest segments. No statement failed. E rated one objection as major (E1), and H two
(H1 and H2). H asked for a minor revision of both papers.

### Reviewer E (formal statements)

| | Objection | Decision | What changed |
|---|---|---|---|
| E1 | Theorem 8(b) was verified in a weaker form than printed, because the constants could depend on the flattening | accepted | The printed form is now verified. The proof is E's |
| E2 | The papers described the formal proof of Theorem 4(a) wrongly | accepted | Corrected |
| E3 | The sum over the pieces in Corollary 3 was not verified, and four sentences did not say so | settled | The whole corollary is now verified |
| E4 | The formal proof of Theorem 5 differs from the printed one, and nothing said so | accepted | Said |
| E5 | The crossing equation, the model of a random great circle, and the restriction of a limit to real numbers were not named | accepted | The first two are named, and the limit is now verified for complex numbers |
| E6 | The guide to the formal statements was incomplete, and one command did not work as written | accepted | Completed and tested |

### Reviewer F (printed proofs)

| | Objection | Decision | What changed |
|---|---|---|---|
| F1 | Appendix C used that G is analytic in its domain, but did not say why | accepted | The reason is given |
| F2 | The explanation of Theorem 7 in the main text was true only to the right of the node | accepted | Restricted, with a remark on the reflections |
| F3 | One of the 36 bounds in Table 4 was too large by one | accepted | The script searches a finer grid and finds 65 |
| F4 | The length of a quarter turn does not fit the southernmost point | accepted | Deleted |

### Reviewer G (numbers, scripts, changed text)

| | Objection | Decision | What changed |
|---|---|---|---|
| G1 | The introduction of Th. claimed interval arithmetic for a bound that rested on numbers with 45 digits (Proposition 38) | accepted | `inverse_bound.py` now proves this bound in ball arithmetic |
| G2 | One of the reasons for fixed samples holds for a single pair only | accepted | Alg. says so in its introduction, and that a few Newton steps could be faster in a long list |
| G3 | The tests of Newton's method contained no exact contact, although the text said so | accepted | Corrected |
| G4 | The effect of the truncated series at a contact was understated, and Table 1 of Alg. left out a condition | accepted | Typically less than a millimeter, some meters at a triple contact, checked with a computation of our own. The table now says "with exact samples" |
| G5 | One check compared its errors with a bound that the theorem does not give for these windows | accepted | Corrected. The errors are far below both bounds |
| G6 | One of the two tests of Theorem 12(b) contains no tangency, but the text read as if it did | accepted | Both numbers are given |
| G7 | Leftovers of older versions, most of them in the web pages | accepted | Corrected |
| G8 | Four small numbers | accepted | Corrected |
| G9 | Four entries of this record said more than was done | accepted | Corrected above |

### Reviewer H (both papers as a whole)

| | Objection | Decision | What changed |
|---|---|---|---|
| H1 | The archive cited in both papers holds an earlier version of Alg. under another title, and no software | accepted, partly open | Alg. says so, and Th. no longer cites this archive. New archives are the author's step |
| H2 | Both papers made a statement about Sjöberg (2002) that nobody had read there | accepted | The sentence on mixed pairs is deleted in Alg. Both papers still say that Sjöberg (2002) treats two loxodromes as well, and Alg. that he uses numerical integration and iteration. This follows the abstracts on the publisher's pages. The web pages of the software keep their own references to this paper. Later the author shared the paper, and both papers now mention its closing remark on arcs of different types (p. 119) |
| H3 | A triple contact moves by meters | accepted | See G4 |
| H4 | Theorem 12 never covers a loxodrome between two places in decimal degrees | accepted | Said in the introduction and after Corollary 13 |
| H5 | "At most 80 windows" and "at most 7 values of Y" need a condition | accepted | Added. The solver treats all other geodesics as meridians |
| H6 | The status of AnTT stood only in the appendices | accepted | Named in both introductions |
| H7 | "Kepler's equation has no closed form" needs its source | accepted | Liouville, after Rosenlicht |
| H8 | The pairs that the test of completeness left out, and the time of the derivatives, were not in the main text | accepted | Added |
| H9 | The proof of Theorem 2 of Alg. used two properties of shortest segments without a reason | accepted | Proved for every f < 1, from two symmetries |

## Round 5 (new material, last round)

Three new reviewers took part. Reviewer I read the formal statements that were new since round 4, J the changed text, the
scripts, and the web pages, and K both papers as a whole. Again none of them found a wrong theorem or a wrong step in a proof. I
compared the count of Corollary 3 with a direct search in more than 5,000 cases and carried eight false versions of the new
statements through the lemmas, all of which AnTT refused. J repeated the new estimates and integrated geodesics in space. K
recomputed samples from all parts of both papers. K rated one objection as major (K1) and asked for a minor revision of both papers.

### Reviewer I (formal statements)

| | Objection | Decision | What changed |
|---|---|---|---|
| I1 | The formal Corollary 3 allowed another division of the arc for each offset, and it did not say that the division contains every division point | accepted | The literal form is now verified. The proof is I's |
| I2 | Three descriptions of Corollary 3 were not exact | accepted | Reworded in Table 10, in the README, and in the files |
| I3 | The list of starting points left out the equations for latitudes and lengths | accepted | Added |
| I4 | One command prints a statement but not the definitions in it, and three names were missing in the guide | accepted | Added |
| I5 | Open question 2 has a trivial answer for parallels | accepted | The question now says "oblique" |

### Reviewer J (changed text, scripts, web pages)

| | Objection | Decision | What changed |
|---|---|---|---|
| J1 | Three sentences of Th. on curves that touch said too much | accepted | Conditions added (sphere, data in decimal degrees, complete loxodrome) |
| J2 | The conclusion of Alg. gave the error bound without "exact samples" | accepted | Added |
| J3 | An equation in the proof of Proposition 3 of Alg. holds only up to a small term | accepted | Term added, with the reason why it does not matter |
| J4 | Two special cases in the new argument on shortest segments had no reason | accepted | Added |
| J5 | The time for the derivatives had no conditions and no source | accepted | Both given |
| J6 | Leftovers in the web pages and in comments of the script | partly accepted | Corrected. The references of the web pages to an equation of Sjöberg (2002) come from the original documentation and stay |
| J7 | Some entries of this record were not exact | accepted | Corrected above |

### Reviewer K (both papers as a whole)

| | Objection | Decision | What changed |
|---|---|---|---|
| K1 | Alg. sent loxodromes along a meridian to closed formulas that do not exist | accepted | The solver has always treated them by the general method. Alg. now says so. Theorem 9 of Th., Theorem 8 of Alg., and the machine check now include them (T = 0), and the test of completeness has a new family of 20,000 such pairs, without a missed or false crossing |
| K2 | Alg. gave no formula for the critical value at imaginary arcs | accepted | Reference and explanation added |
| K3, K6 | Same as J1 and J2 | accepted | See above |
| K4 | "One sample gives the distance between any two points" contradicts the next half sentence, and a bound for the distance from a curve was not said to be missing | accepted | Both corrected |
| K5 | "Each further sample gains more than one decimal digit" is true on average only | accepted | Corrected |
| K7 | The caption of Table 1 of Alg. did not fit two rows, and the limit of 44 pieces needs flattenings up to 1/100 | accepted | Corrected, also in the abstract |
| K8 | An angle with two meanings, two words used before their definition, and an incomplete page range | accepted | Corrected |

## After round 5 (not reviewed)

On December 26 and 27, 2026, the following was added. No reviewer has read it. The machine check covers the parts that are named.

1. **A step that certifies itself** (Theorem 9 of Alg., Section 4.4, Appendices B.6 and C.3). The sixteen samples may merge at
   one place. The compiled solver now takes one step with seven merged samples, and two inequalities prove before the step
   that its error is below 9 × 10⁻¹⁸ rad. The proof assistant has verified the whole theorem. Results that fail a check go to
   the sixteen samples as before.
2. **The comparison with Newton's method** (Section 6.4 of Alg.). It settles the open part of D2 in round 3 and G2 in round 4.
   Both variants of Newton's method run in the same solver. With the merged samples the solver is faster and has the smaller
   median error on every list.
3. **A stronger theorem on closed forms** (Theorem 10 of Th., with a new proof in Appendix F). A closed form may now start from all
   functions that are meromorphic in the whole plane and may use linear differential equations of any order. The proof assistant
   has verified its algebraic part. The independence in Theorem 11(c) and Corollary 27 follow from the same lemmas.
4. **Machine check of Theorems 10 to 15 of Th.**, except for Theorem 12(c). Theorem 12 and Corollary 13 take Baker's theorem as
   a hypothesis, and Theorem 11(b) needs Khovanskii's theorem, which is not included.
5. **A new proof of the permutations in Theorem 11** (Appendix G of Th.). The first proof used the theorem of Jordan and
   Wielandt on groups, Picard's theorem, and symmetric powers of the surface. The new one needs only the maximum principle and
   the lemma on two solutions, and the proof assistant has verified it, together with Lemma 26, by which a crossing is not
   algebraic over the functions that are meromorphic in the whole plane. Lemma 23 of the older version is no longer needed, so
   the numbers of later results have changed.
6. **Machine check of the supplement of Th.** The proof assistant has verified Proposition 32 (levers and lengths), Corollary 33
   (derivatives of all orders), Theorem 34(a) and Theorem 35 (two points), Theorem 37 (two geodesics that are not meridians), Proposition 38 (two loxodromes), and
   Propositions 39 and 40 (distances from geodesics and loxodromes). Theorem 34(b) rests on interval arithmetic, as before.
   The proof of Corollary 33 now ends with the shorter argument of the formal proof, a recursion for the numerators.
7. **Fewer steps between two points** (Appendix J of Th., Section 5 and Appendix C of Alg.). Theorem 34(b) now needs one
   geodesic in place of two samples. Theorem 35(c) is new and gives the result for all pairs of points from two geodesics, so
   the eight samples next to the antipode and their proof are gone. One such step is a step of Newton's method with a
   correction for the curvature, from an explicit start and with an error that is bounded in advance. Both papers say so.
8. **An error bound for every distance from a loxodrome** (Proposition 40 of Th.). Parts (b) and (c) are new. They contain the
   rate at which the foot moves, and a bound for the error of each single result. Two geodesics replace three or five samples.

The original acceptance tests of the repository still hold, with one exception. A test in `tests/test_v04_moat.py` demanded that
two ways to compute the same rhumb line agree to the last bit. It now admits relative differences of 4 × 10⁻¹⁶ in the azimuth
and 10⁻¹⁵ in the distance.

## Open decisions for the author

1. **Name, address, and responsibility.** The author line contains an account name. An editor needs a person
   with an address, and, since AI assistants worked on the proofs, a sentence that says who checked them.
2. **Proofs that no machine has checked.** AI review does not replace a specialist, and none is at hand. What remains for the
   referees of a journal are Theorem 12(c) of Th., the steps from Khovanskii's theorem to Theorem 11(b), Theorem 34(b), whose
   proof uses interval arithmetic, and the results on series in Appendix B of Th. For the other theorems in the main text and in the supplement of Th. and for Theorems 8 and 9 of Alg. the
   machine check supports the proofs, and a referee can concentrate on the formal statements.
3. **Preprints and release.** Each paper cites the other, so both should be posted first and cited with their
   identifiers. Release 0.10.0 has to exist before Alg. is submitted, and its archive needs a DOI. The current
   DOI archives the first version of the manuscript under its old title, and Alg. says so. The archived results come from
   the last build before the release. If the code changes before the release, the experiments have to run again.
4. **README.** Its first table says "77x vs C" for geodesics. This factor belongs to 32 processor cores and to
   version 0.9.0. The paper compares one core with one core and finds 4.2 to 97 times for lists, by kind of
   problem. The table should name the number of cores, or be measured again.
5. **Sources that could not be read in full here.** Muehldorf (1990) only as an abstract, Sjöberg (2008) only as an abstract,
   the erratum of Petrović (2014) through a summary, by which it does not concern the crossing, Opitz (1958) and Larkin (1981) through slides by Zemke (2010),
   Sodano (1965) through Karney, and Remizova (1963) through Anand, Jain, and Kumar (2021). The original manuscript said that
   Sjöberg (2002) named mixed pairs as a next step. The author's copy of this paper says on page 119 that the problem could also be
   defined for a mixture of different types of arcs, and both papers now say so in these terms.
6. **Final times.** All times in Alg. and in the web pages are provisional. They come from a shared machine with two cores in a
   data center, whose speed changes by itself. The command `python paper/measure_times.py` measures all of them again on the
   author's computer and then writes the numbers, tables, and figures, so nothing has to be copied by hand. The errors do not
   depend on the computer.

## Earlier rounds on the theory paper

Before it had its companion, the theory paper went through three rounds with three reviewers each. The numbers
are those of the current version. Later additions, such as the bound for all loxodromes and the geodesic
between two points, were first reviewed in rounds 1 and 2 above.

| Round | Finding | What changed |
|---|---|---|
| 1 | "No finite formula" is false, since a quotient of two contour integrals solves the problem | The claim is about closed forms, and the term is defined |
| 1 | "Never tangent" for decimal degrees holds only for oblique loxodromes given by a point and a bearing | Conditions added (Theorem 12) |
| 1 | Two series slowed down without bound close to triple contact | One series for all crossings (Theorem 18) |
| 1 | The theorem on permutations was proved for almost all pairs only | Proved for every pair (Theorem 11) |
| 1 | The third crossing between two places, the opening problem, was not covered | Covered by the last statement of Theorem 10 |
| 1 | The statement on other surfaces was false if a parallel other than the equator is a geodesic | Condition added (Appendix A.7) |
| 2 | Corollary 3 missed crossings where two arcs share an end point | New statement and proof |
| 2 | "Closed form" covered only elementary functions and integrals | Theorem 10 also excludes solutions of linear differential equations |
| 2 | The series was called short without a condition | It slows down near the poles (Proposition 20) |
| 3 | Corollary 3 fails in floating point at shared end points | Rule added, tested on 938 pairs (Appendix A.8) |
| 3 | Abstract and introduction claimed more than Theorems 10 and 11 prove | Reworded. Formulas that mix both classes of functions are named as open |
| 3 | One numerical test could not fail, and one used the formula of the paper | Removed, and replaced by an independent integration |

For formulas over the constants, the first statement of Theorem 10 follows from Proposition 7.1 of Noordman, van der
Put, and Top (2022), as the paper says. The other crossings need the extension in Lemma 25.
