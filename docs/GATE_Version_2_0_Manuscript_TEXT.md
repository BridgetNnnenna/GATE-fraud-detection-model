# GATE Version 2.0 — Manuscript text (accessibility copy)

**This is an extracted plain-text accessibility copy of the independently prepared November 12, 2026 working paper. For original pagination, tables and figures, obtain the definitive PDF from the research record. Do not treat this text export as a substitute for the formatted PDF.**

Research record: https://ssrn.com/abstract=7078198

\n---\n\n## Source page 1\n

GATE: A Graph-Augmented Temporal Ensemble for Explainable
Financial-Crime Screening
Empirical reassessment using retrospective Bitcoin benchmarks and controlled graph ablations
Bridget Nnenna Chukwu
MBA candidate, Olin Business School, Washington University in St. Louis | Independent research; not institution-
sponsored
Independent working paper | Version 2.0 | November 12, 2026
Version history: This manuscript updates the original 2026 GATE technical white paper associated with the same
SSRN abstract record. The earlier prototype is preserved in the repository archive.
SSRN abstract ID: 7078198 | https://ssrn.com/abstract=7078198

Abstract
GATE (Graph-Augmented Temporal Ensemble) is an explainable financial-crime screening research prototype that
combines transaction attributes, temporal summaries and network descriptors. This working paper audits the original
synthetic implementation and reports exploratory experiments on real Bitcoin benchmarks, asking whether graph
information provides measurable incremental value. On 7,500 synthetic holdout transactions (139 positive), the
original GATE stack achieved average precision (AP) 0.8126, below a simpler gradient-boosting model (0.8241). The
original threshold was selected on test labels, and graph statistics were computed before the chronological split,
limiting the validity of claims about causal prediction. The primary real-data evidence comprises Elliptic transaction
experiments and Elliptic2 suspicious-subgraph controls. In a final fixed, three-seed Elliptic study, mean test AP was
0.5282 with 93 local attributes, 0.0564 with four graph descriptors, and 0.5284 with both. An architecture-matched
directed graph neural network obtained mean AP 0.3326, compared with 0.4173 when edge messages were disabled.
Preliminary Elliptic2 structure-based controls performed close to positive-label prevalence. A controlled, oracle-
informed feature-masking probe revealed substantial sensitivity to altered local attributes, not a verified network-
based defense. The real-data experiments reuse previously examined partitions and evaluate retrospective, coarse-
period tasks; they neither replicate the unchanged original GATE ensemble nor establish real-time detection, banking
outcomes, investigator usability or independent superiority. The contribution is an auditable reassessment of the
prototype, its negative and positive results, and the conditions required for stronger future claims.
Keywords: anti-money laundering; Bitcoin transaction graphs; explainable machine learning; average precision; graph
ablation; temporal leakage; Elliptic; Elliptic2; model-risk considerations
Evidence statement. This is an independent research working paper, not peer-reviewed independent validation. Its real-data results are
exploratory retrospective benchmark analyses. There are no institutional deployments or bank SAR-outcome labels; neither the GLASS
nor RevClassify reference model has been reproduced. Numerical comparisons are specific to their datasets, units and feature sets.

1. Introduction
Financial-crime screening is a prioritization and decision-support problem: institutions must detect potentially harmful
activity in large transaction streams, investigate context, document decisions, and allocate limited analyst resources
without treating every unusual transaction as illicit. Risk-based AML programs cannot be evaluated solely by the
number of alerts generated. Recent FinCEN guidance emphasizes usefulness to authorities, and proposed reform
language emphasizes program effectiveness rather than adoption of any specific technology [8, 9].
A transaction that differs from an account’s historical pattern may reflect fraud, sanctions-related risk, laundering, or
ordinary economic activity. Legitimate corporate cash management, intercompany transfers, trade settlement, and
abrupt transaction-volume changes can resemble rule-based red flags. Graph patterns likewise have ambiguous
meanings without customer identity, expected business activity, and time-of-observation information. The central
research question is therefore not whether a complex model can assign suspicious scores, but whether it adds
reproducible value beyond simpler baselines while supplying explanations that investigators can verify.



                                                                   1

\n---\n\n## Source page 2\n

The first GATE technical white paper described a stacked ensemble combining tabular, engineered historical, and
graph-derived variables, accompanied by permutation importance and a restricted-coalition Shapley analysis. Since
that release, the research program has examined real Bitcoin transaction and subgraph benchmarks and received
practitioner criticism highlighting baselines, time-aware validation, operational workload, and explanation relevance.
This revision responds by disclosing adverse as well as favorable findings, correcting metric interpretation, and
distinguishing a research prototype from a validated live detection system [1-3, 13].
1.1 Research questions
   RQ1: Does the original stacked GATE prototype outperform a simpler classifier on the same synthetic evaluation?
    What methodological conditions limit that comparison?
   RQ2: Do added retrospective graph descriptors or an ensemble improve average precision on the real Elliptic
    transaction benchmark under a fixed chronological protocol?
   RQ3: Do engineered subgraph shape features improve Elliptic2 suspicious-subgraph ranking over a size-only
    control, and how close is the resulting AP to label prevalence?
   RQ4: When the same neural architecture receives or does not receive graph messages on Elliptic, what changes in
    ranking performance, and what evidence remains unavailable for operational use?
   RQ5: How sensitive are fixed transaction and combined models to a predefined numerical feature-masking stress
    test, and does that test establish operational robustness?
1.2 Scope and precise contribution
The paper's primary empirical evidence comes from exploratory real Bitcoin transaction and suspicious-subgraph
benchmarks. The original synthetic GATE prototype is retained as secondary historical evidence for auditing its
architecture and earlier performance claims. Across the real-data work, the 165-feature Elliptic stack, 93-feature
LightGBM comparison, directed GNN/no-edge comparison, final fixed three-arm ablation, and Elliptic2 subgraph
controls are distinct implementations, not replications of one unchanged trained model. We explicitly test whether the
examined graph features contribute beyond strong non-graph alternatives, report negative findings, and do not claim
that the full GATE ensemble or Elliptic2 GLASS/RevClassify models were reproduced. Any stronger accuracy or
operational claim would require a new independent validation study.

2. Background and prior work
2.1 Graph-based illicit-transaction research
Weber and colleagues introduced the original Elliptic benchmark as a labeled Bitcoin transaction graph with temporal
snapshots and compared traditional classifiers with graph convolutional networks [1]. Their work provides an
important caution: a sufficiently strong non-graph learner can be difficult to outperform. Elliptic2 redefines the unit of
prediction as an annotated subgraph of Bitcoin address clusters situated within a larger network; its labeled
components should not be treated as additional transaction-level labels for Elliptic1 [2]. The problem definitions,
observable inputs, label generation, and class prevalences differ. Results obtained on these two datasets therefore
inform separate research questions.
2.2 Explainability and rare-event evaluation
Permutation importance measures performance sensitivity to input perturbations; local Shapley-style methods allocate
a model output among a specified set of variables under a specified reference distribution [3]. These methods
illuminate model dependence but do not by themselves verify that an alert corresponds to a financial crime, that the
cited feature is causally responsible, or that an investigator could explain the underlying transaction in ordinary
language. A useful interpretation system needs a traceable connection from score to customer evidence, timestamps,
transaction paths and investigator resolution. LIME is a distinct local-surrogate method discussed in the wider
literature; it was not implemented in the original GATE prototype [4].
For rare illicit labels, ROC-AUC alone can obscure low precision at operationally relevant workloads. We use
noninterpolated average precision as calculated by scikit-learn, together with class prevalence, ROC-AUC and explicit
top-k review counts. Here “AP” is the exact metric used by the code; historical references to “PR-AUC” in project



                                                            2

\n---\n\n## Source page 3\n

reports are normalized to AP in this manuscript because trapezoidal PR area is not numerically interchangeable with
average precision [5-7].

3. GATE prototype architecture and intended workflow
3.1 Core conceptual architecture
The intended approach is to place an explainable analytical layer alongside existing monitoring controls rather than
replace legal or operational processes. At any proposed scoring instant t, eligible input features must be restricted to
information known by t. A context module captures normal activity relative to an account and customer; a graph
module summarizes known links and transfers; a classifier combines signals; an explanation and case-management
layer gives an analyst relevant evidence and model limitations. The analyst: not the model: must determine whether
further review, escalation, or reporting is warranted.
   Stage                                         Prototype implementation                       Required next-stage control
                                                 Synthetic amount, V1–V14, account ID and       KYC/business-type, payment purpose,
   Transaction/context data
                                                 engineered history                             currencies, missingness, lawful access
                                                 Prior account interval, one-hour velocity,     Recompute causally from events strictly before
   Time/behavior features
                                                 running amount z-score, sequence position      alert time
                                                 Degree, in/out degree, PageRank, clustering,   Only graph edges visible at t; block future-
   Graph features
                                                 k-core, community density and SDAS             node and global-statistic leakage
                                                 RF + gradient boosting + MLP stacked by        Time-respecting meta-folds; compare matched
   Classifier
                                                 logistic meta-learner                          single models and cost
                                                 Permutation sensitivity + reduced-coalition    Case-evidence explanations with stability and
   Explanation
                                                 Shapley values                                 fidelity assessment
                                                                                                Human review, quality checks, escalation and
   Decision                                      Score and thresholded alert
                                                                                                independently documented outcomes
Table 1. Architecture described here is a prototype and validation blueprint, not a production claim.

3.2 Composite density-asymmetry score
The original Subgraph Density Asymmetry Score (SDAS) is defined in the project source code by SDAS(v) = [(C(v)
+ε)/(mean(C)+ε)] × [1 + |d_in(v)−d_out(v)|/(d_in(v)+d_out(v)+1)] × [D(comm(v))+0.01], with ε = 10⁻⁶, C the
undirected local clustering coefficient, D the within-community edge density, and d_in/d_out directed edge counts.
This is a heuristic, descriptive composition; it is not learned from data and does not by itself establish a laundering
typology. In particular, the implemented imbalance uses edge counts, not monetary transaction volumes, a distinction
misstated in parts of the earlier narrative.
The prototype also computes community identifiers and illicit-ring membership flags during data preparation, but the
listed classifier graph-feature set excludes the direct “is_illicit_ring_member” label-like flag. This avoids that
particular direct target proxy in the fitted model. Nonetheless, because the graph is constructed in full before
chronological training/testing, its summary features can encode relationships unavailable at the earlier scoring time;
the presence of a temporal split alone does not eliminate leakage.
3.3 Five non-equivalent software stages
Five non-equivalent stages are distinguished. (1) The July synthetic prototype uses RF/GB/MLP stacked with
engineered graph and historical variables. (2) The November offline Elliptic experiment uses 165 provided attributes,
four retrospective graph descriptors and a validation-fitted stack. (3) Phase 2B compares one fixed gradient-boosting
learner on 93 local attributes, with and without four engineered graph descriptors. (4) Phase 2C trains a separate two-
layer direction-aware GNN and its exact no-edge architectural control over three seeds. (5) Elliptic2 M11B-M11D are
subgraph-level classical controls. None is the unchanged July GATE implementation retrained on all real datasets; an
Elliptic2 GLASS model has not been reproduced.

4. Data sources and provenance
4.1 Original synthetic proof-of-concept data
The July 2026 source generator fixes random seed 42 and creates 25,000 transactions across 2,500 simulated accounts,
with exactly 300 fraud-class records (1.2% overall), and 14 embedded account-network ring motifs. Transaction-level

                                                                       3

\n---\n\n## Source page 4\n

labels are generated from shifted anonymized variables, payment amounts, and a concentrated set of compromised
accounts; synthetic network-ring nodes are sampled independently during the graph-construction stage, rather than by
tracing observed fraud-labeled transactions through transfers. Accordingly, graph structure and transaction fraud
labels are not guaranteed to be strongly coupled by construction. The dataset imitates selected schema characteristics,
but is not an empirical sample from Kaggle/ULB, a bank transaction system, or Elliptic.
The model pipeline sorts records by synthetic Time, trains on the first 70%, and evaluates on the final 30% (7,500
records). The reported confusion matrices imply 139 positive cases in that held-out partition, hence test prevalence =
139/7,500 = 1.853%, not the full-population prevalence of 1.2%. This distinction resolves the internal arithmetic
concern raised during practitioner review. Results from the synthetic test must be interpreted in light of its generated
signal and distribution shift.
4.2 Elliptic transaction-level dataset
The original Elliptic Bitcoin dataset contains 203,769 transaction nodes, 234,355 directed payment-flow edges, and 49
time-step snapshots; 4,545 transactions are labeled illicit, 42,019 licit, and 157,205 unknown [1, 15]. Its feature table
contains a time-step field and 165 anonymized numerical attributes (including features derived from neighborhoods).
Unlabeled transactions are excluded from supervised metrics; they are not silently treated as licit. Our archived offline
audit found every observed edge connected nodes in the same nominal time step, but that does not reveal the order in
which individual edges became available within that step. The data are real Bitcoin observations; they do not provide
the account identities, detailed KYC fields, or precise event timestamps needed to implement all original GATE
account-history variables.
4.3 Elliptic2 labeled-subgraph dataset
Elliptic2 comprises 121,810 labeled subgraphs of Bitcoin address clusters (119,047 licit, 2,763 suspicious) embedded
in a much larger blockchain-derived background graph [2, 16]. The supplied experimental input includes 444,521
node-membership records within these labeled subgraphs and 367,137 internal edges. Unlike the original Elliptic, its
target is a labeled subgraph, not an individual Bitcoin transaction. Our audit reproduced the project’s first-seen
modulo-ten split and found zero labeled cluster identifiers shared across train, validation, and test; this is a necessary
check, not proof of independent graph contexts or absence of other leakage mechanisms.
   Dataset / experiment              Prediction unit                    Known labels / test sample       What the result can address
                                                                                                         Proof-of-concept behavior in
   Synthetic GATE prototype          Generated transaction              25,000 overall / 7,500 test
                                                                                                         generated conditions
                                                                                                         Retrospective transaction-level
   Elliptic offline                  Bitcoin transaction                46,564 labeled / 8,841 test
                                                                                                         generalization and drift
                                                                                                         Simple structural signal within
   Elliptic2 11B–11D                 Bitcoin-cluster subgraph           121,810 labeled / 12,181 test
                                                                                                         labeled subgraphs
Table 2. Do not compare AP values across datasets as if they represented the same prediction task or base rate.

5. Experimental methods and validity checks
5.1 Original prototype: retrospective review of reported setup
The archived model comparison fits logistic regression and random forest on generated tabular features; gradient
boosting on tabular plus engineered temporal features; and a stacking classifier on tabular, temporal and graph
features. Because these learners differ in both model family and feature access, the comparison cannot isolate the
effect of graph augmentation. The stacking code uses internal cv=3 cross-validation without explicitly enforcing
chronological folds. The engineered account graph, including its community metrics and PageRank, is calculated
before the 70/30 time split. These implementation details weaken any claim that the original scores correspond to a
strictly causal deployment simulation.
The F1-maximizing decision threshold was chosen by sweeping probabilities on the held-out test labels, making the
resulting 0.93 operating point a post-hoc descriptive threshold rather than an unbiased deployment setting. Feature
permutation ranking was also calculated on a test sample, and the restricted eight-feature Shapley calculations held
other variables at a reference vector derived from test-set means. These are exploratory interpretation diagnostics, not
independently validated explanation fidelity, and should not be marketed as universal per-transaction reason codes.


                                                                    4

\n---\n\n## Source page 5\n

5.2 Elliptic: time-ordered exploratory comparison
The offline Elliptic experiment fitted base models on known-labeled steps 1-34 (29,894 records), fitted a logistic
stacking meta-learner using predictions and labels from steps 35-41 (7,829 records), and evaluated steps 42-49 (8,841
records). A fixed LightGBM configuration with 160 iterations and 15 leaves compared the 165 supplied anonymized
features with the same attributes plus four retrospective graph descriptors (log in-degree, log out-degree, count-based
imbalance and intermediary indicator). RF and MLP components and a validation-fitted stacking meta-model were
also explored. These are the archived offline benchmark results, not a direct unchanged implementation of the original
GATE synthetic pipeline. Earlier experiments had already inspected the same test steps; these outcomes cannot
support independent holdout inference.
The 165-feature offline benchmark contains anonymized variables, including provided neighborhood aggregates.
Graph descriptors use the complete within-period edge list. Neither exact transaction arrival ordering nor within-
period attribute availability can be established from the supplied data. This remains retrospective end-of-period
ranking, not evidence of real-time bank transaction prevention.
5.3 Elliptic2: progressively richer subgraph controls
The 11B experiment used log subgraph size as a minimal control, selecting logistic regression versus random forest on
validation AP. The 11C experiment added eleven within-subgraph shape variables (edge count, degree concentration,
degree variability, isolates and low-degree fractions) and compared logistic regression with a fixed histogram-
gradient-booster. The 11D experiment added directional proxies (source, sink and intermediary fractions, flow-
imbalance summaries, directed path proxies and reciprocal-edge fraction), selecting among three richer candidate
models using validation AP. The same first-seen modulo-ten train/validation/test split was used across these
milestones. Test outcomes were repeatedly viewed, so their later extensions must be labeled exploratory. Neither the
large background graph nor a published GLASS implementation was trained or replicated.
5.4 Evaluation definitions and reporting rule
AP is noninterpolated average precision as implemented by scikit-learn [7]; ROC-AUC is reported secondarily. Since
the positive-class rate changes by time step and dataset, AP must be interpreted with positive-label prevalence and
target unit. A “2% review budget” denotes a declared number k of the known-labeled test cases, not a bank alert
workload: k=177 for the 8,841-row Elliptic test (rounded to the nearest record) and k=243 for the 12,181-row Elliptic2
test (rounded down in archived controls). No p-values, causal effects, or independent superiority claims are made for
repeatedly inspected test splits.
5.5 Matched 93-feature retrospective graph ablation (Phase 2B)
A separate, fixed LightGBM comparison used only the 93 anonymized local features, once alone and once augmented
with four degree-based graph descriptors. It held the 29,894 / 7,829 / 8,841 known-label chronological
train/validation/test allocation, learner configuration and scoring unit constant. This isolates the tested feature addition
more narrowly than comparing an ensemble to a different learner. The same previously inspected test block limits its
inferential status.
5.6 Matched directed message-passing ablation (Phase 2C)
The Elliptic experiment used a two-layer directed message-passing network with separately pooled inbound and
outbound neighbor messages. An architecture-matched no-edge control suppressed message passing but retained the
same node features, model architecture, split, optimization, validation-based early stopping and per-seed training
recipe. An additional local-only MLP served as a contextual comparator but was not architecture-matched. Three
seeds (42, 43, 44) were used. Inputs were 93 local anonymized features; unlabeled nodes could participate in within-
bin message passing but were excluded from supervised loss and metrics. The design cannot establish transaction-time
prediction because only coarse time bins are available. This is a GNN component study, not an implementation of the
original GATE stacked classifier.




                                                             5

\n---\n\n## Source page 6\n

6. Results: synthetic prototype and operating points
   Model (July 2026)          ROC-AUC                  AP                    Precision @ 0.50      Recall @ 0.50          F1 @ 0.50
   Logistic: tabular          0.7260                   0.1632                6.35%                 54.68%                 0.1139
   Random forest:
                              0.9888                   0.7800                96.43%                19.42%                 0.3234
   tabular
   Gradient boosting:
                              0.9795                   0.8241                88.78%                62.59%                 0.7342
   tabular + history
   GATE: tabular +
                              0.9828                   0.8126                30.75%                91.37%                 0.4601
   history + graph stack
Table 3. Archived synthetic benchmark results; 7,500 test records, 139 positives. AP values calculated with
sklearn.average_precision_score. Different model and feature configurations prevent a graph-only causal attribution.
The synthetic GATE score was high in absolute terms, but it did not outperform gradient boosting on the primary rare-
event ranking metric: 0.8126 versus 0.8241 AP. The stack achieved higher recall at a fixed 0.50 threshold but much
lower precision, generating substantially more false positives. Direct claims that graph information caused better
detection are unsupported without a model-matched ablation, time-causal feature generation and independent test data.
   GATE decision
                           True positives       False positives   False negatives      Precision         Recall              F1
   threshold
   0.50 default            127                  286               12                   30.75%            91.37%              0.4601
   0.55 high-recall
                           126                  252               13                   33.33%            90.65%              0.4874
   (retrospective)
   0.93 F1-max on
                           109                  58                30                   65.27%            78.42%              0.7124
   test labels
Table 4. These operating points are descriptive. Threshold 0.93 was optimized on the test labels; the gain in F1 is not an independently
validated prospective improvement.
The old white paper cited 381.3 false positives per 10,000 transactions at threshold 0.50 and 77.3 at 0.93. These values
correspond to 286/7,500×10,000 and 58/7,500×10,000. They are arithmetically consistent once the test partition is
recognized as 139/7,500 = 1.85% fraud-positive, distinct from the 1.2% synthetic overall rate. The revision therefore
corrects the denominator narrative, not the archived confusion counts.
6.1 Original explanation and adversarial probes
The original code’s feature importance and reduced-coalition Shapley summaries emphasized V8, V1, V12 and V4,
matching the four synthetic attributes given deliberately shifted fraud distributions by the generator. This is evidence
that models can detect inserted statistical signals under the chosen simulation. It is not evidence that the explanations
identify real money-laundering mechanisms, and the two explanation procedures are not independent replications of
ground-truth causal reasoning. For the exact-Shapley module, mathematical exactness applies only to the chosen
eight-feature coalition game and its fixed background vector, not to the unrestricted full model.
Under synthetic targeted mimicry, the archived GATE recall dropped from 91.37% at baseline to 40.29% with a 50%
mimicry mixture and 1.44% at 75%. Gaussian perturbation also affected precision substantially. These probes expose
vulnerability to distributional manipulation, but the attacks are stylized and do not reproduce operational adversaries,
feature constraints or institutional review. Such stress-test outcomes should be used to define the next validation
protocol, not to claim production robustness.

7. Results: real Elliptic transaction benchmark
   Exploratory model                        Test AP                          Test ROC-AUC                     Positives among top 177
   Gradient boosting, 165 features          0.55323                          0.87470                          172 / 177
   Same booster + four graph
                                            0.55011                          0.86788                          172 / 177
   descriptors
   Random forest + graph
                                            0.54621                          0.86669                          176 / 177
   descriptors
   MLP + graph descriptors                  0.33495                          0.85159                          108 / 177
   GATE-inspired stacked classifier         0.54685                          0.86625                          174 / 177




                                                                         6

\n---\n\n## Source page 7\n

Table 5. Exploratory Elliptic analysis of steps 42-49: 8,841 known-labeled transactions, including 408 illicit-labeled cases (prevalence
4.615%). Top 177 is approximately 2% of known-labeled records. These are not financial-institution investigations or SAR conversion
outcomes.
In the original 165-feature offline comparison, the simplest gradient-boosting model had the best AP. Adding four
retrospective graph descriptors changed AP by −0.00312; the GATE-inspired stack trailed the simpler baseline by
−0.00638. An eight-period block bootstrap estimated differences but is too limited for confirmatory claims, and this
test period had already been repeatedly observed in earlier experiments. These results cannot establish a general
negative causal effect of graph information, only a lack of demonstrated incremental benefit in these particular
comparisons.
7.1 Large temporal regime changes




Figure 1. Average precision by Elliptic test time step; the dashed prevalence line is a changing random-ranking reference, not a
performance estimate. Period 42 is exceptional; results from later periods are substantially weaker.
The baseline AP on step 42 was 0.8963 (239 positives among 2,154 known-labeled transactions; prevalence 11.10%);
across steps 43-49 combined it was 0.04440 (169 positives among 6,687; 2.53% prevalence). The pooled AP thus
conceals major temporal heterogeneity. Differences in prevalence contribute to AP variation but do not identify the
source of the full performance shift, and the small number of periods does not establish stable out-of-time
performance.
7.2 Timing audit
An edge-timing audit found that all 234,355 original Elliptic edges connect transactions within the same published
time bin, with no observed cross-bin edge. The dataset does not reveal which within-bin edges existed at an individual
transaction arrival time; completed-bin topology may therefore include later connections. Even models using the
supplied neighborhood aggregates have uncertain as-of-time feature availability. No result in this paper demonstrates
genuine real-time financial intervention.




                                                                     7

\n---\n\n## Source page 8\n

7.3 Subsequent Elliptic graph ablations: matched classical learner and GNN
Phase 2B held one gradient-boosting algorithm fixed while adding four engineered graph descriptors to 93 local
numerical variables. The real-data AP decreased slightly, from 0.532313 to 0.528491. Phase 2C tested three seed-
matched neural training runs. The directed message-passing GNN was less accurate than the otherwise identical model
without graph messages in every seed (42, 43, 44), with mean AP 0.332601 versus 0.417252; the differently
architected local-only MLP had mean AP 0.217596. These are direct tests of particular graph representations, not a
determination that network data cannot help under other representations or outcomes.
   Experiment                        Compared model                         Feature condition                   Test AP
   Phase 2B                          Fixed gradient booster                 93 local numeric variables          0.532313
   Phase 2B                          Same booster                           93 local + four graph descriptors   0.528491
   Phase 2C                          Directed GNN                           93 local + graph messages           0.332601
   Phase 2C                          Same GNN, edges removed                93 local; messages disabled         0.417252
   Phase 2C                          Local-only MLP (context)               93 local; different architecture    0.217596
Table 6. Additional Elliptic experiments, distinct architectures and feature sets; test block 42-49 was previously examined. For neural
results the values are means of three seeds, not pooled predictions.
Table 6 reports AP on a different feature representation from Table 5, so absolute changes across these stages are not
an architecture-controlled comparison. Within Phase 2C, the edge/no-edge comparison is architecture-matched; its
negative AP differences are −0.03056, −0.04824 and −0.17515 by seed. All outcomes are exploratory due to reuse of
the test steps, limited seeds, feature semantics, potential within-step availability, and constrained model search.
7.4 Final bounded real-data ablation and numerical robustness analysis
A final frozen protocol compared three feature sets using the same LightGBM learner, with predefined random seeds
42, 43 and 44: 93 anonymized local attributes, four retrospective within-period graph descriptors, and the combined
set of 97 attributes. The chronological train/validation/test blocks were periods 1-34 / 35-41 / 42-49. Thresholds were
selected on validation F1 only. Original Elliptic unknown labels were excluded from supervised scores; the test block
of 8,841 known-label transactions contained 408 illicit labels (4.615%). The test periods had already been examined in
prior research, hence this study is exploratory rather than independent confirmation. Graph descriptors were computed
after each coarse period closed, not at the moment individual transactions arrived.
   Feature set                Test AP seed 42                 Seed 43                       Seed 44                   Mean AP
   93 local attributes        0.53231                         0.52777                       0.52454                   0.52821
   4 graph descriptors        0.05645                         0.05644                       0.05645                   0.05645
   97 combined attributes     0.52849                         0.53073                       0.52596                   0.52839
Table 7. Matched three-seed Elliptic feature ablation using a fixed LightGBM configuration on 8,841 previously examined known-labeled
test transactions. Values are average precision. The observed marginal difference does not establish a reliable graph effect.
The combined-minus-local AP differences were −0.00382, +0.00296 and +0.00141 by seed, with a mean of
approximately +0.00019 and no consistent advantage. All three period-block bootstrap percentile intervals for this
difference included zero, although eight time bins and repeated test reuse limit inference. At a fixed 2% review
capacity among known-labeled cases (177 cases), the local-only and combined models each retrieved 166 illicit-
labeled transactions on average, versus 35 for graph-only under stable ordering of the original test rows. The graph-
only predictions contain a large tie at the review cutoff, so its top-177 count is ordering-dependent and does not
provide a reliable operational ranking. These are benchmark case counts, not bank alert-to-SAR conversion or
investigator performance.




                                                                        8

\n---\n\n## Source page 9\n

Figure 2. Final matched LightGBM comparison on the original Elliptic test block. Bars show the mean of three seed-specific test AP
scores; error bars are sample standard deviations across seeds. All three conditions use the same 8,841 known-labeled transactions, and
the test block was previously examined.

A single numerical masking probe used the train-only importance ranking to select four anonymized local attributes
(local_52, local_89, local_54 and local_01). Their values in illicit-labeled test transactions were replaced with licit
training medians while retaining the fitted models and validation thresholds. Average AP fell to 0.14454 (local-only)
and 0.17042 (combined); the graph-only AP stayed 0.05645 because its inputs were unchanged. Recall at the
unchanged validation-selected thresholds fell to zero for both local-based models. This probe assumes oracle
identification and controllable modification of labeled illicit records; it is not a realistic fraud-mimicry simulation,
does not validate a robust graph backstop and cannot be translated into bank operating risk.
Period-level performance remained highly unstable. For local-only seed 42, AP was 0.8855 in period 42 (239 illicit
labels of 2,154 known labels) and 0.0310 in period 43 (24 illicit labels of 1,370). Prevalence and case mix shifted,
making aggregate AP insufficient to describe stable use over time. The new work does not run the original stacked
GATE model or establish real-time detection, interpretable customer reason codes, actual bank SAR outcomes or
independent deployment readiness. See the companion Final Bounded Validation Study report for frozen protocol, all
predictions, model seeds and descriptive uncertainty calculations.

8. Results: Elliptic2 subgraph controls
In the Elliptic2 experiments, the training set comprised 97,448 labeled subgraphs (2,199 suspicious), validation 12,181
(273 suspicious) and test 12,181 (291 suspicious). In the test partition, suspicious-label prevalence was 2.389%. No
member cluster ID was present in more than one of the three partitions in the performed audit; this does not exclude
dependencies through unexamined background graph connections.
   Milestone and classifier   Validation AP              Test AP                    Test ROC-AUC               Positives among top 243
   11B size-only logistic     0.02586                    0.02440                    0.51352                    1 / 243
   11C basic structural
                              0.02745                    0.02546                    0.52018                    6 / 243
   logistic
   11D richer directional
                              0.03083                    0.02544                    0.51873                    6 / 243
   logistic
Table 8. Comparable Elliptic2 target and test partition. Positive-label prevalence 0.02389. “Top 243” = 2% of the 12,181 known-labeled
test subgraphs, rounded down in 11C/11D. These are not GATE or GNN model results.




                                                                    9

\n---\n\n## Source page 10\n

Figure 3. The three subgraph-level control models achieve test average precision close to the positive-label prevalence. The slight
structural increase does not amount to established practical detection performance.
The M11D richer model’s validation AP exceeded the simpler structural model (0.03083 vs 0.02745), but its test AP
fell slightly below it (0.025438 vs 0.025465). The observed difference is approximately −0.000027; a preliminary
stratified bootstrap band for the rich-minus-basic AP difference, [−0.00338, 0.00277], spans zero and ignores possible
graph dependence. M11D therefore does not substantiate incremental benefit from these extra features. The results
should motivate improved problem formulation and stronger published reference models, not further post-hoc test-set
optimization.
The attempted Kaggle M11E directed GraphSAGE-style Elliptic2 experiment did not yield a verified real-data results
bundle. The distinct Phase 2C GNN on the original Elliptic transaction dataset is reported separately in Section 7.3
and must not be mistaken for an Elliptic2 model. Neither GLASS nor RevClassify has been reproduced with the full
Elliptic2 background graph.

9. Synthesis and strength of evidence
   Claim                                          Present status                              Evidence boundary
                                                                                              Public code and archived benchmark result
   GATE prototype was implemented                 Supported on synthetic data
                                                                                              summaries; not an institutional implementation
                                                                                              GB exceeded GATE AP on synthetic; simple
   GATE improves detection over simple learners   Not demonstrated
                                                                                              GB exceeded tested adaptations on Elliptic
                                                                                              Marginal or negative changes, unstable and not
   Graph summary features add useful signal       Not established
                                                                                              independently replicated
                                                                                              Restricted coalition attribution on synthetic
   Explainability is technically illustrated      Partially supported
                                                                                              inserted features; not investigator-tested
                                                                                              Coarse Elliptic time steps and retrospective
   Real-time suspicious transfer prevention       Not tested
                                                                                              graph construction
                                                                                              No bank data, decisions, controls assessment
   Regulatory compliance or penalty reduction     Not demonstrated
                                                                                              or counterfactual measurement
                                                                                              Phase 2C mean AP 0.33260 vs 0.41725
   A GNN improves on an identical no-edge                                                     without edge messages across three
                                                  Not demonstrated
   architecture                                                                               exploratory seeds on a reused Elliptic test
                                                                                              block.
Table 9. Claim-evidence mapping. These boundaries govern the abstract, conclusion, SSRN metadata and any subsequent use of the
research.
The evidence points to a narrower contribution than the original paper claimed. On the synthetic benchmark, a simpler
model achieved higher AP, while graph/label construction and held-out threshold selection limit interpretation. On
Elliptic, adding four handcrafted graph descriptors failed to improve either tested gradient-boosting feature setting. A
direction-aware neural network also underperformed its architecture-matched no-edge counterpart in three exploratory
seeds. Elliptic2 shape-based controls were only marginally above class prevalence. These observations do not



                                                                        10

\n---\n\n## Source page 11\n

invalidate graph learning generally; they mean that this particular research record does not demonstrate a robust graph
increment. The research contribution is the explicit methodological assessment and its negative as well as positive
evidence.

10. Translating research signals into investigator evidence
10.1 Illustrative, nonempirical case walkthrough
Consider a hypothetical corporate customer that normally receives monthly wholesale-settlement payments. Several
unusually timed inbound transfers from newly observed counterparties, followed by rapid outward distribution, may
warrant review. A responsible case interface should show (a) the account’s approved expected activity and business
description; (b) the actual money-flow timeline with transaction IDs and precise timestamps; (c) counterparties and
any verified relationships; (d) which rules or model signals fired, with data availability and uncertainty; and (e) a
documented analyst decision. A similar pattern may be legitimate cash pooling. Without purpose, business type,
beneficial ownership and corroborating evidence, the pattern is not proof of money laundering.
This case is an explanatory design example only. It was not observed in Elliptic, was not used to train GATE, and
does not demonstrate that a bank could lawfully block or delay the payment. A future field pilot should evaluate time-
to-investigation, evidence completeness, quality of analyst disposition, differential impact on customer segments, and
detection at a fixed review budget; model features alone cannot supply a reliable suspicious-activity narrative.
10.2 Operational value is a hypothesis to measure
A bank considering a complementary analytical layer should compare its current monitoring process with a proposed
model under the same information access and investigation capacity. In the final Elliptic test, reviewing the highest-
scored 177 of 8,841 known-labeled transactions captured about 166 illicit-labeled cases with either the local-only or
combined model, versus 35 for the graph-only model under the archived stable row-order tie rule (means across three
seeds). This is a retrospective ranking count on a selected labeled subset, not bank alert yield. Real operational
endpoints: alert-to-SAR conversion, investigator minutes per case, false-alert handling costs, effects on legitimate
payments, and regulatory outcomes: were not collected. Thus, time savings, avoided penalties, better SAR outcomes,
and adoption readiness remain hypotheses rather than measured benefits. The graph-only review count is sensitive to
its tied scores and should not be interpreted as stable case selection.

11. U.S. AML regulatory and model-governance context
The BSA/AML monitoring and suspicious-activity reporting framework involves bank-specific procedures and a
reasoned, documented human process; a classification score does not itself satisfy the legal basis for a SAR [8].
Treasury’s 2026 National Money Laundering Risk Assessment describes evolving fraud and financial-crime threats,
but does not validate this particular model or its effectiveness [12]. FinCEN’s April 2026 AML/CFT program reform
is a notice of proposed rulemaking, not a blanket federal mandate to deploy AI. Its described direction is risk-based
program effectiveness and reduction of unnecessary burden, not a presumption that an AI product meets regulatory
obligations [9].
In April 2026, U.S. banking agencies issued revised interagency model-risk guidance (Federal Reserve SR 26-2),
superseding SR 11-7 and SR 21-8. It emphasizes risk-based governance, development, use, validation and monitoring,
with particular relevance for larger banking organizations. The revised guidance is supervisory guidance, not a product
certification or a prescriptive SHAP requirement [10, 11]. The research does not claim that Dodd-Frank mandates
these explanation methods or that the April FinCEN proposed program rule is a currently binding AI-adoption
requirement.
The defensible regulatory relevance of GATE is as a research design that could help evaluate ranking quality, feature
provenance, reviewer explanations and workload under regulated conditions. Prior to institutional use, an independent
team would need to verify input permissions, customer privacy, time-causal logging, outcome labels, performance
across relevant groups, explainability quality, drift controls, and integration with existing policies. The present
research has not completed those steps.



                                                          11

\n---\n\n## Source page 12\n

12. Threats to validity and unresolved issues
   Synthetic realism: class labels and graph motifs were generated by design. Injected V-feature shifts are readily
    learnable; the prototype is not independently validated on real bank transactions.
   Information timing: original graph statistics were computed on a full account graph before temporal partitioning;
    Elliptic graph descriptors use complete same-step edges with unknown intra-step ordering.
   Feature availability: several Elliptic attributes summarize neighbors and have anonymized semantics; feature
    access at actual decision time is not established.
   Method equivalence: the July synthetic stack, the offline 165-feature Elliptic stack, the Phase 2B 93-feature fixed-
    learner ablation, Phase 2C GNN/no-edge comparison, and Elliptic2 subgraph classifiers are not one unchanged
    trained GATE model. Their target units, inputs, class prevalences and model capacities differ.
   Selection and repeated-use bias: the synthetic operating threshold and explanation selection inspected held-out
    data, while subsequent Elliptic and Elliptic2 experiments reused already observed test periods or partitions. All
    reported real-data comparisons are exploratory; their rankings cannot be presented as a new independent
    confirmatory holdout.
   Outcome labels: illicit or suspicious Bitcoin annotations are not bank SAR outcomes and cannot quantify criminal
    culpability, money saved, legal reporting compliance, or live transaction interdiction.
   Uncertainty: Elliptic evaluation spans only eight already-inspected test periods, the neural ablation uses three
    seeds, and Elliptic2 subgraphs may be related through the omitted background network. Available intervals and
    cross-seed ranges do not establish broad external generalization or a statistically defensible positive graph effect.
   Statistical power and drift: Elliptic2 positive labels are rare, and Elliptic1 performance varies by period;
    calibration, transportability and fairness remain untested.
   Operational realism and human factors: available data lack real institutional KYC, expected customer activity,
    internal case resolutions, alert-to-SAR pathways and accurate account-level meaning for anonymized features. No
    independent analyst usability or time-savings trial has been completed.
   Public reproducibility and data licensing: original source code and selected result summaries are public, while
    some generated intermediate data and November 2026 experiment packages are archived separately. Full Elliptic2
    background graph, preprocessed GLASS inputs and model checkpoints were not available locally for a reference
    reproduction. Permission to redistribute raw benchmark data or banking records is not assumed.

13. Conditions for claims beyond this working paper (outside current scope)
13.1 A stronger predictive-performance claim would require new evidence
For a claim that graph augmentation improves detection, a future study would need a prespecified outcome, an
independent or genuinely untouched final evaluation, strictly as-of-time features, and an architecture- and input-
matched ablation against a strong non-graph baseline. These conditions are NOT fulfilled by the results reported here;
this paper does not make that claim. The absence of such a study is a stated limitation, not a defect concealed by
additional unverified experiments.
The latest Elliptic2 GLASS and RevClassify benchmark results are not recreated in this manuscript. Their large
background network and external resources would be needed for a scientifically equivalent replication. This resource
limitation does not prevent publication of the present, explicitly limited evidence audit; it prevents claims of state-of-
the-art or independent cross-benchmark superiority.
13.2 Real-time and operational claims are separate questions
A prospective study of real-time intervention requires event-level timestamps, observed-as-of graph and KYC inputs,
reproducible customer context, admissible outcomes and authorized institutional infrastructure. Neither Elliptic nor
Elliptic2 provides all such information. No bank integration, delayed-payment action, SAR narrative outcome,
regulatory sanction reduction or verified analyst-time improvement is shown. The manuscript does not imply that such
results have been collected.




                                                            12

\n---\n\n## Source page 13\n

13.3 Explanation claims are bounded by the available features
The original restricted Shapley and permutation checks describe associations in a synthetic model that contains
injected fraud signals. The anonymized Bitcoin features do not support a verified customer transaction narrative. The
illustrative case walkthrough is explicitly hypothetical. Practitioner feedback is helpful to scope interpretation but is
not independent technical certification or evidence of analyst effectiveness.
13.4 Research closeout decision
The present paper closes its evidence collection as of November 11, 2026. It reports all verified available results,
including negative graph ablations, rather than deferring publication indefinitely until a stronger score appears. Future
validation is optional follow-up research and must be labeled as a new study with a documented and independent
protocol; its absence does not retroactively improve the findings here.

14. Conclusion
GATE is an implemented synthetic prototype whose network, temporal and explanation components motivate testable
questions. Its original synthetic AP (0.8126) did not exceed a simpler gradient-boosting comparator (0.8241), and the
latter real Bitcoin analyses did not establish a reproducible AP advantage from the examined graph descriptors or
message passing. The most important methodological boundaries are the original graph/label disconnect, complete-
graph features calculated before temporal partitioning, test-selected thresholds, reuse of already examined real-data
test partitions, and absence of bank investigation outcomes. The newer experiments use validation-selected operating
thresholds and explicitly retrospective scoring, but this does not repair leakage in the original prototype or demonstrate
real-time information availability. The defensible contribution is an evidence-bounded analysis and transparent
reporting of negative results: not an independently confirmed superior detector or a deployment-ready AML
compliance system. A new, preregistered and independent evaluation would be necessary to support stronger future
claims.

Data and code availability
A companion repository [13] contains the original prototype code and selected synthetic summaries, together with
prepared Version 2.0 research artifacts. The source-data files for Elliptic and Elliptic2 are available from their
respective owners [14, 15], subject to the original access conditions. The repository package includes saved model
predictions, result summaries, source scripts and a prediction-metric verification program. Public availability of the
Version 2.0 release depends on the author's upload. Some older training environments and intermediate files are not
captured completely, and the released code does not by itself constitute an independent end-to-end replication. No
institutional customer data are provided.

Funding, interests, and author responsibility
The work was conducted independently without identified institutional sponsorship, bank deployment, or external
research funding. The author reports no known competing financial interests. Expert feedback informed the revisions
but is not evidence of institutional endorsement. The author should verify SSRN metadata and any current journal
submission policies before uploading a revised preprint.

References
[1] Weber, M., Domeniconi, G., Chen, J., Weidele, D. K. I., Bellei, C., Robinson, T., and Leiserson, C. E. (2019). Anti-Money
     Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics. arXiv:1908.02591.
     https://arxiv.org/abs/1908.02591
[2] Bellei, C., Xu, M., Phillips, R., Robinson, T., Weber, M., Kaler, T., Leiserson, C. E., Arvind, and Chen, J. (2024). The Shape of
     Money Laundering: Subgraph Representation Learning on the Blockchain with the Elliptic2 Dataset. arXiv:2404.19109.
     https://arxiv.org/abs/2404.19109
[3] Lundberg, S. M., and Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. Advances in Neural Information
     Processing Systems 30. https://arxiv.org/abs/1705.07874




                                                                    13

\n---\n\n## Source page 14\n

[4] Ribeiro, M. T., Singh, S., and Guestrin, C. (2016). “Why Should I Trust You?”: Explaining the Predictions of Any Classifier. KDD
     2016, 1135-1144. https://doi.org/10.1145/2939672.2939778
[5] Davis, J., and Goadrich, M. (2006). The Relationship Between Precision-Recall and ROC Curves. ICML 2006, 233-240.
     https://doi.org/10.1145/1143844.1143874
[6] Saito, T., and Rehmsmeier, M. (2015). The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary
     Classifiers on Imbalanced Datasets. PLOS ONE 10(3), e0118432. https://doi.org/10.1371/journal.pone.0118432
[7] scikit-learn developers. average_precision_score documentation (noninterpolated average precision).
     https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html
[8] Financial Crimes Enforcement Network (FinCEN). (2025, October 9). Frequently Asked Questions Regarding Suspicious Activity
     Reporting Requirements. https://www.fincen.gov/resources/statutes-regulations/guidance/frequently-asked-questions-regarding-
     suspicious-activity
[9] FinCEN. (2026, April 7). FinCEN Proposes Rule to Fundamentally Reform Financial Institution Programs Designed to Fight Illicit
     Finance (NPRM; not a final rule). https://www.fincen.gov/news/news-releases/fincen-proposes-rule-fundamentally-reform-financial-
     institution-programs
[10] Board of Governors of the Federal Reserve System. (2026, April 17). SR 26-2: Revised Guidance on Model Risk Management.
     https://www.federalreserve.gov/supervisionreg/srletters/sr2602.htm
[11] Federal Deposit Insurance Corporation. (2026, April 17). Agencies Issue Revised Model Risk Guidance.
     https://www.fdic.gov/news/press-releases/2026/agencies-issue-revised-model-risk-guidance
[12] U.S. Department of the Treasury. (2026). 2026 National Money Laundering Risk Assessment.
     https://home.treasury.gov/system/files/246/2026-NMLRA.pdf
[13] Chukwu, B. N. (2026). GATE-fraud-detection-model: source code, evaluation scripts and archived research outputs [Software
     repository]. GitHub. https://github.com/BridgetNnnenna/GATE-fraud-detection-model
[14] Elliptic. Elliptic Data Set: labeled Bitcoin transaction graph and features [Data set]. Kaggle.
     https://www.kaggle.com/datasets/ellipticco/elliptic-data-set
[15] MITIBMxGraph. Elliptic2: dataset information and reference implementation [Software repository]. GitHub.
     https://github.com/MITIBMxGraph/Elliptic2

Appendix A. Reproducibility and provenance audit
A1. Archived synthetic prototype: GATE-fraud-detection-model-main.zip (SHA-256
40bb7e22ee22170dd2ea779cc01cc907c7458d929fc887d69ddd94efbf999ece). Source paths include
src/01_generate_data.py through src/06_adversarial_test.py, results/model_comparison_summary.csv,
results/gate_threshold_summary.json, and results/adversarial_results.json. The repo bundle contains scripts and
reported result artifacts but not all generated intermediate CSV/GEXF records. The original test metrics have been
reconciled against the model-comparison CSV and threshold summary, not independently retrained here.
A2. Elliptic source: archive.zip (SHA-256
70ed052c52002392720615a03261039b62d1ad594f6081ad021cb174a8ad5717). The November 10 offline package
includes offline_elliptic_test.py, results.json, test_predictions.csv, test_by_step.csv and check_uncertainty.py. Saved
AP and ROC-AUC values have been recomputed from the retained per-transaction test predictions. Checksum
comparisons require the exact same source archive bytes.
A3. Elliptic2: retained M11B-M11D outputs include an experiment split manifest and test-score files. AP and ROC-
AUC in Table 8 were independently recomputed from those records. Full background graph context was not obtained
locally, and no GLASS or RevClassify reproduction is claimed. A separate, incomplete Kaggle M11E attempt is
excluded from scientific reporting.
A4. New Elliptic controls: Phase 2B stores 8,841-row test scores for both 93-feature LightGBM conditions
(AP=0.532313 and 0.528491, recomputed from retained predictions); Phase 2C retains 3×3 sets of 8,841 scored
transactions for local MLP, directed GNN and no-edge GNN. Each has 408 positives per seed and AP independently
recomputed. These are not the Elliptic2 records. Computation settings are documented in the respective author
research packages; their repository deposition remains incomplete. No new evaluation dataset was used.



                                                                      14

\n---\n\n## Source page 15\n

Appendix B. Corrections relative to the earlier white paper
   Earlier wording or implication                                           Correction in this revision
                                                                            The synthetic gradient booster was higher on AP; real exploratory
   GATE achieves “superior” detection accuracy
                                                                            adaptations did not outperform the simple baseline.
                                                                            1.2% is overall synthetic prevalence; test prevalence is 139/7,500 =
   1.2% fraud stream cited for test precision
                                                                            1.853%.
   F1-optimal threshold presented as recommended                            The 0.93 threshold was chosen on test labels; not externally validated.
                                                                            Whole-graph features and in-step edges have unresolved look-ahead
   Time-ordered holdout guarantees causal monitoring
                                                                            availability.
                                                                            Restricted coalition Shapley diagnostic on 8 selected features; no user-
   Exact SHAP and validated explanations for all predictions
                                                                            level investigator validation.
                                                                            Prototype uses engineered graph/time descriptors; GNN and recurrent
   GNN/LSTM wording implies trained architecture
                                                                            models remain separate future work.
                                                                            No regulatory approval, legal sufficiency or institutional impact is
   AI deployment satisfies model risk or SAR obligations
                                                                            established.
                                                                            In Phase 2C, the directed GNN had lower AP than its matched no-edge
   A graph neural network automatically provides a protective signal        counterpart in all three exploratory seeds; no graph backstop is
                                                                            demonstrated.
Table B1. The revised text expressly removes overly broad inferences rather than disguising methodological shortcomings.

Appendix C. Final frozen validation study closeout
A final 3 × 3 real-data ablation compared 93 anonymized local attributes, four retrospective graph features alone, and
their union under identical LightGBM settings and validation-selected thresholds. Combined mean test AP 0.52839
versus local-only 0.52821 provides no compelling incremental advantage. The graph-only model mean test AP was
0.05645. These studies scored already examined Elliptic test bins and remain exploratory.
A predetermined extreme oracle feature-masking test selected local_52, local_89, local_54 and local_01 by train-only
model gain ranking and set values of illicit-labeled test records to licit-training medians. Local-only and combined
mean AP declined to 0.14454 and 0.17042; their recall at validation-selected thresholds fell to zero, while graph-only
AP remained 0.05645 because its input fields were unchanged. This does not demonstrate realistic evasion or graph
resilience.




                                                                       15