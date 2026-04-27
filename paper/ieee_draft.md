# Customer Segmentation and Churn Prediction in E-Commerce: A CRISP-DM Approach Using the Online Retail II Dataset

**[Author Name]**
School of Computing, Ulster University
Northern Ireland, United Kingdom

---

## Abstract

This paper presents a complete Cross-Industry Standard Process for Data Mining (CRISP-DM) pipeline applied to the Online Retail II dataset from the UCI Machine Learning Repository. The dataset comprises 1,067,371 transactions from a UK-based online gift retailer spanning December 2009 to December 2011. Following systematic cleaning, 805,549 records were retained across 5,878 customers. Recency, Frequency and Monetary (RFM) features were engineered per customer, log-transformed to address severe distributional skewness, and used to segment customers via K-Means clustering, which yielded two distinct behavioural segments with a silhouette score of 0.4381. A binary churn classifier was constructed using Logistic Regression and Random Forest on frequency and monetary features; Logistic Regression achieved a ROC-AUC of 0.777. Market basket analysis using the Apriori algorithm on UK transactions identified strong product associations, with a peak lift of 13.95 between complementary ceramic gift items. Results demonstrate that interpretable machine learning methods deliver actionable retail insights and that a structured CRISP-DM workflow enables reproducible, decision-ready analytics from raw transactional data.

---

## I. Introduction

The rapid expansion of e-commerce has generated transaction datasets of unprecedented scale, providing organisations with the raw material for data-driven customer strategy. Customer retention is a particularly high-priority challenge: retaining existing customers is substantially less costly than acquiring new ones, with some estimates placing the acquisition-to-retention cost ratio at five to one [1]. Identifying customers at risk of disengaging, understanding which products are purchased together, and partitioning audiences into actionable segments are therefore central analytical tasks for modern online retailers.

Recency, Frequency and Monetary (RFM) analysis has emerged as a widely adopted framework for customer value assessment. By reducing a customer's entire transaction history to three interpretable dimensions, RFM provides a compact yet information-rich representation suitable for both unsupervised segmentation and supervised prediction [2]. When combined with partition-based clustering algorithms such as K-Means [5], RFM features enable practitioners to group customers without labelled training data, producing segments that can be characterised and acted upon directly by marketing teams. Supervised machine learning methods, including Logistic Regression and Random Forest, extend this foundation by estimating the individual probability of churn, enabling prioritised intervention [7].

This paper applies a complete CRISP-DM pipeline to the Online Retail II dataset, publicly available from the UCI Machine Learning Repository [4]. The pipeline encompasses data cleaning and quality assessment, RFM feature engineering, customer segmentation via K-Means and DBSCAN, binary churn prediction with two contrasting classifiers, and market basket analysis using the Apriori algorithm. The aim is to demonstrate how a structured, reproducible pipeline can transform 1,067,371 raw transaction records into decision-ready business intelligence. The remainder of this paper is organised as follows: Section II reviews relevant literature; Section III states the aim and objectives; Sections IV and V detail the methods and results; Sections VI through IX address discussion, ethical considerations, limitations and conclusions.

---

## II. Related Works

**RFM Analysis.** The use of Recency, Frequency and Monetary value as a customer scoring framework has a long history in direct marketing and loyalty analytics. Fader et al. [2] demonstrated that RFM-derived iso-value curves can accurately estimate customer lifetime value, establishing RFM as a theoretically grounded rather than purely heuristic tool. Khajvand et al. [3] applied RFM segmentation directly to an e-commerce transaction log, showing that purchase behaviour alone provides sufficient signal to differentiate high-value from low-value customers in the absence of demographic data. Chen et al. [4] provide the methodological basis for the present study by releasing the Online Retail II dataset and demonstrating its applicability to customer segmentation research across two fiscal years of transaction data.

**Customer Segmentation.** MacQueen's K-Means algorithm [5] remains the standard baseline for partition-based customer clustering due to its computational efficiency and the interpretability of its centroids. Density-based alternatives such as DBSCAN [6] have been proposed to handle non-convex cluster geometries and to identify outlier customers without forcing them into an arbitrary cluster, a property that is particularly valuable when a customer base contains a small cohort of extreme high-spenders that would otherwise distort centroid positions.

**Churn Prediction.** Supervised churn modelling has been extensively studied in telecommunications and retail settings. Burez and Van den Poel [7] established that class imbalance is a critical practical concern and demonstrated that linear classifiers often outperform ensemble methods when the decision boundary in the feature space is approximately linear. Breiman's Random Forest [8] provides a strong non-linear benchmark against which linear classifiers can be calibrated on a given dataset.

**Market Basket Analysis.** The Apriori algorithm, introduced by Agrawal and Srikant [9], remains the canonical method for mining frequent itemsets and association rules from transactional data. Lift is the preferred ranking metric because it normalises co-occurrence probability by the marginal frequencies of the constituent items, isolating genuine associative signal from the confounding effect of product popularity.

---

## III. Aim and Objectives

**Aim.** To apply a complete CRISP-DM data science pipeline to the Online Retail II dataset in order to segment customers by behavioural value, predict churn probability, and identify product association rules that can directly inform business strategy.

**Objectives:**

1. Load, inspect and clean the raw transactional data, documenting all removal decisions with row counts and percentage justifications.
2. Engineer RFM features per customer and apply log1p transformation to address distributional skewness prior to clustering.
3. Apply K-Means clustering to identify customer segments, selecting the optimal number of clusters using the silhouette criterion, and benchmark the solution against DBSCAN.
4. Train and evaluate Logistic Regression and Random Forest classifiers for binary churn prediction using frequency and monetary features only, explicitly excluding recency to prevent target leakage.
5. Apply the Apriori algorithm to UK transactions to discover high-lift product association rules suitable for cross-selling recommendations.

---

## IV. Methods

**Framework.** This study follows the CRISP-DM process model [10], which structures analytical projects into six iterative phases: business understanding, data understanding, data preparation, modelling, evaluation and deployment. CRISP-DM was selected because its phase-structured approach maps cleanly onto the sequential data dependencies of this pipeline—cleaning must precede feature engineering, and transformed features must be validated before clustering or classification.

### A. Data Understanding and Preparation

The raw dataset comprised 1,067,371 rows spread across two Excel sheets covering fiscal years 2009–2010 and 2010–2011. Initial inspection revealed missing values in two columns: Description (0.41%, n=4,382) and CustomerID (22.77%, n=243,007). Rows with missing CustomerID were removed as customer identity is a prerequisite for all per-customer analyses. Cancelled transactions—identified by an Invoice value prefixed with the character 'C'—were removed (n=18,744; 1.76%) as they represent reversed rather than completed purchases. Rows with a non-positive UnitPrice (n=71) were removed to eliminate erroneous or complimentary entries. These three steps collectively retained 805,549 rows, representing 75.47% of the raw data. A TotalPrice column was derived as Quantity × UnitPrice.

The three RFM metrics exhibit pronounced positive skewness—Frequency skewness=12.640, Monetary skewness=25.314—indicative of a small cohort of very high-frequency, high-spend customers dominating the raw distributions. A log1p transformation was applied to each metric prior to clustering to compress the long right tails, reduce the influence of extreme outliers on centroid placement, and bring the distributions closer to the approximate normality assumed by Euclidean distance-based clustering.

### B. RFM Feature Engineering

A snapshot date was defined as one day after the latest InvoiceDate in the cleaned dataset (10 December 2011). Recency was computed as the number of elapsed days between each customer's most recent invoice and the snapshot date. Frequency was the count of unique invoices per customer. Monetary was the sum of TotalPrice across all invoices for that customer. Following log1p transformation, all three features were standardised using StandardScaler to produce zero-mean, unit-variance inputs, ensuring that the Euclidean distance metric used by K-Means is not dominated by any single feature's scale.

### C. Customer Segmentation

K-Means was fitted for k=2 to k=10. The elbow method provided a qualitative assessment of inertia reduction; the silhouette score served as the primary quantitative selection criterion, directly measuring the ratio of intra-cluster cohesion to inter-cluster separation. DBSCAN was applied with eps=0.5 and min_samples=5 as a density-based benchmark; noise points (label=−1) were excluded from the silhouette calculation to avoid penalising the method for correctly identifying outliers.

### D. Churn Prediction

Churn was defined as Recency > 90 days (label=1), producing a near-balanced binary target (50.85% churned). An initial model that included R_log as a feature achieved near-perfect performance (ROC-AUC ≈ 1.0) because R_log is a monotonic transformation of Recency, the same variable used to construct the churn label—a form of target leakage. R_log was subsequently excluded; the final feature set comprised F_log and M_log only. An 80/20 stratified train/test split (random_state=42) was used. Logistic Regression required StandardScaler pre-processing; Random Forest (n_estimators=100) operated directly on the log-transformed values.

### E. Market Basket Analysis

Association rule mining was restricted to the 725,250 UK transactions (33,541 unique invoices) to control for country-level variation in purchasing patterns. A binary invoice-by-product basket matrix of shape 33,541 × 5,248 was constructed after removing the non-merchandise 'POSTAGE' entry. Apriori was executed with min_support=0.02; rules were retained at min_confidence=0.3 and min_lift=1.0, and ranked by lift in descending order.

---

## V. Results

### A. Data Preparation

After cleaning, 805,549 rows representing 36,969 unique orders from 5,878 customers across 5,283 distinct products were retained. Total revenue was £17,743,429 with an average order value of £479.95. Monthly revenue peaked at £1,172,336 in November 2010, visible in Fig. 1, consistent with pre-Christmas gifting demand. The top non-UK market was EIRE with £621,631 in revenue. The best-selling product was the Regency Cakestand 3 Tier, generating £286,486 in total revenue.

### B. RFM Distributions

Table I shows the descriptive statistics for raw RFM values. The mean-median gaps—Recency (201 vs 96 days), Frequency (6.3 vs 3.0 orders), and Monetary (£3,018 vs £899)—confirm the strong positive skew. Fig. 2 presents side-by-side histograms of raw versus log1p-transformed values, demonstrating that the transformation substantially reduces skewness across all three dimensions and produces approximately symmetric distributions suitable for Euclidean distance-based clustering.

**Table I – RFM Descriptive Statistics (Raw Values)**

| Metric | Mean | Median | Std | Skewness |
|---|---|---|---|---|
| Recency (days) | 201.3 | 96.0 | 209.3 | 0.887 |
| Frequency (orders) | 6.3 | 3.0 | 13.0 | 12.640 |
| Monetary (£) | 3,018 | 899 | 14,738 | 25.314 |

### C. Customer Segmentation

The silhouette score peaked at k=2 (score=0.4381), indicating that two clusters provide the most internally coherent and externally separated partition of the customer base. Table II summarises the cluster profiles derived from raw RFM means; Fig. 3 shows the K-Means and DBSCAN cluster assignments projected onto two PCA components.

**Table II – K-Means Cluster Profiles (Mean Raw RFM Values)**

| Cluster | Label | Recency (days) | Frequency | Monetary (£) | Size | % of Base |
|---|---|---|---|---|---|---|
| 0 | Champions | 51 | 12.6 | £6,619 | 2,352 | 40% |
| 1 | At Risk | 302 | 2.1 | £616 | 3,526 | 60% |

DBSCAN independently identified two clusters but achieved a lower silhouette score of 0.2783 and flagged 63 customers (1.1%) as noise. Table III compares both methods.

**Table III – Clustering Method Comparison**

| Method | N Clusters | Silhouette Score | Noise Points |
|---|---|---|---|
| K-Means | 2 | 0.4381 | 0 |
| DBSCAN | 2 | 0.2783 | 63 (1.1%) |

The convergence of two independent algorithms on a two-cluster solution provides strong evidence that the bipartite customer structure is a genuine property of the data.

### D. Churn Prediction

With R_log excluded from the feature set, both models produced realistic generalisation performance. Logistic Regression outperformed Random Forest on every metric (Table IV). Fig. 4 presents the ROC curves for both models; Logistic Regression achieves a markedly higher true positive rate at low false positive rates across the full operating threshold range.

**Table IV – Churn Model Comparison (Test Set, n=1,176)**

| Metric | Logistic Regression | Random Forest |
|---|---|---|
| Accuracy | 0.717 | 0.632 |
| Precision | 0.703 | 0.643 |
| Recall | 0.768 | 0.620 |
| F1 | 0.734 | 0.632 |
| ROC-AUC | 0.777 | 0.703 |

### E. Market Basket Analysis

Apriori at min_support=0.02 identified 180 frequent itemsets, from which 15 rules satisfied the confidence and lift filters. The top rule—{Sweetheart Ceramic Trinket Box} → {Strawberry Ceramic Trinket Box}—achieved support=0.0225, confidence=0.689, and lift=13.95. This indicates that customers who purchase the Sweetheart box are approximately 14 times more likely to also purchase the Strawberry box than a randomly selected customer. The second-strongest rule, {Wooden Frame Antique White} → {Wooden Picture Frame White Finish}, achieved lift=11.77. All ten top-ranked rules appear as symmetric antecedent–consequent pairs, and all involve matching or complementary products within the same product family. Fig. 5 presents the scatter of all rules by support and confidence, with colour indicating lift.

---

## VI. Discussion

The two K-Means clusters provide a clear and directly actionable customer segmentation. Cluster 0, labelled 'Champions', comprises 40% of customers and exhibits a mean recency of 51 days, high purchase frequency (12.6 orders), and mean spend of £6,619. These are the retailer's most loyal and highest-value customers, and their continued engagement is critical to revenue stability. Cluster 1, labelled 'At Risk', accounts for 60% of customers and last transacted an average of 302 days ago, with only 2.1 orders and mean spend of £616. The large size of this disengaged segment reveals a significant retention challenge: the majority of the customer base has lapsed. The retailer should prioritise win-back campaigns—personalised incentives, reactivation vouchers, or targeted email sequences—directed at Cluster 1 customers whose last purchase falls between 90 and 180 days ago, before they transition to fully lapsed and become substantially harder to recover.

Logistic Regression outperformed Random Forest across all five evaluation metrics, achieving a ROC-AUC of 0.777 versus 0.703. This result is consistent with findings by Burez and Van den Poel [7], who observed that linear classifiers often generalise better than ensemble methods when the decision boundary in the feature space is approximately linear. In this case, higher purchase frequency and higher cumulative spend are both monotonically and roughly linearly associated with retention; the additional non-linear capacity of a 100-tree Random Forest does not improve generalisation and may introduce slight overfitting to training-set idiosyncrasies.

The Apriori results reveal a pervasive 'complete the set' purchasing behaviour: customers who purchase one item from a matched pair exhibit high probability of also purchasing its companion. The symmetry of all top-10 rules confirms that the association is bidirectional and not driven by a single dominant product. This finding strongly supports a product bundling strategy—displaying companion items on product pages or within post-purchase email sequences—as a mechanism to increase average basket value without requiring demographic targeting or complex personalisation infrastructure.

The November 2010 revenue peak of £1,172,336 reflects predictable Christmas gifting seasonality. The retailer should align inventory procurement, warehouse capacity, and logistics partnerships with this annual demand surge to avoid stockouts in the highest-revenue month of the year.

---

## VII. Professional, Ethical, Social and Sustainability Issues

**Data Privacy and UK GDPR.** The dataset contains CustomerID, which constitutes pseudonymised personal data under the UK General Data Protection Regulation. While re-identification from a transaction log alone is unlikely, the risk increases materially if this dataset were linked with delivery address records, payment data, or browser histories. Any operational deployment of models trained on this data must comply with the UK GDPR principles of data minimisation, purpose limitation and storage limitation. Model inputs should be restricted to aggregated behavioural features; raw per-transaction histories should not be exposed to modelling systems beyond what is strictly necessary.

**Ethical Risks of Behavioural Targeting.** Churn models that assign propensity scores to individual customers introduce the risk of outcome disparities. If high-spend customers in Cluster 0 receive preferential treatment—faster customer service, exclusive discounts, or priority stock access—lower-income customers who fall into the At Risk cluster may receive a systematically inferior experience. Practitioners should ensure that retention interventions do not exploit financially vulnerable customers by incentivising purchases that exceed their means. Model deployment should include a fairness audit examining whether intervention eligibility correlates with any protected characteristic.

**Social Representation and Geographic Bias.** The dataset is heavily skewed towards UK transactions, which account for approximately 83% of total revenue. The churn and segmentation models were trained predominantly on UK customer behaviour. Their predictive validity for customers in EIRE, Germany, France, or other represented countries—where seasonal purchasing patterns, product preferences, and economic conditions differ—cannot be assumed. Outputs should be clearly scoped to the UK customer base in any deployment documentation.

**Sustainability and Computational Responsibility.** Iterative training of ensemble models, hyperparameter search, and repeated re-execution of association rule mining over large transaction logs carry a non-trivial computational footprint. Practitioners should adopt principled model selection rather than exhaustive grid search, retrain models only when evidence of data drift emerges, and implement a proportionate data retention policy that removes obsolete transaction records after the legally required retention period.

**Model Trustworthiness and Explainability.** Logistic Regression coefficients are directly interpretable and can be presented to business stakeholders as transparent evidence for churn scores. Before deploying any model output in a customer-facing decision, organisations should document the model's training data, features, known limitations, and expected performance range in a structured model card consistent with responsible AI principles.

---

## VIII. Limitations

Several limitations constrain the scope and generalisability of this study. First, although R_log was excluded from the churn model, the churn label is still derived from Recency. The model's apparent predictive power partially reflects the correlation between purchase frequency, spend, and recency within this specific retailer's customer base; it may not generalise to retailers with different customer lifecycle patterns.

Second, the dataset originates from a single UK-based gift retailer over a two-year period ending in December 2011. Consumer behaviour, mobile commerce penetration, and the competitive online retail landscape have changed substantially since this period; findings should not be uncritically applied to contemporary e-commerce environments.

Third, the absence of demographic data—age, gender, geographic granularity below country level, or income bracket—means the models cannot control for confounding variables that partially determine purchasing behaviour.

Fourth, the Apriori analysis used a minimum support threshold of 0.02. Rules with support below this value were not examined. Commercially valuable but infrequent product associations—niche gift sets with high margin but low volume—may have been missed.

Fifth, association rules were derived exclusively from UK transactions, excluding potentially distinct purchasing patterns among international customers.

---

## IX. Conclusion

This paper applied a full CRISP-DM pipeline to the Online Retail II dataset, yielding four sets of actionable analytical outputs. K-Means clustering at k=2 (silhouette=0.4381) identified a 'Champions' segment representing 40% of customers with mean spend of £6,619, and a larger 'At Risk' segment (60%; mean spend £616) that represents the retailer's primary retention challenge. Binary churn prediction using Logistic Regression on frequency and monetary features achieved a ROC-AUC of 0.777, demonstrating that spending behaviour carries meaningful signal for recency-based churn in the absence of explicit engagement data. Market basket analysis surfaced strong 'complete the set' product associations with a peak lift of 13.95, directly actionable as bundle recommendations. Practically, the retailer should deploy personalised win-back campaigns for the At Risk cluster, implement companion-product recommendations for the identified item pairs, and plan logistics and inventory around the confirmed November revenue peak. Future work should explore temporally separated churn definitions using a rolling prediction window, apply deep sequence models such as LSTMs to capture purchase order effects, and extend the dataset with demographic features to improve model fairness and cross-market coverage.

---

## References

[1] F. F. Reichheld and P. Schefter, "E-loyalty: Your secret weapon on the Web," *Harvard Business Review*, vol. 78, no. 4, pp. 105–113, Jul.–Aug. 2000.

[2] P. S. Fader, B. G. S. Hardie, and K. L. Lee, "RFM and CLV: Using iso-value curves for customer base analysis," *Journal of Marketing Research*, vol. 42, no. 4, pp. 415–430, Nov. 2005.

[3] M. Khajvand, K. Zolfaghar, S. Ashoori, and S. Alizadeh, "Estimating customer lifetime value based on RFM analysis of customer purchase behavior," *Procedia Computer Science*, vol. 3, pp. 57–63, 2011.

[4] D. Chen, S. L. Sain, and K. Guo, "Data mining for the online retail industry: A case study of RFM model-based customer segmentation using data mining," *Journal of Database Marketing & Customer Strategy Management*, vol. 19, no. 3, pp. 197–208, Sep. 2012.

[5] J. MacQueen, "Some methods for classification and analysis of multivariate observations," in *Proc. 5th Berkeley Symp. on Math. Statist. and Probab.*, Berkeley, CA, USA, 1967, vol. 1, pp. 281–297.

[6] M. Ester, H.-P. Kriegel, J. Sander, and X. Xu, "A density-based algorithm for discovering clusters in large spatial databases with noise," in *Proc. 2nd Int. Conf. on Knowledge Discovery and Data Mining (KDD)*, Portland, OR, USA, Aug. 1996, pp. 226–231.

[7] W. Burez and D. Van den Poel, "Handling class imbalance in customer churn prediction," *Expert Systems with Applications*, vol. 36, no. 3, pp. 4626–4636, Apr. 2009.

[8] L. Breiman, "Random forests," *Machine Learning*, vol. 45, no. 1, pp. 5–32, Oct. 2001.

[9] R. Agrawal and R. Srikant, "Fast algorithms for mining association rules," in *Proc. 20th Int. Conf. on Very Large Data Bases (VLDB)*, Santiago, Chile, Sep. 1994, pp. 487–499.

[10] P. Chapman, J. Clinton, R. Kerber, T. Khabaza, T. Reinartz, C. Shearer, and R. Wirth, "CRISP-DM 1.0: Step-by-step data mining guide," SPSS Inc., Chicago, IL, USA, Tech. Rep., 2000. [Online]. Available: https://www.the-modeling-agency.com/crisp-dm.pdf

---

Word count excluding references = 3,259
