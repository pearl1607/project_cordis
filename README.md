# Thematic Classification of Horizon 2020 Research Projects (CORDIS)

**Final Project — Data Processing (Master in Telecommunication Engineering)**

This repository contains the code, methodology, and experimental report for the multi-class classification of European Horizon 2020 (H2020) research projects from the CORDIS portal using the **EuroSciVoc** hierarchical taxonomy.

---

## Table of Contents
1. [Introduction](#1-introduction)
2. [Methodology & Experimental Setup](#2-methodology--experimental-setup)
3. [Validation Results & Model Comparison](#3-validation-results--model-comparison)
4. [Test Evaluation & Discussion](#4-test-evaluation--discussion)
5. [Extension: What Does the Text Add?](#5-extension-what-does-the-text-add)
6. [Conclusions](#6-conclusions)

---

## 1. Introduction
### 1.1 Problem Description & Dataset
The objective of this project is to classify EU-funded Horizon 2020 research projects into their scientific thematic areas based on their project abstracts (`summary`) and associated metadata.

The dataset comes from the CORDIS Horizon 2020 repository and combines general project records with EuroSciVoc topic annotations. Initially, the raw dataset contains `35,378` projects and `19` variables, including identifiers, titles, project summaries, start and end dates, funding amounts, coordinator countries, and hierarchical topic paths. Text fields (`acronym`, `title`, `summary`) are strings, `startDate`/`endDate` are dates, `totalCost`/`ecMaxContribution` are numeric, and `coordinatorCountry`, `countryContr` and `euroSciVocCode` are categorical or string-encoded fields.

Before training any models, we cleaned the raw data to ensure reliable labels and text inputs. Because of the classification task of the level 2 label, we removed any project without a valid level 2 label. This resulted with `31,982` samples, which makes up 90.40% of all available projects (the task description expects approximately 90.31%). After cleaning, there are no missing values in `projectID`, `title`, `summary` or the target labels, and only `11` of the `31,982` projects (0.03%) have missing values in the metadata fields used in the extension. According to the project description, in case of multiple level 2 labels, we chose the first one as the classification target. This resulted with a total of 39 different level 2 labels / classes. Moreover, every project is mapped to one of 6 first-level labels for granularity comparison.

### 1.2 Exploratory Analysis

#### Level 1 Classes / broad domains
| Level 1 Code | Level 1 Domain | Projects |
| :---: | :--- | ---: |
| `23` | natural sciences | 12,523 |
| `25` | engineering and technology | 6,625 |
| `29` | social sciences | 5,907 |
| `21` | medical and health sciences | 5,134 |
| `31` | humanities | 1,146 |
| `27` | agricultural sciences | 647 |
| **Total** | | **31,982** |

#### Level 2 Target Class Distribution & Majority Baseline
Out of **41** Level 2 categories in the taxonomy, **39** appear as primary labels. The two categories `85` *other agricultural sciences* and `95` *other social sciences* have 0 primary instances, so that these labels are not included in the target dataset. The class distribution is strongly imbalanced (imbalance ratio `384.9:1` between the largest and the smallest class), as illustrated in the following distribution:

![Target Class Distribution - Level 2](figures/distribution_level2.png)

The most frequent categories are *biological sciences* with 10.83%, *computer and information sciences* with 9.11%, and *physical sciences* with 8.17% of all projects. Together, these top three classes account for `28.11%` of the entire dataset. On the other hand, the smallest retained category, *other medical sciences* makes up less than 0.03% (9 projects).

A simple majority classifier would always predict the most frequent category (class `49`), achieving 10.83% accuracy, while its macro-averaged F1 score is only 0.0050. On the 6 first-level classes, the majority classifier (class `23`) reaches 39.18% accuracy and a macro-F1 of 0.0938 on the test set. These majority baselines serve as the minimum benchmark that all subsequent models must outperform, and they motivate evaluating models primarily on macro-F1 alongside overall accuracy.

<details>
<summary>Full Level 2 Category Mapping and Frequency Table (31,982 Projects)</summary>

| Level 2 Code | Level 2 Category Name | Level 1 Domain | Samples | Percentage |
| :---: | :--- | :--- | ---: | ---: |
| 33 | health sciences | medical and health sciences | 616 | 1.93% |
| 35 | basic medicine | medical and health sciences | 1,914 | 5.98% |
| 37 | medical biotechnology | medical and health sciences | 707 | 2.21% |
| 39 | clinical medicine | medical and health sciences | 1,888 | 5.90% |
| 41 | other medical sciences | medical and health sciences | 9 | 0.03% |
| 43 | physical sciences | natural sciences | 2,613 | 8.17% |
| 45 | earth and related environmental sciences | natural sciences | 1,019 | 3.19% |
| 47 | computer and information sciences | natural sciences | 2,912 | 9.11% |
| 49 | biological sciences | natural sciences | 3,464 | 10.83% |
| 51 | mathematics | natural sciences | 929 | 2.90% |
| 53 | chemical sciences | natural sciences | 1,586 | 4.96% |
| 57 | medical engineering | engineering and technology | 129 | 0.40% |
| 59 | other engineering and technologies | engineering and technology | 221 | 0.69% |
| 61 | industrial biotechnology | engineering and technology | 95 | 0.30% |
| 63 | materials engineering | engineering and technology | 955 | 2.99% |
| 65 | chemical engineering | engineering and technology | 130 | 0.41% |
| 67 | environmental engineering | engineering and technology | 2,023 | 6.33% |
| 69 | nanotechnology | engineering and technology | 250 | 0.78% |
| 71 | environmental biotechnology | engineering and technology | 30 | 0.09% |
| 73 | electrical engineering, electronic engineering, information engineering | engineering and technology | 1,909 | 5.97% |
| 75 | mechanical engineering | engineering and technology | 567 | 1.77% |
| 77 | civil engineering | engineering and technology | 316 | 0.99% |
| 79 | agricultural biotechnology | agricultural sciences | 33 | 0.10% |
| 81 | agriculture, forestry, and fisheries | agricultural sciences | 458 | 1.43% |
| 83 | animal and dairy science | agricultural sciences | 132 | 0.41% |
| 85 | other agricultural sciences | agricultural sciences | 0 | 0.00% |
| 87 | veterinary sciences | agricultural sciences | 24 | 0.08% |
| 89 | law | social sciences | 147 | 0.46% |
| 91 | economics and business | social sciences | 1,895 | 5.93% |
| 93 | psychology | social sciences | 287 | 0.90% |
| 95 | other social sciences | social sciences | 0 | 0.00% |
| 97 | political sciences | social sciences | 847 | 2.65% |
| 99 | social geography | social sciences | 1,148 | 3.59% |
| 101 | sociology | social sciences | 1,405 | 4.39% |
| 103 | media and communications | social sciences | 41 | 0.13% |
| 105 | educational sciences | social sciences | 137 | 0.43% |
| 107 | languages and literature | humanities | 311 | 0.97% |
| 109 | arts | humanities | 194 | 0.61% |
| 111 | philosophy, ethics and religion | humanities | 235 | 0.73% |
| 113 | history and archaeology | humanities | 342 | 1.07% |
| 115 | other humanities | humanities | 64 | 0.20% |

</details>

#### Project Metadata & Abstract Lengths
To examine the structure of the project descriptions and funding metadata, we analyzed abstract word counts, project start years, coordinator countries, and total project costs across the `31,982` clean records.

![Abstract Lengths, Start Years, and Coordinator Countries](figures/analysis_length_year_countries.png)

Abstract lengths are tightly concentrated around a median of `276` words (mean `265.3` words, interquartile range `257`–`289`), reflecting standard CORDIS summary length guidelines. Most abstracts fall cleanly between `200` and `320` words, meaning few projects suffer from overly sparse text. Across the temporal dimension, project start dates span from `2014` to `2023`, with the main Horizon 2020 funding wave running steadily between `2015` and `2021` (`3,800` to `4,800` projects per year) and smaller counts at the program boundaries in `2014`, `2022`, and `2023`.

Geographically, projects are coordinated across `57` countries, led by the United Kingdom (`UK`), Spain (`ES`), Germany (`DE`), France (`FR`), and Italy (`IT`). Project budgets vary widely, with a median total cost of `€957,794`, which makes a logarithmic transformation appropriate when using funding amounts as numerical features later on.

#### Preliminary Text Analysis
We also inspected the lemmatized corpus vocabulary to check for uninformative  terms and domain-specific vocabulary differences across classes.

![Most Frequent Terms and Corpus Word Cloud](figures/analysis_wordcloud.png)

As seen in the frequency chart and word cloud, general grant-writing terms such as `project`, `new`, `research`, `develop`, `study`, and `approach` appear most frequently across the entire corpus (`15,000` to `40,000` occurrences). Because these administrative words appear in nearly every proposal regardless of scientific discipline, down-weighting common terms through `max_df` filtering and sublinear TF-IDF scaling is important for separating topics.

Beyond shared grant terminology, domain-specific vocabulary clearly distinguishes individual Level 2 categories. Abstracts in *biological sciences* (`49`) focus on organisms, cells, genetics, and environmental adaptation, whereas *computer and information sciences* (`47`) emphasize data, networks, algorithms, and software systems, and *physical sciences* (`43`) center on astronomical observations, quantum phenomena, and material properties. This can be validated by reading the beginnings of the summaries of the following exemplary projects:

[49]:
Understanding how organisms adapt to their environments is a long-standing problem in Biology with...

[47]:
Data explosion on the web, fuelled by social networking, micro-blogging, as well as crowdsourcing...

[43]:
In the last decades, X-ray astronomy provided a wealth of information on the neutron star thermal...

---

## 2. Methodology & Experimental Setup

### 2.1 Data Splitting & Leakage Prevention
Before applying any feature extraction or scaling, we divided the `31,982` cleaned projects into stratified training, validation, and test subsets using a `70% / 15% / 15%` split (`RAND_STATE = 42`), yielding `22,387` training instances, `4,797` validation instances, and `4,798` test instances. Stratification preserves the exact EuroSciVoc Level 2 class proportions across all three partitions, ensuring that rare categories appear consistently in every split.

To prevent data leakage, all vocabulary builders, embedding models, and feature scalers were fitted strictly on the training split (`X_train`) and then applied to the validation (`X_val`) and test (`X_test`) partitions. During hyperparameter tuning, the TF-IDF vectorizer and the BERT feature scaler were wrapped inside a scikit-learn `Pipeline` or `ColumnTransformer` within `GridSearchCV`, so that fold-level transformations never saw validation fold observations; the Word2Vec model and its scaler were fitted on the training split only. This is encapsulated in the `evaluate` function, which can be repeatedly called by different models. The validation set is used to compare the tuned models, and the test set is used only for the final evaluation (Section 4).

### 2.2 Text Preprocessing & Feature Representations
To examine how linguistic representation affects classification quality, we implemented three distinct text feature pipelines on the project abstracts.

#### TF-IDF (Sparse Lexical Representation)
For the sparse bag-of-words baseline, we normalized raw abstracts into `summary_clean` by converting text to lowercase, removing non-alphabetic characters and punctuation, filtering out standard English stopwords, and applying lemmatization (spaCy `en_core_web_sm`, following Appendix A.1 of the task description). Here, we only kept tokens with a minimum of 3 characters. We then transformed the tokens using `TfidfVectorizer(min_df=5, max_df=0.5, sublinear_tf=True)` with L2 normalization. Setting `min_df=5` removes typos and rare noise terms, `max_df=0.5` automatically filters corpus-specific grant words such as `project` or `research`, and `sublinear_tf=True` applies a dampening to high term frequencies.

#### Word2Vec (Dense Static Embeddings)
To capture dense lexical semantics without relying on exact word overlap, we tokenized and lemmatized the abstracts with spaCy (`en_core_web_sm`), removing stopwords, punctuation, numbers, and tokens shorter than three characters. Using `gensim.models.Word2Vec`, we trained a skip-gram model (`sg=1`, `vector_size=200`, `window=5`, `min_count=5`, `seed=42`) exclusively on the training corpus, yielding a learned vocabulary of `23,657` words. Each project abstract is aggregated as the arithmetic mean of its in-vocabulary word vectors, falling back to a `200`-dimensional zero vector if no valid tokens exist. Out-of-vocabulary rates remain low across all partitions (`3.23%` in training, `4.24%` in validation, and `4.27%` in test) with zero empty documents in any split. Standardizing the resulting matrices with `StandardScaler` produces dense arrays of shape `(22387, 200)`, `(4797, 200)`, and `(4798, 200)`.

<details>
<summary>Qualitative Semantic Proximity Check (Cosine Similarity on Learned H2020 Word2Vec)</summary>

| Query Term | Top-5 Nearest Neighbors (Cosine Similarity) |
| :--- | :--- |
| **`solar`** | `photovoltaic` (`0.7388`), `sun` (`0.6576`), `collector` (`0.6286`), `kesterite` (`0.6132`), `concentrator` (`0.6111`) |
| **`cancer`** | `malignancy` (`0.7722`), `melanoma` (`0.7717`), `breast` (`0.7532`), `tumour` (`0.7388`), `tumor` (`0.7343`) |
| **`quantum`** | `qip` (`0.7453`), `qubit` (`0.7450`), `ultracold` (`0.7242`), `superconducte` (`0.7200`), `polariton` (`0.6965`) |

</details>

#### Contextual Embeddings (Frozen Transformer)
To incorporate contextual language understanding, we extracted dense document representations from the pretrained `bert-base-uncased` encoder (`AutoTokenizer` and `AutoModel`) running in evaluation mode (`eval()`, `torch.no_grad()`) on GPU (`cuda`). The raw summaries (no manual preprocessing) are fed to the model. Long summaries were handled via truncation at `max_length=512` tokens, and token representations were aggregated via attention-masked mean pooling over `last_hidden_state`. This produces `768`-dimensional dense vectors with shapes `(22387, 768)`, `(4797, 768)`, and `(4798, 768)`, which were cached locally and standardized within each cross-validation fold using `StandardScaler`. In this setting the transformer weights are frozen and only the classifier on top is trained.

### 2.3 Classification Models & Hyperparameter Tuning
We evaluated three distinct classifier families across our text representations, selecting hyperparameters via stratified cross-validation (`GridSearchCV`, 5 folds, or 3 folds for the more expensive models) on the training split using macro-averaged F1 (`f1_macro`) as the primary selection metric to account for class imbalance. The ranges of the regularization parameter `C` were adjusted per representation based on the first grid-search results; the explored ranges are visible in the grid-search figures of Section 3.

#### Linear Support Vector Classifier (`LinearSVC`)
As a strong linear margin baseline, we trained `LinearSVC` with `class_weight="balanced"` and `dual="auto"` so that the solver automatically selects between the primal and dual formulation depending on whether samples or features dominate. We tuned the L2 regularization parameter `C` on a logarithmic grid.

#### Multinomial Logistic Regression
We trained L2-regularized multinomial `LogisticRegression` models tailored to the matrix structure of each input representation. For high-dimensional sparse TF-IDF matrices, we used the `saga` solver, whereas for compact dense matrices such as Word2Vec and BERT embeddings, we used the `lbfgs` solver. Across experiments, we tuned the inverse regularization strength `C` on a logarithmic grid.

#### Custom PyTorch Neural Network (MLP)
To test non-linear decision boundaries, we implemented a custom multi-layer perceptron (`CustomClassifier`) in PyTorch featuring configurable hidden layers, `ReLU` activations, dropout regularization, and the Adam optimizer with L2 weight decay (`1e-4`, learning rate `1e-4`, batch size `64`). The network trains with cross-entropy loss for up to `300` epochs and uses internal early stopping (patience `10`, on a stratified 15% hold-out of the training data) to prevent overfitting. We tuned the number of hidden layers (`2` or `3`), hidden neurons (`64` or `128`), and dropout rate (`0.1` or `0.3`) with 3-fold cross-validation.

#### Fine-tuned Transformer (Hugging Face)
In addition to the frozen-feature approach, we fine-tuned `distilbert-base-uncased` end-to-end with `AutoModelForSequenceClassification` and the Hugging Face `Trainer`, i.e. here the weights of the Transformer are updated for the classification task. The model receives the raw summaries truncated to `256` tokens and was trained for `3` epochs on the training split (learning rate `3e-5`, batch size `32`, weight decay `0.01`, mixed precision, seed `42`). After every epoch the model was evaluated on the validation split, and the epoch with the best validation macro-F1 was kept. Because of the limited GPU time, a single configuration was trained without a hyperparameter search.

### 2.4 Evaluation Metrics
Because EuroSciVoc Level 2 exhibits a `384.9:1` imbalance ratio across `39` classes, overall classification accuracy alone can mask poor performance on minority scientific disciplines. We therefore track both overall **Accuracy** and **Macro-Averaged F1 (`Macro-F1`)** across all validation and test experiments, giving every scientific category equal weight in model selection. For the best model we additionally report the per-class precision, recall and F1, a normal-approximation 95% confidence interval for the accuracy and a bootstrap 95% confidence interval (1,000 resamples of the test set) for the macro-F1.

---

## 3. Validation Results & Model Comparison

### 3.1 Summary of Validation Performance
All models were tuned using stratified cross-validation on the training set (`X_train`) and evaluated on the held-out validation set (`X_val`), while the test set (`X_test`) remains untouched for final evaluation. Every evaluated model substantially outperforms the majority class baseline (`10.83%` accuracy and `0.0050` macro-F1).

| Text Representation | Classifier | Best Hyperparameters | Val Accuracy | Val Macro-F1 |
| :--- | :--- | :--- | :---: | :---: |
| Majority Baseline | Always Class `49` | None | `0.1083` | `0.0050` |
| **TF-IDF** | Logistic Regression (`saga`) | `C = 10.0` | **`0.5045`** | `0.3534` |
| **TF-IDF** | LinearSVC (`balanced`) | `C = 0.1` | `0.4949` | **`0.3884`** |
| **TF-IDF** | Custom Neural Network | `layers = 2, neurons = 64, dropout = 0.1, lr = 1e-4` | `0.4326` | `0.1818` |
| **Word2Vec** | Logistic Regression (`lbfgs`) | `C = 0.1` | `0.4617` | `0.3026` |
| **Word2Vec** | LinearSVC (`balanced`) | `C = 0.001` | `0.3867` | `0.2953` |
| **Word2Vec** | Custom Neural Network | `layers = 2, neurons = 128, dropout = 0.1, lr = 1e-4` | `0.4715` | `0.2927` |
| **BERT (`bert-base-uncased`)** | Logistic Regression (`lbfgs`) | `C = 0.01` | `0.4595` | `0.3055` |
| **BERT (`bert-base-uncased`)** | LinearSVC (`balanced`) | `C = 0.0001` | `0.4105` | `0.3089` |
| **BERT (`bert-base-uncased`)** | Custom Neural Network | `layers = 2, neurons = 128, dropout = 0.1, lr = 1e-4` | `0.4609` | `0.2841` |

### 3.2 TF-IDF Models Comparison
Among the sparse TF-IDF models, Logistic Regression and LinearSVC achieve almost identical overall validation accuracy, reaching `50.45%` and `49.49%` respectively, while showing a clear trade-off on class balance. Because LinearSVC uses `class_weight="balanced"`, it sacrifices less than one percentage point in overall accuracy to achieve the highest validation macro-F1 across all experiments at `0.3884`, compared to `0.3534` for unweighted Logistic Regression.

![Grid Search TF-IDF Logistic Regression](figures/grid_search_text_tfidf_logreg.png)

![Grid Search TF-IDF LinearSVC](figures/grid_search_text_tfidf_linsvc.png)

The regularization curves illustrate how differently the two linear objectives respond to the high-dimensional sparse vocabulary. For Logistic Regression, the mean CV accuracy improves sharply as `C` increases from `0.01` (`19.48%`) to `1.0` (`49.76%`), and the macro-F1-based selection finally chose `C = 10.0` (`50.45%` validation accuracy). LinearSVC is much less sensitive to strong regularization (`42.27%` CV accuracy at `C = 0.01`) and reaches its best CV accuracy at `C = 1.0` (`49.55%`), while macro-F1 selects `C = 0.1`.

![Grid Search TF-IDF Neural Network](figures/grid_search_text_tfidf_nn.png)

The custom neural network on the sparse TF-IDF input (`2` layers, `64` neurons, dropout `0.1`) reaches only `43.26%` validation accuracy and a macro-F1 of `0.1818`, clearly below both linear models. We were not able to improve this result within the available time, so the linear models remain the TF-IDF classifiers of choice.

### 3.3 Word2Vec Models Comparison
On the `200`-dimensional domain-specific Word2Vec embeddings, Logistic Regression and the custom PyTorch neural network perform very closely on overall validation accuracy, with the neural network reaching `47.15%` and Logistic Regression achieving `46.17%`. However, Logistic Regression attains a higher macro-F1 score (`0.3026` versus `0.2927`), indicating better recall and precision across smaller EuroSciVoc categories despite the non-linear capacity of the multi-layer perceptron. LinearSVC performs clearly worse on these dense features (`38.67%` accuracy, macro-F1 `0.2953`).

![Grid Search Word2Vec Logistic Regression](figures/grid_search_text_w2v_logreg.png)

![Grid Search Word2Vec LinearSVC](figures/grid_search_text_w2v_linsvc.png)

![Grid Search Word2Vec Neural Network](figures/grid_search_text_w2v_nn.png)

In contrast to sparse TF-IDF, dense Word2Vec features favor stronger L2 regularization in Logistic Regression: the cross-validation accuracy peaks at `C = 0.01` (`45.29%`) and is lowest for the strongest regularization `C = 0.001` (`43.35%`), while `C = 0.1` yielded the best macro-F1 selection on validation (`46.17%` accuracy). For the neural network, the learning curves show steady convergence up to the early-stopping checkpoint at epoch `57` (`layers = 2`, `neurons = 128`, `dropout = 0.1`, `lr = 0.0001`), while deeper `3`-layer configurations and higher dropout (`0.3`) degrade macro-F1 performance.

### 3.4 BERT Embeddings Comparison
Using frozen `bert-base-uncased` representations, Logistic Regression outperforms LinearSVC on overall validation accuracy (`45.95%` versus `41.05%`), while both models achieve very similar macro-F1 scores (`0.3055` and `0.3089`). Because `LinearSVC` applies balanced class weights across all `39` categories, it boosts recall on rare classes at the expense of misclassifying more frequent projects. The neural network on the BERT embeddings (`layers = 2`, `neurons = 128`, `dropout = 0.1`) reaches `46.09%` accuracy and a macro-F1 of `0.2841`, i.e. the same accuracy level as Logistic Regression but no improvement in macro-F1.

![Grid Search BERT Logistic Regression](figures/grid_search_text_bert_logreg.png)

![Grid Search BERT LinearSVC](figures/grid_search_text_bert_linsvc.png)

![Grid Search BERT Neural Network](figures/grid_search_text_bert_nn.png)

Both linear classifiers exhibit a monotonic preference for stronger regularization on the standardized `768`-dimensional BERT space. Logistic Regression drops from `44.80%` mean CV accuracy at `C = 0.01` down to `37.63%` at `C = 10.0`, and LinearSVC similarly peaks at its smallest tested value (`C = 0.0001` with `41.36%` CV accuracy). Across all three text representations, explicit domain vocabulary from TF-IDF (`50.45%` validation accuracy with Logistic Regression, `0.3884` macro-F1 with LinearSVC) outperforms both static Word2Vec and frozen general-domain BERT embeddings, because scientific discipline classification relies heavily on exact technical terminology. None of the MLPs improved the validation macro-F1 over the linear model of the same representation, so the linear models were used for the final comparison.

---

## 4. Test Evaluation & Discussion

### 4.1 Test Performance of the Representations
For each representation, the configuration with the best validation macro-F1 was retrained on the training split and evaluated once on the test set (`X_test`, `4,798` projects). For BERT, the two linear models are practically tied in validation macro-F1 (`0.3055` vs. `0.3089`), and we used Logistic Regression because of its clearly higher accuracy. The fine-tuned DistilBERT (Section 2.3) is evaluated on the same test set.

| Text Representation | Classifier | Test Accuracy | Test Macro-F1 |
| :--- | :--- | :---: | :---: |
| Majority Baseline | Always Class `49` | `0.1084` | `0.0050` |
| **TF-IDF** | LinearSVC (`C = 0.1`) | `0.5015` | **`0.3834`** |
| **Word2Vec** | Logistic Regression (`C = 0.1`) | `0.4660` | `0.3011` |
| **BERT (frozen)** | Logistic Regression (`C = 0.01`) | `0.4594` | `0.2903` |
| **DistilBERT (fine-tuned)** | end-to-end, 3 epochs | **`0.5523`** | `0.3294` |

The validation results of Section 3 carry over to the test set (e.g. TF-IDF + LinearSVC: `0.4949` / `0.3884` on validation vs. `0.5015` / `0.3834` on test), which indicates that the tuning did not overfit the validation set.

### 4.2 Uncertainty of the Test Results
For the best configuration by macro-F1 (TF-IDF + LinearSVC), the test accuracy is `0.5015` with a 95% confidence interval of `[0.4873, 0.5156]` (±1.41 pp), and the macro-F1 is `0.3834` with a bootstrap 95% confidence interval of `[0.3628, 0.4042]` (about ±2.1 pp). As a rule of thumb, we only interpret differences between models that are larger than these half-widths, i.e. about `1.4` pp in accuracy and about `2` pp in macro-F1. Applied to our conclusions:

- **TF-IDF vs. Word2Vec / BERT:** the advantage of TF-IDF is `3.6` / `4.2` pp in accuracy and `8.2` / `9.3` pp in macro-F1, clearly above the thresholds, so TF-IDF + LinearSVC is meaningfully better than the other two representations.
- **Word2Vec vs. BERT:** the differences are `0.7` pp in accuracy and `1.1` pp in macro-F1, both within the noise level. We therefore do **not** claim a ranking between these two representations.
- **Fine-tuned DistilBERT vs. TF-IDF + LinearSVC:** DistilBERT is `5.1` pp better in accuracy but `5.4` pp worse in macro-F1; both differences exceed the thresholds, so the ranking depends on the metric: the fine-tuned model is better on overall accuracy (driven by the large classes), the TF-IDF model is better on the average over all 39 classes.
- Several minority classes have only a handful of test samples (e.g. class `41` has 1 and class `87` has 3 test projects), so their per-class scores are very noisy and contribute to the width of the macro-F1 interval.

### 4.3 Per-Class Performance
The per-class breakdown of the best model (TF-IDF + LinearSVC) shows that the large and topically well-defined classes are predicted best, while small classes are hardest:

| Best classes | F1 | Support | | Worst classes | F1 | Support |
| :--- | :---: | ---: | :-: | :--- | :---: | ---: |
| `51` mathematics | 0.690 | 140 | | `41` other medical sciences | 0.000 | 1 |
| `43` physical sciences | 0.622 | 392 | | `71` environmental biotechnology | 0.000 | 4 |
| `99` social geography | 0.588 | 172 | | `103` media and communications | 0.105 | 6 |
| `49` biological sciences | 0.585 | 520 | | `79` agricultural biotechnology | 0.111 | 5 |
| `37` medical biotechnology | 0.572 | 106 | | `57` medical engineering | 0.114 | 19 |

Overall, the macro-averaged precision (`0.36`) is lower than the macro-averaged recall (`0.46`), i.e. the small classes are often predicted but frequently wrongly. All classes with an F1 below `0.2` have at most `19` test projects.

### 4.4 Error Analysis: Where Do the Models Fail?
Of the `4,798` test projects, `2,392` (`49.85%`) are misclassified by the best model. The confusion matrix of the 15 most frequent classes (row-normalized) is shown below.

![Confusion Matrix of the 15 most frequent Level 2 classes](figures/confusion_matrix_tfidf_linsvc.png)

**Sibling vs. unrelated categories.** `804` errors (`33.61%`) stay within the same Level 1 domain (sibling categories), and `1,588` errors (`66.39%`) cross a domain boundary. However, the most frequent confusions are between topically adjacent categories, even when they belong to different Level 1 domains:

| True class | Predicted class | Same Level 1 | Count |
| :--- | :--- | :---: | ---: |
| `49` biological sciences | `35` basic medicine | no | 30 |
| `35` basic medicine | `39` clinical medicine | yes | 28 |
| `101` sociology | `97` political sciences | yes | 26 |
| `49` biological sciences | `39` clinical medicine | no | 25 |
| `39` clinical medicine | `35` basic medicine | yes | 25 |
| `35` basic medicine | `37` medical biotechnology | yes | 25 |
| `35` basic medicine | `49` biological sciences | no | 23 |
| `49` biological sciences | `45` earth and related environmental sciences | yes | 23 |
| `47` computer and information sciences | `73` electrical engineering, electronic engineering, information engineering | no | 21 |
| `43` physical sciences | `69` nanotechnology | no | 20 |

Biology/medicine, computer science/electrical engineering and physics/nanotechnology are neighboring fields, so these confusions are reasonable and reflect overlapping content rather than random failures.

**Label ambiguity vs. genuine model failure.** As discussed in Section 3 of the task description, the target is only the first of possibly several Level 2 categories of a project. To quantify how much of the error is due to this choice, we checked for every misclassified test project whether the predicted class is one of the project's other (discarded) Level 2 categories:

- `49.04%` of all errors (about `1,170` projects) predict a class that is a valid, but discarded, Level 2 category of the same project.
- If a prediction is counted as correct whenever it matches *any* of the project's Level 2 categories, the accuracy rises from `50.15%` to `74.59%`.

Hence, roughly half of the classification errors are due to the ambiguity of the single-label setup, and only the remaining half (about `25%` of all test projects) are predictions that do not match any of the project's categories. This also shows why accuracies close to 100% cannot be expected for this task.

### 4.5 Granularity Analysis: Level 1 (6 classes) vs. Level 2 (39 classes)
We repeated the best configuration of each representation (same hyperparameters as for Level 2) with the six first-level domains as target.

| Representation & Model | L2 Acc (39 cls) | L2 Macro-F1 | L1 Acc (6 cls) | L1 Macro-F1 |
| :--- | :---: | :---: | :---: | :---: |
| Majority Baseline | `0.1084` | `0.0050` | `0.3918` | `0.0938` |
| TF-IDF + LinearSVC | `0.5015` | `0.3834` | `0.6815` | `0.6407` |
| Word2Vec + LogReg | `0.4660` | `0.3011` | `0.6453` | `0.5565` |
| BERT + LogReg | `0.4594` | `0.2903` | `0.6457` | `0.5708` |

With only six coarse classes, all representations improve substantially (accuracy by `18` to `19` pp, macro-F1 by `26` to `28` pp) and remain far above the majority baseline. **Does the ranking change?** TF-IDF is the best representation at both levels, with advantages that exceed the noise thresholds of Section 4.2 (`3.6` pp accuracy and `7`–`8` pp macro-F1 at Level 1). The apparent swap between Word2Vec and BERT (BERT is `1.4` pp ahead in macro-F1 at Level 1 and `1.1` pp behind at Level 2) lies within the noise level, and their accuracies are practically identical at Level 1 (`0.6453` vs. `0.6457`). So the only robust ranking is TF-IDF first at both granularities, and the order of Word2Vec and BERT cannot be resolved with this test set. At Level 1, the weakest class is *agricultural sciences* (`27`, F1 `0.44`, 97 test projects); the other classes reach F1 between `0.65` and `0.74`.

---

## 5. Extension: What Does the Text Add?
In the extension, we investigated how much of the classification performance could be obtained from the project metadata alone, i.e. without reading the abstracts. We built three kinds of classifiers on the Level 2 target: (i) metadata only, (ii) text only and (iii) text + metadata.

**Metadata features:** project duration in days, start year, logarithm of the total cost and of the EU contribution, cyclic (sine/cosine) encoding of the start and end day of the year, the number of participating countries (derived from `countryContr`), and the one-hot encoded coordinator country. Numerical features were standardized, and the encoders were fitted on the training split only. The few projects with missing metadata (`9` in training, `2` in test) were dropped from this experiment, which leaves `22,378` training and `4,796` test projects. All models are Logistic Regression classifiers; the text-only baselines were retrained on exactly the same subset, so that all rows of the table are comparable. For the combined models, `C` was taken from the corresponding text-only grid search.

![Grid Search Metadata only Logistic Regression](figures/grid_search_meta_logreg.png)

**Test results:**

| Features | Representation | Test Accuracy | Test Macro-F1 |
| :--- | :--- | :---: | :---: |
| Majority Baseline | – | `0.1084` | `0.0050` |
| Metadata only | – | `0.1439` | `0.0281` |
| Text only | TF-IDF | `0.5256` | `0.3575` |
| Text + metadata | TF-IDF | `0.5281` | `0.3505` |
| Text only | Word2Vec | `0.4677` | `0.3076` |
| Text + metadata | Word2Vec | `0.4698` | `0.3091` |
| Text only | BERT | `0.4591` | `0.2895` |
| Text + metadata | BERT | `0.4570` | `0.2894` |

To decide whether adding the metadata changes anything, we computed paired bootstrap confidence intervals (1,000 resamples of the test set) of the difference *(text + metadata) − (text only)*:

| Representation | Δ Accuracy (95% CI) | Δ Macro-F1 (95% CI) |
| :--- | :---: | :---: |
| TF-IDF | `[-0.0056, +0.0102]` | `[-0.0190, +0.0033]` |
| Word2Vec | `[-0.0035, +0.0077]` | `[-0.0053, +0.0089]` |
| BERT | `[-0.0077, +0.0033]` | `[-0.0083, +0.0072]` |

**Findings.** The metadata alone classify only slightly better than the majority baseline (`14.4%` vs. `10.8%` accuracy, macro-F1 `0.028` vs. `0.005`); this is about `27%` of the accuracy and less than `8%` of the macro-F1 of the best text-only model. Thus, almost everything the text models achieve comes from the abstracts. Adding the metadata to the text features does not produce a meaningful change for any of the three representations: all confidence intervals of the differences contain zero. The metadata are therefore not informative about the topic beyond what the abstract already contains.

---

## 6. Conclusions
- **Representation:** TF-IDF with a linear classifier is the best text representation for this task, at the fine (39 classes) and the coarse (6 classes) level. Its advantage over Word2Vec and frozen BERT embeddings (`3.6`–`4.2` pp accuracy, `8`–`9` pp macro-F1 at Level 2) is larger than the uncertainty of the test set, whereas Word2Vec and BERT cannot be separated. Exact technical vocabulary is very informative for scientific topics.
- **Models:** linear models are the strongest classifiers on the TF-IDF features; the custom MLPs did not improve the macro-F1 on any representation. Fine-tuning DistilBERT gives the highest overall accuracy (`55.2%`) but a lower macro-F1 (`0.329`) than TF-IDF + LinearSVC (`0.383`), i.e. it is better on the large classes and worse on average over all classes.
- **Task difficulty:** accuracies around `50%` at Level 2 are not a sign of a poor model: about half of the errors of the best model predict another valid category of the same project (lenient accuracy `74.6%`), and most remaining confusions happen between neighboring scientific fields.
- **Granularity:** moving from 39 to 6 classes improves all models considerably (accuracy `65%`–`68%`) without changing the best representation.
- **Extension:** project metadata alone are almost uninformative about the topic and add nothing on top of the text; the abstract carries practically all the useful information.
- **Limitations:** the single-label target only keeps the first of several categories, which sets a ceiling for the achievable accuracy; the smallest classes have only a few test samples, which makes their scores and the macro-F1 noisy; all results come from one stratified train/validation/test split
