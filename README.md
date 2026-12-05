# Spam and Phishing Email Detection with TF-IDF and Machine Learning

A beginner-friendly machine learning project that classifies emails as **phishing/spam** or **safe** using Python, Pandas, TF-IDF, Logistic Regression and Naive Bayes. It also tests whether URL and style features add any value on top of the email text, and includes a small Gradio app for trying out emails.

> **Honest summary:** the dataset labels emails as "phishing", but most of that class is classic spam and scam email, so in practice this is a **spam/scam detector**. It would need real phishing data (credential-theft emails impersonating banks, couriers or colleagues) before it could be trusted for that job. The final model is a text-only Logistic Regression (F1 ≈ 0.96 on the test set). URL and style features were built and tested, but did not improve results. See [Limitations](#limitations) before drawing any real-world conclusions.

## Dataset

[`zefang-liu/phishing-email-dataset`](https://huggingface.co/datasets/zefang-liu/phishing-email-dataset) on Hugging Face (a copy of the Kaggle "Phishing Email Detection" dataset, LGPL-3.0). It is **not** included in this repo; the notebook downloads it automatically.

| Step | Rows |
|---|---|
| Original | 18,650 |
| After removing placeholder rows (`null`, `empty`, blank) | 18,098 |
| After removing duplicates and empty cleaned text | 17,498 |
| Train / test split (80/20, stratified) | 13,998 / 3,500 |

Class balance after cleaning: about 63% safe, 37% phishing.

**A note on the labels:** the dataset calls the positive class "Phishing Email", but inspection shows it is dominated by spam (pill ads, mortgage offers, adult content, stock-pump newsletters) plus some scam emails. The "Safe" class comes mainly from Enron business emails, an academic mailing list and news feeds. This README uses "phishing" for the dataset's label, but see [Spam or phishing?](#spam-or-phishing).

## Pipeline

1. **Cleaning:** drop placeholders and duplicates, cap text at 5,000 characters, repair URLs split by spaces (`http : / / a . com`), strip HTML, lowercase, keep letters only. Every link is replaced by a placeholder token.
2. **Split before fitting:** stratified 80/20 split; TF-IDF is fitted on the training set only to avoid leakage.
3. **Features:**
   - TF-IDF on unigrams and bigrams (up to 20,000 features)
   - URL features: link count, length, IP-address links, `@` in links, HTTPS count, dots and hyphens in the host
   - Style features: urgency-word count, `!` count, `$` count
4. **Models:** Logistic Regression and Multinomial Naive Bayes.
5. **Evaluation:** accuracy, precision, recall, F1, ROC-AUC, confusion matrices, an ablation study and a threshold analysis.
6. **Interface:** Gradio app showing the verdict and a "red flags" panel.

## Demo

The Gradio app shows a verdict and a "red flags" panel (links found, IP-address links, urgency words). The red flags are extra hints and do not change the score.

**Classic spam: flagged with near-full confidence**

![App: classic spam email](images/app_spam.png)

**Polite credential-theft email: flagged, but with low confidence (0.67)**

The model was trained mostly on spam, so well-written phishing with little spam vocabulary is the kind of email it is least sure about.

![App: polite phishing email](images/app_polite_phishing.png)

**Legitimate marketing email: a false alarm (0.83)**

A known limitation: promotional wording such as "sale" and "free" looks like spam to the model.

![App: legitimate marketing email](images/app_marketing.png)

## Results

### Model comparison (text + URL/style features)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.9746 | 0.9599 | **0.9724** | **0.9661** | 0.9963 |
| Naive Bayes | 0.9697 | **0.9815** | 0.9363 | 0.9584 | **0.9968** |

On 1,304 phishing emails in the test set, Logistic Regression missed 36 and raised 53 false alarms. Naive Bayes missed 83 and raised 23. Logistic Regression was chosen because missing phishing is usually the costlier mistake.

![Confusion matrices](images/confusion_matrices.png)

*Confusion matrices for the text + URL/style models on the 3,500-email test set.*

### Ablation: do the URL and style features help?

| Features | Model | Recall | F1 |
|---|---|---|---|
| Text only | Logistic Regression | 0.9778 | 0.9718 |
| Text + URL/style | Logistic Regression | 0.9724 | 0.9661 |
| Text only | Naive Bayes | 0.9363 | 0.9584 |
| Text + URL/style | Naive Bayes | 0.9363 | 0.9584 |

**No.** Logistic Regression was slightly worse with the extra features and Naive Bayes was unchanged. In this dataset only about a third of emails contain links, and links look similar in both classes. The urgency-style features mostly repeat information already present in the words. The final model is therefore text-only. The URL and style features are kept only to power the explanation panel in the app.

### Leakage analysis

Inspecting the words the model relied on showed it was partly learning **where emails came from**, not what makes them suspicious:

- "Safe" words included `enron`, `vince`, `ect`, `linguistics`, `edu`, `cnet`
- A "phishing" word was `spamassassin sightings`, from a mailing list

Removing these source-specific words (plus the link placeholder token) lowered the score:

| Stage | F1 |
|---|---|
| Text only, no removal | 0.9718 |
| After first round of removal | 0.9628 |
| After second round (final model) | **0.9597** |

The roughly 1.2-point drop is the part of the original score that came from recognizing email sources. **The final reported result is Logistic Regression, text only, leak words removed: Precision 0.9601, Recall 0.9594, F1 0.9597.**

![Top words in the final model](images/top_words_final.png)

*Words with the strongest influence in the final model. Before the cleanup, the "safe" side was dominated by source-specific words such as `enron`, `vince` and `linguistics`.*

### Threshold analysis (final model)

| Threshold | Recall | Precision | Missed phishing | False alarms |
|---|---|---|---|---|
| 0.3 | 0.989 | 0.854 | 14 | 220 |
| 0.4 | 0.981 | 0.926 | 25 | 102 |
| **0.5** | 0.959 | 0.960 | 53 | 52 |
| 0.6 | 0.920 | 0.981 | 104 | 23 |
| 0.7 | 0.850 | 0.988 | 195 | 14 |

The default 0.5 balances both kinds of mistakes. A security-focused deployment might choose a lower threshold and accept more false alarms. The threshold was **not** tuned on the test set.

### Hand-written examples (outside the dataset)

| Email | Phishing probability |
|---|---|
| Classic spam ("FREE viagra online!!!") | 1.00 |
| Polite credential-theft message | 0.67 |
| Legitimate marketing email | 0.83 (false alarm) |
| Normal business email | 0.08 |

Four examples are a demonstration, not evidence of real-world performance.

## Limitations

- **Effectively a spam detector.** Most of the "phishing" class is classic spam (pills, mortgage offers, adult content, stock-pump newsletters), not credential theft. The model learned spam vocabulary, so it has **not been shown to detect real phishing**. A polite, well-written credential-theft email I wrote by hand scored only 0.67, far less confident than spam, even though it is the more dangerous kind.
- **Source bias.** The safe class comes from a few sources (Enron emails, an academic mailing list, news feeds). Despite removing obvious fingerprint words, subtler source signals remain, so the test score is likely optimistic.
- **Marketing false alarms.** Legitimate marketing email using words like "sale" and "free" is flagged as phishing, and no threshold fixes this without letting real phishing through.
- **Bag-of-words.** TF-IDF ignores word order, meaning and context beyond two-word phrases.
- **Weak link signal.** The dataset has had most HTML removed and has few links, so URL features could not show their value.
- **Not a security product.** This is a learning project.

## Spam or phishing?

**In practice, spam.** The dataset's "phishing" label covers mostly spam and scam email, so this project demonstrates a complete spam-detection workflow (cleaning, TF-IDF, model comparison, leakage analysis, threshold analysis, a demo app), but it cannot claim to identify real phishing.

Real phishing usually impersonates a bank, courier or colleague and often reads like polite, ordinary business writing, with little of the spam vocabulary the model learned. Detecting it needs training data that contains real phishing emails, sender and header information, and evaluation on sources the model has not seen. See [Future work](#future-work).

## Is it "context-aware"?

Only in a limited sense. The system combines text and URL/style signals for **explanations**, but the verdict itself comes from text alone, because the extra features did not improve results here.

## Future work

- Train on data with **real phishing** (for example the Nazario corpus or the Phishing Pot honeypot collection) and a wider range of legitimate email, including marketing and business mail
- Evaluate **across sources**: train on some corpora and test on one the model has never seen, so the score is not inflated by source fingerprints
- Add sender, subject and header features (for example, display-name versus sender-domain mismatch)
- Detect link-text mismatch using raw HTML
- Try a transformer model (DistilBERT or BERT) that reads words in context
- Choose the decision threshold on a separate validation set
- Cross-dataset evaluation: train on one source, test on another

## Run it

1. Open `phishing_detection.ipynb` in Google Colab.
2. Run **Runtime → Restart session and run all**.
3. The first cells install and download everything. The last cell launches the Gradio app.

Install locally with `pip install -r requirements.txt`.

## Tech stack

Python, Pandas, NumPy, scikit-learn, SciPy, Matplotlib, Seaborn, Hugging Face `datasets`, Gradio, joblib.

## License

Code: choose a license (for example MIT). Dataset: LGPL-3.0, see the [dataset page](https://huggingface.co/datasets/zefang-liu/phishing-email-dataset).
