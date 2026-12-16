# Offline Email Triage

A small Python project for first-line IT support. It learns to categorise **synthetic** emails about account access, connectivity or software. It prints a queue of reply drafts for a person to review. It cannot open a mailbox or send anything.

## Try it

Use Python 3.10+ from the project directory. No packages, accounts or API keys are needed.

```bash
python3 triage.py demo
python3 triage.py evaluate
python3 -m unittest discover -s tests -v
```

On Windows, replace `python3` with `py -3` if that is your Python launcher.

The demo has six input rows and five unique IDs. Three get draft templates; two are marked for review without drafts. An exact duplicate is suppressed. The separate holdout contains nine synthetic examples not present in training. The bundled model gets all nine correct. This is a reproducibility check, not a real-world accuracy estimate.

## Make a new synthetic batch

Copy `fixtures/inbox.csv` and use the same `id,text` header. IDs must be `SYN-` plus 3–6 digits. Each text field must be one line of at most 500 characters. Quote fields containing commas. Run:

```bash
python3 triage.py triage path/to/my-synthetic-inbox.csv
```

Only use invented content. **Do not export an actual mailbox or put personal information, credentials, attachments or real customer messages in this tool.** The input format helps label fake records; it cannot prove the text is synthetic.

## How it works

1. The program learns word frequencies per category from 21 labelled examples using multinomial naive Bayes with Laplace smoothing. It uses these frequencies, not a hand-written keyword routing table, to choose a category.
2. It abstains when there are fewer than two distinct words seen in training, the top score is below 0.70, or the gap between the two highest scores is below 0.25. These thresholds are fixed demo settings.
3. It maps an accepted category to a fixed reply template and marks it for human review. No generated free text, mailbox permissions, network calls or send action exist. The queue contains the synthetic ID and decision, never the raw incoming text.
4. Identical repeated IDs are counted once within a batch. If the same ID appears with different text, the whole batch is rejected; no partial queue is printed. The program also rejects unsupported input and bounds CSV size and row count.

## Limits and authorship

The model has three categories, a small English vocabulary and simple tokenisation. It does not understand intent, detect phishing or protect private data. Its normalised scores are not calibrated probabilities. The training and holdout were hand-written for this demo and use similar vocabulary. Duplicate detection is within one invocation only, not across restarts. The JSON is an offline review artifact, not a message delivery system.

This is an AI-assisted starter. Before sharing it, run the demo yourself, add and explain a new test or feature, and document your actual changes. Do not imply production use or personal authorship of work you did not do. See [LEARNING.md](LEARNING.md) for interview practice.
