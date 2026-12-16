# Learn and demonstrate it

## Five-minute tour

1. Run the demo. Find the three drafts, two abstentions and one suppressed duplicate.
2. Open `fixtures/train.csv`. Explain why adding labelled examples changes the model without editing the draft templates.
3. Find `classify()`. Explain the difference between scoring a message and allowing an action. Here the action is only creating a fixed draft for review; sending is impossible in the code.
4. Run the held-out evaluation and the tests. Explain why 9/9 on similarly styled holdout text would not prove production performance. In this project there are 21 training messages and 9 distinct holdout messages.

## Pick one change to make yourself

- Extend the duplicate test: add two identical rows with leading or trailing spaces and explain whether the normalised rows should produce one draft. Then try an empty body and explain why input validation rejects the batch before classification.
- Add three wholly new synthetic messages written in a different style. Before testing, predict which should be routed and which should abstain. Write down where the model gets it wrong.
- Add a summary that counts drafts and abstentions by category without printing incoming text. Add a test and show the before and after JSON.

In an interview, describe what you built or changed, how you checked it and one failure mode you found. A good 60-second demo starts with one standard request and finishes with a case that the tool leaves for a person rather than guessing.
