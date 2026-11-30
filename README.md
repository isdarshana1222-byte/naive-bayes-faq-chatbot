# Naive Bayes University FAQ Chatbot

From-scratch Python implementation of a Multinomial Naive Bayes intent recognition classifier for a university FAQ chatbot.

## Features
- Custom text preprocessing (lowercasing, punctuation stripping, tokenization)
- Multinomial Naive Bayes training with Laplace smoothing (`alpha = 1.0`)
- Log-probability summation to prevent floating-point underflow
- Softmax-normalized confidence scores across 5 university FAQ intents (`admissions`, `fees`, `courses`, `campus`, `contact`)
- Automated test runner and interactive CLI chat loop

## Files
- `faq_chatbot.py` — `NBClassifier` implementation, test suite, and interactive CLI chatbot
- `nb_intent_classifier.py` — Extended `NaiveBayesClassifier` class with NumPy and configurable Laplace smoothing

## Run Locally
```bash
python faq_chatbot.py
```
