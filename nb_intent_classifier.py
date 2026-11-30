"""
Naive Bayes Classifier for University FAQ Chatbot
Intent Recognition System
Author: [Your Name]
Course: COMP1827 AI
"""

import numpy as np
from collections import defaultdict, Counter
import re
import math


class NaiveBayesClassifier:
    """
    Multinomial Naive Bayes classifier for text classification
    Used for intent recognition in FAQ chatbot
    """

    def __init__(self, alpha=1.0):
        """
        Initialize the Naive Bayes classifier

        Args:
            alpha: Laplace smoothing parameter (default=1.0)
        """
        self.alpha = alpha
        self.class_priors = {}  # P(class)
        self.word_probs = {}  # P(word|class)
        self.vocabulary = set()
        self.classes = []

    def preprocess(self, text):
        """
        Preprocess text: lowercase, tokenize, remove punctuation

        Args:
            text: Input string

        Returns:
            List of tokens
        """
        text = text.lower()
        text = re.sub(r'[^\w\s]', '', text)
        tokens = text.split()
        return tokens

    def train(self, X_train, y_train):
        """
        Train the Naive Bayes classifier

        Args:
            X_train: List of training texts
            y_train: List of corresponding labels (intents)
        """
        # Get unique classes
        self.classes = list(set(y_train))
        n_samples = len(y_train)

        # Calculate class priors P(class)
        class_counts = Counter(y_train)
        for cls in self.classes:
            self.class_priors[cls] = class_counts[cls] / n_samples

        # Build vocabulary and count words per class
        word_counts = {cls: defaultdict(int) for cls in self.classes}
        class_word_totals = {cls: 0 for cls in self.classes}

        for text, label in zip(X_train, y_train):
            tokens = self.preprocess(text)
            for token in tokens:
                self.vocabulary.add(token)
                word_counts[label][token] += 1
                class_word_totals[label] += 1

        # Calculate word probabilities P(word|class) with Laplace smoothing
        vocab_size = len(self.vocabulary)
        self.word_probs = {cls: {} for cls in self.classes}

        for cls in self.classes:
            for word in self.vocabulary:
                count = word_counts[cls][word]
                # Laplace smoothing
                self.word_probs[cls][word] = (count + self.alpha) / \
                                             (class_word_totals[cls] + self.alpha * vocab_size)

    def predict(self, text):
        """
        Predict the class (intent) for a given text

        Args:
            text: Input query string

        Returns:
            Predicted class label and confidence scores
        """
        tokens = self.preprocess(text)

        # Calculate log probabilities to avoid underflow
        class_scores = {}

        for cls in self.classes:
            # Start with log prior
            log_prob = math.log(self.class_priors[cls])

            # Add log probabilities for each word
            for token in tokens:
                if token in self.vocabulary:
                    log_prob += math.log(self.word_probs[cls][token])

            class_scores[cls] = log_prob

        # Get predicted class (highest log probability)
        predicted_class = max(class_scores, key=class_scores.get)

        # Convert log probs to probabilities for confidence
        max_score = max(class_scores.values())
        exp_scores = {cls: math.exp(score - max_score) for cls, score in class_scores.items()}
        total = sum(exp_scores.values())
        confidences = {cls: score / total for cls, score in exp_scores.items()}

        return predicted_class, confidences


class UniversityFAQChatbot:
    """
    University FAQ Chatbot using Naive Bayes for intent recognition
    """

    def __init__(self):
        self.classifier = NaiveBayesClassifier(alpha=1.0)
        self.responses = {}
        self.trained = False

    def setup_training_data(self):
        """
        Define training data: questions mapped to intents
        """
        # Training questions for each intent
        training_data = {
            'admissions': [
                "How do I apply to the university?",
                "What are the admission requirements?",
                "When is the application deadline?",
                "How can I submit my application?",
                "What documents do I need for admission?",
                "Tell me about the admission process",
                "How do I get admitted?",
                "What are the entry requirements?",
                "When can I apply?",
                "Application procedure for new students"
            ],
            'fees': [
                "How much are the tuition fees?",
                "What is the cost of studying here?",
                "Do you offer scholarships?",
                "Can I get financial aid?",
                "How do I pay my fees?",
                "What are the payment deadlines?",
                "Are there any fee waivers?",
                "Tell me about the costs",
                "How expensive is it to study here?",
                "What fees do I need to pay?"
            ],
            'courses': [
                "What courses do you offer?",
                "Tell me about computer science program",
                "What can I study here?",
                "Do you have engineering courses?",
                "What are the available majors?",
                "Course catalog information",
                "What subjects can I take?",
                "Tell me about the curriculum",
                "What programs are available?",
                "Do you offer online courses?"
            ],
            'campus': [
                "Where is the campus located?",
                "How do I get to the university?",
                "Tell me about campus facilities",
                "Is there student accommodation?",
                "What facilities are available?",
                "Do you have a library?",
                "Tell me about the campus",
                "Where can I stay?",
                "What is campus life like?",
                "Are there sports facilities?"
            ],
            'contact': [
                "How can I contact the university?",
                "What is your email address?",
                "How do I reach admissions office?",
                "Can I visit the campus?",
                "Who should I talk to?",
                "Contact information please",
                "How do I get in touch?",
                "What is your phone number?",
                "Where is the information desk?",
                "I need to speak to someone"
            ]
        }

        # Prepare training data
        X_train = []
        y_train = []

        for intent, questions in training_data.items():
            for question in questions:
                X_train.append(question)
                y_train.append(intent)

        return X_train, y_train

    def setup_responses(self):
        """
        Define responses for each intent
        """
        self.responses = {
            'admissions': """
            To apply to our university:
            1. Visit our online application portal at www.university.edu/apply
            2. Submit required documents (transcripts, test scores, personal statement)
            3. Application deadline is January 15th for Fall admission
            4. You'll receive a decision within 6-8 weeks
            For more details, contact admissions@university.edu
            """,
            'fees': """
            Tuition Fees Information:
            - Undergraduate: £9,250 per year (UK students)
            - International: £15,000-£25,000 per year
            - Scholarships available for eligible students
            - Payment plans can be arranged
            Visit www.university.edu/fees or contact finance@university.edu
            """,
            'courses': """
            We offer a wide range of courses including:
            - Computer Science & AI
            - Engineering (Civil, Mechanical, Electrical)
            - Business & Management
            - Natural Sciences
            - Arts & Humanities
            View our full course catalog at www.university.edu/courses
            """,
            'campus': """
            Campus Information:
            - Main campus located in [City Center]
            - Modern library open 24/7 during term time
            - Student accommodation available on campus
            - Sports center, cafeterias, and study spaces
            - Excellent transport links (bus, train, metro)
            Visit www.university.edu/campus for virtual tour
            """,
            'contact': """
            Contact Information:
            - General Enquiries: info@university.edu
            - Phone: +44 (0)123 456 7890
            - Admissions Office: admissions@university.edu
            - Visit us: Monday-Friday, 9am-5pm
            - Address: University Building, City, Postcode
            We're here to help!
            """
        }

    def train(self):
        """
        Train the chatbot's classifier
        """
        X_train, y_train = self.setup_training_data()
        self.classifier.train(X_train, y_train)
        self.setup_responses()
        self.trained = True
        print("Chatbot trained successfully!")
        print(f"Trained on {len(X_train)} examples across {len(set(y_train))} intents")

    def get_response(self, user_query):
        """
        Get response for user query

        Args:
            user_query: User's question

        Returns:
            Response string and confidence
        """
        if not self.trained:
            return "Chatbot not trained yet. Please train first.", {}

        predicted_intent, confidences = self.classifier.predict(user_query)
        response = self.responses.get(predicted_intent, "I'm not sure how to answer that.")

        return predicted_intent, response, confidences

    def chat(self):
        """
        Interactive chat loop
        """
        print("\n" + "=" * 60)
        print("University FAQ Chatbot - Naive Bayes Intent Classifier")
        print("=" * 60)
        print("Ask me anything about the university!")
        print("Type 'quit' or 'exit' to end the conversation")
        print("=" * 60 + "\n")

        while True:
            user_input = input("You: ").strip()

            if user_input.lower() in ['quit', 'exit', 'bye']:
                print("\nChatbot: Thank you for using University FAQ Chatbot. Goodbye!")
                break

            if not user_input:
                continue

            intent, response, confidences = self.get_response(user_input)

            print(f"\nChatbot (Intent: {intent}, Confidence: {confidences[intent]:.2%}):")
            print(response)
            print("\n" + "-" * 60 + "\n")


def evaluate_classifier(chatbot):
    """
    Evaluate the classifier with test examples
    """
    print("\n" + "=" * 60)
    print("CLASSIFIER EVALUATION")
    print("=" * 60 + "\n")

    # Test questions
    test_questions = [
        "What's the application deadline?",
        "How much does it cost to study?",
        "What programs do you have?",
        "Where is the university?",
        "I need help with my application",
        "Can I get a scholarship?",
        "Do you have computer science?",
        "How do I contact you?"
    ]

    correct = 0
    total = len(test_questions)

    for question in test_questions:
        intent, response, confidences = chatbot.get_response(question)
        print(f"Q: {question}")
        print(f"Predicted Intent: {intent} (Confidence: {confidences[intent]:.2%})")
        print(f"Top 3 predictions: {sorted(confidences.items(), key=lambda x: x[1], reverse=True)[:3]}")
        print("-" * 60)


# Main execution
if __name__ == "__main__":
    # Create and train chatbot
    chatbot = UniversityFAQChatbot()
    chatbot.train()

    # Evaluate
    evaluate_classifier(chatbot)

    # Start interactive chat
    chatbot.chat()