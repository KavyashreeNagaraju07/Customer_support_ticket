## Customer Support Ticket Classification System
## Project Overview

Modern customer support teams handle thousands of tickets daily. Manually triaging these tickets—deciding which team should handle them and how urgent they are—is slow, inconsistent, and expensive.

This project builds an end-to-end machine learning system that automatically classifies incoming customer support tickets into:

Queue – the appropriate support category or team

Priority – the urgency level of the ticket

The system is designed to be:

Simple and explainable

Fast enough for real-time use

Easy to deploy as an API

It combines classical NLP techniques with production-ready engineering practices.

## Business Problem

Customer support workflows often suffer from:

Delayed response times due to manual ticket routing

Inconsistent prioritization based on human judgment

Scalability issues during peak ticket volumes

By automating ticket classification, support teams can:

Reduce first-response time

Route tickets to the right team immediately

Ensure high-priority issues are addressed faster

Scale support operations without increasing headcount

## Solution Summary

This project implements two independent text classification models:

Queue Prediction Model – determines the correct support queue

Priority Prediction Model – predicts the urgency of the ticket

Both models:

Use the ticket subject and body as text input

Are trained using TF-IDF features + Logistic Regression

Are exposed through a FastAPI service for real-time inference

## Data Processing Strategy

Each ticket consists of:

subject (optional)

body (required)

During training and inference, text is constructed as:

<subject>

<body>


This ensures:

Context from the subject is preserved

The model learns from the full ticket content

Inference logic exactly matches training logic (no data leakage)

Rows missing required labels or body text are excluded from training to maintain data quality.

## Modeling Approach

The project intentionally uses classical NLP models instead of large language models to ensure:

Low latency

Low cost

High interpretability

Easy retraining and debugging

## Model Pipeline

Text Vectorization: TF-IDF

Unigrams only (performance + speed)

Vocabulary capped for memory efficiency

Classifier: Logistic Regression

Training: 80/20 train-test split

Evaluation Metric: Accuracy

Two separate pipelines are trained and stored:

queue_model.pkl

priority_model.pkl

This separation allows independent improvement of each task.

## System Architecture
Raw Ticket Data (CSV)
        ↓
Text Construction (subject + body)
        ↓
TF-IDF Vectorization
        ↓
Logistic Regression Models
        ↓
Saved Models (.pkl)
        ↓
FastAPI Inference Service

## API Design

The system exposes a single REST endpoint:

POST /predict

### Input
{
  "subject": "Refund request",
  "body": "I was charged twice for my subscription."
}

### Output
{
  "queue": "Billing",
  "priority": "High"
}


The API is stateless, fast, and suitable for integration with:

Ticketing platforms

CRM systems

Internal support tools

## Engineering Highlights

Shared text preprocessing logic for training and inference

Clear separation of concerns:

data.py → text construction

train.py → model training

predict.py → inference logic

api.py → service layer

Config-driven paths and column names

Persisted models and evaluation reports

Production-ready FastAPI deployment

## Model Artifacts & Reports

After training, the following artifacts are generated:

Trained models:

Queue classifier

Priority classifier

Evaluation reports:

Accuracy metrics stored as JSON

This ensures reproducibility and auditability of results.

## Use Cases

Automated ticket routing

Priority-based SLA enforcement

Support workload balancing

Analytics on incoming ticket trends

Foundation for future AI-assisted support systems
