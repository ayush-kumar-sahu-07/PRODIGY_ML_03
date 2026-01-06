# Task-03: Cat vs Dog Classification using SVM

## Objective
To classify images of cats and dogs using a Support Vector Machine (SVM).

## Dataset
Dogs vs Cats dataset from Kaggle.
A balanced subset of 400 images (200 cats and 200 dogs) was used.

All images are stored in a single `train` folder.
Class labels are inferred from file names:
- cat.*.jpg → Cat
- dog.*.jpg → Dog

## Methodology
- Images resized to 64×64 pixels
- Converted to grayscale
- Flattened into feature vectors
- Linear SVM used for classification

## Why a Subset?
Using a limited dataset ensures:
- Faster training
- Clear demonstration of ML concepts
- Internship-level implementation suitable for evaluation

## How to Run
1. Install dependencies:
   pip install -r requirements.txt

2. Run the program:
   python main.py

## Output
- Classification accuracy
- Precision, recall, and F1-score

This project is implemented using pure Python (.py files only)
and follows best practices suitable for internship evaluation.
