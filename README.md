Personal Loan Predictor
Business Problem
- A bank wants to market to potential customers, and wants to save money by eliminating people less likely to apply for loans. Using the dataset, I will narrow this search.

Best Model -  GradientBoostingClassifier
PyCaret Timer - 210 Seconds

The PyCaret section ran in 78 s and took about 30 lines
The scikit-learn section ran in 2 s and took about 53 lines
PyCaret was more efficient per line of code and for finding a model; scikit-learn was faster to run and gave me full control over the final pipeline. 

Why the scores differ
PyCaret reported [loan] = .8424
My classification report shows [loan] = .84 
The scores actually didn't end up differing for my data, but if they did differ it would probably be because the models are evaluated on different rows, and my hand-built preprocessing isn't identical to PyCaret's 

Metric that matters.
For my business problem, accuracy matters most because a false positive could cost the bank a potential customer for a loan. If the model states that someone already has a loan, making the less likely to take out another, then the bank could lose a potential customer by not reaching out to them

API Inputs and Results
Input 1 - Result - Yes
{
  "age": 44,
  "job": "technician",
  "marital": "single",
  "education": "secondary",
  "default": "yes",
  "balance": 29,
  "housing": "no"
}

Input 2 - Result - No
{
  "age": 44,
  "job": "technician",
  "marital": "single",
  "education": "secondary",
  "default": "yes",
  "balance": 29,
  "housing": "yes"
}


This change would make sense, as people with mortgages may be less willing to take out a personal loan

AI Usage
Which parts did you write yourself, and which did you have an AI write? Why did you split it that way?
- I wrote the Class section, because it was easier to get the column labels myself and omit the unnecessary information from the data. 

Name one thing the AI got wrong, left out, or that you had to change. If nothing, how did you check its work?
- I had a tough time getting the AI to code properly with the original comparison with PyCaret. I had to go back after submitting and rerun for the proper Confusion Matrix. For some reason it was just spitting back the data not actually opening the Pycaret.
