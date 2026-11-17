from datasets import load_dataset
import pandas as pd

pd.set_option('display.max_colwidth', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)

#-------------------------------------------
# Load the dataset from Hugging Face Hub
#-------------------------------------------

dataraw = load_dataset("Tobi-Bueck/customer-support-tickets", split="train")
# data = dataraw.set_format(type='pandas')
data = dataraw.to_pandas()

#-------------------------------------------
# # Data Cleaning and Export to CSV
#-------------------------------------------

data_cleaned = data[['subject', 'body', 'answer', 'type', 'priority', 'language']]
data_cleaned.head()

print(f"Count of unique langueages: {data_cleaned['language'].nunique()}")
print(f"Total number of records: {len(data_cleaned)}")
print(f"Number of English records: {(data_cleaned['language']=='en').sum()}")
data_cleaned.to_csv('customer_support_tickets.csv', index=False)