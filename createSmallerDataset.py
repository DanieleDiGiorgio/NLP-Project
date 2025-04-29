import pandas as pd
import sys

if len(sys.argv)>1:
   frac = sys.argv[1]
else:
   frac = 0.1

if len(sys.argv)>2:
   name = sys.argv[2]
else:
   name = "small_dataset.csv"

df = pd.read_csv('full_dataset.csv')
new_df = df.sample(frac=0.1) #random_state=42

print("Original dataset rows:", len(df))
print("Subset dataset rows:", len(new_df))

new_df.to_csv(name, index=False)
print(new_df.head(5))