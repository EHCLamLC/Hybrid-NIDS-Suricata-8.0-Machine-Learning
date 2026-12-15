import pandas as pd

path = r"C:\Users\tom\Downloads\dataset\test\capture20110810.binetflow"
df = pd.read_csv(path, low_memory=False)

print("Số dòng:", len(df))
print("\nCác ngày trong file:")
print(pd.to_datetime(df["StartTime"], errors="coerce").dt.date.value_counts().sort_index())

print("\nCác nhãn phổ biến:")
print(df["Label"].value_counts().head(20))