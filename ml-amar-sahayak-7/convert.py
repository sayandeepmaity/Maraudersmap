import pandas as pd

# Load your text dataset
lines = open("data/odia-english-corus.txt", "r", encoding="utf-8").read().splitlines()

data = []
for line in lines:
    if "||" in line:
        en, oria = line.split("||", 1)  # split only on first occurrence
        en, oria = en.strip(), oria.strip()
        # English to Odia
        data.append({"source": en, "target": oria})
        # Odia to English
        data.append({"source": oria, "target": en})

df = pd.DataFrame(data)
df.to_csv("data/odia_english_bidirectional.csv", index=False)
print("CSV file saved to data/odia_english_bidirectional.csv")
