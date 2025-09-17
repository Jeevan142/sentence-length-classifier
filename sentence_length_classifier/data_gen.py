# data_gen.py
import random
import csv

# A small corpus of common words to create synthetic but realistic sentences.
WORDS = """
the a and to is in it you that he was for on are as with his they I at be this have from or one had by word but not what
all were we when your can said there use an each which she do how their if will up other about out many then them these
so some her would make like him into time has look two more write go see number no way could people my than first water
been call who oil its now find long down day did get come made may part
""".split()

def make_sentence(min_w, max_w):
    length = random.randint(min_w, max_w)
    # Randomly choose words and sometimes insert punctuation
    words = [random.choice(WORDS) for _ in range(length)]
    sentence = " ".join(words).capitalize() + random.choice([".", "!", "?"])
    return sentence

def generate_dataset(n_per_class=15000, filename="dataset.csv"):
    rows = []
    # Short: 1-5 words
    for _ in range(n_per_class):
        rows.append((make_sentence(1,5), "short"))
    # Medium: 6-15 words
    for _ in range(n_per_class):
        rows.append((make_sentence(6,15), "medium"))
    # Large: 16-40 words
    for _ in range(n_per_class):
        rows.append((make_sentence(16,40), "large"))

    random.shuffle(rows)
    with open(filename, "w", newline='', encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sentence", "label"])
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {filename}")

if __name__ == "__main__":
    generate_dataset()
