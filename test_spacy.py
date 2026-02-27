import spacy

nlp = spacy.load("en_core_web_sm")

text = "We are looking for a Python developer with machine learning experience."

doc = nlp(text)

for token in doc:
    print(token.text, token.pos_)